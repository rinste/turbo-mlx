import Foundation
import MLX
import MLXNN

// Ideogram 4.6's transformer, after `modeling_ideogram4_6.py` in ideogram-oss/ideogram4.6: one stream of
// text, reference and image tokens through 34 blocks modulated by the time. The parameters have the names of
// the published checkpoint (diffusers' layout: separate query, key and value projections).
//
// The reference runs a packed batch: every token has the width of all three kinds, zeroed where it is not its
// own, and a mask keeps the samples of a batch apart. Here a batch is one image, so each kind is projected on
// its own and every token sees every other, which is the same sum. The text and the reference pictures do not
// depend on the time, so they are projected once for an image (`Context`) instead of at each step.

/// `Ideogram4_6Attention`.
final class IdeogramAttention: Module {
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "to_out") var toOut: Linear
    @ModuleInfo(key: "norm_q") var normQ: RMSNorm
    @ModuleInfo(key: "norm_k") var normK: RMSNorm

    let heads: Int
    let headDim: Int

    init(dim: Int, heads: Int) {
        self.heads = heads
        headDim = dim / heads
        _toQ.wrappedValue = Linear(dim, dim, bias: false)
        _toK.wrappedValue = Linear(dim, dim, bias: false)
        _toV.wrappedValue = Linear(dim, dim, bias: false)
        _toOut.wrappedValue = Linear(dim, dim, bias: false)
        _normQ.wrappedValue = RMSNorm(dimensions: dim / heads, eps: 1e-5)
        _normK.wrappedValue = RMSNorm(dimensions: dim / heads, eps: 1e-5)
        super.init()
    }

    /// `rotary`: cosines and sines [1, 1, L, headDim].
    func callAsFunction(_ x: MLXArray, rotary: (cos: MLXArray, sin: MLXArray)) -> MLXArray {
        let (batch, length, dim) = (x.dim(0), x.dim(1), x.dim(2))
        func split(_ y: MLXArray) -> MLXArray { y.reshaped([batch, length, heads, headDim]) }
        func rotated(_ y: MLXArray) -> MLXArray {
            let halves = MLX.split(y, parts: 2, axis: -1)
            return y * rotary.cos + concatenated([-halves[1], halves[0]], axis: -1) * rotary.sin
        }
        let q = rotated(normQ(split(toQ(x))).transposed(0, 2, 1, 3))
        let k = rotated(normK(split(toK(x))).transposed(0, 2, 1, 3))
        let v = split(toV(x)).transposed(0, 2, 1, 3)
        let attended = attend(q, k, v)
        return toOut(attended.transposed(0, 2, 1, 3).reshaped([batch, length, dim]))
    }

    /// MLX's fused attention does not take heads of 256: it computes the scores in full, [heads, L, L], 0.6 GB
    /// at 1024 px and 9 GB at 2048. Past `scoresBudget` bytes the queries go a band at a time, the same math
    /// for each, so that only a band's scores are in memory.
    private func attend(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray) -> MLXArray {
        let scale = 1 / Float(headDim).squareRoot()
        let length = q.dim(2)
        let rows = max(1, Self.scoresBudget / (q.dim(0) * heads * k.dim(2) * q.dtype.size))
        guard length > rows else { return MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none) }
        eval(q, k, v)
        let bands = stride(from: 0, to: length, by: rows).map { start -> MLXArray in
            let band = MLXFast.scaledDotProductAttention(
                queries: q[0..., 0..., start ..< min(start + rows, length), 0...], keys: k, values: v, scale: scale, mask: .none)
            eval(band)
            return band
        }
        return concatenated(bands, axis: 2)
    }

    private static let scoresBudget = 1 << 30
}

/// `Ideogram4_6MLP`: a SiLU-gated feed-forward.
final class IdeogramMLP: Module {
    @ModuleInfo(key: "w1") var w1: Linear
    @ModuleInfo(key: "w2") var w2: Linear
    @ModuleInfo(key: "w3") var w3: Linear

    init(dim: Int, hiddenDim: Int) {
        _w1.wrappedValue = Linear(dim, hiddenDim, bias: false)
        _w2.wrappedValue = Linear(hiddenDim, dim, bias: false)
        _w3.wrappedValue = Linear(dim, hiddenDim, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { w2(silu(w1(x)) * w3(x)) }
}

/// `Ideogram4_6TransformerBlock`: each branch normalized before and after, scaled on the way in and gated
/// by a tanh on the way out.
final class IdeogramBlock: Module {
    @ModuleInfo(key: "attention") var attention: IdeogramAttention
    @ModuleInfo(key: "feed_forward") var feedForward: IdeogramMLP
    @ModuleInfo(key: "attention_norm1") var attentionNorm1: RMSNorm
    @ModuleInfo(key: "attention_norm2") var attentionNorm2: RMSNorm
    @ModuleInfo(key: "ffn_norm1") var ffnNorm1: RMSNorm
    @ModuleInfo(key: "ffn_norm2") var ffnNorm2: RMSNorm
    @ModuleInfo(key: "adaln_modulation") var adalnModulation: Linear

    init(config: IdeogramConfig.Transformer) {
        _attention.wrappedValue = IdeogramAttention(dim: config.dim, heads: config.numHeads)
        _feedForward.wrappedValue = IdeogramMLP(dim: config.dim, hiddenDim: config.intermediateSize)
        _attentionNorm1.wrappedValue = RMSNorm(dimensions: config.dim, eps: config.normEps)
        _attentionNorm2.wrappedValue = RMSNorm(dimensions: config.dim, eps: config.normEps)
        _ffnNorm1.wrappedValue = RMSNorm(dimensions: config.dim, eps: config.normEps)
        _ffnNorm2.wrappedValue = RMSNorm(dimensions: config.dim, eps: config.normEps)
        _adalnModulation.wrappedValue = Linear(config.adalnDim, 4 * config.dim)
        super.init()
    }

    /// `time` [1, 1, adalnDim].
    func callAsFunction(_ x: MLXArray, rotary: (cos: MLXArray, sin: MLXArray), time: MLXArray) -> MLXArray {
        // Scale and gate of the attention, then of the feed-forward.
        let modulation = split(adalnModulation(time), parts: 4, axis: -1)
        let h = x + tanh(modulation[1]) * attentionNorm2(attention(attentionNorm1(x) * (1 + modulation[0]), rotary: rotary))
        return h + tanh(modulation[3]) * ffnNorm2(feedForward(ffnNorm1(h) * (1 + modulation[2])))
    }
}

/// `Ideogram4_6EmbedScalar`: the time's sinusoid (1e4 · t, sines then cosines) through two layers.
final class IdeogramTimeEmbedding: Module {
    @ModuleInfo(key: "mlp_in") var mlpIn: Linear
    @ModuleInfo(key: "mlp_out") var mlpOut: Linear

    let dim: Int

    init(dim: Int) {
        self.dim = dim
        _mlpIn.wrappedValue = Linear(dim, dim)
        _mlpOut.wrappedValue = Linear(dim, dim)
        super.init()
    }

    /// The sinusoid [1, dim] of a time, its frequencies and phases in float32 as the reference's.
    func sinusoid(_ time: Float) -> MLXArray {
        let half = dim / 2
        let step = log(1e4) / Double(half - 1)
        let frequencies = MLXArray((0 ..< half).map { Float(exp(-Double($0) * step)) })
        let phases = (1e4 * time) * frequencies
        return concatenated([sin(phases), cos(phases)], axis: -1).reshaped([1, dim])
    }

    func callAsFunction(_ time: Float, dtype: DType) -> MLXArray { mlpOut(silu(mlpIn(sinusoid(time).asType(dtype)))) }
}

/// `Ideogram4_6FinalLayer`: a plain layer norm, scaled by the time, then the velocity.
final class IdeogramFinalLayer: Module {
    @ModuleInfo(key: "linear") var linear: Linear
    @ModuleInfo(key: "adaln_modulation") var adalnModulation: Linear

    init(config: IdeogramConfig.Transformer) {
        _linear.wrappedValue = Linear(config.dim, config.inChannels)
        _adalnModulation.wrappedValue = Linear(config.adalnDim, config.dim)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, time: MLXArray) -> MLXArray {
        // The time comes in with its SiLU already applied; the reference applies another here.
        linear(MLXFast.layerNorm(x, eps: 1e-6) * (1 + adalnModulation(silu(time))))
    }
}

public final class IdeogramTransformer: Module {
    @ModuleInfo(key: "input_proj") var inputProj: Linear
    @ModuleInfo(key: "ref_latent_proj") var refLatentProj: Linear
    @ModuleInfo(key: "llm_cond_norm") var llmCondNorm: RMSNorm
    @ModuleInfo(key: "llm_cond_proj") var llmCondProj: Linear
    @ModuleInfo(key: "t_embedding") var tEmbedding: IdeogramTimeEmbedding
    @ModuleInfo(key: "adaln_proj") var adalnProj: Linear
    @ModuleInfo(key: "embed_image_indicator") var embedImageIndicator: Embedding
    @ModuleInfo(key: "reference_latent_indicator") var referenceLatentIndicator: Embedding
    @ModuleInfo(key: "layers") var layers: [IdeogramBlock]
    @ModuleInfo(key: "final_layer") var finalLayer: IdeogramFinalLayer

    public let config: IdeogramConfig.Transformer

    /// The image's positions start here, so that they never meet the text's or the references'.
    static let imagePositionOffset = 65536

    /// What an image's steps share: the projected text and reference tokens, the positions' cosines and
    /// sines for the whole sequence.
    public struct Context {
        /// [1, text + references, dim].
        let tokens: MLXArray
        let rotary: (cos: MLXArray, sin: MLXArray)
    }

    public init(config: IdeogramConfig.Transformer) {
        self.config = config
        _inputProj.wrappedValue = Linear(config.inChannels, config.dim)
        _refLatentProj.wrappedValue = Linear(config.refInChannels, config.dim)
        _llmCondNorm.wrappedValue = RMSNorm(dimensions: config.llmFeaturesDim, eps: 1e-6)
        _llmCondProj.wrappedValue = Linear(config.llmFeaturesDim, config.dim)
        _tEmbedding.wrappedValue = IdeogramTimeEmbedding(dim: config.dim)
        _adalnProj.wrappedValue = Linear(config.dim, config.adalnDim)
        _embedImageIndicator.wrappedValue = Embedding(embeddingCount: 2, dimensions: config.dim)
        _referenceLatentIndicator.wrappedValue = Embedding(embeddingCount: 2, dimensions: config.dim)
        _layers.wrappedValue = (0 ..< config.numLayers).map { _ in IdeogramBlock(config: config) }
        _finalLayer.wrappedValue = IdeogramFinalLayer(config: config)
        super.init()
    }

    /// The weights' dtype (a norm's: quantized projections pack theirs).
    public var dtype: DType { llmCondNorm.weight.dtype }

    /// The checkpoint's keys under the module's names, without the derived rotary frequencies.
    public static func keys(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var mapped: [String: MLXArray] = [:]
        for (key, value) in weights where !key.hasPrefix("rotary_emb.") {
            mapped[key.replacingOccurrences(of: ".to_out.0.", with: ".to_out.")] = value
        }
        return mapped
    }

    // MARK: Positions

    /// The (t, h, w) positions of a sequence: the text's index on all three axes, then the references' grids
    /// as Qwen-VL numbers pictures (each starts one past the longer side of the one before), then the image's.
    public static func positions(text: Int, references: [(height: Int, width: Int)], height: Int, width: Int) -> MLXArray {
        var values: [Int32] = []
        func append(_ t: Int, _ h: Int, _ w: Int) { values += [Int32(t), Int32(h), Int32(w)] }
        for index in 0 ..< text { append(index, index, index) }
        var start = text
        for grid in references {
            for row in 0 ..< grid.height {
                for column in 0 ..< grid.width { append(start, start + row, start + column) }
            }
            start += max(grid.height, grid.width) + 1
        }
        let offset = imagePositionOffset
        for row in 0 ..< height {
            for column in 0 ..< width { append(offset, offset + row, offset + column) }
        }
        return MLXArray(values, [values.count / 3, 3])
    }

    /// `Ideogram4_6MRoPE`: every position times the frequencies, in float32 (at 65536 and past it each
    /// product is rounded, and the model learned with those roundings), interleaved: of the first
    /// `3 · mropeSection` frequencies, every third takes the row and the next one the column, all the
    /// others the first axis. Cosines and sines [1, 1, L, headDim], the halves alike, in `dtype`.
    public func rotary(positions: MLXArray, dtype: DType) -> (cos: MLXArray, sin: MLXArray) {
        let half = config.headDim / 2
        let frequencies = (0 ..< half).map { index -> Float in
            1 / Float(pow(config.ropeTheta, Double(Float(2 * index) / Float(config.headDim))))
        }
        var axes = [Int32](repeating: 0, count: half)
        for axis in 1 ... 2 {
            for index in stride(from: axis, to: min(half, 3 * config.mropeSection[axis]), by: 3) { axes[index] = Int32(axis) }
        }
        let phases = positions.asType(.float32).take(MLXArray(axes), axis: 1) * MLXArray(frequencies)
        let both = concatenated([phases, phases], axis: -1).reshaped([1, 1, positions.dim(0), config.headDim])
        return (cos(both).asType(dtype), sin(both).asType(dtype))
    }

    // MARK: Forward

    /// Projects what does not change from step to step: the prompt's features [1, S, llmFeaturesDim], the
    /// reference tokens [1, R, refInChannels] with the grid of each picture, and the image's grid.
    /// `computeType`: the activations', the weights' by default (float32 to measure what rounding moves).
    public func context(
        text: MLXArray, references: MLXArray? = nil, referenceGrids: [(height: Int, width: Int)] = [], height: Int, width: Int,
        computeType: DType? = nil
    ) -> Context {
        let dtype = computeType ?? self.dtype
        let (notImage, notReference) = (embedImageIndicator(MLXArray(Int32(0))), referenceLatentIndicator(MLXArray(Int32(0))))
        var tokens = llmCondProj(llmCondNorm(text.asType(dtype))) + notImage + notReference
        if let references {
            let projected = refLatentProj(references.asType(dtype)) + notImage + referenceLatentIndicator(MLXArray(Int32(1)))
            tokens = concatenated([tokens, projected], axis: 1)
        }
        let positions = Self.positions(text: text.dim(1), references: referenceGrids, height: height, width: width)
        let rotary = rotary(positions: positions, dtype: tokens.dtype)
        eval(tokens, rotary.cos, rotary.sin)
        return Context(tokens: tokens, rotary: rotary)
    }

    /// The velocity [1, N, inChannels] (towards the image, in float32) of the image tokens `latents`
    /// [1, N, inChannels] at `time`, 0 for noise and 1 for the image.
    public func callAsFunction(_ latents: MLXArray, time: Float, context: Context) -> MLXArray {
        let dtype = context.tokens.dtype
        // The reference rounds the time to the weights' precision before it embeds it.
        let rounded = MLXArray(time).asType(self.dtype).asType(.float32).item(Float.self)
        let modulation = silu(adalnProj(tEmbedding(rounded, dtype: dtype))).expandedDimensions(axis: 1)
        let image = inputProj(latents.asType(dtype)) + embedImageIndicator(MLXArray(Int32(1))) + referenceLatentIndicator(MLXArray(Int32(0)))
        var h = concatenated([context.tokens, image], axis: 1)
        for layer in layers { h = layer(h, rotary: context.rotary, time: modulation) }
        return finalLayer(h[0..., context.tokens.dim(1)..., 0...], time: modulation).asType(.float32)
    }
}
