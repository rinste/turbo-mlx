import Foundation
import MLX
import MLXNN

/// Ideogram 4.6 (Ideogram Non-Commercial Model Agreement): thirteen of Qwen3-VL-8B's hidden states for the
/// prompt, a 9.3B single-stream transformer, FLUX.2's VAE. Distilled to 12 steps without guidance; makes an
/// image from a prompt (plain words, or Ideogram's JSON captions) and edits pictures, putting back the pixels
/// the edit left alone (`IdeogramReferences`, `IdeogramSnapback`). Reads mflux's checkpoints and the diffusers
/// folders of `ideogram-ai/Ideogram-4.6-dev` alike, quantizing an unquantized one on loading when asked.
public final class IdeogramModel: PreviewingFamilyModel, LoRAAdaptable {
    public let config: IdeogramConfig
    public let modelPath: URL
    public let vae: Flux2VAE
    private let vaePrecision: DType
    public private(set) var bits: Int?
    /// Save memory: the text encoder (8.6 GB in 8 bits) goes once the job's prompts are encoded, the
    /// transformer (9.9 GB) once the image is denoised, so the two are never in memory together and the
    /// decode, which from 1024 px takes more than the steps do, has it to itself.
    public var lowRam = false {
        // Turned on after an image without it, which left the text encoder and the transformer both in memory.
        didSet { if lowRam, residentTextEncoder != nil { releaseTransformer() } }
    }
    private var residentTransformer: IdeogramTransformer?
    private var residentTextEncoder: Qwen3TextEncoder?
    private let loadingBits: Int?
    private var tokenizer: TemplatePrompter?
    private var promptCache: [String: MLXArray] = [:]
    public let loras = LoRAAdapters(table: .ideogram)
    /// The transformer, nil once Save memory has released it: `transformer` puts the LoRAs back on the one
    /// it reads again.
    public var adaptedModule: Module? { residentTransformer }

    /// `_tokenize`'s template. With reference pictures the reference leaves out the last turn, three tokens:
    /// the encoder never looks ahead, so the states before them are the same and `features` drops theirs.
    public static let template = "<|im_start|>user\n{}<|im_end|>\n" + assistantTurn
    public static let assistantTurn = "<|im_start|>assistant\n"
    public static let assistantTokens = 3

    /// Loads the checkpoint at `modelPath`. `quantize` (4, 6, 8) applies to an unquantized one, the linears of
    /// the transformer and the text encoder in groups of 64.
    public init(modelPath: URL, quantize: Int? = nil, loadTokenizer: Bool = true, vaePrecision: DType = .bfloat16) throws {
        self.modelPath = modelPath
        self.vaePrecision = vaePrecision
        config = IdeogramConfig(modelPath: modelPath)
        var checkpoint = Checkpoint(root: modelPath)
        var vaeWeights = try checkpoint.loadComponent("vae")
        // mflux saves its convolutions in MLX's layout, diffusers in PyTorch's.
        if checkpoint.mfluxVersion == nil { vaeWeights = Flux3Model.originalVAEKeys(vaeWeights) }
        vae = Flux2VAE(precision: vaePrecision, stepwise: true)
        try WeightLoading.apply(vaeWeights.mapValues { $0.dtype.isFloatingPoint ? $0.asType(vaePrecision) : $0 }, to: vae,
                                ignoring: { $0.hasSuffix("num_batches_tracked") })
        let (transformer, stored) = try Self.loadTransformer(modelPath: modelPath, config: config, quantize: quantize)
        residentTransformer = transformer
        loadingBits = stored == nil ? quantize : nil
        bits = stored ?? quantize
        residentTextEncoder = try Self.loadTextEncoder(modelPath: modelPath, config: config, quantize: loadingBits)
        if loadTokenizer {
            tokenizer = try TemplatePrompter(folder: modelPath.appending(path: "tokenizer", directoryHint: .isDirectory),
                                             template: Self.template, maxLength: nil, addSpecialTokens: false)
        }
    }

    /// Every linear in groups of 64.
    static func quantize(_ module: Module, bits: Int) {
        MLXNN.quantize(model: module, groupSize: 64, bits: bits) { _, layer in
            (layer as? Linear).map { $0.weight.dim(1) % 64 == 0 } ?? false
        }
    }

    /// The transformer from the checkpoint (lazily: its weights are read when it first runs), and the bits it
    /// was saved with.
    static func loadTransformer(modelPath: URL, config: IdeogramConfig, quantize: Int?) throws -> (IdeogramTransformer, bits: Int?) {
        let transformer = IdeogramTransformer(config: config.transformer)
        var checkpoint = Checkpoint(root: modelPath)
        try WeightLoading.apply(IdeogramTransformer.keys(try checkpoint.loadComponent("transformer")), to: transformer)
        if let quantize, checkpoint.bits == nil { Self.quantize(transformer, bits: quantize) }
        return (transformer, checkpoint.bits)
    }

    /// The transformer, read again (its LoRAs with it) if Save memory had released it.
    public var transformer: IdeogramTransformer {
        get throws {
            if let residentTransformer { return residentTransformer }
            let (transformer, _) = try Self.loadTransformer(modelPath: modelPath, config: config, quantize: loadingBits)
            for line in try loras.reapply(on: transformer) { Emitter.shared.log(line + " (again, on the reloaded transformer)") }
            residentTransformer = transformer
            return transformer
        }
    }

    /// The text encoder from the checkpoint (lazily: its weights are read when it first runs).
    static func loadTextEncoder(modelPath: URL, config: IdeogramConfig, quantize: Int?) throws -> Qwen3TextEncoder {
        let encoder = Qwen3TextEncoder(config: config.textEncoder)
        var checkpoint = Checkpoint(root: modelPath)
        try WeightLoading.apply(textEncoderKeys(try checkpoint.loadComponent("text_encoder")), to: encoder)
        if let quantize { Self.quantize(encoder, bits: quantize) }
        return encoder
    }

    /// The text encoder's keys: Qwen3-VL's language tower without the vision one; mflux's own unchanged.
    static func textEncoderKeys(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var kept: [String: MLXArray] = [:]
        for (key, value) in weights {
            var name = key
            for prefix in ["model.", "language_model."] where name.hasPrefix(prefix) { name.removeFirst(prefix.count) }
            if name.hasPrefix("visual.") || name.hasPrefix("lm_head.") || name.hasPrefix("rotary_emb.") { continue }
            kept[name] = value
        }
        return kept
    }

    /// The text encoder, read again if Save memory had released it (after the transformer, with Save memory).
    public func textEncoder() throws -> Qwen3TextEncoder {
        if let residentTextEncoder { return residentTextEncoder }
        if lowRam { releaseTransformer() }
        let encoder = try Self.loadTextEncoder(modelPath: modelPath, config: config, quantize: loadingBits)
        residentTextEncoder = encoder
        return encoder
    }

    private func releaseTransformer() {
        guard residentTransformer != nil else { return }
        residentTransformer = nil
        Memory.clearCache()
    }

    // MARK: Prompt

    public enum PromptError: LocalizedError {
        case tooLong(Int, Int)

        public var errorDescription: String? {
            switch self {
            case .tooLong(let count, let limit): "The prompt is too long for Ideogram: \(count) tokens, at most \(limit)."
            }
        }
    }

    public func isCached(_ prompt: String) -> Bool { promptCache[prompt] != nil }

    public func encode(_ prompt: String) throws { _ = try encodePrompt(prompt) }

    public func promptsEncoded() {
        if lowRam, residentTextEncoder != nil {
            residentTextEncoder = nil
            Memory.clearCache()
        }
    }

    public func dropPromptCache() { promptCache.removeAll() }

    /// The prompt's token ids, for an image made from the prompt alone or (`editing`) from pictures too.
    public func tokenIds(_ prompt: String, editing: Bool = false) throws -> [Int] {
        guard let tokenizer else { throw Qwen3Prompter.PromptError.noTokenizer(modelPath) }
        let ids = tokenizer.tokenIds(prompt)
        guard ids.count <= config.maxSequenceLength else { throw PromptError.tooLong(ids.count, config.maxSequenceLength) }
        return editing ? Array(ids.dropLast(Self.assistantTokens)) : ids
    }

    /// The features of a prompt's tokens [1, S, llmFeaturesDim], the last turn's included (once; later calls
    /// read the cache).
    @discardableResult
    public func encodePrompt(_ prompt: String) throws -> MLXArray {
        if let cached = promptCache[prompt] { return cached }
        let ids = try tokenIds(prompt)
        let features = try encode(ids: MLXArray(ids.map { Int32($0) }, [1, ids.count]))
        promptCache[prompt] = features
        return features
    }

    /// `_encode_text` on token ids [1, S]: the outputs of the thirteen layers side by side for each of the
    /// 4096 features, the layer fastest: [1, S, 4096 · 13].
    public func encode(ids: MLXArray, computeType: DType? = nil) throws -> MLXArray {
        let states = try textEncoder().hiddenStates(
            inputIds: ids, attentionMask: MLXArray.ones(ids.shape, dtype: .int32), computeType: computeType,
            through: config.activationLayers.max().map { $0 + 1 })
        // `hiddenStates` starts from the embeddings: the output of layer i is the state i + 1.
        let features = stacked(config.activationLayers.map { states[$0 + 1] }, axis: -1).reshaped([ids.dim(0), ids.dim(1), -1])
        eval(features)
        return features
    }

    // MARK: Latents

    /// The initial noise for a size and seed, [1, h · w, 128], in float32.
    public static func initialNoise(width: Int, height: Int, seed: Int, channels: Int = 128) -> MLXArray {
        MLXRandom.normal([1, (height / 16) * (width / 16), channels], key: MLXRandom.key(UInt64(seed)))
    }

    private static let shift = MLXArray(IdeogramLatentNorm.shift)
    private static let scale = MLXArray(IdeogramLatentNorm.scale)

    /// Image tokens on their grid [1, h, w, 128] → the VAE's latents [1, 2h, 2w, 32].
    static func unpacked(_ grid: MLXArray) -> MLXArray {
        let (height, width) = (grid.dim(1), grid.dim(2))
        return (grid * scale + shift).reshaped([1, height, width, 2, 2, -1]).transposed(0, 1, 3, 2, 4, 5)
            .reshaped([1, 2 * height, 2 * width, -1])
    }

    /// `_encode_reference_image`: a picture with sides multiples of 32 as tokens [1, h · w, 512], 4 × 4 latent
    /// pixels each (row, column, channel, the channel fastest), normalized where the 2 × 2 tiles of the
    /// statistics fall.
    public func referenceTokens(_ picture: IdeogramReferences.Picture) -> MLXArray {
        let latents = withSmallCache { vae.encode(Flux3References.pixels(picture).asType(vaePrecision)).asType(.float32) }
        let (height, width, channels) = (latents.dim(1), latents.dim(2), latents.dim(3))
        func tiled(_ statistics: MLXArray) -> MLXArray {
            MLX.tiled(statistics.reshaped([1, 2, 2, channels]), repetitions: [1, height / 2, width / 2, 1])
        }
        let tokens = ((latents - tiled(Self.shift)) / tiled(Self.scale))
            .reshaped([1, height / 4, 4, width / 4, 4, channels]).transposed(0, 1, 3, 2, 4, 5)
            .reshaped([1, (height / 4) * (width / 4), 16 * channels])
        eval(tokens)
        return tokens
    }

    // MARK: Sampling

    /// What the steps of an image share: the prompt's features, the pictures' tokens, the positions.
    public func context(features: MLXArray, pictures: [IdeogramReferences.Picture] = [], width: Int, height: Int) throws -> IdeogramTransformer.Context {
        let tokens = pictures.map(referenceTokens)
        return try transformer.context(
            text: features, references: tokens.isEmpty ? nil : concatenated(tokens, axis: 1),
            referenceGrids: pictures.map { ($0.height / IdeogramReferences.side, $0.width / IdeogramReferences.side) },
            height: height / 16, width: width / 16)
    }

    /// The loop from `noise` [1, N, 128]: one Euler step for each of the schedule's intervals.
    public func denoise(
        noise: MLXArray, context: IdeogramTransformer.Context, schedule: IdeogramSchedule,
        progress: (Int, Int) -> Void = { _, _ in }, preview: (Int, MLXArray) -> Void = { _, _ in },
        isCancelled: () -> Bool = { false }
    ) throws -> MLXArray {
        let transformer = try self.transformer
        var latents = noise.asType(.float32)
        for index in 0 ..< schedule.steps {
            let time = schedule.times[index]
            let velocity = transformer(latents, time: time, context: context)
            // The velocity points at the image, 1 − t away.
            let glimpse = LatentPreview.shows(step: index + 1, of: schedule.steps) ? latents + (1 - time) * velocity : nil
            latents = latents + (schedule.times[index + 1] - time) * velocity
            eval(latents)
            progress(index + 1, schedule.steps)
            if let glimpse { preview(index + 1, glimpse) }
            if isCancelled() { throw GenerationError.cancelled }
        }
        return latents
    }

    public func generate(
        _ request: FamilyRequest,
        phase: (GenerationPhase) -> Void,
        progress: (Int, Int) -> Void,
        preview: (Preview) -> Void,
        isCancelled: () -> Bool
    ) throws -> GeneratedImage {
        phase(.encoding)
        var features = try encodePrompt(request.prompt)
        var (width, height) = (16 * (request.width / 16), 16 * (request.height / 16))
        var plan: IdeogramReferences.Plan?
        if !request.imagePaths.isEmpty {
            let prepared = try IdeogramReferences.plan(try request.imagePaths.map(Flux3References.load), width: request.width, height: request.height)
            (width, height) = prepared.canvas
            features = features[0..., 0 ..< (features.dim(1) - Self.assistantTokens), 0...]
            plan = prepared
        }
        guard width >= 16, height >= 16 else { throw GenerationError.sizeTooSmall }
        if isCancelled() { throw GenerationError.cancelled }
        let context = try context(features: features, pictures: plan?.pictures ?? [], width: width, height: height)
        if isCancelled() { throw GenerationError.cancelled }

        phase(.denoising)
        let (rows, columns) = (height / 16, width / 16)
        let latents = try denoise(
            noise: Self.initialNoise(width: width, height: height, seed: request.seed, channels: config.transformer.inChannels),
            context: context, schedule: IdeogramSchedule(steps: request.steps, width: width, height: height),
            progress: progress,
            preview: { step, glimpse in preview(Preview(pixels: self.previewPixels(glimpse, rows: rows, columns: columns), step: step)) },
            isCancelled: isCancelled
        )

        phase(.decoding)
        if lowRam { releaseTransformer() }
        var pixels = decode(latents, rows: rows, columns: columns)
        eval(pixels)
        if let picture = plan?.aligned { pixels = Self.aligned(pixels, with: picture) }
        return GeneratedImage(pixels: pixels)
    }

    /// An edit [H, W, 3] brought to the size of the picture it lines up with, the pixels it left alone put back.
    public static func aligned(_ pixels: MLXArray, with picture: IdeogramReferences.Picture) -> MLXArray {
        let edited = IdeogramReferences.resized(
            .init(rgb: pixels.asArray(UInt8.self), width: pixels.dim(1), height: pixels.dim(0)), to: (picture.width, picture.height), filter: .bicubic)
        return MLXArray(IdeogramSnapback.restore(edited: edited.rgb, picture: picture.rgb, width: picture.width, height: picture.height),
                        [picture.height, picture.width, 3])
    }

    /// A small image of what latents [1, h · w, 128] (a step's prediction) hold.
    func previewPixels(_ latents: MLXArray, rows: Int, columns: Int) -> MLXArray {
        let grid = latents.reshaped([1, rows, columns, -1])
        let pooled = LatentPreview.pooled(grid, factor: LatentPreview.factor(height: rows, width: columns, scale: 16))
        return Pixels.toPixels(vae.decode(Self.unpacked(pooled).asType(vaePrecision)))
    }

    /// Latents [1, h · w, 128] → [H, W, 3] uint8.
    public func decode(_ latents: MLXArray, rows: Int, columns: Int) -> MLXArray {
        withSmallCache { Pixels.toPixels(vae.decode(Self.unpacked(latents.reshaped([1, rows, columns, -1])).asType(vaePrecision))) }
    }

    /// The autoencoder's layers ask for buffers of many sizes, and MLX hands out of its cache ones up to twice
    /// as large: with little in it, each gets its own size.
    private func withSmallCache(_ body: () -> MLXArray) -> MLXArray {
        let limit = Memory.cacheLimit
        Memory.cacheLimit = min(limit, 1 << 30)
        defer { Memory.cacheLimit = limit }
        Memory.clearCache()
        let result = body()
        eval(result)
        return result
    }
}
