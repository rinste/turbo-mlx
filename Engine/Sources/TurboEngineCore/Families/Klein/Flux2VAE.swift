import Foundation
import MLX
import MLXNN

// The FLUX.2 autoencoder, after mflux's `flux2_vae/*`: the decoder for every image, the encoder
// for the reference images an image is edited from. Activations are kept channels-last
// throughout (MLX's convolution layout); the reference transposes around every convolution,
// which changes nothing numerically.

/// `x`, computed now when `stepwise` (`Flux2VAE.stepwise`).
private func settled(_ x: MLXArray, _ stepwise: Bool) -> MLXArray {
    if stepwise { eval(x) }
    return x
}

/// `conv(x)` of a 3 × 3 convolution with a border of zeros, a band of rows at a time when `stepwise` and the
/// picture is large: MLX computes them by Winograd's algorithm, whose buffers take several times the picture,
/// and a band needs only its own. Bands are whole rows of its 6 × 6 tiles, with the row before and the row
/// after them, so every tile is the one the whole picture would have.
private func banded(_ conv: Conv2d, _ x: MLXArray, _ stepwise: Bool) -> MLXArray {
    let (height, width) = (x.dim(1), x.dim(2))
    let rows = max(6, bandPixels / width / 6 * 6)
    guard stepwise, height > rows else { return conv(x) }
    let bands = stride(from: 0, to: height, by: rows).map { start -> MLXArray in
        let end = min(start + rows, height)
        var band = x[0..., max(start - 1, 0) ..< min(end + 1, height), 0..., 0...]
        band = padded(band, widths: [0, IntOrPair((start == 0 ? 1 : 0, end == height ? 1 : 0)), 0, 0])
        var out = conv2d(band, conv.weight, stride: 1, padding: [0, 1])
        if let bias = conv.bias { out = out + bias }
        eval(out)
        return out
    }
    return concatenated(bands, axis: 1)
}

private let bandPixels = 512 * 1024

final class Flux2ResnetBlock2D: Module {
    @ModuleInfo(key: "norm1") var norm1: GroupNorm
    @ModuleInfo(key: "conv1") var conv1: Conv2d
    @ModuleInfo(key: "norm2") var norm2: GroupNorm
    @ModuleInfo(key: "conv2") var conv2: Conv2d
    @ModuleInfo(key: "conv_shortcut") var convShortcut: Conv2d?

    let precision: DType

    init(inChannels: Int, outChannels: Int, eps: Float, groups: Int, precision: DType) {
        self.precision = precision
        _norm1.wrappedValue = GroupNorm(groupCount: groups, dimensions: inChannels, eps: eps, pytorchCompatible: true)
        _conv1.wrappedValue = Conv2d(inputChannels: inChannels, outputChannels: outChannels, kernelSize: 3, stride: 1, padding: 1)
        _norm2.wrappedValue = GroupNorm(groupCount: groups, dimensions: outChannels, eps: eps, pytorchCompatible: true)
        _conv2.wrappedValue = Conv2d(inputChannels: outChannels, outputChannels: outChannels, kernelSize: 3, stride: 1, padding: 1)
        _convShortcut.wrappedValue = inChannels != outChannels
            ? Conv2d(inputChannels: inChannels, outputChannels: outChannels, kernelSize: 1, stride: 1, padding: 0)
            : nil
        super.init()
    }

    func callAsFunction(_ x: MLXArray, stepwise: Bool = false) -> MLXArray {
        var h = norm1(x.asType(.float32)).asType(precision)
        h = settled(banded(conv1, silu(h), stepwise), stepwise)
        h = norm2(h.asType(.float32)).asType(precision)
        h = banded(conv2, silu(h), stepwise)
        let residual = convShortcut.map { $0(x) } ?? x
        return h + residual
    }
}

final class Flux2AttentionBlock: Module {
    @ModuleInfo(key: "group_norm") var groupNorm: GroupNorm
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "to_out") var toOut: Linear

    let precision: DType

    init(channels: Int, groups: Int, eps: Float, precision: DType) {
        self.precision = precision
        _groupNorm.wrappedValue = GroupNorm(groupCount: groups, dimensions: channels, eps: eps, pytorchCompatible: true)
        _toQ.wrappedValue = Linear(channels, channels)
        _toK.wrappedValue = Linear(channels, channels)
        _toV.wrappedValue = Linear(channels, channels)
        _toOut.wrappedValue = Linear(channels, channels)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (batch, height, width, channels) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3])
        let normed = groupNorm(x.asType(.float32)).asType(precision)
        let q = toQ(normed).reshaped([batch, height * width, 1, channels]).transposed(0, 2, 1, 3)
        let k = toK(normed).reshaped([batch, height * width, 1, channels]).transposed(0, 2, 1, 3)
        let v = toV(normed).reshaped([batch, height * width, 1, channels]).transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: 1 / Float(channels).squareRoot(), mask: nil
        )
        let merged = attended.transposed(0, 2, 1, 3).reshaped([batch, height, width, channels])
        return x + toOut(merged)
    }
}

final class Flux2Upsample2D: Module {
    @ModuleInfo(key: "conv") var conv: Conv2d

    init(channels: Int) {
        _conv.wrappedValue = Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: 3, stride: 1, padding: 1)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, stepwise: Bool = false) -> MLXArray {
        // Nearest-neighbour doubling of height and width.
        let doubled = repeated(repeated(x, count: 2, axis: 1), count: 2, axis: 2)
        return banded(conv, doubled, stepwise)
    }
}

final class Flux2UNetMidBlock2D: Module {
    @ModuleInfo(key: "resnets") var resnets: [Flux2ResnetBlock2D]
    @ModuleInfo(key: "attentions") var attentions: [Flux2AttentionBlock]

    init(channels: Int, eps: Float, groups: Int, precision: DType) {
        _resnets.wrappedValue = [
            Flux2ResnetBlock2D(inChannels: channels, outChannels: channels, eps: eps, groups: groups, precision: precision),
            Flux2ResnetBlock2D(inChannels: channels, outChannels: channels, eps: eps, groups: groups, precision: precision),
        ]
        _attentions.wrappedValue = [Flux2AttentionBlock(channels: channels, groups: groups, eps: eps, precision: precision)]
        super.init()
    }

    func callAsFunction(_ x: MLXArray, stepwise: Bool = false) -> MLXArray {
        var h = settled(resnets[0](x, stepwise: stepwise), stepwise)
        h = settled(attentions[0](h), stepwise)
        return settled(resnets[1](h, stepwise: stepwise), stepwise)
    }
}

final class Flux2UpDecoderBlock2D: Module {
    @ModuleInfo(key: "resnets") var resnets: [Flux2ResnetBlock2D]
    @ModuleInfo(key: "upsamplers") var upsamplers: [Flux2Upsample2D]

    init(inChannels: Int, outChannels: Int, numLayers: Int, eps: Float, groups: Int, addUpsample: Bool, precision: DType) {
        _resnets.wrappedValue = (0 ..< numLayers).map { index in
            Flux2ResnetBlock2D(inChannels: index == 0 ? inChannels : outChannels, outChannels: outChannels, eps: eps, groups: groups, precision: precision)
        }
        _upsamplers.wrappedValue = addUpsample ? [Flux2Upsample2D(channels: outChannels)] : []
        super.init()
    }

    func callAsFunction(_ x: MLXArray, stepwise: Bool = false) -> MLXArray {
        var h = x
        for resnet in resnets { h = settled(resnet(h, stepwise: stepwise), stepwise) }
        for upsampler in upsamplers { h = settled(upsampler(h, stepwise: stepwise), stepwise) }
        return h
    }
}

final class Flux2Decoder: Module {
    @ModuleInfo(key: "conv_in") var convIn: Conv2d
    @ModuleInfo(key: "mid_block") var midBlock: Flux2UNetMidBlock2D
    @ModuleInfo(key: "up_blocks") var upBlocks: [Flux2UpDecoderBlock2D]
    @ModuleInfo(key: "conv_norm_out") var convNormOut: GroupNorm
    @ModuleInfo(key: "conv_out") var convOut: Conv2d

    let precision: DType

    init(inChannels: Int = 32, outChannels: Int = 3, blockOutChannels: [Int] = [128, 256, 512, 512], layersPerBlock: Int = 2, groups: Int = 32, eps: Float = 1e-6, precision: DType) {
        self.precision = precision
        _convIn.wrappedValue = Conv2d(inputChannels: inChannels, outputChannels: blockOutChannels[blockOutChannels.count - 1], kernelSize: 3, stride: 1, padding: 1)
        _midBlock.wrappedValue = Flux2UNetMidBlock2D(channels: blockOutChannels[blockOutChannels.count - 1], eps: eps, groups: groups, precision: precision)
        let reversedChannels = Array(blockOutChannels.reversed())
        _upBlocks.wrappedValue = reversedChannels.enumerated().map { index, outChannels in
            Flux2UpDecoderBlock2D(
                inChannels: index == 0 ? outChannels : reversedChannels[index - 1],
                outChannels: outChannels,
                numLayers: layersPerBlock + 1,
                eps: eps,
                groups: groups,
                addUpsample: index != reversedChannels.count - 1,
                precision: precision
            )
        }
        _convNormOut.wrappedValue = GroupNorm(groupCount: groups, dimensions: blockOutChannels[0], eps: eps, pytorchCompatible: true)
        _convOut.wrappedValue = Conv2d(inputChannels: blockOutChannels[0], outputChannels: outChannels, kernelSize: 3, stride: 1, padding: 1)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, stepwise: Bool = false) -> MLXArray {
        var h = convIn(x)
        h = midBlock(h, stepwise: stepwise)
        for block in upBlocks { h = block(h, stepwise: stepwise) }
        h = settled(convNormOut(h.asType(.float32)).asType(precision), stepwise)
        h = silu(h).asType(precision)
        return banded(convOut, h, stepwise)
    }
}

final class Flux2Downsample2D: Module {
    @ModuleInfo(key: "conv") var conv: Conv2d

    init(channels: Int) {
        _conv.wrappedValue = Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: 3, stride: 2, padding: 0)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // A row and a column of zeros after the image (bottom, right), then the stride-2 convolution.
        conv(padded(x, widths: [IntOrPair(0), IntOrPair((0, 1)), IntOrPair((0, 1)), IntOrPair(0)]))
    }
}

final class Flux2DownEncoderBlock2D: Module {
    @ModuleInfo(key: "resnets") var resnets: [Flux2ResnetBlock2D]
    @ModuleInfo(key: "downsamplers") var downsamplers: [Flux2Downsample2D]

    init(inChannels: Int, outChannels: Int, numLayers: Int, eps: Float, groups: Int, addDownsample: Bool, precision: DType) {
        _resnets.wrappedValue = (0 ..< numLayers).map { index in
            Flux2ResnetBlock2D(inChannels: index == 0 ? inChannels : outChannels, outChannels: outChannels, eps: eps, groups: groups, precision: precision)
        }
        _downsamplers.wrappedValue = addDownsample ? [Flux2Downsample2D(channels: outChannels)] : []
        super.init()
    }

    func callAsFunction(_ x: MLXArray, stepwise: Bool = false) -> MLXArray {
        var h = x
        for resnet in resnets { h = settled(resnet(h, stepwise: stepwise), stepwise) }
        for downsampler in downsamplers { h = settled(downsampler(h), stepwise) }
        return h
    }
}

final class Flux2Encoder: Module {
    @ModuleInfo(key: "conv_in") var convIn: Conv2d
    @ModuleInfo(key: "down_blocks") var downBlocks: [Flux2DownEncoderBlock2D]
    @ModuleInfo(key: "mid_block") var midBlock: Flux2UNetMidBlock2D
    @ModuleInfo(key: "conv_norm_out") var convNormOut: GroupNorm
    @ModuleInfo(key: "conv_out") var convOut: Conv2d

    let precision: DType

    init(inChannels: Int = 3, outChannels: Int = 32, blockOutChannels: [Int] = [128, 256, 512, 512], layersPerBlock: Int = 2, groups: Int = 32, eps: Float = 1e-6, precision: DType = modelPrecision) {
        self.precision = precision
        _convIn.wrappedValue = Conv2d(inputChannels: inChannels, outputChannels: blockOutChannels[0], kernelSize: 3, stride: 1, padding: 1)
        _downBlocks.wrappedValue = blockOutChannels.enumerated().map { index, outChannels in
            Flux2DownEncoderBlock2D(
                inChannels: index == 0 ? blockOutChannels[0] : blockOutChannels[index - 1],
                outChannels: outChannels,
                numLayers: layersPerBlock,
                eps: eps,
                groups: groups,
                addDownsample: index != blockOutChannels.count - 1,
                precision: precision
            )
        }
        let top = blockOutChannels[blockOutChannels.count - 1]
        _midBlock.wrappedValue = Flux2UNetMidBlock2D(channels: top, eps: eps, groups: groups, precision: precision)
        _convNormOut.wrappedValue = GroupNorm(groupCount: groups, dimensions: top, eps: eps, pytorchCompatible: true)
        // The mean and the log-variance of the latent distribution.
        _convOut.wrappedValue = Conv2d(inputChannels: top, outputChannels: 2 * outChannels, kernelSize: 3, stride: 1, padding: 1)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, stepwise: Bool = false) -> MLXArray {
        var h = settled(banded(convIn, x, stepwise), stepwise)
        for block in downBlocks { h = block(h, stepwise: stepwise) }
        h = midBlock(h, stepwise: stepwise)
        h = convNormOut(h.asType(.float32)).asType(precision)
        h = silu(h).asType(precision)
        return convOut(h)
    }
}

/// Running statistics the transformer's packed latents are normalized with.
final class Flux2BatchNormStats: Module {
    @ParameterInfo(key: "running_mean") var runningMean: MLXArray
    @ParameterInfo(key: "running_var") var runningVar: MLXArray
    let eps: Float = 1e-4

    init(features: Int) {
        _runningMean.wrappedValue = MLXArray.zeros([features])
        _runningVar.wrappedValue = MLXArray.ones([features])
        super.init()
    }
}

public final class Flux2VAE: Module {
    @ModuleInfo(key: "encoder") var encoder: Flux2Encoder
    @ModuleInfo(key: "quant_conv") var quantConv: Conv2d
    @ModuleInfo(key: "decoder") var decoder: Flux2Decoder
    @ModuleInfo(key: "post_quant_conv") var postQuantConv: Conv2d
    @ModuleInfo(key: "bn") var bn: Flux2BatchNormStats

    static let latentChannels = 32

    /// Compute each layer before the next is queued. MLX queues a whole graph ahead of the GPU and holds what
    /// the queued layers need, which at 4 MP takes several times the memory of the layers one by one; the
    /// result is the same.
    private let stepwise: Bool

    /// `decoderChannels`: the decoder's widths, FLUX.2's own by default; MOSS-Image ships BFL's
    /// small decoder ([96, 192, 384, 384]) behind the same encoder.
    /// `precision`: what the activations are rounded to after each norm; the weights are to be in it too.
    public init(decoderChannels: [Int] = [128, 256, 512, 512], precision: DType = .bfloat16, stepwise: Bool = false) {
        self.stepwise = stepwise
        _encoder.wrappedValue = Flux2Encoder(precision: precision)
        _quantConv.wrappedValue = Conv2d(inputChannels: 2 * Self.latentChannels, outputChannels: 2 * Self.latentChannels, kernelSize: 1, stride: 1, padding: 0)
        _decoder.wrappedValue = Flux2Decoder(blockOutChannels: decoderChannels, precision: precision)
        _postQuantConv.wrappedValue = Conv2d(inputChannels: Self.latentChannels, outputChannels: Self.latentChannels, kernelSize: 1, stride: 1, padding: 0)
        _bn.wrappedValue = Flux2BatchNormStats(features: 4 * Self.latentChannels)
        super.init()
    }

    /// An image [B, H, W, 3] in [-1, 1] → the mean of its latent distribution [B, H/8, W/8, 32].
    public func encode(_ image: MLXArray) -> MLXArray {
        let moments = quantConv(encoder(image, stepwise: stepwise))
        return moments[.ellipsis, 0 ..< Self.latentChannels]
    }

    /// A reference image [1, H, W, 3] in [-1, 1] → tokens the transformer reads next to the image's
    /// own [1, h·w, 128], normalized with the running statistics, on a grid of h × w: as
    /// `prepare_reference_image_conditioning` encodes, crops to even, patchifies and packs it.
    public func encodePacked(_ image: MLXArray) -> (tokens: MLXArray, height: Int, width: Int) {
        var latents = encode(image)
        let height = latents.shape[1] / 2 * 2
        let width = latents.shape[2] / 2 * 2
        latents = latents[0..., 0 ..< height, 0 ..< width, 0...]
        let patched = Self.patchify(latents)
        let mean = bn.runningMean.asType(patched.dtype)
        let std = sqrt(bn.runningVar + bn.eps).asType(patched.dtype)
        let normalized = (patched - mean) / std
        return (normalized.reshaped([1, (height / 2) * (width / 2), 4 * Self.latentChannels]), height / 2, width / 2)
    }

    /// [B, 2h, 2w, 32] → [B, h, w, 128], the inverse of `unpatchify`: pixel (2y + dy, 2x + dx) of
    /// channel c goes to channel c·4 + dy·2 + dx.
    static func patchify(_ latents: MLXArray) -> MLXArray {
        let (batch, height, width, channels) = (latents.shape[0], latents.shape[1], latents.shape[2], latents.shape[3])
        // Reference (channels first): reshape (B, C, H/2, 2, W/2, 2) → transpose (0, 1, 3, 5, 2, 4) → (B, 4C, H/2, W/2).
        let x = latents.reshaped([batch, height / 2, 2, width / 2, 2, channels])   // b, y, dy, x, dx, c
        return x.transposed(0, 1, 3, 5, 2, 4).reshaped([batch, height / 2, width / 2, channels * 4])
    }

    /// From the transformer's packed latents [B, h, w, 128] (channels last) to an image
    /// [B, H, W, 3] in [-1, 1]: de-normalize with the running statistics, unshuffle the 2 × 2
    /// patches, then decode.
    public func decodePacked(_ packed: MLXArray) -> MLXArray {
        let std = sqrt(bn.runningVar + bn.eps)
        let denormalized = packed * std + bn.runningMean
        let unpacked = Self.unpatchify(denormalized)
        return decode(unpacked)
    }

    /// [B, h, w, 128] → [B, 2h, 2w, 32]: channel c·4 + dy·2 + dx lands at pixel (2y + dy, 2x + dx).
    static func unpatchify(_ latents: MLXArray) -> MLXArray {
        let (batch, height, width, channels) = (latents.shape[0], latents.shape[1], latents.shape[2], latents.shape[3])
        let c = channels / 4
        // Reference (channels first): reshape (B, C, 2, 2, H, W) → transpose (0, 1, 4, 2, 5, 3) → (B, C, 2H, 2W).
        let x = latents.reshaped([batch, height, width, c, 2, 2])       // b, y, x, c, dy, dx
        return x.transposed(0, 1, 4, 2, 5, 3).reshaped([batch, height * 2, width * 2, c])
    }

    /// [B, H/8, W/8, 32] channels-last latents → image.
    public func decode(_ latents: MLXArray) -> MLXArray {
        decoder(postQuantConv(latents), stepwise: stepwise)
    }
}
