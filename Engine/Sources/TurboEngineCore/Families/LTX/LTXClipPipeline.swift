import Foundation
import MLX

// LTX runs on a clip of the user's: an IC-LoRA reading it as its reference (ltx-2-mlx 0.18
// `ICLoraPipeline`, `VideoConditionByReferenceLatent`). The clip is laid on a canvas on the latent's
// grid, padded rather than cut (Lightricks' preparation for its IC-LoRAs), and the result is the
// canvas with the padding cut off again: the size asked, frame for frame with the clip.

/// The size and length the file gets, and the canvas the latent works on: each side padded out to
/// the run's grid, the frames to 8k + 1 by repeating the last one.
struct LTXClipCanvas: Equatable {
    let width: Int
    let height: Int
    let frames: Int
    let canvasWidth: Int
    let canvasHeight: Int
    let encodedFrames: Int

    init(width: Int, height: Int, frames: Int, grid: Int) {
        self.width = max(64, width / 2 * 2)
        self.height = max(64, height / 2 * 2)
        self.frames = max(1, frames)
        canvasWidth = (self.width + grid - 1) / grid * grid
        canvasHeight = (self.height + grid - 1) / grid * grid
        encodedFrames = 1 + 8 * max(1, (self.frames - 1 + 7) / 8)
    }

    var latentFrames: Int { (encodedFrames - 1) / LTXConfig.temporalScale + 1 }
}

extension LTXVideoModel {
    /// `ICLoraPipeline.generate` with the distilled transformer: the reference clip's tokens appended
    /// clean (mask `1 − strength`) at positions spread `reference_downscale_factor` times over the
    /// stage's, with no keyframe marker; the noise drawn over the whole stream once the conditioning
    /// is in (`create_noised_state`); the deterministic Euler loop on the distilled sigmas. One pass
    /// at full size ("none", Lightricks' recipe), or half the size and then a second pass on the
    /// upsampled latent: with the LoRAs switched off and no reference ("plain", the reference's
    /// clean stage-2 model) or with both, the clip read again at full size ("lora", its control-aware
    /// refine). Pictures to start, end and pass through condition both passes as in a text run. The
    /// sound is the clip's own.
    func generateReferenced(
        _ request: FamilyRequest, reference spec: ReferenceVideoSpec,
        phase: (GenerationPhase) -> Void, progress: (Int, Int) -> Void, isCancelled: () -> Bool,
        audio audioSink: (MLXArray?, Int) throws -> Void, frames sink: (MLXArray) throws -> Void
    ) throws -> GeneratedClip {
        let previousLimit = Memory.cacheLimit
        Memory.cacheLimit = min(previousLimit, 4 << 30)
        defer { Memory.cacheLimit = previousLimit }
        let passes = request.secondPass
        guard ["none", "plain", "lora"].contains(passes) else { throw LTXError.unknownPasses(passes) }
        let single = passes == "none"
        let source = try LTXVideoSource(path: spec.path)
        let downscale = try loras.referenceDownscaleFactor()
        let strength = min(max(spec.strength ?? 1, 0), 1)
        let totalSteps = totalSteps(request)

        phase(.encoding)
        try encode(request.prompt)
        promptsEncoded()
        guard let (videoText, audioText) = promptCache[request.prompt] else { throw GenerationError.cancelled }
        if isCancelled() { throw GenerationError.cancelled }

        // The clip from its first frame, as long as asked (at most its own length), at its own rate.
        let fps = request.fps ?? source.fps
        var clip: MLXArray? = try source.frames(count: request.frames ?? .max)
        let canvas = LTXClipCanvas(width: request.width, height: request.height, frames: clip!.dim(0), grid: (single ? 32 : 64) * downscale)
        let images = try LTXClipImages(request, frames: canvas.frames)
        var encoder: LTXVideoEncoder? = try videoEncoder()

        // Stage 1: the canvas, or half of it, from noise.
        phase(.denoising)
        let half = single ? 1 : 2
        let f = canvas.latentFrames
        let (h1, w1) = (canvas.canvasHeight / 32 / half, canvas.canvasWidth / 32 / half)
        let audioTokens = Self.audioTokenCount(frames: canvas.encodedFrames, fps: fps)
        var video1 = Self.emptyState(tokens: f * h1 * w1)
        var positions1 = Self.videoPositions(frames: f, height: h1, width: w1, fps: fps)
        (video1, positions1) = images.applied(to: video1, positions: positions1, height: h1, width: w1, fps: fps, encoder: encoder!)
        let reference1 = Self.referenceTokens(clip!, canvas: canvas, stageScale: half, downscale: downscale, fps: fps, encoder: encoder!)
        video1 = Self.appendingKeyframe(video1, tokens: reference1.tokens, strength: strength)
        positions1 = concatenated([positions1, reference1.positions], axis: 1)
        video1 = Self.noised(video1, sigma: 1, seed: request.seed)
        if single || passes == "plain" {
            clip = nil
            if single { encoder = nil }
        }
        let audio1 = Self.initialState(shape: [1, audioTokens, 128], seed: request.seed + 1)
        var step = 0
        let (stage1Video, stage1Audio) = try denoise(
            transformer: try loadedTransformer(), video: video1, audio: audio1,
            sigmas: Self.shortened(LTXConfig.distilledSigmas, steps: request.steps),
            videoText: videoText, audioText: audioText,
            videoPositions: positions1, audioPositions: Self.audioPositions(audioTokens), keyframeTokens: h1 * w1,
            onStep: { step += 1; progress(step, totalSteps) }, isCancelled: isCancelled
        )
        transformerUsed = true
        var videoTokens = stage1Video[0..., 0 ..< f * h1 * w1, 0...]
        var (h, w) = (h1, w1)

        if !single {
            // Stage 2: the canvas, the upsampled latent renoised at the table's first sigma.
            let upsampled = try upsample(videoTokens, frames: f, height: h1, width: w1)
            if isCancelled() { throw GenerationError.cancelled }
            (h, w) = (h1 * 2, w1 * 2)
            let start = LTXConfig.stage2Sigmas[0]
            var video2 = Self.renoised(upsampled, sigma: start, seed: request.seed + LTXConfig.stage2SeedOffset)
            var positions2 = Self.videoPositions(frames: f, height: h, width: w, fps: fps)
            (video2, positions2) = images.applied(to: video2, positions: positions2, height: h, width: w, fps: fps, encoder: encoder!)
            if passes == "lora", let full = clip {
                let reference2 = Self.referenceTokens(full, canvas: canvas, stageScale: 1, downscale: downscale, fps: fps, encoder: encoder!)
                video2 = Self.appendingKeyframe(video2, tokens: reference2.tokens, strength: strength)
                positions2 = concatenated([positions2, reference2.positions], axis: 1)
            }
            (clip, encoder) = (nil, nil)
            let audio2 = Self.renoisedMasked(stage1Audio, sigma: start, seed: request.seed + LTXConfig.stage2SeedOffset)
            loras.suspend(passes == "plain")
            defer { loras.suspend(false) }
            let (stage2Video, _) = try denoise(
                transformer: try loadedTransformer(), video: video2, audio: audio2, sigmas: LTXConfig.stage2Sigmas,
                videoText: videoText, audioText: audioText,
                videoPositions: positions2, audioPositions: Self.audioPositions(audioTokens), keyframeTokens: h * w,
                onStep: { step += 1; progress(step, totalSteps) }, isCancelled: isCancelled
            )
            videoTokens = stage2Video[0..., 0 ..< f * h * w, 0...]
        }

        phase(.decoding)
        if lowRam {
            self.transformer = nil
            Memory.clearCache()
        }
        try audioSink(try source.sound(seconds: Double(canvas.frames) / fps), 48000)
        let latent = videoTokens.reshaped([1, f, h, w, 128]).transposed(0, 4, 1, 2, 3)
        try decodeCropped(latent, canvas: canvas, fps: fps, isCancelled: isCancelled, sink: sink)
        return GeneratedClip(width: canvas.width, height: canvas.height, frames: canvas.frames, fps: fps)
    }

    /// The latent decoded, the canvas's padding cut off, and of its frames the `count` after the
    /// first `skip` (the clip's, by default).
    func decodeCropped(
        _ latent: MLXArray, canvas: LTXClipCanvas, skip: Int = 0, frames count: Int? = nil, fps: Double,
        isCancelled: () -> Bool, sink: (MLXArray) throws -> Void
    ) throws {
        let wanted = count ?? canvas.frames
        var (seen, written) = (0, 0)
        try decodeVideo(latent, fps: fps, isCancelled: isCancelled) { chunk in
            let from = max(0, skip - seen)
            seen += chunk.dim(0)
            let keep = min(chunk.dim(0) - from, wanted - written)
            guard keep > 0 else { return }
            try sink(chunk[from ..< from + keep, 0 ..< canvas.height, 0 ..< canvas.width, 0...])
            written += keep
        }
    }

    // MARK: States

    /// `create_noised_state` before its conditioning: zeros, every token generated.
    static func emptyState(tokens: Int) -> LTXLatentState {
        let zeros = MLXArray.zeros([1, tokens, 128], dtype: .bfloat16)
        return LTXLatentState(latent: zeros, clean: zeros, mask: MLXArray.ones([1, tokens, 1], dtype: .bfloat16), uniform: true)
    }

    /// `noise_latent_state` over the whole stream, the conditioning tokens included: one draw of
    /// `seed` as large as the stream, `noise · mask·σ + clean · (1 − mask·σ)`.
    static func noised(_ state: LTXLatentState, sigma: Double, seed: Int) -> LTXLatentState {
        let noise = seededNormal(state.clean.shape, seed: seed).asType(state.clean.dtype)
        let scaled = state.mask * Float(sigma)
        let latent = noise * scaled + state.clean * (1 - scaled)
        return LTXLatentState(latent: latent, clean: state.clean, mask: state.mask, uniform: state.uniform)
    }

    /// `append_ic_lora_reference_video_conditionings` for one clip at a stage: the clip laid on the
    /// stage's canvas (`stageScale` 1: the whole canvas, 2: half of it) shrunk `downscale` times,
    /// encoded (in tiles when large), and its positions at the clip's own grid spread `downscale`
    /// times on the spatial axes, so they cover the stage's.
    static func referenceTokens(
        _ clip: MLXArray, canvas: LTXClipCanvas, stageScale: Int, downscale: Int, fps: Double, encoder: LTXVideoEncoder
    ) -> (tokens: MLXArray, positions: MLXArray) {
        let latent = encodedClip(clip, canvas: canvas, shrink: stageScale * downscale, encoder: encoder)
        let (f, h, w) = (latent.dim(2), latent.dim(3), latent.dim(4))
        let tokens = latent.transposed(0, 2, 3, 4, 1).reshaped([1, -1, 128])
        var positions = videoPositions(frames: f, height: h, width: w, fps: fps)
        if downscale != 1 {
            positions = positions * MLXArray([Float(1), Float(downscale), Float(downscale)]).reshaped([1, 1, 3])
        }
        eval(tokens, positions)
        return (tokens, positions)
    }

    /// A clip laid on the canvas shrunk `shrink` times (the picture scaled to cover the size, its
    /// sides and frames padded out) and encoded, in tiles when large: [1, 128, f, h, w] bfloat16.
    static func encodedClip(_ clip: MLXArray, canvas: LTXClipCanvas, shrink: Int, encoder: LTXVideoEncoder) -> MLXArray {
        let video = LTXVideoSource.prepared(
            clip,
            width: max(1, Int((Double(canvas.width) / Double(shrink)).rounded())),
            height: max(1, Int((Double(canvas.height) / Double(shrink)).rounded())),
            canvasWidth: canvas.canvasWidth / shrink, canvasHeight: canvas.canvasHeight / shrink,
            frames: canvas.encodedFrames
        )
        return LTXEncodeTiling.encode(video, encoder: encoder)
    }

    /// A latent [1, 128, f, h, w] as tokens [1, f·h·w, 128] (`VideoLatentPatchifier`, patch 1).
    static func tokens(_ latent: MLXArray) -> MLXArray {
        latent.transposed(0, 2, 3, 4, 1).reshaped([1, -1, 128])
    }

    /// `compute_audio_token_count`: 25 audio tokens a second, rounded half to even.
    static func audioTokenCount(frames: Int, fps: Double) -> Int {
        Int((Double(frames) / fps * LTXConfig.audioLatentsPerSecond).rounded(.toNearestOrEven))
    }
}

/// The pictures a run on a clip starts on, ends on and passes through, as a text run takes them.
struct LTXClipImages {
    let first: LTXReferenceImage?
    let last: LTXReferenceImage?
    let keys: [(image: LTXReferenceImage, frame: Int, strength: Double)]
    let frames: Int

    init(_ request: FamilyRequest, frames: Int) throws {
        first = try request.imagePath.map { try LTXReferenceImage(path: $0) }
        last = try request.lastImagePath.map { try LTXReferenceImage(path: $0) }
        keys = try request.keyframes.map { key in
            (image: try LTXReferenceImage(path: key.path), frame: min(max(key.frame, 1), max(1, frames - 1)), strength: key.strength ?? 1)
        }
        self.frames = frames
    }

    /// The first picture in place of the first latent frame, the last one and the keyframes
    /// appended at their frames, at a stage of `height` × `width` latent cells.
    func applied(
        to state: LTXLatentState, positions: MLXArray, height: Int, width: Int, fps: Double, encoder: LTXVideoEncoder
    ) -> (LTXLatentState, MLXArray) {
        var state = state
        var positions = positions
        if let first {
            state = LTXVideoModel.conditioned(state, firstFrame: first.tokens(width: width * 32, height: height * 32, encoder: encoder),
                                              tokensPerFrame: height * width)
        }
        var appended: [(LTXReferenceImage, Int, Double)] = keys.map { ($0.image, $0.frame, $0.strength) }
        if let last { appended.insert((last, frames - 1, 1), at: 0) }
        for (image, frame, strength) in appended {
            state = LTXVideoModel.appendingKeyframe(state, tokens: image.tokens(width: width * 32, height: height * 32, encoder: encoder),
                                                    strength: strength)
            positions = concatenated([positions, LTXVideoModel.keyframePositions(frame: frame, height: height, width: width, fps: fps)], axis: 1)
        }
        return (state, positions)
    }
}

// MARK: - Retake and Extend

/// The pixel frames an extension carries from the clip (upstream's `next_video_carry_frames`),
/// and the latent frames they make.
enum LTXExtendCarry {
    static let pixelFrames = 25
    static let latentFrames = (pixelFrames - 1) / LTXConfig.temporalScale + 1
}

extension LTXVideoModel {
    /// `RetakePipeline.retake` with `distilled=True` (upstream's default): the clip encoded on the
    /// canvas, its latent frames inside the window generated again (`TemporalRegionMask`) and the
    /// others kept, its sound likewise (`audio_window_tokens`), in one pass at full size on the
    /// deterministic Euler loop of the distilled sigmas, the first latent frame marked as a
    /// keyframe. The sound is the model's, or with `keep_sound` the clip's own, whole.
    func generateRetake(
        _ request: FamilyRequest, retake spec: RetakeSpec,
        phase: (GenerationPhase) -> Void, progress: (Int, Int) -> Void, isCancelled: () -> Bool,
        audio audioSink: (MLXArray?, Int) throws -> Void, frames sink: (MLXArray) throws -> Void
    ) throws -> GeneratedClip {
        let source = try LTXVideoSource(path: spec.path)
        let fps = request.fps ?? source.fps
        let totalSteps = totalSteps(request)

        phase(.encoding)
        try encode(request.prompt)
        promptsEncoded()
        guard let (videoText, audioText) = promptCache[request.prompt] else { throw GenerationError.cancelled }
        if isCancelled() { throw GenerationError.cancelled }

        let clip = try source.frames(count: request.frames ?? .max)
        let canvas = LTXClipCanvas(width: request.width, height: request.height, frames: clip.dim(0), grid: 32)
        let latent = Self.encodedClip(clip, canvas: canvas, shrink: 1, encoder: try videoEncoder())
        let (f, h, w) = (latent.dim(2), latent.dim(3), latent.dim(4))
        guard let window = Self.retakeWindow(start: spec.start, end: spec.end, fps: fps, latentFrames: f) else {
            throw LTXError.emptyRetake(spec.start, spec.end)
        }
        let sound = try encodedSound(source, from: 0, seconds: Double(canvas.encodedFrames) / fps,
                                     tokens: Self.audioTokenCount(frames: canvas.encodedFrames, fps: fps), fitted: false)
        let audioWindow = Self.audioWindow(window, tokens: sound.dim(1), fps: fps)

        let video = Self.noised(LTXLatentState(
            latent: Self.tokens(latent), clean: Self.tokens(latent),
            mask: Self.windowMask(window, count: f, tokensPerFrame: h * w, dtype: .float32),
            uniform: window == 0 ..< f
        ), sigma: 1, seed: request.seed)
        let audio = Self.noised(LTXLatentState(
            latent: sound, clean: sound,
            mask: Self.windowMask(audioWindow, count: sound.dim(1), tokensPerFrame: 1, dtype: .bfloat16),
            uniform: audioWindow == 0 ..< sound.dim(1)
        ), sigma: 1, seed: request.seed + 1)

        phase(.denoising)
        var step = 0
        let (videoTokens, audioTokens) = try denoise(
            transformer: try loadedTransformer(), video: video, audio: audio,
            sigmas: Self.shortened(LTXConfig.distilledSigmas, steps: request.steps),
            videoText: videoText, audioText: audioText,
            videoPositions: Self.videoPositions(frames: f, height: h, width: w, fps: fps),
            audioPositions: Self.audioPositions(sound.dim(1)), keyframeTokens: h * w,
            onStep: { step += 1; progress(step, totalSteps) }, isCancelled: isCancelled
        )
        transformerUsed = true

        phase(.decoding)
        if lowRam {
            self.transformer = nil
            Memory.clearCache()
        }
        if spec.keepSound == true {
            try audioSink(try source.sound(seconds: Double(canvas.frames) / fps), 48000)
        } else {
            try audioSink(try decodeAudio(audioTokens), 48000)
        }
        let out = videoTokens.reshaped([1, f, h, w, 128]).transposed(0, 4, 1, 2, 3)
        try decodeCropped(out, canvas: canvas, fps: fps, isCancelled: isCancelled, sink: sink)
        return GeneratedClip(width: canvas.width, height: canvas.height, frames: canvas.frames, fps: fps)
    }

    /// `ExtendDistilledPipeline.extend_from_video`: the clip's last 4 latent frames (25 pixel
    /// frames) and the sound under them pinned at the start of a window of `4 + added` latent
    /// frames (`VideoConditionByLatentIndex` / `AudioConditionByLatentIndex`, strength 1), which the
    /// distilled pipeline generates as a text run (half size, upsampled, refined; ancestral on
    /// LTX-2.5); the window's new latent frames appended to the clip's own, decoded once. The clip
    /// is its last 8k + 1 frames (the encoder's lengths: the reference drops its last ones, which
    /// would leave the continuation short of the clip's end). The file holds the new frames and
    /// their sound, or with `whole` the clip and its continuation.
    func generateExtended(
        _ request: FamilyRequest, extend spec: ExtendSpec,
        phase: (GenerationPhase) -> Void, progress: (Int, Int) -> Void, isCancelled: () -> Bool,
        audio audioSink: (MLXArray?, Int) throws -> Void, frames sink: (MLXArray) throws -> Void
    ) throws -> GeneratedClip {
        let source = try LTXVideoSource(path: spec.path)
        let fps = request.fps ?? source.fps
        let totalSteps = totalSteps(request)
        let carry = LTXExtendCarry.latentFrames
        let added = max(1, (spec.frames + LTXConfig.temporalScale - 1) / LTXConfig.temporalScale)

        phase(.encoding)
        try encode(request.prompt)
        promptsEncoded()
        guard let (videoText, audioText) = promptCache[request.prompt] else { throw GenerationError.cancelled }
        if isCancelled() { throw GenerationError.cancelled }

        var all = try source.frames(count: .max)
        let kept = LTXVideoSource.encodable(all.dim(0))
        guard all.dim(0) >= LTXExtendCarry.pixelFrames else {
            throw LTXVideoSourceError.tooShort(spec.path, all.dim(0), LTXExtendCarry.pixelFrames)
        }
        let skipped = all.dim(0) - kept
        let canvas = LTXClipCanvas(width: request.width, height: request.height, frames: kept, grid: 64)
        // The clip at full size (the file's first part) and at half (stage 1's carry); its frames,
        // the encoder and the half-size latent are let go once the carry is taken.
        let (full, carryHalf) = try { () throws -> (MLXArray, MLXArray) in
            let clip = all[skipped...]
            let encoder = try videoEncoder()
            let full = Self.encodedClip(clip, canvas: canvas, shrink: 1, encoder: encoder)
            let half = Self.encodedClip(clip, canvas: canvas, shrink: 2, encoder: encoder)
            let carryHalf = Self.tokens(half[0..., 0..., (half.dim(2) - carry)...])
            eval(carryHalf)
            return (full, carryHalf)
        }()
        all = MLXArray.zeros([1])
        let sourceFrames = full.dim(2)
        let carryFull = Self.tokens(full[0..., 0..., (sourceFrames - carry)...])
        let sourceTokens = Self.audioTokenCount(frames: kept, fps: fps)
        let sourceSound = try encodedSound(source, from: Double(skipped) / fps, seconds: Double(kept) / fps,
                                           tokens: sourceTokens, fitted: true)
        let carrySound = max(1, Self.audioTokenCount(frames: LTXExtendCarry.pixelFrames, fps: fps))
        let soundCarry = sourceSound[0..., (sourceTokens - carrySound)..., 0...]
        eval(carryFull, soundCarry)

        // Stage 1: the window at half size from noise, the clip's tail pinned at its start.
        phase(.denoising)
        let f = carry + added
        let windowFrames = 1 + LTXConfig.temporalScale * (f - 1)
        let (h1, w1) = (canvas.canvasHeight / 64, canvas.canvasWidth / 64)
        let audioCount = Self.audioTokenCount(frames: windowFrames, fps: fps)
        let video1 = Self.pinned(Self.initialState(shape: [1, f * h1 * w1, 128], seed: request.seed), prefix: carryHalf)
        let audio1 = Self.pinned(Self.initialState(shape: [1, audioCount, 128], seed: request.seed + 1), prefix: soundCarry)
        var step = 0
        let (videoHalf, audioHalf) = try denoise(
            transformer: try loadedTransformer(), video: video1, audio: audio1,
            sigmas: Self.shortened(LTXConfig.distilledSigmas, steps: request.steps),
            videoText: videoText, audioText: audioText,
            videoPositions: Self.videoPositions(frames: f, height: h1, width: w1, fps: fps),
            audioPositions: Self.audioPositions(audioCount), keyframeTokens: h1 * w1,
            ancestralSeed: config.isLTX25 ? request.seed + LTXConfig.ancestralSeedOffset : nil,
            onStep: { step += 1; progress(step, totalSteps) }, isCancelled: isCancelled
        )
        transformerUsed = true

        // Stage 2: full size, the upsampled window renoised, the tail pinned again.
        let upsampled = try upsample(videoHalf[0..., 0 ..< f * h1 * w1, 0...], frames: f, height: h1, width: w1)
        if isCancelled() { throw GenerationError.cancelled }
        let (h2, w2) = (h1 * 2, w1 * 2)
        let start = LTXConfig.stage2Sigmas[0]
        let video2 = Self.pinned(Self.renoised(upsampled, sigma: start, seed: request.seed + LTXConfig.stage2SeedOffset), prefix: carryFull)
        let audio2 = Self.noised(Self.pinned(LTXLatentState(
            latent: audioHalf, clean: audioHalf, mask: MLXArray.ones([1, audioHalf.dim(1), 1], dtype: .bfloat16), uniform: true
        ), prefix: soundCarry), sigma: start, seed: request.seed + LTXConfig.stage2SeedOffset)
        let (videoWindow, audioWindow) = try denoise(
            transformer: try loadedTransformer(), video: video2, audio: audio2, sigmas: LTXConfig.stage2Sigmas,
            videoText: videoText, audioText: audioText,
            videoPositions: Self.videoPositions(frames: f, height: h2, width: w2, fps: fps),
            audioPositions: Self.audioPositions(audioCount), keyframeTokens: h2 * w2,
            ancestralSeed: config.isLTX25 ? request.seed + LTXConfig.stage2AncestralSeedOffset : nil,
            onStep: { step += 1; progress(step, totalSteps) }, isCancelled: isCancelled
        )

        // The clip's latent and the window's new frames, decoded as one clip.
        phase(.decoding)
        if lowRam {
            self.transformer = nil
            Memory.clearCache()
        }
        let window = videoWindow[0..., 0 ..< f * h2 * w2, 0...].reshaped([1, f, h2, w2, 128]).transposed(0, 4, 1, 2, 3)
        let latent = concatenated([full, window[0..., 0..., carry...].asType(full.dtype)], axis: 2)
        let sound = concatenated([sourceSound, audioWindow[0..., carrySound..., 0...].asType(sourceSound.dtype)], axis: 1)
        let whole = spec.whole == true
        let newFrames = added * LTXConfig.temporalScale
        var waveform: MLXArray? = try decodeAudio(sound)
        if !whole, let samples = waveform {
            let offset = Int((Double(kept) / fps * 48000).rounded())
            waveform = offset < samples.dim(1) ? samples[0..., offset...] : nil
        }
        try audioSink(waveform, 48000)
        try decodeCropped(latent, canvas: canvas, skip: whole ? 0 : kept, frames: whole ? kept + newFrames : newFrames, fps: fps,
                          isCancelled: isCancelled, sink: sink)
        return GeneratedClip(width: canvas.width, height: canvas.height, frames: whole ? kept + newFrames : newFrames, fps: fps)
    }

    /// The clip's sound from `start` for `seconds`, through the audio VAE's encoder (16 kHz mel):
    /// tokens [1, T, 128]. Zeros in bfloat16 when it has none (`encode_source_audio_latent`);
    /// padded with zeros to `tokens` when it ends sooner, and cut to them when `fitted`
    /// (`fit_audio_latent`).
    func encodedSound(_ source: LTXVideoSource, from start: Double, seconds: Double, tokens count: Int, fitted: Bool) throws -> MLXArray {
        var tokens = MLXArray.zeros([1, count, 128], dtype: .bfloat16)
        if let waveform = try source.sound(from: start, seconds: seconds, rate: LTXAudioMel.rate),
           waveform.dim(1) > LTXAudioMel.fft / 2 {
            let encoder = try loadModule(LTXAudioEncoder(), file: "audio_vae.safetensors", weights: LTXAudioEncoder.weights)
            let latent = encoder.encode(LTXAudioMel.mel(waveform))
            tokens = latent.transposed(0, 2, 1, 3).reshaped([1, latent.dim(2), 128])
        }
        let have = tokens.dim(1)
        if have < count {
            tokens = concatenated([tokens, MLXArray.zeros([1, count - have, 128], dtype: tokens.dtype)], axis: 1)
        } else if fitted, have > count {
            tokens = tokens[0..., 0 ..< count, 0...]
        }
        eval(tokens)
        return tokens
    }

    /// The latent frames a retake's seconds cover: from the one holding its first pixel frame to
    /// the one holding its last (latent frame 0 holds pixel frame 0, latent frame k ≥ 1 holds
    /// pixel frames 8k − 7 … 8k), within the clip; nil when that leaves none.
    static func retakeWindow(start: Double, end: Double, fps: Double, latentFrames: Int) -> Range<Int>? {
        let first = max(0, Int((start * fps).rounded()))
        let last = Int((end * fps).rounded()) - 1
        guard last >= first else { return nil }
        func latent(_ pixel: Int) -> Int { pixel <= 0 ? 0 : (pixel + LTXConfig.temporalScale - 1) / LTXConfig.temporalScale }
        let lower = min(latent(first), latentFrames)
        let upper = min(latent(last) + 1, latentFrames)
        return lower < upper ? lower ..< upper : nil
    }

    /// `audio_window_tokens`: the audio tokens whose time (4 mel frames of 10 ms each, the first
    /// one shortened as the encoder's causal padding makes it) overlaps that of the window's latent
    /// frames.
    static func audioWindow(_ window: Range<Int>, tokens: Int, fps: Double) -> Range<Int> {
        let scale = LTXConfig.temporalScale
        let startTime = Double(max(0, window.lowerBound * scale + 1 - scale)) / fps
        let endTime = Double(max(0, window.upperBound * scale + 1 - scale)) / fps
        let secondsPerMel = 0.01
        let inside = (0 ..< tokens).filter { (i: Int) -> Bool in
            let ends: Double = Double(max(0, (i + 1) * 4 - 3)) * secondsPerMel
            let begins: Double = Double(max(0, i * 4 - 3)) * secondsPerMel
            return ends > startTime && begins < endTime
        }
        guard let first = inside.first, let last = inside.last else { return 0 ..< 0 }
        return first ..< last + 1
    }

    /// A denoise mask of `count` frames of `tokensPerFrame` tokens: 1 on the frames in `window`
    /// (generated), 0 elsewhere (kept).
    static func windowMask(_ window: Range<Int>, count: Int, tokensPerFrame: Int, dtype: DType) -> MLXArray {
        let parts = [(0, window.lowerBound), (1, window.count), (0, count - window.upperBound)].filter { $0.1 > 0 }
        let arrays = parts.map { value, frames in
            value == 1 ? MLXArray.ones([1, frames * tokensPerFrame, 1], dtype: dtype) : MLXArray.zeros([1, frames * tokensPerFrame, 1], dtype: dtype)
        }
        return arrays.count == 1 ? arrays[0] : concatenated(arrays, axis: 1)
    }

    /// `VideoConditionByLatentIndex` / `AudioConditionByLatentIndex` from index 0 at strength 1:
    /// `tokens` in place of the state's first ones in the latent and the clean latent, kept (mask 0
    /// in float32); the arrays take the wider type of the two, as the reference's concatenation.
    static func pinned(_ state: LTXLatentState, prefix tokens: MLXArray) -> LTXLatentState {
        let count = tokens.dim(1)
        let rest = count ..< state.latent.dim(1)
        return LTXLatentState(
            latent: concatenated([tokens, state.latent[0..., rest, 0...]], axis: 1),
            clean: concatenated([tokens, state.clean[0..., rest, 0...]], axis: 1),
            mask: concatenated([MLXArray.zeros([1, count, 1], dtype: .float32), state.mask[0..., rest, 0...]], axis: 1),
            uniform: false
        )
    }
}
