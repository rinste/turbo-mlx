import Foundation
import ImageIO

/// How long a generation should take on this Mac, for the Generate button. It follows the finished
/// generations of the same model in the history; a model not used yet gets the times measured on an
/// M1 Max, scaled by how this Mac compared on the models it did use (or by its chip, before any).
enum TimeEstimate {
    struct Result {
        var seconds: Double
        /// Fitted to this Mac's own generations with the model, not guessed from another Mac.
        var isFromHistory: Bool
    }

    /// A job's expected seconds, step by step and for the decode, to count down from while it
    /// runs: a clip's refining steps cost several times its first ones.
    struct Plan {
        var steps: [Double]
        var decode: Double
        /// A song's composing, before its steps.
        var compose: Double = 0
    }

    static func plan(model: ModelDescriptor, request: GenerationRequest, history: [HistoryItem], models: [ModelDescriptor]) -> Plan {
        let work = Work(model: model, size: request.size, steps: request.denoisingSteps, guidance: request.guidance, frames: request.frames,
                        references: request.editedPictures, lastFrame: request.lastFrameImage != nil, quality: request.quality == true,
                        gaussians: request.numGaussians, songSeconds: request.duration)
        let byID = Dictionary(models.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        let (rates, _) = rates(for: model, work: work, lowMemory: request.lowMemory, halfPrecision: request.halfPrecision ?? false,
                               history: history, models: byID)
        // An upscale's decode rate also covers the picture's encode, done before its step: the
        // decode itself is 72% of the two.
        let decodeShare = model.family.isUpscaler ? 0.72 : 1
        return Plan(steps: work.stepUnits.map { $0 * rates.denoise }, decode: rates.decode * work.decode * decodeShare,
                    compose: rates.compose * work.compose)
    }

    /// `count` generations with these settings, after loading the model if it is not in memory.
    static func estimate(
        model: ModelDescriptor, size: PixelSize, steps: Int, guidance: Double, frames: Int?, references: [String], lastFrame: Bool = false,
        lowMemory: Bool, halfPrecision: Bool, quality: Bool = false, gaussians: Int? = nil, songSeconds: Double? = nil, count: Int,
        isLoaded: Bool, history: [HistoryItem], models: [ModelDescriptor]
    ) -> Result {
        let work = Work(model: model, size: size, steps: steps, guidance: guidance, frames: frames, references: references,
                        lastFrame: lastFrame, quality: quality, gaussians: gaussians, songSeconds: songSeconds)
        let byID = Dictionary(models.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        let (rates, isFromHistory) = rates(for: model, work: work, lowMemory: lowMemory, halfPrecision: halfPrecision,
                                           history: history, models: byID)
        let seconds = (isLoaded ? 0 : rates.load) + Double(max(count, 1)) * rates.seconds(for: work)
        return Result(seconds: seconds, isFromHistory: isFromHistory)
    }

    /// What a generation's time grows with.
    private struct Work {
        /// Each step's thousands of tokens, weighted by attention (twice with CFG). A clip's first
        /// stage runs at half size, a quarter of its tokens, then three steps refine it at full size.
        var stepUnits: [Double]
        /// Megapixels, × frames for a clip.
        var decode: Double
        var cfg: Bool
        /// A song's thousands of frames, which its language models write one by one.
        var compose = 0.0

        var denoise: Double { stepUnits.reduce(0, +) }

        init(model: ModelDescriptor, size: PixelSize, steps: Int, guidance: Double, frames: Int?, references: [String],
             lastFrame: Bool = false, quality: Bool = false, gaussians: Int? = nil, songSeconds: Double? = nil) {
            // A clip is made at sides of 64, larger than what is kept of it.
            let made = model.family.media == .video ? size.ltxRenderSize : size
            let pixels = Double(made.width * made.height)
            cfg = model.supportsGuidance && guidance > 1
            if model.family.media == .audio, !model.family.isSong {
                // A sound effect: every step runs the DiT over the whole 30 s of latents (twice with guidance); the decode
                // grows with the length kept, a unit for 10 s.
                stepUnits = Array(repeating: cfg ? 2 : 1, count: max(steps, 0))
                decode = (songSeconds ?? 10) / 10
            } else if model.family.media == .audio {
                // A song: its frames (the ones it came out at, else the longest asked, 25 a second), then the flow's steps
                // on each window of 200 frames, one every 100 (the last ones shorter, counted whole), each decoded.
                let count = frames ?? Int((songSeconds ?? 60) * 25)
                let windows = count <= 200 ? 1 : (count - 100 + 99) / 100
                compose = Double(count) / 1000
                stepUnits = Array(repeating: 1, count: max(steps, 0) * windows)
                decode = Double(windows)
            } else if model.family.media == .model3D {
                // A 3D object has no size: every step runs the same tokens (twice with guidance), and the
                // decode grows with the Gaussians, 262,144 a unit.
                stepUnits = Array(repeating: 1, count: max(steps, 0))
                decode = Double(gaussians ?? 262_144) / 262_144
            } else if model.family.media == .video {
                let frames = frames ?? 121
                // 32 × 32 pixels and 8 frames per token (the first frame alone). The Quality
                // mode's first stage runs four passes a step (the prompt, the negative prompt, STG,
                // the isolated modalities), each dearer than the token count says: on an M1 Max a
                // 2 s 768 × 512 clip denoised in 79 s fast and 663 s in 30 Quality steps, 1.4 times
                // what four passes of this measure would give. A last frame's image adds a latent
                // frame of tokens to every pass.
                let tokens = pixels / 1024 * Double((frames - 1) / 8 + 1 + (lastFrame ? 1 : 0))
                stepUnits = Array(repeating: (quality ? 4 * 1.4 : 1) * Self.attended(tokens / 4) / 1000, count: max(steps, 0))
                    + Array(repeating: Self.attended(tokens) / 1000, count: 3)
                decode = pixels / 1_000_000 * Double(frames)
            } else if model.family.isUpscaler {
                // One step over the result's tokens, in windows of a few hundred: no attention
                // term. Encoding the picture (at the result's size) counts with the decode.
                stepUnits = [pixels / 256 / 1000]
                decode = pixels / 1_000_000
            } else {
                // 16 × 16 pixels per token; FLUX.2 Klein reads its reference images' tokens in every
                // pass too, FLUX 3 a single picture whole and several as Klein does, and Qwen-Image
                // Edit each picture's, encoded at about the image's size.
                let referenceTokens = switch model.family {
                case .flux2Klein, .flux3Klein, .qwenImageEdit:
                    TimeEstimate.tokens(of: references, family: model.family, imagePixels: pixels)
                default: 0.0
                }
                stepUnits = Array(repeating: (cfg ? 2 : 1) * Self.attended(pixels / 256 + referenceTokens) / 1000, count: max(steps, 0))
                decode = pixels / 1_000_000
            }
        }

        /// Attention makes a token dearer the more tokens there are: at about 25,000 it costs as
        /// much as the rest of a block.
        private static func attended(_ tokens: Double) -> Double {
            tokens * (1 + tokens / 25_000)
        }
    }

    /// Seconds per unit of `Work`, plus the parts that do not grow with it.
    private struct Rates {
        var denoise: Double
        var decode: Double
        /// Reading the prompt and saving the result.
        var fixed: Double
        /// Loading the model, when it is not in memory yet.
        var load: Double
        /// Seconds per thousand frames of a song.
        var compose = 0.0

        func seconds(for work: Work) -> Double {
            fixed + denoise * work.denoise + decode * work.decode + compose * work.compose
        }
    }

    /// The native engine on an M1 Max (32 GPU cores), from the generations made while building it,
    /// scaled on 29 September 2026 by what mlx-swift 0.32.2 changed in the same requests (Klein's
    /// and Ming's steps 16% faster, the Qwen-Image and Ming decoders twice as fast, LTX's decoder
    /// too, SeedVR2's encode and decode two to three times).
    private static func reference(_ model: ModelDescriptor, cfg: Bool) -> Rates {
        switch model.family {
        case .flux2Klein: Rates(denoise: 1.56, decode: 1.2, fixed: 0.8, load: 3)
        // 16 steps at 512 / 1024 px in 31 and 138 s (1.82 and 1.81 s a unit), edits from a 600 × 450
        // picture 2.0; decodes 0.3 / 1.1 / 3.4 / 6.1 s at 512 / 1024 / 1536 / 2048 px. Its weights are
        // read and quantized when first used, a few seconds more.
        case .flux3Klein: Rates(denoise: 1.85, decode: 1.4, fixed: 0.8, load: 10)
        // 8 bits, guidance's two passes: 50 steps at 512 / 1024 px in 245 and 983 s (2.30 and 2.06 s a
        // unit), decodes 0.3 / 1.0 s; reading the prompt 1.4 s. Its weights are read and quantized
        // when first used, and with Save memory the transformer again after a new prompt (~14 s).
        case .mossImage: Rates(denoise: 2.2, decode: 1, fixed: 1.5, load: 12)
        case .zImageTurbo: Rates(denoise: 2.5, decode: 1, fixed: 0.5, load: 3)
        // With CFG, Ming-Image takes three times as long, not two.
        case .ming: Rates(denoise: cfg ? 3.55 : 2.3, decode: 2, fixed: 1.3, load: 5)
        case .qwenImage: Rates(denoise: 2.5, decode: 3.4, fixed: 3.3, load: 5)
        // Qwen-Image's transformer over the image's and the picture's tokens: 745 s for 672 × 880 in
        // 20 steps (mflux; the native engine matched it at 336 × 432), reading the picture ~4 s.
        case .qwenImageEdit: Rates(denoise: 3.2, decode: 3.4, fixed: 5, load: 5)
        // 8 steps at 512 / 1024 / 2048 px in 7, 27–31 and 150 s; the pixel head is part of each
        // step, so there is no decode to speak of. An edit reads its picture with the prompt
        // (5 s at 1024 px, 17 s at 2048), which the history's fixed part learns.
        case .senseNova: Rates(denoise: 0.72, decode: 0.05, fixed: 1.3, load: 3)
        // The 8-bit transformer is as fast as the 4-bit one since mlx-swift 0.32.2: 5 s at
        // 768 × 512 in 219 s without Save memory, against 206 s with it for the 4-bit one.
        case .ltx2 where model.id.contains("q8"): Rates(denoise: 5.4, decode: 0.28, fixed: 12, load: 5)
        case .ltx2: Rates(denoise: 5.3, decode: 0.28, fixed: 12, load: 5)
        // Not measured yet: LTX-2.3's rates, the same transformer and decoder.
        case .ltx25: Rates(denoise: 5.3, decode: 0.28, fixed: 12, load: 5)
        // 1280 × 1024 in 10 s, 2304 × 2304 in 41 s, 4096 × 4096 in 125 s (encode and decode 5, 20
        // and 62 s of it).
        case .seedVR2: Rates(denoise: 0.97, decode: 4, fixed: 1, load: 3)
        // 50 guided steps in 294 s (5.9 s each), the octree and Gaussian decoders 2.6 s for 262,144 Gaussians; the
        // picture's cutout 1 s and its encoders 2.4 s, the GLB 0.2 s (1 November 2026).
        case .idol: Rates(denoise: 5.9, decode: 2.6, fixed: 3.6, load: 4)
        // A minute of song (1 November 2026): 1,500 frames composed in 171 s (114 ms each), 420 steps on 14 windows in
        // 651 s (1.55 s each), the vocoder 13 s (0.95 s a window); 836 s in all against 816 estimated.
        case .minimaxMusic3: Rates(denoise: 1.5, decode: 1, fixed: 0.5, load: 3, compose: 113)
        // 100 guided steps on the 30 s of latents in 157–164 s whatever the length (0.8 s a pass); decoding 10 s in
        // 1.1 s, 30 s in 2.5 s; reading the prompt 0.1 s (2 November 2026).
        case .mossSoundEffect: Rates(denoise: 0.81, decode: 0.9, fixed: 0.3, load: 3)
        // Not estimated: Draw Things' times depend on its own model and settings (the Generate button shows none).
        case .drawThings: Rates(denoise: 0, decode: 0, fixed: 0, load: 0)
        }
    }

    /// A finished generation's times split along `Work`, or nil when it has no timings.
    private struct Sample {
        var work: Work
        var denoise: Double
        var decode: Double
        var fixed: Double
        var load: Double
        var compose: Double
        var lowMemory: Bool
        var halfPrecision: Bool

        init?(_ item: HistoryItem, model: ModelDescriptor) {
            let request = item.request
            guard let timings = item.timings, let denoise = timings["denoise"], denoise > 0 else { return nil }
            work = Work(model: model, size: request.size, steps: request.denoisingSteps, guidance: request.guidance, frames: request.frames,
                        references: request.editedPictures, lastFrame: request.lastFrameImage != nil, quality: request.quality == true,
                        gaussians: request.numGaussians, songSeconds: request.duration)
            guard work.denoise > 0, work.decode > 0 else { return nil }
            self.denoise = denoise
            // An upscale's encode is the picture's, at the result's size: it counts with the decode.
            decode = (timings["decode"] ?? 0) + (model.family.isUpscaler ? timings["encode"] ?? 0 : 0)
            load = timings["load"] ?? 0
            compose = timings["compose"] ?? 0
            fixed = max(0, item.seconds - denoise - decode - load - compose)
            lowMemory = request.lowMemory
            halfPrecision = request.halfPrecision ?? false
        }
    }

    private static func rates(
        for model: ModelDescriptor, work: Work, lowMemory: Bool, halfPrecision: Bool, history: [HistoryItem], models: [String: ModelDescriptor]
    ) -> (Rates, Bool) {
        let reference = reference(model, cfg: work.cfg)
        // Recent generations with the same model, preferably with the same CFG, memory saving and
        // precision, and the five closest in size: small images use the GPU less well than large ones.
        var samples: [Sample] = Array(history.lazy.filter { $0.modelID == model.id }.compactMap { Sample($0, model: model) }.prefix(20))
        if samples.contains(where: { $0.work.cfg == work.cfg }) { samples = samples.filter { $0.work.cfg == work.cfg } }
        if samples.contains(where: { $0.lowMemory == lowMemory }) { samples = samples.filter { $0.lowMemory == lowMemory } }
        if samples.contains(where: { $0.halfPrecision == halfPrecision }) { samples = samples.filter { $0.halfPrecision == halfPrecision } }
        samples = Array(samples.sorted { abs(log($0.work.denoise / work.denoise)) < abs(log($1.work.denoise / work.denoise)) }.prefix(5))
        if !samples.isEmpty {
            let rates = Rates(
                denoise: median(samples.map { $0.denoise / $0.work.denoise }) ?? reference.denoise,
                decode: median(samples.map { $0.decode / $0.work.decode }) ?? reference.decode,
                fixed: median(samples.map(\.fixed)) ?? reference.fixed,
                load: median(samples.compactMap { $0.load > 0 ? $0.load : nil }) ?? reference.load,
                compose: median(samples.compactMap { $0.work.compose > 0 ? $0.compose / $0.work.compose : nil }) ?? reference.compose
            )
            return (rates, true)
        }
        let factor = machineFactor(history: history, models: models)
        return (Rates(denoise: reference.denoise * factor, decode: reference.decode * factor,
                      fixed: reference.fixed * factor, load: reference.load, compose: reference.compose * factor), false)
    }

    /// This Mac's denoising time against the M1 Max's, on the models it used; before it used any,
    /// a guess from its chip.
    private static func machineFactor(history: [HistoryItem], models: [String: ModelDescriptor]) -> Double {
        let ratios = history.prefix(40).compactMap { item -> Double? in
            guard let model = models[item.modelID], let sample = Sample(item, model: model) else { return nil }
            return sample.denoise / (reference(model, cfg: sample.work.cfg).denoise * sample.work.denoise)
        }
        return median(ratios) ?? chipFactor
    }

    /// Time against an M1 Max from the chip's name ("Apple M3 Pro"): the size of its GPU (base,
    /// Pro, Max, Ultra) and how much faster each generation's cores are. Rough, and replaced by
    /// what this Mac measures from its first image on.
    private static let chipFactor: Double = {
        var length = 0
        sysctlbyname("machdep.cpu.brand_string", nil, &length, nil, 0)
        var buffer = [CChar](repeating: 0, count: max(length, 1))
        sysctlbyname("machdep.cpu.brand_string", &buffer, &length, nil, 0)
        let name = String(decoding: buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
        let size = name.contains("Ultra") ? 2.0 : name.contains("Max") ? 1.0 : name.contains("Pro") ? 0.55 : 0.3
        let generation = name.firstMatch(of: /M(\d+)/).flatMap { Int($0.1) } ?? 1
        let perCore = [1: 1.0, 2: 1.15, 3: 1.3, 4: 1.5][generation] ?? 2.0
        return 1 / (size * perCore)
    }()

    /// The tokens `references` add to each pass of a family that reads several, for an image of `imagePixels`.
    static func tokens(of references: [String], family: ModelFamily, imagePixels: Double) -> Double {
        switch family {
        case .flux3Klein where references.count == 1: Double(flux3ReferenceTokens(references[0]))
        case .flux2Klein, .flux3Klein: Double(references.map { referenceTokens($0) }.reduce(0, +))
        // Each at about the image's size; it always has one.
        case .qwenImageEdit: imagePixels / 256 * Double(max(references.count, 1))
        default: 0
        }
    }

    /// The tokens a reference image adds to each of FLUX.2 Klein's passes, as the engine encodes it
    /// (`KleinReference`): in its own proportions at most about a megapixel, sides cut to multiples of
    /// 16, a token per 16 × 16 pixels. FLUX 3 reads each of several pictures the same way
    /// (`Flux3References.prepareMultiReference`). Read from the file's header once per picture.
    static func referenceTokens(_ name: String?) -> Int {
        guard let name else { return 0 }
        if let known = referenceTokenCounts[name] { return known }
        var tokens = 0
        if let source = CGImageSourceCreateWithURL(HistoryStore.referenceURL(name) as CFURL, nil),
           let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
           let width = properties[kCGImagePropertyPixelWidth] as? Int, let height = properties[kCGImagePropertyPixelHeight] as? Int {
            let scale = min(1, (1_048_576 / Double(width * height)).squareRoot())
            tokens = (Int((Double(width) * scale).rounded()) / 16) * (Int((Double(height) * scale).rounded()) / 16)
        }
        referenceTokenCounts[name] = tokens
        return tokens
    }

    private static var referenceTokenCounts: [String: Int] = [:]

    /// FLUX 3 reads a single picture whole, on a canvas of up to 4 MP (`Flux3References`): its
    /// tokens, from the PNG's header.
    static func flux3ReferenceTokens(_ name: String?) -> Int {
        guard let name else { return 0 }
        if let known = flux3ReferenceTokenCounts[name] { return known }
        var tokens = 0
        if let source = CGImageSourceCreateWithURL(HistoryStore.referenceURL(name) as CFURL, nil),
           let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
           let width = properties[kCGImagePropertyPixelWidth] as? Int, let height = properties[kCGImagePropertyPixelHeight] as? Int {
            let scale = min(1, (4_194_304 / Double(width * height)).squareRoot(), 4096 / Double(max(width, height)))
            func canvas(_ side: Int) -> Int { min(4096, max(64, (Int((Double(side) * scale).rounded()) + 15) / 16 * 16)) }
            tokens = (canvas(width) / 16) * (canvas(height) / 16)
        }
        flux3ReferenceTokenCounts[name] = tokens
        return tokens
    }

    private static var flux3ReferenceTokenCounts: [String: Int] = [:]

    private static func median(_ values: [Double]) -> Double? {
        guard !values.isEmpty else { return nil }
        let sorted = values.sorted()
        let middle = sorted.count / 2
        return sorted.count.isMultiple(of: 2) ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle]
    }
}
