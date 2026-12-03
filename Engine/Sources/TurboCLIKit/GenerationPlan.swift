import Foundation

/// The engine's `generate` command, as the wire's JSON: the model object and the parameters.
struct EngineRequest {
    var model: [String: Any]
    var params: [String: Any]

    /// One line of the engine's protocol, which `Wire.command(from:)` decodes.
    func commandLine(id: String) -> String {
        let command: [String: Any] = ["cmd": "generate", "id": id, "model": model, "params": params]
        let data = (try? JSONSerialization.data(withJSONObject: command, options: [.sortedKeys, .withoutEscapingSlashes])) ?? Data()
        return String(decoding: data, as: UTF8.self)
    }
}

/// What one `turbo generate` makes, settled from the options and the model's defaults the way the
/// app settles its settings (AppModel.generate): the size, the steps, the guidance, the inputs.
/// Unlike the app, which clamps, it refuses a value the model does not take and says what it does.
struct GenerationPlan {
    let model: ModelDescriptor
    let options: GenerateOptions
    let size: PixelSize
    let steps: Int
    let guidance: Double
    let lowMemory: Bool
    let quality: Bool
    let frames: Int?
    let fps: Int?
    let duration: Double?
    let lyrics: String?
    let negativePrompt: String?

    /// The defaults the app starts a clip, a song and a sound effect with (GenerationSettings).
    static let defaultVideoSeconds = 5.0
    static let defaultFrameRate = 24
    static let defaultVideoResolution = 640
    static let defaultResolution = 1024
    static let defaultSongSeconds = 60.0
    static let defaultSoundSeconds = 10.0
    /// The app's guidance slider (GenerationSettings.guidanceRange).
    static let guidanceRange = 1.0...7.0

    /// `pictureSize` reads an input picture's size (an upscale's result depends on it).
    init(options: GenerateOptions, model: ModelDescriptor, memory: Double, pictureSize: (String) -> PixelSize?) throws {
        self.model = model
        self.options = options
        let family = model.family
        let name = model.shortID

        // Inputs.
        let prompt = options.prompt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if family.takesPrompt, prompt.isEmpty {
            // A song's too: the description of the music, besides its lyrics.
            throw CLIError.usage("\(name) needs a prompt: turbo generate \(name) \"\(family.isSong ? "the genre, the voice, the instruments" : "what to make")\"")
        }
        if !family.takesPrompt, !prompt.isEmpty {
            throw CLIError.usage("\(name) takes no prompt, only a picture (--image)")
        }
        if family.requiresReferenceImage, options.images.isEmpty {
            throw CLIError.usage("\(name) needs a picture: --image FILE")
        }
        if !family.takesReferenceImage, !options.images.isEmpty {
            throw CLIError.usage("\(name) takes no input picture")
        }
        if let limit = family.referenceLimit, options.images.count > limit {
            throw CLIError.usage(limit == 1
                ? "\(name) takes one input picture; FLUX.2 Klein, FLUX 3 Image Klein and Qwen-Image Edit take several"
                : "\(name) takes at most \(limit) input pictures")
        }
        if options.lastImage != nil, !family.takesLastFrame {
            throw CLIError.usage("--last-image is for clips (LTX)")
        }
        if options.lora != nil, !family.takesLoRAs {
            throw CLIError.usage("\(family.displayName) takes no LoRA")
        }

        // Modes.
        if options.quality, !family.isLTX { throw CLIError.usage("--quality is LTX's full pipeline, for clips") }
        quality = options.quality
        if options.autoDuration, !family.picksDuration { throw CLIError.usage("--auto-duration is LTX-2.5's") }
        if options.halfPrecision, !family.supportsHalfPrecision {
            throw CLIError.usage("--half-precision is for Z-Image Turbo and Qwen-Image")
        }
        if options.transparent, !family.producesAlpha { throw CLIError.usage("--transparent is Ming-Image's") }
        if options.gaussians != nil || options.objectMode != nil, family != .idol {
            throw CLIError.usage("--gaussians and --object-mode are for 3D objects (Idol)")
        }
        if let gaussians = options.gaussians, gaussians % 32 != 0 {
            throw CLIError.usage("--gaussians is a multiple of 32 (e.g. 262144), not \(gaussians)")
        }
        if options.upscale != nil || options.softness != nil, !family.isUpscaler {
            throw CLIError.usage("--scale and --softness are the upscaler's: turbo upscale")
        }
        if options.lyrics != nil || options.lyricsFile != nil || options.instrumental, !family.isSong {
            throw CLIError.usage("--lyrics and --instrumental are for songs (MiniMax-Music3)")
        }
        if options.fps != nil, family.media != .video { throw CLIError.usage("--fps is for clips") }
        // Save memory is on by default below 64 GB, as on the app's first launch.
        lowMemory = options.saveMemory ?? (memory < 64)

        // Steps and guidance.
        let range = model.stepRange(quality: quality)
        if let steps = options.steps, !range.contains(steps) {
            throw CLIError.usage("--steps for \(name) is \(range.lowerBound)…\(range.upperBound), not \(steps)")
        }
        steps = options.steps ?? model.defaultSteps(quality: quality)
        if let guidance = options.guidance, guidance != 1, !model.supportsGuidance(quality: quality) {
            throw CLIError.usage("\(name) has no guidance\(family.isLTX ? " outside --quality" : "") (it is distilled): leave --guidance out")
        }
        if let guidance = options.guidance, model.supportsGuidance(quality: quality), !Self.guidanceRange.contains(guidance) {
            throw CLIError.usage("--guidance is \(format(Self.guidanceRange.lowerBound))…\(format(Self.guidanceRange.upperBound)), not \(format(guidance))")
        }
        guidance = family.isUpscaler ? 1 : options.guidance ?? model.defaultGuidance(quality: quality)
        let negative = options.negativePrompt?.trimmingCharacters(in: .whitespacesAndNewlines)
        if let negative, !negative.isEmpty, !model.supportsNegativePrompt(quality: quality) {
            throw CLIError.usage("\(name) takes no negative prompt")
        }
        // Without guidance above 1 there is no unconditional pass for it to steer (LTX's Quality mode always has one).
        let steered = quality || guidance > 1
        negativePrompt = negative.flatMap { $0.isEmpty || !steered ? nil : $0 }

        // Size and length.
        switch family.media {
        case .model3D, .audio:
            if options.size != nil || options.aspect != nil || options.resolution != nil {
                throw CLIError.usage("\(name) makes no picture: no --size, --aspect or --resolution")
            }
            size = PixelSize(width: 0, height: 0)
        case .video:
            if let custom = options.size {
                size = PixelSize(width: PixelSize.snapped(Double(custom.width), multiple: 64),
                                 height: PixelSize.snapped(Double(custom.height), multiple: 64))
            } else {
                // Square, as the app starts: its aspect is one setting for images and clips.
                size = (options.aspect ?? .square).size(base: options.resolution ?? Self.defaultVideoResolution, multiple: 64)
            }
        case .image where family.isUpscaler:
            if options.size != nil || options.aspect != nil || options.resolution != nil {
                throw CLIError.usage("an upscale's size is the picture's times --scale")
            }
            let factor = options.upscale ?? 2
            let result = options.images.first.flatMap(pictureSize).map { Upscale.outputSize(of: $0, factor: factor) }
                ?? PixelSize(width: Int(1024 * factor), height: Int(1024 * factor))
            if result.megapixels > Upscale.maxMegapixels {
                throw CLIError.usage("the upscale would be \(result.width) × \(result.height), above \(format(Upscale.maxMegapixels)) MP: choose a smaller --scale")
            }
            size = result
        case .image:
            let multiple = family.sizeMultiple
            if let custom = options.size {
                size = PixelSize(width: PixelSize.snapped(Double(custom.width), multiple: multiple),
                                 height: PixelSize.snapped(Double(custom.height), multiple: multiple))
            } else {
                size = (options.aspect ?? .square).size(base: options.resolution ?? Self.defaultResolution, multiple: multiple)
            }
        }

        if family.media == .video {
            let fps = options.fps ?? Self.defaultFrameRate
            guard [24, 25, 30].contains(fps) else { throw CLIError.usage("--fps is 24, 25 or 30") }
            let seconds = options.duration ?? Self.defaultVideoSeconds
            guard (1.0...10.0).contains(seconds) else { throw CLIError.usage("a clip's --duration is 1 to 10 seconds") }
            self.fps = fps
            // 8k + 1 frames: LTX-2's latent frames cover eight.
            frames = Int((seconds * Double(fps) / 8).rounded()) * 8 + 1
            duration = nil
        } else if family.isSong {
            let seconds = options.duration ?? Self.defaultSongSeconds
            guard (10.0...360.0).contains(seconds) else { throw CLIError.usage("a song's --duration is 10 to 360 seconds") }
            fps = nil
            frames = Int(seconds * 25)
            duration = seconds
        } else if family.media == .audio {
            let seconds = options.duration ?? Self.defaultSoundSeconds
            guard (0.5...30.0).contains(seconds) else { throw CLIError.usage("a sound effect's --duration is 0.5 to 30 seconds") }
            fps = nil
            // In the tenths the model reads.
            duration = (seconds * 10).rounded() / 10
            frames = Int(seconds * 50)
        } else {
            if options.duration != nil { throw CLIError.usage("--duration is for clips, songs and sound effects") }
            fps = nil
            frames = nil
            duration = nil
        }

        if family.isSong {
            let text = options.lyrics?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            guard options.instrumental || !text.isEmpty else {
                throw CLIError.usage("a song needs --lyrics (or --lyrics-file), or --instrumental")
            }
            lyrics = options.instrumental ? "[instrumental]" : text
        } else {
            lyrics = nil
        }
    }

    var fileExtension: String {
        switch model.family.media {
        case .image: "png"
        case .video: "mp4"
        case .model3D: "glb"
        case .audio: "wav"
        }
    }

    /// The request for one seed, written to `output`: the keys and values WorkerCommand sends.
    func request(seed: Int, output: URL, modelPath: URL, textEncoderPath: URL?) -> EngineRequest {
        let family = model.family
        var modelObject: [String: Any] = [
            "family": family.rawValue,
            "path": modelPath.path,
            "name": model.id,
            "variant": model.variant ?? "",
            "low_ram": lowMemory,
        ]
        if let textEncoderPath, family.companion != nil { modelObject["text_encoder_path"] = textEncoderPath.path }
        if let quantize = model.quantize { modelObject["quantize"] = quantize }

        var params: [String: Any] = [
            "prompt": family.takesPrompt ? (options.prompt ?? "").trimmingCharacters(in: .whitespacesAndNewlines) : "",
            "seed": seed,
            "width": size.width,
            "height": size.height,
            "steps": steps,
            "guidance": guidance,
            "flatten_alpha": !(options.transparent && family.producesAlpha),
            "output": output.path,
            "upcoming_prompts": [String](),
        ]
        if let negativePrompt { params["negative_prompt"] = negativePrompt }
        if let frames, family.media == .video {
            params["frames"] = frames
            params["fps"] = Double(fps ?? Self.defaultFrameRate)
        }
        if options.autoDuration, family.picksDuration { params["auto_duration"] = true }
        if family.isUpscaler {
            params["upscale"] = options.upscale ?? 2
            params["softness"] = options.softness ?? 0
        }
        if options.halfPrecision { params["precision"] = "bf16" }
        if quality { params["quality"] = true }
        if family == .idol {
            params["num_gaussians"] = options.gaussians ?? 262_144
            params["mode"] = options.objectMode ?? "synthetic"
        }
        if let lyrics { params["lyrics"] = lyrics }
        if let duration { params["duration"] = duration }
        if let lora = options.lora { params["loras"] = [["path": lora.path, "scale": lora.scale]] }
        if options.images.count > 1 {
            params["images"] = options.images
        } else if let image = options.images.first {
            params["image"] = image
        }
        if let lastImage = options.lastImage { params["last_image"] = lastImage }
        return EngineRequest(model: modelObject, params: params)
    }

    /// Why this Mac cannot hold the request, with the change that would make it fit, as the app's
    /// refusal (AppModel.memoryBlocker); nil when it fits or the model is not measured.
    /// `heldElsewhere` is what the app's engine holds now: its last model stays loaded between
    /// jobs. Less than a gigabyte is its own setup (Metal, MLX), not a model, and is not counted.
    func memoryBlocker(memory: Double, models: [ModelDescriptor], loraGigabytes: Double = 0, heldElsewhere: Double = 0) -> String? {
        guard let peak = MemoryEstimate.peak(model: model, size: size, frames: frames, lowMemory: lowMemory, memory: memory)
        else { return nil }
        let held = heldElsewhere >= Self.idleEngine ? heldElsewhere : 0
        let available = MemoryEstimate.available(memory: memory) - held
        let needed = peak + loraGigabytes
        guard needed > available else { return nil }
        let fitsAtAll = { (candidate: ModelDescriptor) in
            MemoryEstimate.smallestPeak(model: candidate, memory: memory).map { $0 <= available } ?? false
        }
        let app = held > 0 ? ", with the Turbo MLX app's engine holding \(Int(held.rounded(.up))) GB for its last model" : ""
        let quitApp = held > 0 && needed <= available + held ? "quit the Turbo MLX app (its engine keeps its last model loaded)" : nil
        let remedy: String
        if !lowMemory,
           let saving = MemoryEstimate.peak(model: model, size: size, frames: frames, lowMemory: true, memory: memory),
           saving + loraGigabytes <= available {
            remedy = "add --save-memory"
        } else if MemoryEstimate.smallestPeak(model: model, memory: memory) != nil, !fitsAtAll(model) {
            let others = models.filter { $0.family.media == model.family.media && fitsAtAll($0) }.map(\.shortID)
            remedy = quitApp ?? (others.isEmpty ? "this model needs a Mac with more memory"
                : "choose another model (\(others.joined(separator: ", ")))")
        } else if model.family.isUpscaler {
            remedy = "choose a smaller --scale" + (quitApp.map { ", or \($0)" } ?? "")
        } else if model.family.media == .video {
            remedy = "choose a smaller size or a shorter --duration" + (quitApp.map { ", or \($0)" } ?? "")
        } else {
            remedy = "choose a smaller --size or --resolution" + (quitApp.map { ", or \($0)" } ?? "")
        }
        return "\(model.shortID) would need about \(Int(needed.rounded(.up))) GB at its peak; this Mac has \(Int(memory.rounded())) GB\(app): \(remedy)"
    }

    /// An engine with no model loaded: Metal's and MLX's own setup.
    static let idleEngine = 1.0
}
