import Foundation
import MLX

/// The worker behind the JSON protocol: keeps one model loaded, generates images with phases,
/// progress and timings, and answers `load`, `cancel` and `unload` like `turbo_worker.py`.
public final class Engine {
    public static let version = "0.5"
    public static let mlxSwiftVersion = "0.32.3"
    /// Families this engine implements, as the app names them.
    public static var families: [String] { FamilyLoader.families }

    private let emitter = Emitter.shared
    private var loaded: (key: String, model: FamilyModel)?
    private let defaultCacheLimit = Memory.cacheLimit
    private var marks: [String: Double] = [:]
    private let cancelLock = NSLock()
    private var cancelledIDs: Set<String> = []

    public init() {}

    // MARK: Commands

    public func cancel(id: String) {
        cancelLock.lock()
        cancelledIDs.insert(id)
        cancelLock.unlock()
    }

    private func isCancelled(_ id: String) -> Bool {
        cancelLock.lock()
        defer { cancelLock.unlock() }
        return cancelledIDs.contains(id)
    }

    private func forget(_ id: String) {
        cancelLock.lock()
        cancelledIDs.remove(id)
        cancelLock.unlock()
    }

    public func unload() {
        loaded = nil
        Memory.clearCache()
        emitter.emit("unloaded")
    }

    /// Loads a model ahead of its first image.
    public func load(_ spec: ModelSpec) {
        marks = [:]
        do {
            _ = try ensureModel(spec, jobID: nil)
        } catch {
            emitter.log("[turbo] could not load the model in advance: \(error.localizedDescription)")
            // So that the app stops showing the load as under way.
            emitter.emit("load_failed", ["path": spec.path, "message": error.localizedDescription])
        }
    }

    private func ensureModel(_ spec: ModelSpec, jobID: String?) throws -> FamilyModel {
        if let loaded, loaded.key == spec.key { return loaded.model }
        guard Self.families.contains(spec.family) else {
            throw EngineError.unsupportedFamily(spec.family)
        }
        loaded = nil
        Memory.clearCache()
        emitter.emit("phase", ["id": jobID.map { $0 as Any } ?? NSNull(), "phase": "loading"])
        let started = Date()
        let model = try FamilyLoader.load(spec)
        let seconds = Date().timeIntervalSince(started)
        marks["load", default: 0] += seconds
        loaded = (spec.key, model)
        emitter.log("[turbo] model loaded in \(String(format: "%.1f", seconds))s: \(spec.path) (\(FamilyLoader.describe(model, spec: spec)))")
        emitter.emit("model_loaded", ["path": spec.path, "seconds": (seconds * 10).rounded() / 10])
        return model
    }

    public func generate(id: String, spec: ModelSpec, params: GenerationParams) {
        let started = Date()
        marks = [:]
        // Metal keeps what the job uses resident while it runs, as mlx-lm and the Python worker did:
        // under memory pressure macOS would otherwise page the weights out, and a 10 s step could
        // take 60. The allowance goes back when the job ends, so an idle engine pins nothing.
        let wired = WiredAllowance.begin()
        defer {
            wired?.end()
            forget(id)
            Memory.clearCache()
        }
        do {
            Memory.peakMemory = 0
            if isCancelled(id) { throw GenerationError.cancelled }
            // A 3D object's settings are refused before anything loads.
            if spec.family == "idol" { try IdolError.validate(Self.meshRequest(params)) }
            // So are a song's and a sound effect's.
            if spec.family == "minimax-music3" { try Music3Error.validate(Self.audioRequest(params)) }
            if spec.family == "moss-soundeffect" { try MossSoundEffectError.validate(Self.audioRequest(params)) }
            let model = try ensureModel(spec, jobID: id)
            try applyLoRAs(params.loras ?? [], to: model, spec: spec)
            let lowRam = spec.lowRam == true
            model.lowRam = lowRam
            // What mflux's --low-ram does that suits a long-lived process: a small buffer cache
            // (and, inside the families, tiled decoding and a released text encoder).
            Memory.cacheLimit = lowRam ? 1 << 30 : defaultCacheLimit
            if isCancelled(id) { throw GenerationError.cancelled }
            if let mesh = model as? MeshFamilyModel {
                try generateMesh(mesh, id: id, spec: spec, params: params, started: started)
                return
            }
            if let audio = model as? AudioFamilyModel {
                try generateAudio(audio, id: id, spec: spec, params: params, started: started)
                return
            }

            emitter.emit("phase", ["id": id, "phase": "encoding"])
            mark("encode_start")
            // A negative prompt only counts where guidance runs an unconditional pass. LTX's full
            // pipeline always runs one (its sound's guidance is fixed): the request's negative
            // prompt, or the reference's own.
            let givenNegative = params.negativePrompt.flatMap { $0.isEmpty ? nil : $0 }
            let fullLTX = params.quality == true && model is LTXVideoModel
            let negativePrompt = fullLTX ? givenNegative ?? LTXFullPipeline.defaultNegativePrompt
                : params.guidance > 1 ? givenNegative : nil
            // This prompt and its negative, then the queued ones (their negatives among them),
            // encode now while the text encoder is resident.
            let current = [params.prompt] + (negativePrompt.map { [$0] } ?? [])
            let upcoming = (params.upcomingPrompts ?? []).filter { !$0.isEmpty && !current.contains($0) }
            for text in current + upcoming.prefix(8) where !model.isCached(text) {
                try model.encode(text)
                if isCancelled(id) { throw GenerationError.cancelled }
            }
            model.promptsEncoded()

            var request = FamilyRequest(
                prompt: params.prompt, negativePrompt: negativePrompt, seed: params.seed, width: params.width, height: params.height,
                steps: params.steps, guidance: params.guidance, flattenAlpha: params.flattenAlpha ?? false,
                frames: params.frames, fps: params.fps, imagePaths: params.imagePaths,
                upscale: params.upscale, softness: params.softness,
                halfPrecision: params.precision == "bf16"
            )
            // Only the families whose loop can start from a picture take a strength.
            if model is ImageToImageFamily {
                request.imageStrength = params.imageStrength.flatMap { $0 > 0 && !params.imagePaths.isEmpty ? $0 : nil }
            }
            // The steps the loop runs: an image that starts from a picture skips the first ones.
            let denoisingSteps = params.steps - ImageToImage.startStep(steps: params.steps, strength: request.imageStrength)
            if let video = model as? VideoFamilyModel {
                var request = request
                request.autoDuration = params.autoDuration ?? false
                request.quality = params.quality ?? false
                request.lastImagePath = params.lastImage
                request.keyframes = params.keyframes ?? []
                request.referenceVideo = params.referenceVideo
                request.secondPass = params.secondPass ?? "none"
                request.retake = params.retake
                request.extend = params.extend
                request.speed = params.speed
                try generateVideo(video, request: request, id: id, spec: spec, params: params, started: started)
                return
            }
            let phaseChanged: (GenerationPhase) -> Void = { [self] phase in
                switch phase {
                case .denoising:
                    mark("denoise_start")
                    emitter.emit("phase", ["id": id, "phase": "denoising", "total": denoisingSteps])
                case .decoding:
                    mark("denoise_end")
                    emitter.emit("phase", ["id": id, "phase": "decoding"])
                default:
                    break
                }
            }
            let progressed: (Int, Int) -> Void = { [self] step, total in
                emitter.emit("progress", ["id": id, "step": step, "total": total])
            }
            let cancelled: () -> Bool = { [self] in isCancelled(id) }
            let output = URL(fileURLWithPath: params.output)
            let source = Provenance.sourceType(inputs: params.imagePaths.map { URL(fileURLWithPath: $0) })
            let image: GeneratedImage
            if params.preview == true, let previewing = model as? PreviewingFamilyModel {
                // The image as it forms: a small PNG beside the output, written again at each
                // preview for the app to read, and gone once the image is decoded.
                let previewURL = Self.previewURL(for: output)
                defer { try? FileManager.default.removeItem(at: previewURL) }
                image = try previewing.generate(
                    request, phase: phaseChanged, progress: progressed,
                    preview: { [self] preview in writePreview(preview, to: previewURL, id: id, source: source) },
                    isCancelled: cancelled
                )
            } else {
                image = try model.generate(request, phase: phaseChanged, progress: progressed, isCancelled: cancelled)
            }
            mark("decode_end")

            emitter.emit("phase", ["id": id, "phase": "saving"])
            var metadata: [String: Any] = [
                "engine": "turbo-engine \(Self.version)",
                "model": spec.name ?? spec.path,
                "prompt": params.prompt,
                "seed": params.seed,
                "steps": params.steps,
                "guidance": params.guidance,
                "width": image.width,
                "height": image.height,
            ]
            if let negativePrompt { metadata["negative_prompt"] = negativePrompt }
            if let loras = (model as? LoRAAdaptable)?.loras.specs, !loras.isEmpty {
                metadata["loras"] = loras.map { ["name": $0.name, "scale": $0.scale] as [String: Any] }
            }
            if request.halfPrecision { metadata["precision"] = "bf16" }
            if let strength = request.imageStrength { metadata["image_strength"] = strength }
            try ImageOutput.writePNG(image.pixels, to: output, source: source, metadata: metadata)
            mark("save_end")

            let timings = self.timings()
            emitter.log("[turbo] " + timings.map { "\($0.key) \(String(format: "%.1f", $0.value))s" }.sorted().joined(separator: " · "))
            emitter.emit("done", [
                "id": id,
                "path": params.output,
                "seed": params.seed,
                "width": image.width,
                "height": image.height,
                "seconds": (Date().timeIntervalSince(started) * 100).rounded() / 100,
                "peak_memory": Memory.peakMemory,
                "timings": timings,
            ])
        } catch GenerationError.cancelled {
            emitter.emit("cancelled", ["id": id])
        } catch {
            emitter.log("[turbo] \(error)")
            emitter.emit("failed", ["id": id, "message": error.localizedDescription])
        }
    }

    /// A clip: the sound decoded first, then the frames written to the MP4 with it as the decoder
    /// produces them, a PNG of the first frame next to it as the poster.
    private func generateVideo(
        _ model: VideoFamilyModel, request: FamilyRequest, id: String, spec: ModelSpec, params: GenerationParams, started: Date
    ) throws {
        let output = URL(fileURLWithPath: params.output)
        var writer: VideoOutput?
        var sound: (samples: MLXArray?, rate: Int) = (nil, 48000)
        // A length left to the model is settled now that the prompt is encoded, and reported with
        // the first step so the app can plan the clip it will get.
        var request = request
        // A run on a clip plays at the clip's frame rate unless asked otherwise.
        if let clip = request.referenceVideo?.path ?? request.retake?.path ?? request.extend?.path {
            request.autoDuration = false
            if request.fps == nil { request.fps = try LTXVideoSource(path: clip).fps }
        }
        let asked = request.frames
        request.frames = try model.resolvedFrames(request)
        request.autoDuration = false
        // The keyframes, given on the clip asked for, on the clip it will be: from its end when
        // negative, moved in proportion when the model picked another length.
        if !request.keyframes.isEmpty {
            request.keyframes = try LTXKeyframes.resolved(request.keyframes, frames: request.frames ?? 121, asked: asked)
        }
        let totalSteps = model.totalSteps(request)
        // A clip stopped or failed halfway leaves no partial MP4 behind.
        var clip: GeneratedClip?
        defer { if clip == nil { writer?.cancel() } }
        clip = try model.generateVideo(
            request,
            phase: { [self] phase in
                switch phase {
                case .denoising:
                    mark("denoise_start")
                    var fields: [String: Any] = ["id": id, "phase": "denoising", "total": totalSteps]
                    if let frames = request.frames { fields["frames"] = frames }
                    emitter.emit("phase", fields)
                case .decoding:
                    mark("denoise_end")
                    emitter.emit("phase", ["id": id, "phase": "decoding"])
                default:
                    break
                }
            },
            progress: { [self] step, total in
                emitter.emit("progress", ["id": id, "step": step, "total": total])
            },
            isCancelled: { [self] in isCancelled(id) },
            audio: { samples, rate in sound = (samples, rate) },
            frames: { frames in
                let frames = try VideoOutput.crop(frames: frames, width: params.videoWidth, height: params.videoHeight)
                if writer == nil {
                    writer = try VideoOutput(url: output, width: frames.shape[2], height: frames.shape[1],
                                             fps: request.fps ?? 24, audio: sound.samples, sampleRate: sound.rate)
                }
                try writer!.append(frames: frames)
            }
        )
        mark("decode_end")

        emitter.emit("phase", ["id": id, "phase": "encoding_video"])
        guard let writer, let clip else { throw VideoOutput.OutputError.cannotWrite("no frames were decoded") }
        let clips = [request.referenceVideo?.path, request.retake?.path, request.extend?.path].compactMap { $0 }
        let inputs = params.imagePaths + request.keyframes.map(\.path) + (params.lastImage.map { [$0] } ?? []) + clips
        let source = Provenance.sourceType(inputs: inputs.map { URL(fileURLWithPath: $0) })
        do {
            try writer.finish()
            try Provenance.markVideo(at: output, as: source)
        } catch {
            writer.cancel()
            throw error
        }
        let poster = output.deletingPathExtension().appendingPathExtension("png")
        if let first = writer.firstFrame {
            var metadata: [String: Any] = [
                "engine": "turbo-engine \(Self.version)",
                "model": spec.name ?? spec.path,
                "prompt": params.prompt,
                "seed": params.seed,
            ]
            if let loras = (model as? LoRAAdaptable)?.loras.specs, !loras.isEmpty {
                metadata["loras"] = loras.map { ["name": $0.name, "scale": $0.scale] as [String: Any] }
            }
            if request.quality {
                metadata["quality"] = true
                metadata["steps"] = request.steps
                metadata["guidance"] = request.guidance
                if let negative = params.negativePrompt, !negative.isEmpty { metadata["negative_prompt"] = negative }
            }
            try ImageOutput.writePNG(first, to: poster, source: source, metadata: metadata)
        }
        mark("save_end")

        let timings = self.timings()
        emitter.log("[turbo] " + timings.map { "\($0.key) \(String(format: "%.1f", $0.value))s" }.sorted().joined(separator: " · "))
        emitter.emit("done", [
            "id": id,
            "path": params.output,
            "poster": poster.path,
            "seed": params.seed,
            "width": writer.width,
            "height": writer.height,
            "frames": writer.frameCount,
            "fps": clip.fps,
            "seconds": (Date().timeIntervalSince(started) * 100).rounded() / 100,
            "peak_memory": Memory.peakMemory,
            "timings": timings,
        ])
    }

    /// A 3D object (Idol): the family writes the GLB itself. Phases segmenting, encoding, denoising (with its total),
    /// decoding, saving; `done` gives the GLB's path, the discs written as `gaussians`, the time of each phase, and no
    /// poster or size (the app draws its own still).
    private func generateMesh(_ model: MeshFamilyModel, id: String, spec: ModelSpec, params: GenerationParams, started: Date) throws {
        let request = Self.meshRequest(params)
        try IdolError.validate(request)
        var spans: [String: Double] = [:]
        if let load = marks["load"] { spans["load"] = load }
        var current: (name: String, since: Date)?
        func enter(_ name: String?) {
            if let current { spans[current.name, default: 0] += Date().timeIntervalSince(current.since) }
            current = name.map { ($0, Date()) }
        }
        let mesh = try model.generateMesh(
            request, output: URL(fileURLWithPath: params.output),
            phase: { [self] phase in
                switch phase {
                case .segmenting:
                    enter("segment")
                    emitter.emit("phase", ["id": id, "phase": "segmenting"])
                case .encoding:
                    enter("encode")
                    emitter.emit("phase", ["id": id, "phase": "encoding"])
                case .denoising(let total):
                    enter("denoise")
                    emitter.emit("phase", ["id": id, "phase": "denoising", "total": total])
                case .decoding:
                    enter("decode")
                    emitter.emit("phase", ["id": id, "phase": "decoding"])
                case .saving:
                    enter("save")
                    emitter.emit("phase", ["id": id, "phase": "saving"])
                }
            },
            progress: { [self] step, total in emitter.emit("progress", ["id": id, "step": step, "total": total]) },
            isCancelled: { [self] in isCancelled(id) }
        )
        enter(nil)
        let timings = spans.mapValues { ($0 * 100).rounded() / 100 }
        emitter.log("[turbo] " + timings.map { "\($0.key) \(String(format: "%.1f", $0.value))s" }.sorted().joined(separator: " · ")
                    + " · \(mesh.discs) discs of \(mesh.gaussians) Gaussians")
        emitter.emit("done", [
            "id": id,
            "path": params.output,
            "seed": params.seed,
            "gaussians": mesh.discs,
            "seconds": (Date().timeIntervalSince(started) * 100).rounded() / 100,
            "peak_memory": Memory.peakMemory,
            "timings": timings,
        ])
    }

    /// A 3D object's request: the picture, the steps, guidance and seed, the Gaussians and the mode (the prompt, the size
    /// and the alpha flag are not read).
    static func meshRequest(_ params: GenerationParams) -> FamilyRequest {
        var request = FamilyRequest(
            prompt: "", seed: params.seed, width: params.width, height: params.height, steps: params.steps, guidance: params.guidance,
            flattenAlpha: false, imagePaths: params.imagePaths
        )
        request.gaussians = params.numGaussians
        request.mode = params.mode
        return request
    }

    /// A song (MiniMax Music 3) or a sound effect (MOSS-SoundEffect), written as a WAV. Phases encoding, composing
    /// (songs: `total` the most frames the song may take, `frame_rate` a second), denoising (with its total), decoding,
    /// saving; `progress` counts the frames while composing (the model may end the song before `total`), then the steps.
    /// `done` gives the WAV's path, the sound's length in seconds (`duration`), its sample rate and frames, and the time
    /// of each phase.
    private func generateAudio(_ model: AudioFamilyModel, id: String, spec: ModelSpec, params: GenerationParams, started: Date) throws {
        let request = Self.audioRequest(params)
        var spans: [String: Double] = [:]
        if let load = marks["load"] { spans["load"] = load }
        var current: (name: String, since: Date)?
        func enter(_ name: String?) {
            if let current { spans[current.name, default: 0] += Date().timeIntervalSince(current.since) }
            current = name.map { ($0, Date()) }
        }
        let song = try model.generateAudio(
            request,
            phase: { [self] phase in
                switch phase {
                case .encoding:
                    enter("encode")
                    emitter.emit("phase", ["id": id, "phase": "encoding"])
                case .composing(let frames):
                    enter("compose")
                    emitter.emit("phase", ["id": id, "phase": "composing", "total": frames])
                case .denoising(let total):
                    enter("denoise")
                    emitter.emit("phase", ["id": id, "phase": "denoising", "total": total])
                case .decoding:
                    enter("decode")
                    emitter.emit("phase", ["id": id, "phase": "decoding"])
                }
            },
            progress: { [self] step, total in emitter.emit("progress", ["id": id, "step": step, "total": total]) },
            isCancelled: { [self] in isCancelled(id) }
        )
        enter("save")
        emitter.emit("phase", ["id": id, "phase": "saving"])
        var metadata: [String: Any] = [
            "engine": "turbo-engine \(Self.version)",
            "model": spec.name ?? spec.path,
            "prompt": params.prompt,
            "seed": params.seed,
            "steps": params.steps,
            "duration": (song.seconds * 100).rounded() / 100,
        ]
        if let lyrics = params.lyrics { metadata["lyrics"] = lyrics }
        if model is MossSoundEffectModel {
            metadata["guidance"] = params.guidance
            if let negative = params.negativePrompt, !negative.isEmpty { metadata["negative_prompt"] = negative }
        }
        try AudioOutput.writeWAV(song.samples, sampleRate: song.sampleRate, to: URL(fileURLWithPath: params.output),
                                 source: .trainedAlgorithmicMedia, metadata: metadata)
        enter(nil)
        let timings = spans.mapValues { ($0 * 100).rounded() / 100 }
        emitter.log("[turbo] " + timings.map { "\($0.key) \(String(format: "%.1f", $0.value))s" }.sorted().joined(separator: " · ")
                    + " · \(song.frames) frames, \(String(format: "%.1f", song.seconds)) s of sound")
        emitter.emit("done", [
            "id": id,
            "path": params.output,
            "seed": params.seed,
            "duration": (song.seconds * 1000).rounded() / 1000,
            "sample_rate": song.sampleRate,
            "frames": song.frames,
            "seconds": (Date().timeIntervalSince(started) * 100).rounded() / 100,
            "peak_memory": Memory.peakMemory,
            "timings": timings,
        ])
    }

    /// A sound's request: the description, the lyrics (songs), the duration (a song's longest, a sound effect's own),
    /// the steps, the guidance and negative prompt (sound effects; a song's guidance is the reference's) and the seed.
    static func audioRequest(_ params: GenerationParams) -> FamilyRequest {
        var request = FamilyRequest(
            prompt: params.prompt, seed: params.seed, width: params.width, height: params.height, steps: params.steps,
            guidance: params.guidance, flattenAlpha: false
        )
        request.lyrics = params.lyrics
        request.duration = params.duration
        request.negativePrompt = params.negativePrompt.flatMap { $0.isEmpty ? nil : $0 }
        return request
    }

    // MARK: Describe Image

    /// What a description takes at most, the describer's weights (5.7 GB) included: it peaked at 6.5 to 7.1 GB, the
    /// picture's 256 to 1280 tokens and the text's 300 at most.
    static let describerPeak = 7 << 30

    /// A text-to-image prompt describing the picture at `imagePath`, by Qwen2.5-VL from the pack `spec` names
    /// (`Qwen25VLDescriber`). Phases `loading` (the describer), `encoding` (the picture and the prompt read) and
    /// `writing`; `text` events with the description so far as it grows; `done` with the `text`, the `tokens` written,
    /// the seconds, the peak and the timings `load`, `read` and `write`; `failed` or `cancelled` otherwise. Commands
    /// run one at a time, so a description asked for during a generation waits for it, and the next generation waits
    /// for the description. The describer is loaded for each one and released after it. The image model stays loaded
    /// beside it, unless the two would not fit in the GPU's working set: then it goes first (`unloaded`), and the next
    /// generation loads it again.
    public func describe(id: String, spec: ModelSpec, imagePath: String) {
        let started = Date()
        let wired = WiredAllowance.begin()
        defer {
            wired?.end()
            forget(id)
            Memory.clearCache()
        }
        do {
            Memory.peakMemory = 0
            if isCancelled(id) { throw GenerationError.cancelled }
            guard spec.family == Qwen25VLDescriber.family else { throw EngineError.unsupportedFamily(spec.family) }
            let picture = try Qwen25VLPicture(path: imagePath)
            Memory.clearCache()
            if loaded != nil, let budget = GPU.maxRecommendedWorkingSetBytes(), Memory.activeMemory + Self.describerPeak > budget {
                emitter.log("[turbo] the image model makes way for the describer")
                unload()
            }
            emitter.emit("phase", ["id": id, "phase": "loading"])
            let describer = try Qwen25VLDescriber(folder: URL(fileURLWithPath: spec.path))
            let read = Date()
            if isCancelled(id) { throw GenerationError.cancelled }
            emitter.emit("phase", ["id": id, "phase": "encoding"])
            var write: Date?
            let description = try describer.describe(
                picture,
                writing: { [self] in
                    write = Date()
                    emitter.emit("phase", ["id": id, "phase": "writing"])
                },
                text: { [self] text in emitter.emit("text", ["id": id, "text": text]) },
                isCancelled: { [self] in isCancelled(id) }
            )
            let finished = Date()
            let writing = write ?? finished
            let timings = [
                "load": read.timeIntervalSince(started), "read": writing.timeIntervalSince(read), "write": finished.timeIntervalSince(writing),
            ].mapValues { ($0 * 100).rounded() / 100 }
            emitter.log("[turbo] described " + timings.map { "\($0.key) \(String(format: "%.1f", $0.value))s" }.sorted().joined(separator: " · ")
                        + " · \(description.pictureTokens) picture tokens, \(description.tokens.count) written")
            emitter.emit("done", [
                "id": id,
                "text": description.text,
                "tokens": description.tokens.count,
                "seconds": (finished.timeIntervalSince(started) * 100).rounded() / 100,
                "peak_memory": Memory.peakMemory,
                "timings": timings,
            ])
        } catch GenerationError.cancelled {
            emitter.emit("cancelled", ["id": id])
        } catch {
            emitter.log("[turbo] \(error)")
            emitter.emit("failed", ["id": id, "message": error.localizedDescription])
        }
    }

    // MARK: LoRAs

    /// Puts the request's LoRAs on the model (and takes off those it no longer has). A family that
    /// takes none refuses a request with some.
    private func applyLoRAs(_ specs: [LoRASpec], to model: FamilyModel, spec: ModelSpec) throws {
        guard let adaptable = model as? LoRAAdaptable else {
            if !specs.isEmpty { throw EngineError.noLoRAs(spec.family) }
            return
        }
        let started = Date()
        let lines = try adaptable.loras.set(specs, on: adaptable.adaptedModule)
        guard !lines.isEmpty else { return }
        for line in lines { emitter.log(line) }
        emitter.log("[turbo] LoRAs set in \(String(format: "%.2f", Date().timeIntervalSince(started)))s")
    }

    // MARK: Previews

    /// Where a generation's previews go: the output's name with `.preview` before its extension.
    public static func previewURL(for output: URL) -> URL {
        output.deletingPathExtension().appendingPathExtension("preview").appendingPathExtension(output.pathExtension)
    }

    /// Writes a preview where the app looks for it, whole or not at all (written beside it, then
    /// renamed over the last one), and tells the app. A preview that cannot be written is only logged.
    private func writePreview(_ preview: Preview, to url: URL, id: String, source: Provenance.SourceType) {
        let staging = url.appendingPathExtension("tmp")
        do {
            eval(preview.pixels)
            try ImageOutput.writePNG(preview.pixels, to: staging, source: source, metadata: ["preview": preview.step])
            guard rename(staging.path, url.path) == 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
            emitter.emit("preview", ["id": id, "step": preview.step, "path": url.path])
        } catch {
            try? FileManager.default.removeItem(at: staging)
            emitter.log("[turbo] no preview at step \(preview.step): \(error.localizedDescription)")
        }
    }

    // MARK: Timings

    private func mark(_ name: String) {
        marks[name] = Date().timeIntervalSince1970
    }

    private func timings() -> [String: Double] {
        var spans: [String: Double] = [:]
        if let load = marks["load"] { spans["load"] = load }
        for (name, begin, end) in [
            ("encode", "encode_start", "denoise_start"),
            ("denoise", "denoise_start", "denoise_end"),
            ("decode", "denoise_end", "decode_end"),
            ("save", "decode_end", "save_end"),
        ] {
            if let b = marks[begin], let e = marks[end] { spans[name] = e - b }
        }
        return spans.compactMapValues { value in
            let rounded = (value * 100).rounded() / 100
            return rounded > 0 ? rounded : nil
        }
    }
}

public enum EngineError: LocalizedError {
    case unsupportedFamily(String)
    case missingTextEncoder(String)
    case noLoRAs(String)

    public var errorDescription: String? {
        switch self {
        case .unsupportedFamily(let family): "The native engine does not run the \(family) family."
        case .missingTextEncoder(let family): "The \(family) model needs the path of its text encoder."
        case .noLoRAs(let family): "The \(family) family does not take LoRAs."
        }
    }
}

/// A job's wired-memory allowance: mlx-swift's ticket, as large as the GPU's recommended working
/// set (what the Python worker set with `mx.set_wired_limit`), started and ended from the
/// engine's synchronous thread. When the last ticket ends, MLX goes back to the limit it had.
struct WiredAllowance {
    private let ticket: WiredMemoryTicket

    static func begin() -> WiredAllowance? {
        guard let size = GPU.maxRecommendedWorkingSetBytes(), size > 0 else { return nil }
        let allowance = WiredAllowance(ticket: WiredMemoryTicket(size: size, policy: WiredMaxPolicy()))
        let ticket = allowance.ticket
        wait { await ticket.start() }
        return allowance
    }

    func end() {
        let ticket = ticket
        Self.wait { await ticket.end() }
    }

    private static func wait(_ work: @escaping @Sendable () async -> Int) {
        let done = DispatchSemaphore(value: 0)
        Task.detached {
            _ = await work()
            done.signal()
        }
        done.wait()
    }
}
