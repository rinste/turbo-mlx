import Foundation
#if canImport(ImageIO)
import ImageIO
#endif

/// `turbo`: the command line of Turbo MLX. Results (file paths, or JSON) go to stdout and nothing
/// else does; progress, the seed and every message go to stderr; the exit code says how it ended
/// (ExitCode).
public enum TurboCLI {
    /// The app's version (MARKETING_VERSION): the tool ships inside it.
    public static let version = "1.13"

    /// This binary's real path, links resolved.
    public static var executablePath: String { CLIEnvironment.executable() }

    /// The tool as the `turbo` executable runs it: this Mac, the app's downloader, the real engine.
    public static func main(_ arguments: [String], backend: @escaping () -> GenerationBackend) -> Int32 {
        run(arguments, environment: .current, console: .standard, backend: backend, fetcher: HubFetcher())
    }

    static func run(_ arguments: [String], environment: CLIEnvironment, console: Console,
                    backend: () -> GenerationBackend, fetcher: ModelFetching) -> Int32 {
        do {
            let parsed = try Arguments.parse(arguments)
            switch parsed.command {
            case .help(let topic):
                console.line(Arguments.help(topic))
                return ExitCode.ok.rawValue
            case .version:
                // "Turbo MLX" tells it from other tools called turbo (Turborepo's).
                console.line("turbo \(version) (Turbo MLX)")
                return ExitCode.ok.rawValue
            default:
                break
            }
            let folder = environment.modelsFolder(flag: parsed.modelsDirectory)
            let session = Session(environment: environment, console: console, folder: folder, fetcher: fetcher)
            switch parsed.command {
            case .help, .version:
                break
            case .models(let installedOnly, let json):
                try session.models(installedOnly: installedOnly, json: json)
            case .download(let query, let quality, let json):
                try session.download(query, quality: quality, json: json)
            case .remove(let query, let yes):
                try session.remove(query, yes: yes)
            case .generate(let options):
                try session.generate(options, backend: backend())
            case .doctor(let json):
                session.doctor(json: json, backend: backend())
            case .link(let directory):
                try session.link(directory)
            }
            return ExitCode.ok.rawValue
        } catch let error as CLIError {
            console.note("turbo: \(error.message)")
            return error.code.rawValue
        } catch {
            console.note("turbo: \(error.localizedDescription)")
            return ExitCode.failure.rawValue
        }
    }
}

/// One run of the tool: the folder it reads, where it writes, how it downloads.
struct Session {
    let environment: CLIEnvironment
    let console: Console
    let folder: ModelsFolder
    let fetcher: ModelFetching

    var locator: ModelLocator { ModelLocator(hubCache: folder.hub) }
    var catalog: [ModelDescriptor] { ModelCatalog.builtIn }

    // MARK: models

    func models(installedOnly: Bool, json: Bool) throws {
        let rows = catalog.filter { !installedOnly || locator.installedLocation(of: $0) != nil }
        if json {
            console.line(Reports.json(rows.map(row)))
            return
        }
        guard !rows.isEmpty else {
            console.note(installedOnly ? "no model downloaded in \(folder.hub.path): turbo models lists them" : "the catalog is empty")
            return
        }
        let width = rows.map(\.id.count).max() ?? 0
        for model in rows {
            let installed = locator.installedLocation(of: model) != nil
            let fits = Self.fits(model, memory: environment.memory)
            var notes = [model.family.media == .audio && model.family.isSong ? "song" : model.family.media == .audio ? "sound" : model.family.media.rawValue,
                         "\(model.recommendedMemoryGB ?? 0) GB RAM",
                         model.sizeBytes.map(Bytes.format) ?? "?"]
            notes.append(installed ? "installed" : "not downloaded")
            if !fits { notes.append("too large for this Mac") }
            console.line(model.id.padding(toLength: width + 2, withPad: " ", startingAt: 0) + notes.joined(separator: " · "))
        }
    }

    /// One model for `turbo models --json`: what it is, what it takes, its defaults, its state here.
    func row(_ model: ModelDescriptor) -> [String: Any] {
        let family = model.family
        let location = locator.installedLocation(of: model)
        var row: [String: Any] = [
            "id": model.id,
            "short_id": model.shortID,
            "name": model.shortName,
            "family": family.rawValue,
            "media": family.isSong ? "song" : family.media == .audio ? "sound" : family.media.rawValue,
            "ram_gb": model.recommendedMemoryGB ?? 0,
            // The catalog's sizes include a companion (LTX-2.3's text encoder) already.
            "size_bytes": model.sizeBytes ?? 0,
            "installed": location != nil,
            "fits": Self.fits(model, memory: environment.memory),
            "recommended": model.isRecommended,
            "license": model.license ?? "Apache 2.0",
            "download": "turbo download \(model.id)",
            "inputs": [
                "prompt": family.takesPrompt,
                "negative_prompt": model.supportsNegativePrompt,
                "image": family.requiresReferenceImage ? "required" : family.takesReferenceImage ? "optional" : "none",
                "max_images": family.takesReferenceImage ? family.maxReferenceImages : 0,
                // The image starts from the picture, by --strength, rather than being edited from it.
                "strength": family.startsFromImage,
                "last_image": family.takesLastFrame,
                "max_loras": family.takesLoRAs ? ModelFamily.maxLoRAs : 0,
                "lyrics": family.isSong,
                "transparent": family.producesAlpha,
                "half_precision": family.supportsHalfPrecision,
                "auto_duration": family.picksDuration,
                "quality_mode": family.isLTX,
            ] as [String: Any],
            "defaults": [
                "steps": model.defaultSteps,
                "step_range": [model.stepRange.lowerBound, model.stepRange.upperBound],
                "guidance": model.defaultGuidance,
                "guidance_adjustable": model.supportsGuidance,
                "guidance_range": model.supportsGuidance ? [GenerationPlan.guidanceRange.lowerBound, GenerationPlan.guidanceRange.upperBound] : [1, 1],
            ].merging(family.isLTX ? ["quality": [
                // --quality: LTX's full, guided pipeline.
                "steps": model.defaultSteps(quality: true),
                "step_range": [model.stepRange(quality: true).lowerBound, model.stepRange(quality: true).upperBound],
                "guidance": model.defaultGuidance(quality: true),
                "guidance_range": [GenerationPlan.guidanceRange.lowerBound, GenerationPlan.guidanceRange.upperBound],
            ] as [String: Any]] : [:]) { first, _ in first } as [String: Any],
        ]
        if let notice = family.usageNotice { row["license_terms"] = notice }
        if let location { row["path"] = location.path }
        if let url = model.webURL { row["url"] = url.absoluteString }
        return row
    }

    /// Whether the smallest request the model takes fits this Mac (unmeasured models are given the benefit of the doubt).
    static func fits(_ model: ModelDescriptor, memory: Double) -> Bool {
        MemoryEstimate.smallestPeak(model: model, memory: memory).map { $0 <= MemoryEstimate.available(memory: memory) } ?? true
    }

    // MARK: download / remove

    func download(_ query: String, quality: Bool, json: Bool) throws {
        let model = try ModelResolver.resolve(query, in: catalog)
        if quality, !model.family.isLTX { throw CLIError.usage("--quality is for LTX's clips") }
        let path = try ensureInstalled(model, quality: quality)
        if json {
            console.line(Reports.json(["id": model.id, "path": path.path, "models_dir": folder.hub.path] as [String: Any]))
        } else {
            console.line(path.path)
        }
    }

    /// The model's folder, downloading it first when it is not complete.
    @discardableResult
    func ensureInstalled(_ model: ModelDescriptor, quality: Bool = false) throws -> URL {
        // Quality mode's file goes with the model: the model (and its companion) first.
        if quality, locator.installedLocation(of: model) == nil { try ensureInstalled(model) }
        let installed = locator.installedLocation(of: model)
        if let installed, ModelLocator.hasFiles(quality ? model.family.qualityFiles : model.family.durationFiles, in: installed) {
            return installed
        }
        // Installed without its duration file (the app up to 1.12 left it out): that one alone is fetched.
        let bytes = quality ? model.qualitySizeBytes : installed == nil ? model.sizeBytes : ModelFamily.durationFileBytes
        let size = bytes.map { " (\(Bytes.format($0)))" } ?? ""
        console.note("downloading \(model.id)\(size) into \(folder.hub.path)")
        let progress = Progress(console: console, label: "download")
        try fetcher.fetch(model, parts: DownloadPart.parts(for: model, quality: quality), hubCache: folder.hub) { bytes, total in
            progress.update(fraction: total > 0 ? Double(bytes) / Double(total) : nil,
                            detail: "\(Bytes.format(bytes)) of \(Bytes.format(total))")
        }
        progress.finish()
        guard let location = locator.installedLocation(of: model) else {
            throw CLIError(.failure, "the download of \(model.id) ended incomplete; run it again to resume")
        }
        return location
    }

    func remove(_ query: String, yes: Bool) throws {
        let model = try ModelResolver.resolve(query, in: catalog)
        guard let repo = model.repo else { throw CLIError.usage("\(model.id) is not a downloaded repository") }
        let folder = locator.repoFolder(repo)
        guard FileManager.default.fileExists(atPath: folder.path) else {
            throw CLIError(.modelUnavailable, "\(model.id) is not downloaded")
        }
        let size = locator.bytesOnDisk(of: repo)
        guard yes else {
            throw CLIError.usage("this deletes \(folder.path) (\(Bytes.format(size))): add --yes")
        }
        try FileManager.default.removeItem(at: folder)
        console.note("removed \(model.id), \(Bytes.format(size)) freed")
        // The companion is shared by the family's other models: it stays.
    }

    // MARK: generate

    func generate(_ options: GenerateOptions, backend: GenerationBackend) throws {
        let model = try ModelResolver.resolve(options.model, in: catalog)
        var options = options
        options.images = try options.images.map(existingFile)
        options.lastImage = try options.lastImage.map(existingFile)
        options.loras = try options.loras.map { LoRAOption(path: try existingFile($0.path), scale: $0.scale) }
        if let file = options.lyricsFile {
            guard let text = try? String(contentsOfFile: try existingFile(file), encoding: .utf8) else {
                throw CLIError.usage("cannot read the lyrics in \(file)")
            }
            options.lyrics = text
        }
        let plan = try GenerationPlan(options: options, model: model, memory: environment.memory, pictureSize: Self.pictureSize)

        // Before anything is downloaded: a request this Mac cannot hold must not fetch gigabytes first.
        let loraGigabytes = options.loras.reduce(0.0) { total, lora in
            let bytes = (try? FileManager.default.attributesOfItem(atPath: lora.path)[.size] as? Int64) ?? 0
            return total + Double(bytes) / Double(1 << 30)
        }
        if let blocker = plan.memoryBlocker(memory: environment.memory, models: catalog, loraGigabytes: loraGigabytes) {
            throw CLIError(.notEnoughMemory, blocker)
        }

        // The model, downloaded only when asked: models are gigabytes.
        var location = locator.installedLocation(of: model)
        if location == nil {
            guard options.yes else {
                let size = model.sizeBytes.map { " (\(Bytes.format($0)))" } ?? ""
                throw CLIError(.modelUnavailable, "\(model.id) is not downloaded\(size). Run: turbo download \(model.id) (or add --yes)")
            }
            location = try ensureInstalled(model)
        }
        if plan.quality, let folder = location, !ModelLocator.hasFiles(model.family.qualityFiles, in: folder) {
            guard options.yes else {
                throw CLIError(.modelUnavailable, "Quality mode needs one more file. Run: turbo download \(model.id) --quality (or add --yes)")
            }
            location = try ensureInstalled(model, quality: true)
        }
        if options.autoDuration, let folder = location, !ModelLocator.hasFiles(model.family.durationFiles, in: folder) {
            guard options.yes else {
                throw CLIError(.modelUnavailable, "--auto-duration needs one more file (\(Bytes.format(ModelFamily.durationFileBytes))). Run: turbo download \(model.id) (or add --yes)")
            }
            location = try ensureInstalled(model)
        }
        guard let modelPath = location else { throw CLIError(.modelUnavailable, "\(model.id) is not downloaded") }

        let seeds = Seeds.make(seed: options.seed, count: options.count, random: environment.randomSeed)
        let outputs = try OutputPaths.urls(output: options.output, directory: options.outDirectory,
                                           currentDirectory: environment.currentDirectory, seeds: seeds,
                                           fileExtension: plan.fileExtension, now: environment.now(),
                                           exists: { FileManager.default.fileExists(atPath: $0.path) })
        for output in outputs {
            try FileManager.default.createDirectory(at: output.deletingLastPathComponent(), withIntermediateDirectories: true)
        }

        // One generation at a time on this Mac: the app's, another turbo's, this one's.
        let lock = GenerationLock(url: environment.lockURL)
        switch lock.acquire() {
        case .acquired, .unavailable:
            break
        case .busy:
            guard options.wait else {
                throw CLIError(.busy, "Turbo MLX is already generating (the app, or another turbo); two would share the memory. Try again when it is done, or add --wait to queue behind it")
            }
            console.note("waiting for the generation already running…")
            _ = lock.acquire(wait: true)
        }
        defer { lock.release() }

        // With the lock ours, the app is not generating; what its engine still holds is its last model.
        if let blocker = plan.memoryBlocker(memory: environment.memory, models: catalog, loraGigabytes: loraGigabytes,
                                            heldElsewhere: environment.memoryHeldElsewhere()) {
            throw CLIError(.notEnoughMemory, blocker)
        }

        if model.family.media == .video, plan.size.isExperimentalClip {
            console.note("experimental: \(plan.size.width) × \(plan.size.height) is far larger than the clips LTX was made for; it takes very long, and a long clip may not finish")
        }
        let textEncoder = locator.companionLocation(of: model)
        for (index, (seed, output)) in zip(seeds, outputs).enumerated() {
            let counter = outputs.count > 1 ? " (\(index + 1) of \(outputs.count))" : ""
            console.note("\(model.shortID): seed \(seed), \(Self.describe(plan))\(counter)")
            let request = plan.request(seed: seed, output: output, modelPath: modelPath, textEncoderPath: textEncoder)
            let id = "turbo-\(seed)-\(index)"
            let progress = Progress(console: console, label: model.shortID)
            var done: [String: Any]?
            var failure: String?
            var cancelled = false
            backend.generate(commandLine: request.commandLine(id: id)) { event, fields in
                guard fields["id"] == nil || fields["id"] is NSNull || fields["id"] as? String == id else { return }
                switch event {
                case "phase":
                    progress.phase(fields["phase"] as? String ?? "")
                case "progress":
                    if let step = fields["step"] as? Int, let total = fields["total"] as? Int, total > 0 {
                        progress.update(fraction: Double(step) / Double(total), detail: "\(step)/\(total)")
                    }
                case "done": done = fields
                case "failed": failure = fields["message"] as? String ?? "the generation failed"
                case "cancelled": cancelled = true
                default: break
                }
            }
            progress.finish()
            if cancelled { throw CLIError(.cancelled, "interrupted") }
            if let failure { throw CLIError(.failure, failure) }
            guard let done else { throw CLIError(.failure, "the engine stopped without finishing") }
            let path = done["path"] as? String ?? output.path
            if options.json {
                console.line(Reports.json(result(done, path: path, seed: seed, plan: plan)))
            } else {
                console.line(path)
            }
        }
    }

    /// The `--json` object of one file: what was made, with what, how long it took.
    func result(_ done: [String: Any], path: String, seed: Int, plan: GenerationPlan) -> [String: Any] {
        var result: [String: Any] = [
            "path": path,
            "model": plan.model.id,
            "family": plan.model.family.rawValue,
            "media": plan.model.family.isSong ? "song" : plan.model.family.media == .audio ? "sound" : plan.model.family.media.rawValue,
            "seed": done["seed"] as? Int ?? seed,
            "steps": plan.steps,
            "guidance": plan.guidance,
        ]
        if let prompt = plan.options.prompt, plan.model.family.takesPrompt { result["prompt"] = prompt }
        for key in ["width", "height", "frames", "fps", "duration", "sample_rate", "gaussians", "poster"] {
            if let value = done[key], !(value is NSNull) { result[key] = value }
        }
        if let seconds = done["seconds"] as? Double { result["seconds"] = Reports.number(seconds, decimals: 2) }
        if let peak = done["peak_memory"] as? Int { result["peak_memory_gb"] = Reports.number(Double(peak) / Double(1 << 30), decimals: 1) }
        return result
    }

    static func describe(_ plan: GenerationPlan) -> String {
        var parts: [String] = []
        if plan.size.width > 0 { parts.append("\(plan.size.width) × \(plan.size.height)") }
        if let frames = plan.frames, plan.model.family.media == .video { parts.append("\(frames) frames") }
        if let duration = plan.duration { parts.append("\(format(duration)) s") }
        parts.append("\(plan.steps) steps")
        if plan.guidance != 1 { parts.append("guidance \(format(plan.guidance))") }
        if let kept = plan.imageStrength { parts.append("strength \(format(((1 - kept) * 100).rounded() / 100))") }
        if plan.lowMemory { parts.append("save memory") }
        return parts.joined(separator: ", ")
    }

    func existingFile(_ path: String) throws -> String {
        let expanded = (path as NSString).expandingTildeInPath
        let url = expanded.hasPrefix("/") ? URL(fileURLWithPath: expanded) : environment.currentDirectory.appending(path: expanded)
        guard FileManager.default.fileExists(atPath: url.path) else { throw CLIError.usage("no file \(path)") }
        return url.standardizedFileURL.path
    }

    static func pictureSize(_ path: String) -> PixelSize? {
        #if canImport(ImageIO)
        guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              var width = properties[kCGImagePropertyPixelWidth] as? Int, var height = properties[kCGImagePropertyPixelHeight] as? Int
        else { return nil }
        // Turned upright, as the engine reads it.
        if let orientation = properties[kCGImagePropertyOrientation] as? Int, orientation >= 5 { swap(&width, &height) }
        return PixelSize(width: width, height: height)
        #else
        return nil
        #endif
    }

    // MARK: doctor

    func doctor(json: Bool, backend: GenerationBackend) {
        let installed = catalog.filter { locator.installedLocation(of: $0) != nil }.map(\.id)
        let fits = catalog.filter { Self.fits($0, memory: environment.memory) }.map(\.id)
        var report: [String: Any] = [
            "turbo": TurboCLI.version,
            "engine": backend.engineDescription,
            "memory_gb": Int(environment.memory.rounded()),
            "models_dir": folder.hub.path,
            "models_dir_source": folder.source.rawValue,
            "installed": installed,
            "fits": fits,
            "busy": GenerationLock(url: environment.lockURL).isBusy,
            "macos": ProcessInfo.processInfo.operatingSystemVersionString,
        ]
        if let free = environment.freeDiskBytes(folder.hub) { report["free_disk_bytes"] = free }
        for (key, value) in backend.diagnostics { report[key] = value }
        if json {
            console.line(Reports.json(report))
            return
        }
        console.line("turbo \(TurboCLI.version), \(backend.engineDescription)")
        for (key, value) in backend.diagnostics.sorted(by: { $0.key < $1.key }) { console.line("\(key): \(value)") }
        console.line("memory: \(Int(environment.memory.rounded())) GB")
        console.line("models: \(folder.hub.path) (\(folder.source.rawValue))"
            + (environment.freeDiskBytes(folder.hub).map { ", \(Bytes.format($0)) free" } ?? ""))
        console.line("downloaded: " + (installed.isEmpty ? "none (turbo download <model>)" : installed.joined(separator: ", ")))
        console.line("fit this Mac: \(fits.count) of \(catalog.count) models")
        if report["busy"] as? Bool == true { console.line("a generation is running (the app, or another turbo)") }
    }

    // MARK: link

    func link(_ directory: String?) throws {
        let given = directory ?? "~/.local/bin"
        let folder = given.hasPrefix("~/") ? environment.home.appending(path: String(given.dropFirst(2)), directoryHint: .isDirectory)
            : given.hasPrefix("/") ? URL(fileURLWithPath: given, isDirectory: true)
            : environment.currentDirectory.appending(path: given, directoryHint: .isDirectory)
        let target = environment.executablePath
        guard !target.isEmpty, FileManager.default.fileExists(atPath: target) else {
            throw CLIError(.failure, "cannot tell where this turbo is")
        }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let link = folder.appending(path: "turbo")
        if let existing = try? FileManager.default.destinationOfSymbolicLink(atPath: link.path) {
            // Only a link to a Turbo MLX turbo is replaced (an earlier `turbo link`, another build):
            // one inside an app, or beside its turbo-engine.
            // A relative link is relative to its own folder, not to where turbo runs.
            let resolved = existing.hasPrefix("/") ? URL(fileURLWithPath: existing) : folder.appending(path: existing).standardizedFileURL
            let besideEngine = resolved.deletingLastPathComponent().appending(path: "turbo-engine")
            guard existing == target || existing.hasSuffix(".app/Contents/MacOS/turbo")
                    || FileManager.default.fileExists(atPath: besideEngine.path) else {
                throw CLIError.usage("\(link.path) links to \(existing), another turbo: remove it first, or link into another folder")
            }
            try FileManager.default.removeItem(at: link)
        } else if FileManager.default.fileExists(atPath: link.path) {
            throw CLIError.usage("\(link.path) is another program (Turborepo's turbo?): remove it first, or link into another folder")
        }
        try FileManager.default.createSymbolicLink(atPath: link.path, withDestinationPath: target)
        console.line(link.path)
        let path = environment.variables["PATH"]?.split(separator: ":").map(String.init) ?? []
        if !path.contains(folder.path) {
            console.note("\(folder.path) is not on your PATH: add it (e.g. echo 'export PATH=\"\(folder.path):$PATH\"' >> ~/.zshrc)")
        }
    }
}

/// Progress on stderr: one redrawn line in a terminal, a line now and then otherwise (an agent's log).
final class Progress: @unchecked Sendable {
    private let console: Console
    private let label: String
    private var phase = ""
    private var lastPrinted = -1
    private let lock = NSLock()

    init(console: Console, label: String) {
        self.console = console
        self.label = label
    }

    func phase(_ name: String) {
        lock.withLock { phase = name.replacingOccurrences(of: "_", with: " ") }
        guard !console.errIsTerminal, !name.isEmpty else { return }
        console.note("\(label): \(name.replacingOccurrences(of: "_", with: " "))")
    }

    func update(fraction: Double?, detail: String) {
        lock.lock()
        defer { lock.unlock() }
        let percent = fraction.map { Int(($0 * 100).rounded(.down)) } ?? 0
        if console.errIsTerminal {
            console.err("\r\u{1B}[K\(label): \(phase.isEmpty ? "" : phase + " ")\(detail) \(percent)%")
        } else if percent / 10 > lastPrinted / 10 || lastPrinted < 0 {
            lastPrinted = percent
            console.note("\(label): \(phase.isEmpty ? "" : phase + " ")\(detail) \(percent)%")
        }
    }

    func finish() {
        if console.errIsTerminal { console.err("\r\u{1B}[K") }
    }
}

enum Reports {
    /// A number with that many decimals at most: JSONSerialization writes a Double's 17 digits (26.629999999999999).
    static func number(_ value: Double, decimals: Int) -> NSDecimalNumber {
        NSDecimalNumber(string: String(format: "%.\(decimals)f", locale: Locale(identifier: "en_US_POSIX"), value),
                        locale: Locale(identifier: "en_US_POSIX"))
    }

    /// One line of JSON with sorted keys: what `--json` prints.
    static func json(_ value: Any) -> String {
        let data = (try? JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .withoutEscapingSlashes])) ?? Data("{}".utf8)
        return String(decoding: data, as: UTF8.self)
    }
}
