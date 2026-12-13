#if !SEALED
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// What a tool could not do, in words the agent can act on.
nonisolated struct MCPToolError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

/// The tools agents get through `MCPServer`: the models, generating, following a job, the queue, the
/// history. A job an agent queues runs in the app's queue, after those already there, and lands in
/// the history like those queued in the window; the controls are left as they are.
enum MCPTools {
    static let instructions = """
    Turbo MLX makes images, video clips with sound, songs, sound effects and 3D objects on this Mac's GPU, with models the user downloaded in the app. Nothing leaves the Mac.
    - Call list_models first. Only a model with "downloaded": true can generate; the user downloads models in Turbo MLX (several GB each), so ask them rather than settle for a model that is not there. "fits_this_mac" says whether its memory needs fit.
    - generate queues the work and returns its jobs at once. get_job with wait_seconds (50 at a time is safe) says when a job is done, gives the path of its file and shows the image. An image takes seconds to a minute, a clip several minutes; jobs run one at a time, after those already in the queue.
    - list_queue says how many generations are running and waiting, whose they are and about how long they will take; move_jobs changes the order of those waiting, cancel_job takes out one, clear_queue many. The queue is the user's too: leave their jobs, and other agents', as they are unless the user asks. Jobs of the same model in a row save loading it again.
    - The user names a result by the number under it in Turbo MLX's history ("image 3", "#3"): give that number wherever a job_id goes.
    - To edit a picture, animate it, upscale it or make a 3D object of it, give reference_image: the number or job_id of an earlier result, or the path of a picture on this Mac. A model that lists more_reference_images reads several at once, a person and a place for instance: the prompt names them by their order, "the first picture", "the second picture".
    - To make a result again, changed or with another model, get_job on it gives what it was made with, under the names generate takes. Another model has its own steps, guidance and LoRAs: carry over the prompt and the size, and those only if the user asks.
    - A model whose list_models entry lists "loras" (the user's, added in the app) takes up to \(LoRAChoice.maxCount) of them together, a person and a style for instance: give their names in loras, each with its strength. Put a LoRA's trigger_words, when it has some, in the prompt.
    - save_to copies the result to a file or folder you name. Without it, the path is inside the app's own folder, which macOS may ask the user about before letting you read it.
    """

    private static let jobID: [String: Any] = ["type": "string", "description": "The job_id generate returned, or a result's number in Turbo MLX's history, such as 3."]
    private static let aspects = AspectRatio.allCases.map(\.rawValue)
    private static let details = ObjectDetail.choices.map(\.label)
    /// The most pictures any model reads after the first.
    private static let moreReferences = (ModelFamily.allCases.map(\.maxReferenceImages).max() ?? 1) - 1

    static let list: [[String: Any]] = [
        [
            "name": "list_models",
            "title": "List models",
            "description": "The models Turbo MLX knows: what each makes, the inputs it takes, its steps and guidance, whether it is downloaded and whether it fits this Mac's memory. Only downloaded models can generate.",
            "inputSchema": ["type": "object", "properties": [String: Any](), "additionalProperties": false] as [String: Any],
            "annotations": ["readOnlyHint": true, "openWorldHint": false],
        ],
        [
            "name": "generate",
            "title": "Generate",
            "description": "Queues images, a clip, a song, a sound or a 3D object in Turbo MLX and returns the jobs at once; follow them with get_job. Inputs a model does not take (see list_models) are left aside.",
            "inputSchema": [
                "type": "object",
                "properties": [
                    "model": ["type": "string", "description": "A model's id from list_models (its name works too). It must be downloaded."],
                    "prompt": ["type": "string", "description": "What to make: the picture, the clip, the style of the music, the sound. Not for the upscaler and 3D models, which work from reference_image alone."],
                    "prompt_blocks": [
                        "type": "array",
                        "description": "Instead of prompt, the same in named pieces, as the app's prompt blocks: the subject, the style, the lighting, each its own. They are joined in order, and the user finds them apart in the app.",
                        "items": [
                            "type": "object",
                            "properties": [
                                "name": ["type": "string", "description": "What the piece is about: Subject, Style, Lighting…"],
                                "text": ["type": "string"],
                            ] as [String: Any],
                            "required": ["text"],
                            "additionalProperties": false,
                        ] as [String: Any],
                    ] as [String: Any],
                    "negative_prompt": ["type": "string", "description": "What the picture should not have, for the models that take it, with guidance above 1."],
                    "aspect_ratio": ["type": "string", "enum": aspects, "description": "The shape of an image or a clip, at the resolution. Left out with width and height too, reference_image's shape when there is one, else a square."],
                    "resolution": ["type": "integer", "description": "How large an image or a clip is: the side of the square with as many pixels. The app offers \(GenerationSettings.resolutions.map(String.init).joined(separator: ", ")) for images, \(GenerationSettings.videoResolutions.map(String.init).joined(separator: ", ")) for clips; also, for clips, \(GenerationSettings.hdVideoResolutions.map(String.init).joined(separator: ", ")), the short side then, experimental and very slow (a second takes minutes at 1080, far longer above): only when the user asks for them, with a duration of 1 or 2. The model's usual one if left out."],
                    "width": ["type": "integer", "description": "Instead of aspect_ratio and resolution, the exact size in pixels, 256 to 2048, rounded to what the model takes. One side alone makes a square."],
                    "height": ["type": "integer", "description": "Pixels, as width."],
                    "mode": ["type": "string", "enum": ["fast", "quality"], "description": "LTX clips: fast, the distilled model, or quality, the full one, with guidance and a negative prompt, about ten times slower. fast if left out."],
                    "steps": ["type": "integer", "description": "Denoising steps, kept within the model's range. Its default if left out."],
                    "guidance": ["type": "number", "description": "1 to 7, for the models list_models gives a guidance, and LTX's quality mode."],
                    "seed": ["type": "integer", "description": "0 to 4294967295; random if left out. Several results take consecutive seeds."],
                    "count": ["type": "integer", "description": "How many to make, 1 to 8, each its own job. 1 if left out."],
                    "duration": ["type": "number", "description": "Seconds: a clip's length (1 to 10), a song's longest (10 to 360), a sound's (0.5 to 30)."],
                    "auto_duration": ["type": "boolean", "description": "Clips, for the models that list it: the model makes the clip as long as the prompt describes, up to duration."],
                    "fps": ["type": "integer", "description": "Clips: \(GenerationSettings.videoFrameRates.map(String.init).joined(separator: ", ")) frames a second. \(GenerationSettings().videoFrameRate) if left out."],
                    "lyrics": ["type": "string", "description": "A song's lyrics, section tags such as [verse] and [chorus] on lines of their own."],
                    "instrumental": ["type": "boolean", "description": "A song without words. A song given no lyrics is one."],
                    "reference_image": ["type": "string", "description": "The picture to start from: the number or job_id of an earlier result, or the path of an image on this Mac (a clip stands for its first frame). Needed by the edit, upscale and 3D models; a clip starts on it."],
                    "more_reference_images": [
                        "type": "array", "maxItems": moreReferences, "items": ["type": "string"],
                        "description": "Images, for the models that list it: further pictures to make the image from, after reference_image, each given as it is. The prompt names them by their order: reference_image is \"the first picture\", these are \"the second picture\" and on.",
                    ] as [String: Any],
                    "last_frame_image": ["type": "string", "description": "LTX clips: the picture the clip ends on, given as reference_image."],
                    "scale": ["type": "number", "description": "The upscaler: 2, 3 or 4 times the picture's sides. 2 if left out."],
                    "softness": ["type": "number", "description": "The upscaler: 0 to 1, how much the picture is softened before it is enlarged, for smoother results from a noisy or over-sharpened one. 0 if left out."],
                    "detail": ["type": "string", "enum": details, "description": "3D objects: how many Gaussians the object is made of. \(ObjectDetail.label(ObjectDetail.defaultGaussians)) if left out."],
                    "picture_kind": ["type": "string", "enum": ["render", "photo"], "description": "3D objects: what reference_image is, a render or generated picture, or a photo, which is cropped looser. render if left out."],
                    "transparent_background": ["type": "boolean", "description": "Images, for the models that list it: no background. true if left out, for those."],
                    "half_precision": ["type": "boolean", "description": "Images, for the models that list it: faster, with slightly different fine detail. false if left out."],
                    "strength": ["type": "number", "description": "Images made from a reference_image, for the models that list it: how far from the picture the new one may go, 0 to 1. At 0.75 it keeps the layout and colors, at 0.3 only the details change; the prompt describes the whole new image. FLUX.2 Klein edits the picture as the prompt says unless strength is given, and then starts from it like the others. \(GenerationSettings().imageChange) if left out, \(DrawThings.defaultStrength) for Draw Things' models."],
                    "loras": [
                        "type": "array", "maxItems": LoRAChoice.maxCount,
                        "description": "Up to \(LoRAChoice.maxCount) LoRAs applied together, for the models whose list_models entry lists some under \"loras\": each its name as listed there, with its strength (scale, 0 to 2: 1 as trained, its own for Draw Things' if left out). Left out, none.",
                        "items": [
                            "type": "object",
                            "properties": [
                                "name": ["type": "string", "description": "A LoRA's name, as list_models gives it for the model."],
                                "scale": ["type": "number", "description": "How strongly it applies, 0 to 2."],
                            ] as [String: Any],
                            "required": ["name"],
                            "additionalProperties": false,
                        ] as [String: Any],
                    ] as [String: Any],
                    "save_memory": ["type": "boolean", "description": "Load the model in parts to need less memory, slower. The app's choice for this Mac if left out."],
                    "save_to": ["type": "string", "description": "A path on this Mac to copy the result to once it is done: a file, or a folder (ending in /) to keep the app's file name. With several results the file names are numbered."],
                ] as [String: Any],
                "required": ["model"],
                "additionalProperties": false,
            ] as [String: Any],
            "annotations": ["readOnlyHint": false, "destructiveHint": false, "openWorldHint": false],
        ],
        [
            "name": "get_job",
            "title": "Get job",
            "description": "How a job is going, or, given a result's number or job_id, what it is and all it was made with: queued (with the jobs ahead of it), running (with its step), done (with its file's path, and the picture), failed (with why) or cancelled. With wait_seconds it answers once the job has ended or the time is up.",
            "inputSchema": [
                "type": "object",
                "properties": [
                    "job_id": jobID,
                    "wait_seconds": ["type": "number", "description": "How long to wait for the job to end, up to 300; 0 if left out. Many agents give up on a tool after a minute: 50 is safe, then ask again."],
                ] as [String: Any],
                "required": ["job_id"],
                "additionalProperties": false,
            ] as [String: Any],
            "annotations": ["readOnlyHint": true, "openWorldHint": false],
        ],
        [
            "name": "cancel_job",
            "title": "Cancel job",
            "description": "Stops the job that is running, or takes one out of the queue.",
            "inputSchema": [
                "type": "object", "properties": ["job_id": jobID], "required": ["job_id"], "additionalProperties": false,
            ] as [String: Any],
            "annotations": ["readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false],
        ],
        [
            "name": "list_queue",
            "title": "List queue",
            "description": "What Turbo MLX is generating and what waits after it, the user's own jobs included: how many wait (queued_count), then each one's job_id, position (1 is the next to start), model, prompt, who asked for it (requested_by; yours for those you did) and about how many seconds it takes, the loading of its model aside.",
            "inputSchema": [
                "type": "object",
                "properties": [
                    "limit": ["type": "integer", "description": "How many of the waiting jobs to list, from the next to start, 1 to 200; 50 if left out. queued_count counts them all."],
                ] as [String: Any],
                "additionalProperties": false,
            ] as [String: Any],
            "annotations": ["readOnlyHint": true, "openWorldHint": false],
        ],
        [
            "name": "move_jobs",
            "title": "Move jobs",
            "description": "Changes the order of the jobs waiting in the queue: puts those given one after the other, in the order given, from a position on. The running job is not interrupted. Returns the queue as it is then.",
            "inputSchema": [
                "type": "object",
                "properties": [
                    "job_ids": ["type": "array", "minItems": 1, "items": ["type": "string"], "description": "The job_ids of the waiting jobs to move, in the order they should run."],
                    "position": ["type": "integer", "description": "Where the first of them goes among the waiting jobs: 1, the next to start, if left out; a number past the end puts them last."],
                ] as [String: Any],
                "required": ["job_ids"],
                "additionalProperties": false,
            ] as [String: Any],
            "annotations": ["readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": false],
        ],
        [
            "name": "clear_queue",
            "title": "Clear queue",
            "description": "Takes the waiting jobs out of the queue, and stops the running one if asked. They cannot be put back. Returns how many were taken out, and the queue as it is then. For a single job, cancel_job.",
            "inputSchema": [
                "type": "object",
                "properties": [
                    "jobs": ["type": "string", "enum": ["mine", "all"], "description": "mine: only those you asked for; all: the user's and other agents' too, when the user wants the whole queue cleared."],
                    "stop_running": ["type": "boolean", "description": "Also stop the job that is running, if it is among those. false if left out."],
                ] as [String: Any],
                "required": ["jobs"],
                "additionalProperties": false,
            ] as [String: Any],
            "annotations": ["readOnlyHint": false, "destructiveHint": true, "idempotentHint": true, "openWorldHint": false],
        ],
        [
            "name": "list_history",
            "title": "List history",
            "description": "The latest results in Turbo MLX's history, the user's own included, newest first: each one's number (the one under it in the app, by which the user names it), job_id, model, prompt and file. get_job on one gives all it was made with.",
            "inputSchema": [
                "type": "object",
                "properties": [
                    "limit": ["type": "integer", "description": "How many, 1 to 50; 10 if left out."],
                    "model": ["type": "string", "description": "Only this model's results (an id from list_models)."],
                ] as [String: Any],
                "additionalProperties": false,
            ] as [String: Any],
            "annotations": ["readOnlyHint": true, "openWorldHint": false],
        ],
    ]

    /// A tool's result for an error the agent should read and act on.
    static func failure(_ message: String) -> [String: Any] {
        ["content": [["type": "text", "text": message]], "isError": true]
    }

    /// `agent` is who asks, for the app to show while it generates.
    static func call(_ tool: String, _ arguments: [String: Any], agent: String, app: AppModel, server: MCPServer) async -> [String: Any] {
        do {
            var images: [[String: Any]] = []
            let result: [String: Any]
            switch tool {
            case "list_models":
                app.loraLibrary.refresh()
                result = listModels(app)
            case "generate":
                app.loraLibrary.refresh()
                result = try await generate(arguments, agent: agent, app: app, server: server)
            case "get_job":
                let id = try jobID(arguments, app: app)
                if let job = app.pendingJobs.first(where: { $0.id == id }) { server.remember(job) }
                let wait = min(max(number(arguments, "wait_seconds") ?? 0, 0), 300)
                let deadline = Date().addingTimeInterval(wait)
                while Date() < deadline, app.pendingJobs.contains(where: { $0.id == id }) {
                    try? await Task.sleep(for: .milliseconds(250))
                }
                result = try describe(job: id, app: app, server: server)
                if let item = app.history.item(withID: id), let image = preview(of: item, app: app) { images.append(image) }
            case "cancel_job":
                let id = try jobID(arguments, app: app)
                guard let job = app.pendingJobs.first(where: { $0.id == id }) else {
                    _ = try describe(job: id, app: app, server: server)
                    throw MCPToolError("The job has already ended.")
                }
                server.remember(job)
                app.cancel(job)
                result = try describe(job: id, app: app, server: server)
            case "list_queue":
                result = queue(limit: integer(arguments, "limit"), agent: agent, app: app, server: server)
            case "move_jobs":
                let jobs = try waitingJobs(arguments, app: app, server: server)
                app.moveInQueue(jobs, to: (integer(arguments, "position") ?? 1) - 1)
                result = queue(agent: agent, app: app, server: server)
            case "clear_queue":
                result = try clearQueue(arguments, agent: agent, app: app, server: server)
            case "list_history":
                result = history(arguments, app: app)
            default:
                throw MCPToolError("Unknown tool: \(tool).")
            }
            let data = try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
            return ["content": [["type": "text", "text": String(decoding: data, as: UTF8.self)]] + images, "isError": false]
        } catch {
            // What went wrong is for the agent to read and act on: a result, not a protocol error.
            return failure(error.localizedDescription)
        }
    }

    // MARK: Models

    /// The catalog's models (and those added by hand), then Draw Things' while its server answers.
    private static func listModels(_ app: AppModel) -> [String: Any] {
        let drawThings = LocalAppCatalog.shared.isReachable(.drawThings) ? app.drawThingsModels : []
        return ["models": (app.models + drawThings).map { describe($0, app: app) }]
    }

    private static func describe(_ model: ModelDescriptor, app: AppModel) -> [String: Any] {
        let family = model.family
        var inputs: [String] = []
        if family.takesPrompt { inputs += ["prompt", "prompt_blocks"] }
        if model.supportsNegativePrompt { inputs.append("negative_prompt") }
        if family.isLTX { inputs += ["mode", "negative_prompt (mode quality)", "guidance (mode quality)", "fps"] }
        if family.picksDuration { inputs.append("auto_duration") }
        if family.takesReferenceImage { inputs.append(family.requiresReferenceImage ? "reference_image (required)" : "reference_image") }
        if family.maxReferenceImages > 1 { inputs.append("more_reference_images (up to \(family.maxReferenceImages - 1))") }
        if family.takesLastFrame { inputs.append("last_frame_image") }
        if family.media == .image || family.media == .video, !family.isUpscaler { inputs += ["aspect_ratio", "resolution", "width", "height"] }
        if family.isSong { inputs += ["lyrics", "instrumental"] }
        if family.media == .video || family.media == .audio { inputs.append("duration") }
        if family.isUpscaler { inputs += ["scale", "softness"] }
        if family.media == .model3D { inputs += ["detail", "picture_kind"] }
        if family.producesAlpha { inputs.append("transparent_background") }
        if family.supportsHalfPrecision { inputs.append("half_precision") }
        if family == .drawThings || family.startsFromImage {
            inputs.append(family.editsReference ? "strength (starts from reference_image instead of editing it)" : "strength")
        }
        let loras = availableLoRAs(for: model, app: app)
        if loras != nil { inputs.append("loras") }
        let defaults = AppModel.initialSettings(for: model)
        var entry: [String: Any] = [
            "id": model.id,
            "name": model.shortName,
            "makes": family.isSong ? "song" : family.media == .audio ? "sound" : family.media.rawValue,
            "inputs": inputs,
            "downloaded": app.isInstalled(model),
        ]
        if family.runsInEngine {
            entry["downloading"] = app.downloads.isDownloading(model)
            if let bytes = model.sizeBytes { entry["download_gb"] = (Double(bytes) / 1e8).rounded() / 10 }
            if let memory = model.recommendedMemoryGB { entry["memory_gb"] = memory }
            if let peak = MemoryEstimate.smallestPeak(model: model) { entry["fits_this_mac"] = peak <= MemoryEstimate.available() }
            entry["steps"] = ["default": model.defaultSteps, "min": model.stepRange.lowerBound, "max": model.stepRange.upperBound]
            if model.supportsGuidance { entry["guidance"] = model.defaultGuidance }
            if let license = model.license { entry["license"] = license }
            if let notice = family.usageNotice { entry["license_terms"] = notice }
        } else {
            entry["runs_in"] = "Draw Things"
        }
        let size = defaults.size(for: family)
        if size.width > 0, !family.isUpscaler { entry["default_size"] = "\(size.width)x\(size.height)" }
        if let loras {
            entry["loras"] = loras.map { lora -> [String: Any] in
                lora.triggerWords.isEmpty ? ["name": lora.name] : ["name": lora.name, "trigger_words": lora.triggerWords]
            }
        }
        return entry
    }

    /// The LoRAs an agent can give a model, by name: those of the user's LoRAs (added in the app,
    /// under the model) made for it or that do not say, each as trained; for a model of Draw Things
    /// over gRPC, those Draw Things lists for its family, at the strength it gives them. Nil for a
    /// model that takes none.
    private static func availableLoRAs(
        for model: ModelDescriptor, app: AppModel
    ) -> [(name: String, file: String, scale: Double, triggerWords: [String])]? {
        if model.family.takesLoRAs {
            return app.loraLibrary.entries.filter { $0.info?.base.fits(model) != false }.map { ($0.name, $0.file, 1, $0.info?.triggerWords ?? []) }
        }
        let apps = LocalAppCatalog.shared
        guard model.family == .drawThings, apps.drawThingsProtocol == .grpc else { return nil }
        let own = apps.drawThingsModel(of: model.id)
        return apps.drawThingsLoRAs.filter { own.map($0.fits) != false }.map { lora in
            (lora.name, lora.file, lora.weight.map { min(max($0, LoRAChoice.scaleRange.lowerBound), LoRAChoice.scaleRange.upperBound) } ?? 1,
             lora.triggerWords)
        }
    }

    /// The LoRAs an agent asked for, by their names in `availableLoRAs`, each once.
    private static func loras(_ value: Any, for model: ModelDescriptor, app: AppModel) throws -> [LoRAChoice] {
        guard let list = value as? [Any] else { throw MCPToolError("loras is a list of {name, scale}.") }
        guard let available = availableLoRAs(for: model, app: app) else {
            throw MCPToolError("\(model.shortName) takes no LoRAs: leave loras out.")
        }
        guard list.count <= LoRAChoice.maxCount else { throw MCPToolError("At most \(LoRAChoice.maxCount) LoRAs go together.") }
        var choices: [LoRAChoice] = []
        for item in list {
            let object = item as? [String: Any]
            guard let name = (object?["name"] as? String ?? item as? String)?.trimmingCharacters(in: .whitespacesAndNewlines), !name.isEmpty else {
                throw MCPToolError("Each LoRA needs its name, as list_models gives it.")
            }
            guard let lora = available.first(where: { $0.name.caseInsensitiveCompare(name) == .orderedSame || $0.file.caseInsensitiveCompare(name) == .orderedSame }) else {
                throw MCPToolError("\(model.shortName) has no LoRA \"\(name)\"" + (available.isEmpty
                    ? ": the user adds LoRAs in Turbo MLX, under the model."
                    : ": its LoRAs are " + available.map { "\"\($0.name)\"" }.joined(separator: ", ") + "."))
            }
            guard !choices.contains(where: { $0.file == lora.file }) else {
                throw MCPToolError("The LoRA \"\(lora.name)\" is given twice: give it once, at the strength wanted.")
            }
            let scale = (object?["scale"] as? NSNumber).map(\.doubleValue) ?? lora.scale
            guard scale.isFinite else { throw MCPToolError("A LoRA's scale is a number from 0 to 2.") }
            choices.append(LoRAChoice(file: lora.file, scale: min(max(scale, LoRAChoice.scaleRange.lowerBound), LoRAChoice.scaleRange.upperBound)))
        }
        return choices
    }

    /// A model by its id, or by its name for an agent that read it off the list or knows it by
    /// another spelling ("minimax music3" for "MiniMax-Music3 8-bit"): letters and digits alone are
    /// compared, the whole name first, then its start. Of the versions that share a name (Z-Image
    /// Turbo 4-bit and 8-bit), a downloaded one.
    private static func model(named name: String, app: AppModel) -> ModelDescriptor? {
        if let model = app.model(id: name) { return model }
        func key(_ text: String) -> String { String(text.lowercased().unicodeScalars.filter(CharacterSet.alphanumerics.contains).map(Character.init)) }
        let wanted = key(name)
        guard !wanted.isEmpty else { return nil }
        let all = app.models + (LocalAppCatalog.shared.isReachable(.drawThings) ? app.drawThingsModels : [])
        let names = all.map { model in [model.name, model.shortName, model.repo.map { String($0.split(separator: "/").last ?? "") } ?? ""].map(key) }
        var named = all.indices.filter { names[$0].contains(wanted) }.map { all[$0] }
        if named.isEmpty {
            // The start of a name only when it names one family: "flux" alone could be any of them.
            named = all.indices.filter { names[$0].contains { $0.hasPrefix(wanted) } }.map { all[$0] }
            if Set(named.map(\.family)).count > 1 { return nil }
        }
        return named.first(where: app.isInstalled) ?? named.first
    }

    // MARK: Generating

    private static func generate(_ arguments: [String: Any], agent: String, app: AppModel, server: MCPServer) async throws -> [String: Any] {
        guard let name = string(arguments, "model") else { throw MCPToolError("Say which model: an id from list_models.") }
        guard let model = model(named: name, app: app) else {
            throw MCPToolError("There is no model \"\(name)\": list_models has the ids.")
        }
        let family = model.family

        // What the controls start from for this model, then what the agent asked.
        var settings = AppModel.initialSettings(for: model)
        settings.blocks = try blocks(arguments)
        settings.negativePrompt = string(arguments, "negative_prompt") ?? ""
        if family.isLTX, let mode = try choice("mode", ["fast", "quality"], arguments) {
            settings.videoQuality = mode == "quality"
            settings.steps = model.defaultSteps(quality: settings.videoQuality)
            settings.guidance = model.defaultGuidance(quality: settings.videoQuality)
        }
        let aspect = try choice("aspect_ratio", aspects, arguments).flatMap(AspectRatio.init(rawValue:))
        if let aspect { settings.aspect = aspect }
        if let resolution = integer(arguments, "resolution") {
            settings.resolution = min(max(resolution, 256), 2048)
            settings.videoResolution = GenerationSettings.hdVideoResolutions.contains(resolution) ? resolution : min(max(resolution, 256), 1024)
        }
        let width = integer(arguments, "width"), height = integer(arguments, "height")
        if let side = width ?? height {
            // `GenerationSettings.size(for:)` rounds them to what the model takes.
            settings.usesCustomSize = true
            settings.customWidth = min(max(width ?? side, 256), 2048)
            settings.customHeight = min(max(height ?? side, 256), 2048)
        }
        if let steps = integer(arguments, "steps") { settings.steps = steps }
        if let guidance = number(arguments, "guidance"), model.supportsGuidance(quality: settings.fullPipeline(for: model)) {
            settings.guidance = min(max(guidance, GenerationSettings.guidanceRange.lowerBound), GenerationSettings.guidanceRange.upperBound)
        }
        if let seed = arguments["seed"] as? NSNumber {
            let value = seed.doubleValue
            guard value >= 0, value <= Double(UInt32.max), value.rounded() == value else {
                throw MCPToolError("seed must be a whole number from 0 to 4294967295.")
            }
            settings.randomSeed = false
            settings.seed = Int(value)
        }
        if let count = integer(arguments, "count") { settings.batchCount = min(max(count, 1), GenerationSettings.maxBatch) }
        if let duration = number(arguments, "duration") {
            settings.videoSeconds = min(max(duration, GenerationSettings.videoDurations.lowerBound), GenerationSettings.videoDurations.upperBound)
            // Kept within their own lengths when the job is queued.
            settings.songSeconds = duration
            settings.soundSeconds = duration
        }
        if let automatic = arguments["auto_duration"] as? Bool { settings.videoAutoDuration = automatic }
        if let fps = integer(arguments, "fps") {
            guard GenerationSettings.videoFrameRates.contains(fps) else {
                throw MCPToolError("fps must be \(GenerationSettings.videoFrameRates.map(String.init).joined(separator: ", ")).")
            }
            settings.videoFrameRate = fps
        }
        settings.lyrics = string(arguments, "lyrics") ?? ""
        settings.instrumental = arguments["instrumental"] as? Bool ?? settings.lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        if let scale = number(arguments, "scale") {
            guard GenerationSettings.upscaleFactors.contains(scale) else { throw MCPToolError("scale must be 2, 3 or 4.") }
            settings.upscale = scale
        }
        if let softness = number(arguments, "softness") { settings.softness = min(max(softness, 0), 1) }
        if let detail = try choice("detail", details, arguments), let picked = ObjectDetail.choices.first(where: { $0.label == detail }) {
            settings.gaussians = picked.gaussians
        }
        if let kind = try choice("picture_kind", ["render", "photo"], arguments) { settings.objectMode = kind == "photo" ? .photo : .render }
        if let transparent = arguments["transparent_background"] as? Bool { settings.transparentBackground = transparent }
        if let half = arguments["half_precision"] as? Bool { settings.halfPrecision = half }
        if let strength = number(arguments, "strength") {
            settings.strength = min(max(strength, 0), 1)
            let range = GenerationSettings.imageChangeRange
            settings.imageChange = min(max(strength, range.lowerBound), range.upperBound)
            // FLUX.2 Klein edits its picture unless told how far from it to go.
            settings.startsFromReference = true
        }
        if let given = arguments["loras"] {
            let choices = try loras(given, for: model, app: app)
            if family == .drawThings {
                settings.setDrawThingsLoRAs(choices, key: LocalAppCatalog.shared.drawThingsLoRAKey(of: model.id))
            } else {
                settings.setLoRAs(choices, for: family)
            }
        }
        if let saveMemory = arguments["save_memory"] as? Bool { settings.lowMemory = saveMemory }
        if family.takesReferenceImage {
            settings.referenceImage = try await reference("reference_image", arguments, app: app)
        }
        if let given = arguments["more_reference_images"] {
            settings.moreReferenceImages = try await moreReferences(given, for: model, starts: settings.startsFromImage(for: family) && family.editsReference,
                                                                        after: settings.referenceImage, app: app)
        }
        if family.takesLastFrame {
            settings.lastFrameImage = try await reference("last_frame_image", arguments, app: app)
        }
        // An edit, or a clip from a picture, keeps the picture's shape at the model's usual size,
        // unless the agent gave a shape.
        if width == nil, height == nil, aspect == nil, !family.isUpscaler, family.media == .image || family.media == .video,
           let picture = settings.referenceImage.flatMap(ReferencePicture.size), picture.width > 0, picture.height > 0 {
            let ratio = Double(picture.width) / Double(picture.height)
            let size = family.media == .video ? PixelSize.clip(ratio: ratio, resolution: settings.videoResolution)
                : family.restoresPicture ? EditSize.matching(picture, base: settings.resolution, multiple: family.sizeMultiple)
                : PixelSize.fitting(ratio: ratio, base: settings.resolution, multiple: family.sizeMultiple)
            settings.usesCustomSize = true
            settings.customWidth = size.width
            settings.customHeight = size.height
        }

        switch app.blocker(for: model, with: settings) {
        case nil:
            break
        case .modelNotDownloaded?:
            let size = model.sizeBytes.map { String(format: " (%.1f GB)", Double($0) / 1e9) } ?? ""
            throw MCPToolError("\(model.shortName) is not downloaded: ask the user to download it in Turbo MLX\(size), or pick a downloaded model from list_models.")
        case .modelDownloading?:
            throw MCPToolError("\(model.shortName) is still downloading in Turbo MLX: try again once it is done.")
        case .missingReference?:
            throw MCPToolError("\(model.shortName) works from a picture: give reference_image, the number or job_id of an earlier result or the path of an image.")
        case .emptyPrompt?:
            throw MCPToolError("Write a prompt.")
        case .qualityNotDownloaded?:
            let size = model.qualitySizeBytes.map { String(format: " (%.1f GB)", Double($0) / 1e9) } ?? ""
            throw MCPToolError("Mode quality needs \(model.shortName)'s full model, which is not downloaded: ask the user to download it in Turbo MLX, under Clip › Quality\(size), or use mode fast.")
        case .durationFileMissing?:
            throw MCPToolError("auto_duration needs a small file that this copy of \(model.shortName) lacks: ask the user to turn on Duration from the prompt in Turbo MLX, under Clip, and press Download, or leave auto_duration out.")
        case let blocker?:
            throw MCPToolError(blocker.hint)
        }
        let jobs = app.enqueue(model, with: settings, agent: agent)
        guard !jobs.isEmpty else { throw MCPToolError("Nothing was queued.") }
        jobs.forEach(server.remember)
        return ["jobs": try jobs.map { try describe(job: $0.id, app: app, server: server) }]
    }

    /// A picture an agent gives: a result of the history by its number or job_id, the picture the helper read
    /// for it (`<key>_data`, base 64), or a file the app itself can read.
    private static func reference(_ key: String, _ arguments: [String: Any], app: AppModel) async throws -> String? {
        try await picture(arguments[key], data: string(arguments, "\(key)_data"), key: key, app: app)
    }

    /// The pictures after the first, in order: each as `reference` takes it, the ones the helper read in an
    /// object of their own (`{"data": …}`) in the path's place.
    private static func moreReferences(_ given: Any, for model: ModelDescriptor, starts: Bool, after first: String?,
                                       app: AppModel) async throws -> [String] {
        let key = "more_reference_images"
        guard let list = given as? [Any] else { throw MCPToolError("\(key) must be an array of pictures, each given as reference_image.") }
        guard !list.isEmpty else { return [] }
        let most = model.family.maxReferenceImages - 1
        guard !starts else { throw MCPToolError("An image with a strength starts from one picture, reference_image: leave out \(key), or strength.") }
        guard most > 0 else {
            throw MCPToolError("\(model.shortName) reads \(model.family.takesReferenceImage ? "one picture, reference_image" : "no reference image"): leave out \(key), or pick a model that lists it in list_models.")
        }
        guard list.count <= most else { throw MCPToolError("\(model.shortName) reads up to \(most) pictures in \(key), after reference_image, not \(list.count).") }
        guard first != nil else { throw MCPToolError("Give the first picture as reference_image: \(key) come after it.") }
        var names: [String] = []
        for (index, value) in list.enumerated() {
            let name = "\(key), picture \(index + 1)"
            guard let picture = try await picture(value, data: (value as? [String: Any])?["data"] as? String, key: name, app: app) else {
                throw MCPToolError("\(name): give the number or job_id of a result, or the path of an image file.")
            }
            names.append(picture)
        }
        return names
    }

    private static func picture(_ given: Any?, data encoded: String?, key: String, app: AppModel) async throws -> String? {
        if let encoded, !encoded.isEmpty {
            guard let data = Data(base64Encoded: encoded) else { throw MCPToolError("\(key) could not be read.") }
            do { return try HistoryStore.importReference(data: data) } catch {
                throw MCPToolError("\(key) is not a picture Turbo MLX can read.")
            }
        }
        guard let value = reference(given) else { return nil }
        guard case .path(let path) = value else {
            let item = try result(value, app: app)
            guard item.kind == .image || item.kind == .video else {
                throw MCPToolError("\(key): that result is a \(item.noun), not a picture or a clip.")
            }
            return try await HistoryStore.importReference(from: app.url(for: item))
        }
        do {
            return try await HistoryStore.importReference(from: URL(fileURLWithPath: (path as NSString).expandingTildeInPath))
        } catch {
            throw MCPToolError("Turbo MLX cannot read \(path): give the number or job_id of a result, or the path of an image file.")
        }
    }

    // MARK: Jobs

    private static func jobID(_ arguments: [String: Any], app: AppModel) throws -> UUID {
        guard let value = reference(arguments["job_id"]) else {
            throw MCPToolError("Give the job_id generate returned, or a result's number in Turbo MLX's history.")
        }
        switch value {
        case .id(let id): return id
        case .number: return try result(value, app: app).id
        case .path(let text): throw MCPToolError("\"\(text)\" is neither a job_id nor a result's number.")
        }
    }

    /// What names a result: its job_id, its number under it in the app ("3", "#3", 3), or, for a
    /// picture, a path.
    private enum Reference {
        case id(UUID)
        case number(Int)
        case path(String)
    }

    private static func reference(_ value: Any?) -> Reference? {
        if let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() {
            return number.doubleValue.rounded() == number.doubleValue && abs(number.doubleValue) < 1e15 ? .number(number.intValue) : nil
        }
        guard let text = (value as? String)?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty else { return nil }
        if let id = UUID(uuidString: text) { return .id(id) }
        let digits = text.hasPrefix("#") ? text.dropFirst() : text[...]
        if !digits.isEmpty, digits.allSatisfy({ $0.isASCII && $0.isNumber }) { return .number(Int(digits) ?? .max) }
        return .path(text)
    }

    /// The history's result a job_id or a number names.
    private static func result(_ reference: Reference, app: AppModel) throws -> HistoryItem {
        switch reference {
        case .id(let id):
            guard let item = app.history.item(withID: id) else { throw MCPToolError("There is no result \(id.uuidString) in the history.") }
            return item
        case .number(let number):
            guard let item = app.history.item(numbered: number) else {
                throw MCPToolError("There is no result number \(number) in the history: list_history has the latest ones' numbers.")
            }
            return item
        case .path(let path):
            throw MCPToolError("\"\(path)\" is neither a job_id nor a result's number.")
        }
    }

    /// A job as it stands: in the history once it has its file, in the queue until then, and after
    /// that in what the server remembers of the jobs agents queued.
    private static func describe(job id: UUID, app: AppModel, server: MCPServer) throws -> [String: Any] {
        if let item = app.history.item(withID: id) {
            var entry = describe(item, app: app).merging(inputs(of: item, app: app)) { described, _ in described }
            entry["status"] = "done"
            return entry
        }
        var entry: [String: Any] = ["job_id": id.uuidString]
        if let job = app.pendingJobs.first(where: { $0.id == id }) {
            entry = describe(pending: job, app: app)
        } else if let job = server.rememberedJob(id) {
            entry["model"] = job.model.id
            if let failure = job.failure {
                entry["status"] = "failed"
                entry["message"] = failure
            } else {
                entry["status"] = "cancelled"
            }
        } else {
            throw MCPToolError("There is no job \(id.uuidString).")
        }
        return entry
    }

    /// A job running or waiting.
    private static func describe(pending job: GenerationJob, app: AppModel) -> [String: Any] {
        var entry: [String: Any] = [
            "job_id": job.id.uuidString,
            "model": job.model.id,
            "seed": job.request.seed,
            "requested_by": job.agent ?? "the user",
        ]
        if !job.request.prompt.isEmpty { entry["prompt"] = job.request.prompt }
        if job === app.activeJob {
            entry["status"] = "running"
            entry["phase"] = job.statusLabel
            if job.phase == .denoising || job.phase == .composing {
                entry["step"] = job.step
                entry["total_steps"] = job.totalSteps
            }
            if let fraction = job.fraction { entry["progress"] = (fraction * 100).rounded() / 100 }
        } else {
            entry["status"] = "queued"
            entry["jobs_ahead"] = app.pendingJobs.firstIndex { $0 === job } ?? 0
            if let index = app.queue.firstIndex(where: { $0 === job }) { entry["position"] = index + 1 }
        }
        if let seconds = secondsLeft(of: job) { entry["seconds_left"] = Int(seconds.rounded()) }
        return entry
    }

    /// About how long a job still takes, its model's loading aside: the app's countdown while it
    /// runs, its whole plan before that. Nil where there is neither (Draw Things' jobs).
    private static func secondsLeft(of job: GenerationJob) -> Double? {
        if let seconds = job.secondsRemaining() { return seconds }
        switch job.phase {
        case .queued, .starting, .loadingModel, .encodingPrompt, .composing:
            return job.plan.map { $0.compose + $0.steps.reduce(0, +) + $0.decode }
        case .encodingVideo, .saving: return 0
        case .denoising, .decoding: return nil
        }
    }

    // MARK: Queue

    /// The running job and those waiting, as many as `limit`, with their prompts cut short: get_job has
    /// them whole.
    private static func queue(limit: Int? = nil, agent: String, app: AppModel, server: MCPServer) -> [String: Any] {
        func entry(_ job: GenerationJob) -> [String: Any] {
            // So that get_job still knows it once it is out of the queue, whoever asked for it.
            server.remember(job)
            var entry = describe(pending: job, app: app)
            entry["yours"] = job.agent == agent
            entry["jobs_ahead"] = nil
            if let prompt = entry["prompt"] as? String, prompt.count > 160 { entry["prompt"] = prompt.prefix(160) + "…" }
            return entry
        }
        var result: [String: Any] = [
            "queued_count": app.queue.count,
            "queued": app.queue.prefix(min(max(limit ?? 50, 1), 200)).map(entry),
        ]
        if let running = app.activeJob { result["running"] = entry(running) }
        let seconds = app.pendingJobs.map(secondsLeft)
        if !seconds.isEmpty, !seconds.contains(nil) { result["seconds_left"] = Int(seconds.compactMap(\.self).reduce(0, +).rounded()) }
        if app.waitsForTool { result["waiting_for"] = "the turbo command-line tool, which is generating: the queue starts when it is done" }
        return result
    }

    /// The jobs move_jobs names, which must all be waiting.
    private static func waitingJobs(_ arguments: [String: Any], app: AppModel, server: MCPServer) throws -> [GenerationJob] {
        guard let given = arguments["job_ids"] as? [Any], !given.isEmpty else {
            throw MCPToolError("Give job_ids, the job_ids of the waiting jobs to move: list_queue has them.")
        }
        var jobs: [GenerationJob] = []
        for value in given {
            let id = try jobID(["job_id": value], app: app)
            guard let job = app.queue.first(where: { $0.id == id }) else {
                guard app.activeJob?.id != id else {
                    throw MCPToolError("The job \(id.uuidString) is running already: only the jobs waiting can be moved.")
                }
                _ = try describe(job: id, app: app, server: server)
                throw MCPToolError("The job \(id.uuidString) has already ended: only the jobs waiting can be moved.")
            }
            guard !jobs.contains(where: { $0 === job }) else { throw MCPToolError("The job \(id.uuidString) is given twice.") }
            jobs.append(job)
        }
        return jobs
    }

    private static func clearQueue(_ arguments: [String: Any], agent: String, app: AppModel, server: MCPServer) throws -> [String: Any] {
        guard let whose = try choice("jobs", ["mine", "all"], arguments) else {
            throw MCPToolError("Say which jobs: mine, those you asked for, or all, the user's and other agents' too.")
        }
        func isMeant(_ job: GenerationJob) -> Bool { whose == "all" || job.agent == agent }
        let waiting = app.queue.filter(isMeant)
        for job in waiting {
            server.remember(job)
            app.cancel(job)
        }
        var stopping = false
        if arguments["stop_running"] as? Bool == true, let running = app.activeJob, isMeant(running) {
            server.remember(running)
            // Asked again of a job already stopping, `cancel` would restart the engine.
            if !running.isCancelling { app.cancel(running) }
            stopping = true
        }
        var result = queue(agent: agent, app: app, server: server)
        result["removed_count"] = waiting.count
        result["stopped_running"] = stopping
        return result
    }

    private static func describe(_ item: HistoryItem, app: AppModel) -> [String: Any] {
        var entry: [String: Any] = [
            "job_id": item.id.uuidString,
            "model": item.modelID,
            "makes": item.isSoundEffect ? "sound" : item.kind == .audio ? "song" : item.kind.rawValue,
            "path": app.url(for: item).path,
            "seed": item.request.seed,
            "seconds_taken": (item.seconds * 10).rounded() / 10,
            "created": ISO8601DateFormatter().string(from: item.createdAt),
        ]
        if let number = app.history.number(of: item) { entry["number"] = number }
        if !item.prompt.isEmpty { entry["prompt"] = item.prompt }
        if let loras = item.request.loras, !loras.isEmpty {
            let drawThings = LocalApp.drawThings.owns(item.modelID)
            entry["loras"] = loras.map { lora -> [String: Any] in
                ["name": drawThings ? LocalAppCatalog.shared.drawThingsLoRA(file: lora.file).name : lora.name, "scale": lora.scale]
            }
        }
        if item.size.width > 0 { entry["width"] = item.size.width; entry["height"] = item.size.height }
        if item.kind == .video, let frames = item.request.frames, let fps = item.request.fps, fps > 0 {
            entry["duration"] = (Double(frames) / Double(fps) * 10).rounded() / 10
        }
        if item.posterFileName != nil, item.posterFileName != item.fileName { entry["poster_path"] = app.posterURL(for: item).path }
        return entry
    }

    /// What a result was made with beyond what `describe` says, under the names `generate` takes, so
    /// that an agent can make it again or change it.
    private static func inputs(of item: HistoryItem, app: AppModel) -> [String: Any] {
        let request = item.request
        let model = app.model(id: item.modelID)
        var inputs: [String: Any] = ["save_memory": request.lowMemory]
        if let blocks = request.blocks, blocks.count > 1 {
            inputs["prompt_blocks"] = blocks.map { ["name": $0.name, "text": $0.text] }
        }
        if let negative = request.negativePrompt, !negative.isEmpty { inputs["negative_prompt"] = negative }
        if request.steps > 1 { inputs["steps"] = request.steps }
        if model?.supportsGuidance(quality: request.quality == true) ?? (request.guidance != 1) { inputs["guidance"] = request.guidance }
        if item.kind == .video {
            inputs["mode"] = request.quality == true ? "quality" : "fast"
            if let fps = request.fps { inputs["fps"] = fps }
            if request.autoDuration == true { inputs["auto_duration"] = true }
        }
        if item.kind == .audio, let duration = request.duration { inputs["duration"] = duration }
        if let lyrics = request.lyrics {
            if lyrics == GenerationSettings.instrumentalTag { inputs["instrumental"] = true } else { inputs["lyrics"] = lyrics }
        }
        if let scale = request.upscale { inputs["scale"] = scale }
        if let softness = request.softness { inputs["softness"] = softness }
        if let gaussians = request.numGaussians { inputs["detail"] = ObjectDetail.label(gaussians) }
        if let mode = request.objectMode.flatMap(ObjectMode.init(rawValue:)) { inputs["picture_kind"] = mode == .photo ? "photo" : "render" }
        if request.transparentBackground { inputs["transparent_background"] = true }
        if request.halfPrecision == true { inputs["half_precision"] = true }
        if let strength = request.strength { inputs["strength"] = strength }
        if let kept = request.imageStrength { inputs["strength"] = ((1 - kept) * 100).rounded() / 100 }
        // The pictures themselves stay in the app's folder: the agent asks the user for them.
        if request.referenceImage != nil { inputs["had_reference_image"] = true }
        if let more = request.moreReferenceImages, !more.isEmpty { inputs["had_more_reference_images"] = more.count }
        if request.lastFrameImage != nil { inputs["had_last_frame_image"] = true }
        return inputs
    }

    private static func history(_ arguments: [String: Any], app: AppModel) -> [String: Any] {
        let limit = min(max(integer(arguments, "limit") ?? 10, 1), 50)
        let model = string(arguments, "model")
        let items = app.history.items.filter { model == nil || $0.modelID == model }.prefix(limit)
        return ["results": items.map { describe($0, app: app) }]
    }

    /// What the agent sees of a result: the picture, a clip's or an object's still, at most 768
    /// pixels on the long side. A song's or a sound's waveform says nothing worth the tokens.
    private static func preview(of item: HistoryItem, app: AppModel) -> [String: Any]? {
        guard item.kind != .audio else { return nil }
        let url = item.kind == .image ? app.url(for: item) : app.posterURL(for: item)
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                  kCGImageSourceCreateThumbnailFromImageAlways: true,
                  kCGImageSourceCreateThumbnailWithTransform: true,
                  kCGImageSourceThumbnailMaxPixelSize: 768,
              ] as CFDictionary) else { return nil }
        // A picture with transparency stays a PNG; the rest is smaller as a JPEG.
        let alpha = ![.none, .noneSkipFirst, .noneSkipLast].contains(image.alphaInfo)
        let type = alpha ? UTType.png : UTType.jpeg
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data, type.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(destination, image, [kCGImageDestinationLossyCompressionQuality: 0.85] as CFDictionary)
        guard CGImageDestinationFinalize(destination) else { return nil }
        return ["type": "image", "data": (data as Data).base64EncodedString(), "mimeType": type.preferredMIMEType ?? "image/jpeg"]
    }

    // MARK: Arguments

    private static func string(_ arguments: [String: Any], _ key: String) -> String? {
        (arguments[key] as? String).flatMap { $0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : $0 }
    }

    /// One of `values`, whatever its case; an error naming them for anything else.
    private static func choice(_ key: String, _ values: [String], _ arguments: [String: Any]) throws -> String? {
        guard let given = string(arguments, key)?.trimmingCharacters(in: .whitespacesAndNewlines) else { return nil }
        guard let value = values.first(where: { $0.caseInsensitiveCompare(given) == .orderedSame }) else {
            throw MCPToolError("\(key) must be one of \(values.joined(separator: ", ")).")
        }
        return value
    }

    /// The prompt's blocks: those given as prompt_blocks, named as the app names them when the agent
    /// does not, or the prompt as one subject.
    private static func blocks(_ arguments: [String: Any]) throws -> [PromptBlock] {
        guard let list = arguments["prompt_blocks"] as? [Any], !list.isEmpty else {
            return [PromptBlock(name: PromptBlock.subjectName, text: string(arguments, "prompt") ?? "")]
        }
        guard string(arguments, "prompt") == nil else { throw MCPToolError("Give prompt or prompt_blocks, not both.") }
        var blocks: [PromptBlock] = []
        for item in list {
            guard let text = (item as? [String: Any])?["text"] as? String ?? item as? String else {
                throw MCPToolError("prompt_blocks is a list of {name, text}.")
            }
            let name = ((item as? [String: Any])?["name"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
            blocks.append(PromptBlock(name: name.flatMap { $0.isEmpty ? nil : $0 } ?? (blocks.isEmpty ? PromptBlock.subjectName : PromptBlock.defaultName(among: blocks)),
                                      text: text))
        }
        return blocks
    }

    private static func number(_ arguments: [String: Any], _ key: String) -> Double? {
        (arguments[key] as? NSNumber).map(\.doubleValue).flatMap { $0.isFinite ? $0 : nil }
    }

    /// A whole number, clamped to what an Int holds so that no conversion traps.
    private static func integer(_ arguments: [String: Any], _ key: String) -> Int? {
        number(arguments, key).map { Int(min(max($0.rounded(), -1e15), 1e15)) }
    }
}
#endif
