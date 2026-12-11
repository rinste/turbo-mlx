import AppKit
import ImageIO
import UniformTypeIdentifiers

/// Draw Things as Turbo MLX runs it, through its API server: what may be set here, and how the
/// settings become that server's.
nonisolated enum DrawThings {
    /// The model selected in Draw Things, whichever it is: the one entry over HTTP.
    static let modelId = LocalApp.drawThings.prefix + "current"

    /// The steps when none are set here: Draw Things' own over HTTP, the model family's (`own`) over
    /// gRPC, where the request tells everything, or those of a LoRA that makes the picture in a few.
    static func stepsAsSet(own: Int?, forLoRA: Bool = false) -> String {
        own.map { "Default (\($0), \(forLoRA ? "for the LoRA" : "the model’s own"))" } ?? "Default (as set in Draw Things)"
    }

    /// The steps offered under Advanced; none chosen (0), as set in Draw Things.
    static let stepChoices = [1, 2, 4, 6, 8, 10, 12, 16, 20, 25, 30, 40, 50]

    /// How far the reference image is changed, 0 to 1 (Draw Things' Strength).
    static let strengthRange = 0.05...1.0
    static let defaultStrength = 0.7

    /// A model's name as the picker writes it, from its file's as Draw Things' server gives it:
    /// "flux_1_schnell_q8p.ckpt" is "FLUX.1 Schnell (8-bit)". The words of the file's name, the
    /// known ones as they are written (`written`), a number after FLUX joined to it, the bits its
    /// weights are kept in ("q8p", "q6p", "q5p") in brackets at the end, the full ones ("f16") left
    /// out. The server gives no other name; a file named otherwise keeps its words, capitalised.
    static func modelName(_ file: String) -> String {
        var stem = file.trimmingCharacters(in: .whitespaces)
        for ending in [".ckpt", ".safetensors", ".gguf"] where stem.lowercased().hasSuffix(ending) { stem = String(stem.dropLast(ending.count)) }
        var words: [String] = []
        var bits: String?
        for part in stem.split(whereSeparator: { "_- ".contains($0) }).map(String.init) {
            let low = part.lowercased()
            if low == "f16" || low == "f32" { continue }
            if low.count >= 2, low.count <= 4, low.first == "q", let n = Int(low.dropFirst().prefix { $0.isNumber }),
               low.dropFirst().drop(while: { $0.isNumber }).allSatisfy({ $0 == "p" }) {
                bits = bits ?? "\(n)-bit"
                continue
            }
            if let known = written[low] {
                words.append(known)
            } else if part.first?.isNumber == true {
                // "14b" is 14 billion weights; a size ("720p") and a version ("1.0") stay as they are.
                words.append(low.last == "b" && low.dropLast().allSatisfy { $0.isNumber || $0 == "." } ? low.uppercased() : part)
            } else if low.first == "v", low.dropFirst().first?.isNumber == true {
                words.append(low)
            } else {
                words.append(part.prefix(1).uppercased() + part.dropFirst())
            }
        }
        // "FLUX" and the number after it are one name: FLUX.1, FLUX.2.
        if let at = words.firstIndex(of: "FLUX"), at + 1 < words.count, words[at + 1].allSatisfy(\.isNumber) {
            words[at] = "FLUX." + words[at + 1]
            words.remove(at: at + 1)
        }
        guard !words.isEmpty else { return file }
        return words.joined(separator: " ") + (bits.map { " (\($0))" } ?? "")
    }

    /// A LoRA's name from its file's, where Draw Things' list gives none: as a model's, without
    /// the word LoRA ("detail_tweaker_lora_f16.ckpt" is "Detail Tweaker").
    static func loraName(_ file: String) -> String {
        var stem = file
        for ending in [".ckpt", ".safetensors"] where stem.lowercased().hasSuffix(ending) { stem = String(stem.dropLast(ending.count)) }
        let words = stem.split(whereSeparator: { "_- ".contains($0) }).filter { $0.lowercased() != "lora" }
        return words.isEmpty ? file : modelName(words.joined(separator: "_"))
    }

    /// The families of models Draw Things' list names, by their version, as they are known.
    static let families: [String: String] = [
        "v1": "SD 1.5", "v2": "SD 2", "sdxl_base_v0.9": "SDXL", "sdxl_refiner_v0.9": "SDXL Refiner", "ssd_1b": "SSD-1B", "sd3": "SD3",
        "sd3_large": "SD3 Large", "flux1": "FLUX.1", "flux2": "FLUX.2", "z_image": "Z Image", "qwen_image": "Qwen Image", "hidream_i1": "HiDream I1",
        "pixart": "PixArt", "auraflow": "AuraFlow", "ltx2": "LTX-2", "ltx2.3": "LTX-2.3", "wan_v2.1_1.3b": "Wan 2.1 1.3B", "wan_v2.1_14b": "Wan 2.1 14B",
        "wan_v2.2_5b": "Wan 2.2 5B", "hunyuan_video": "Hunyuan Video", "svd_i2v": "SVD",
    ]

    /// What a run says when it was asked over gRPC with a LoRA and Draw Things answers over HTTP
    /// now, where the request cannot name one.
    static let loraOverHTTP = "Draw Things answers over HTTP now, where it uses the LoRAs selected in it: generate again to make the image that way, or turn its API Server back to gRPC."

    /// The words of a model's file written as they are known.
    private static let written: [String: String] = [
        "flux": "FLUX", "sd": "SD", "sdxl": "SDXL", "xl": "XL", "sd3": "SD3", "ssd": "SSD", "wan": "Wan", "hidream": "HiDream", "qwen": "Qwen",
        "ltx": "LTX", "pixart": "PixArt", "auraflow": "AuraFlow", "t2v": "T2V", "i2v": "I2V", "ti2v": "TI2V", "t2i": "T2I", "svd": "SVD",
        "lcm": "LCM", "hd": "HD", "vae": "VAE",
    ]

    /// The file a model id names (`drawthings:<file>`); nil for the model selected in Draw Things.
    static func file(of id: String) -> String? {
        guard id != modelId, LocalApp.drawThings.owns(id) else { return nil }
        let file = String(id.dropFirst(LocalApp.drawThings.prefix.count))
        return file.isEmpty ? nil : file
    }

    /// Over gRPC each request names its model: what a run says when none is named and none was
    /// ever seen selected there.
    static let noModelNamed = "Draw Things’ gRPC server needs a model named. Turn on Enable Model Browsing in its API Server, then choose a model under Draw Things in the model picker."
    /// Its gRPC server refused the call, or wants a shared secret Settings does not have.
    static let refusedCall = "Draw Things refused the call. If its API Server has a shared secret, enter it in Settings › Apps."
    /// What a run says when Draw Things has no model to make the picture with.
    static let noModel = "No model is selected in Draw Things. Choose one there, then generate again."

    /// The picture an image is made from, as the server wants it: exactly `width` × `height` (it
    /// refuses any other), so the file's picture fills that frame, cut at its middle where its shape
    /// differs, on white where it is transparent; a PNG.
    static func picture(_ file: URL, width: Int, height: Int) throws -> Data {
        guard let source = CGImageSourceCreateWithURL(file as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, [kCGImageSourceShouldCache: false] as CFDictionary),
              let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else { throw DrawThingsRefusal(message: "The reference image cannot be read") }
        context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        context.interpolationQuality = .high
        let scale = max(Double(width) / Double(image.width), Double(height) / Double(image.height))
        let w = Double(image.width) * scale, h = Double(image.height) * scale
        context.draw(image, in: CGRect(x: (Double(width) - w) / 2, y: (Double(height) - h) / 2, width: w, height: h))
        guard let fitted = context.makeImage(), let png = png(fitted) else {
            throw DrawThingsRefusal(message: "The reference image cannot be read")
        }
        return png
    }

    static func png(_ image: CGImage) -> Data? {
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(destination, image, nil)
        return CGImageDestinationFinalize(destination) ? data as Data : nil
    }
}

/// One image to make in Draw Things.
nonisolated struct DrawThingsRequest: Sendable {
    var prompt: String
    var negativePrompt: String?
    var seed: Int
    /// Multiples of 64.
    var width: Int
    var height: Int
    /// 0: as set in Draw Things (HTTP), the model's own number (gRPC).
    var steps: Int
    /// The picture the image is made from, at most one.
    var images: [URL] = []
    /// How far that picture is changed; nil, as set in Draw Things.
    var strength: Double?
    /// The model's file, for a model named (gRPC); nil for the one selected in Draw Things.
    var serverModel: String?
    /// The LoRAs, each a file of Draw Things' and its strength (gRPC only: over HTTP, those
    /// selected in Draw Things).
    var loras: [LoRAChoice] = []
    /// The guidance; nil, the model family's (gRPC) or as set in Draw Things (HTTP).
    var guidance: Float?
}

/// What Draw Things says while it works, over gRPC (nothing, over HTTP).
nonisolated enum DrawThingsEvent: Sendable {
    /// "encoding", "denoising" (a second pass), "decoding".
    case phase(String)
    case progress(step: Int, total: Int)
}

/// Draw Things refused, or made nothing that can be read: said as it is.
nonisolated struct DrawThingsRefusal: LocalizedError {
    var message: String
    var errorDescription: String? { message }
}

/// What carries a generation to Draw Things and brings its picture back: its HTTP or its gRPC server.
nonisolated protocol DrawThingsTransport {
    /// Makes the picture `request` asks for on the server at `base`: the picture's file as the
    /// server gives it. `onEvent` gets what it says meanwhile.
    func generate(_ request: DrawThingsRequest, at base: URL, onEvent: @escaping @MainActor (DrawThingsEvent) -> Void) async throws -> Data
}

/// Draw Things' HTTP API: one request for a picture, answered when the picture is made. The prompt,
/// size and seed are always sent; the negative prompt, the steps and the strength only when set;
/// one picture each run. Everything else is as set in Draw Things.
nonisolated struct DrawThingsHTTP: DrawThingsTransport {
    /// The request's body, and whether it is made from a picture.
    static func body(_ request: DrawThingsRequest) throws -> (json: [String: Any], fromPicture: Bool) {
        var body: [String: Any] = ["prompt": request.prompt, "width": request.width, "height": request.height, "seed": request.seed,
                                   "batch_count": 1, "batch_size": 1]
        if let negative = request.negativePrompt, !negative.isEmpty { body["negative_prompt"] = negative }
        if request.steps > 0 { body["steps"] = request.steps }
        // A model chosen by name (while Draw Things spoke gRPC): asked for by name.
        if let model = request.serverModel { body["model"] = model }
        guard let picture = request.images.first else { return (body, false) }
        body["init_images"] = [try DrawThings.picture(picture, width: request.width, height: request.height).base64EncodedString()]
        if let strength = request.strength { body["strength"] = strength }
        return (body, true)
    }

    func generate(_ request: DrawThingsRequest, at base: URL, onEvent: @escaping @MainActor (DrawThingsEvent) -> Void) async throws -> Data {
        let (body, fromPicture) = try DrawThingsHTTP.body(request)
        var post = URLRequest(url: base.appending(path: fromPicture ? "sdapi/v1/img2img" : "sdapi/v1/txt2img"), timeoutInterval: 3600)
        post.httpMethod = "POST"
        post.setValue("application/json", forHTTPHeaderField: "Content-Type")
        post.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await ServerHTTP.session.data(for: post)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        let answer = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        guard (200..<300).contains(status), let first = (answer?["images"] as? [String])?.first,
              let picture = Data(base64Encoded: first, options: .ignoreUnknownCharacters), !picture.isEmpty
        else {
            let said = (answer?["detail"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? answer?["error"] as? String
            // With no model selected in it, Draw Things asks for one by name.
            if said?.contains("Missing 'model'") == true { throw DrawThingsRefusal(message: DrawThings.noModel) }
            throw DrawThingsRefusal(message: said.map { "Draw Things refused: \($0)" } ?? "Draw Things made no picture (HTTP \(status)).")
        }
        return picture
    }
}

/// One generation in Draw Things, from the queue's job to the PNG in the history folder. The queue
/// runs one job at a time, the engine's and these in turn, so Draw Things and the engine never
/// make pictures at once on a Mac they share.
enum DrawThingsRun {
    enum Outcome {
        /// The picture's size, the seconds it took and the steps it ran (0: as set in Draw Things).
        case done(width: Int, height: Int, seconds: Double, steps: Int)
        case cancelled
        case failed(String)
    }

    static func generate(_ job: GenerationJob, onEvent: @escaping @MainActor (DrawThingsEvent) -> Void) async -> Outcome {
        let app = LocalApp.drawThings
        let apps = LocalAppCatalog.shared
        let address = apps.address(of: app)
        guard let base = apps.base(of: app) else { return .failed("Draw Things’ address in Settings › Apps is not one: \(address)") }
        let reachable = await apps.reaches(app)
        if Task.isCancelled { return .cancelled }
        guard reachable else { return .failed(app.unreachable(at: address)) }
        let request = job.request
        var drawRequest = DrawThingsRequest(
            prompt: request.prompt, negativePrompt: request.negativePrompt, seed: request.seed,
            width: request.size.width, height: request.size.height, steps: request.steps,
            strength: request.referenceImage == nil ? nil : request.strength,
            serverModel: DrawThings.file(of: job.model.id)
        )
        if let reference = request.referenceImage { drawRequest.images = [HistoryStore.referenceURL(reference)] }
        drawRequest.loras = request.loras ?? []
        // The protocol its server answered with just now: gRPC is told the model in each request
        // (the one chosen, or the one last seen selected there), HTTP has the one selected there.
        var transport: any DrawThingsTransport = DrawThingsHTTP()
        var server = base
        var steps = request.steps
        if apps.drawThingsProtocol == .grpc, let calls = apps.drawThingsCalls {
            guard !apps.drawThingsNeedsSecret else { return .failed(DrawThings.refusedCall) }
            guard let file = drawRequest.serverModel ?? apps.drawThingsModel else { return .failed(DrawThings.noModelNamed) }
            let model = apps.drawThingsModel(file: file)
            // The family's sampling, or a LoRA's that makes the picture in a few steps.
            let sampling = apps.drawThingsSampling(of: model, loras: drawRequest.loras)
            if drawRequest.steps <= 0 { drawRequest.steps = sampling.steps }
            drawRequest.guidance = sampling.guidance
            steps = drawRequest.steps
            transport = DrawThingsGRPC(model: model, secret: apps.secret(of: app))
            server = calls
        } else if !drawRequest.loras.isEmpty {
            return .failed(DrawThings.loraOverHTTP)
        }
        let began = Date()
        do {
            let picture = try await transport.generate(drawRequest, at: server, onEvent: onEvent)
            if Task.isCancelled { return .cancelled }
            // A PNG as it came; anything else the server gave is written as one.
            guard let source = CGImageSourceCreateWithData(picture as CFData, nil),
                  let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
            else { return .failed("Draw Things gave a picture that cannot be read.") }
            let isPNG = (CGImageSourceGetType(source) as String?) == UTType.png.identifier
            guard let file = isPNG ? picture : DrawThings.png(image) else { return .failed("Draw Things gave a picture that cannot be read.") }
            try FileManager.default.createDirectory(at: job.outputURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try file.write(to: job.outputURL, options: .atomic)
            return .done(width: image.width, height: image.height, seconds: Date().timeIntervalSince(began), steps: steps)
        } catch {
            if Task.isCancelled || error is CancellationError || (error as? URLError)?.code == .cancelled { return .cancelled }
            if let refusal = error as? DrawThingsRefusal { return .failed(refusal.message) }
            // The server went away while it was generating.
            if let lost = error as? URLError, [.cannotConnectToHost, .networkConnectionLost, .cannotFindHost, .timedOut].contains(lost.code) {
                return .failed(app.unreachable(at: address))
            }
            return .failed("Draw Things didn’t answer: \(error.localizedDescription)")
        }
    }
}
