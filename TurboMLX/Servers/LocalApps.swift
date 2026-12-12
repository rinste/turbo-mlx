import AppKit
import Observation
import Security
import Synchronization

/// Another app whose models Turbo MLX can use through the server it offers on this Mac (or on
/// another one of the network, at the address given in Settings › Apps): LM Studio writes the
/// prompt, Draw Things makes images. Turbo MLX only ever connects to them: it starts neither, and
/// reads none of their files.
nonisolated enum LocalApp: String, CaseIterable, Identifiable, Sendable {
    case lmStudio = "lmstudio"
    case drawThings = "drawthings"

    var id: String { rawValue }

    var title: String { self == .lmStudio ? "LM Studio" : "Draw Things" }

    /// What starts the ids of its models (`drawthings:current`, the model selected in Draw Things,
    /// or `drawthings:<file>`, one named).
    var prefix: String { rawValue + ":" }

    /// The model `id` is one of this app's.
    func owns(_ id: String) -> Bool { id.hasPrefix(prefix) }

    /// Where its server listens unless told otherwise.
    var defaultAddress: String { self == .lmStudio ? "http://127.0.0.1:1234" : "http://127.0.0.1:7860" }

    /// What it does here, under its name in Settings › Apps.
    var detail: String {
        switch self {
        case .lmStudio: "Writes the prompt from what the blocks say, with a language model of LM Studio’s: the wand next to Prompt. One that reads pictures does Describe Image too."
        case .drawThings: "Makes images with Draw Things’ models: choose one under Draw Things in the model picker."
        }
    }

    /// How its server is started, in its own words.
    var howTo: String {
        switch self {
        case .lmStudio:
            "In LM Studio, open Developer and turn on Start Server. Any other server that speaks the same API (OpenAI’s chat completions) works at its own address."
        case .drawThings:
            "In Draw Things, open the settings and turn on API Server. With HTTP as its protocol, images are made with the model and the settings selected there. With gRPC (Transport Layer Security on, and Enable Model Browsing on to list the models) each model can be chosen here, every step shows as it goes, and Stop ends the generation."
        }
    }

    /// What is said when it does not answer.
    func unreachable(at address: String) -> String {
        switch self {
        case .lmStudio: "LM Studio isn’t answering at \(address). Start its server (Developer › Start Server), or check the address in Settings › Apps."
        case .drawThings: "Draw Things isn’t answering at \(address). Turn on its API Server (HTTP or gRPC), or check the address in Settings › Apps."
        }
    }

    /// TURBO_LMSTUDIO_API, TURBO_DRAWTHINGS_API: another address for a run started from the terminal.
    var environmentName: String { "TURBO_\(rawValue.uppercased())_API" }

    /// Its secret's name in the keychain: LM Studio's API token, Draw Things' shared secret.
    var secretName: String { self == .lmStudio ? "API token" : "shared secret" }

    fileprivate var addressKey: String { "apps.\(rawValue).address" }
    fileprivate var seenKey: String { "apps.\(rawValue).seen" }
    fileprivate var listKey: String { "apps.\(rawValue).models" }
    fileprivate var lorasKey: String { "apps.\(rawValue).loras" }
}

/// The two ways Draw Things' API server answers, one at a time, as chosen in its settings: HTTP
/// (the picture made with what is set in the app, nothing said meanwhile) or gRPC (`DrawThingsGRPC`).
nonisolated enum DrawThingsProtocol: String, Sendable {
    case http = "HTTP"
    case grpc = "gRPC"
}

/// A language model LM Studio's server offers.
nonisolated struct ServerTextModel: Equatable, Codable, Sendable, Identifiable {
    /// The server's name for it, sent as `model`.
    var key: String
    var name: String
    /// Whether it reads pictures; nil where the server does not say (the plain `/v1/models` list).
    var vision: Bool?
    /// Whether it is in memory there now; nil where the server does not say.
    var loaded: Bool?

    var id: String { key }
}

/// The requests to the apps' servers. Draw Things sends nothing until its picture is made, and a
/// language model may be loaded first: an hour between bytes, a day for the whole.
nonisolated enum ServerHTTP {
    static let session: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 3600
        config.timeoutIntervalForResource = 60 * 60 * 24
        config.urlCache = nil
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        config.waitsForConnectivity = false
        return URLSession(configuration: config)
    }()

    /// A GET that answers JSON, or nil: within `timeout`, with the token if there is one.
    static func json(_ url: URL, token: String? = nil, timeout: TimeInterval = 2) async -> (status: Int, body: Any?)? {
        var request = URLRequest(url: url, timeoutInterval: timeout)
        if let token, !token.isEmpty { request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization") }
        guard let (data, response) = try? await session.data(for: request) else { return nil }
        return ((response as? HTTPURLResponse)?.statusCode ?? 0, try? JSONSerialization.jsonObject(with: data))
    }
}

/// LM Studio's API token and Draw Things' shared secret, each an item of its own in the login
/// keychain, as the Hugging Face token is (`HuggingFaceToken`).
nonisolated enum AppSecret {
    private static let service = "io.github.rinste.TurboMLX.apps"
    /// Read once: the servers are asked often.
    private static let cache = Mutex<[String: String?]>([:])

    static func value(for app: LocalApp) -> String? {
        if let known = cache.withLock({ $0[app.rawValue] }) { return known }
        var query = baseQuery(app)
        query[kSecReturnData as String] = true
        query[kSecMatchLimit as String] = kSecMatchLimitOne
        var result: CFTypeRef?
        var found: String?
        if SecItemCopyMatching(query as CFDictionary, &result) == errSecSuccess, let data = result as? Data,
           let text = String(data: data, encoding: .utf8), !text.isEmpty {
            found = text
        }
        cache.withLock { $0[app.rawValue] = .some(found) }
        return found
    }

    /// Stores the secret in place of the previous one, or removes it (nil, or blank).
    static func set(_ secret: String?, for app: LocalApp) throws {
        let trimmed = secret?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        SecItemDelete(baseQuery(app) as CFDictionary)
        cache.withLock { $0[app.rawValue] = .some(nil) }
        guard !trimmed.isEmpty else { return }
        var item = baseQuery(app)
        item[kSecValueData as String] = Data(trimmed.utf8)
        item[kSecAttrLabel as String] = "Turbo MLX: \(app.title) \(app.secretName)"
        let status = SecItemAdd(item as CFDictionary, nil)
        guard status == errSecSuccess else {
            throw NSError(domain: NSOSStatusErrorDomain, code: Int(status),
                          userInfo: [NSLocalizedDescriptionKey: SecCopyErrorMessageString(status, nil) as String? ?? "Keychain error \(status)"])
        }
        cache.withLock { $0[app.rawValue] = .some(trimmed) }
    }

    private static func baseQuery(_ app: LocalApp) -> [String: Any] {
        [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service, kSecAttrAccount as String: app.rawValue]
    }
}

/// The apps' servers as Turbo MLX knows them: where each is, whether it answers, and what it offers
/// (LM Studio's language models, Draw Things' models). Asked again when the app comes to the front,
/// when Settings › Apps shows, on Refresh and before each use; what was last seen is kept, so a
/// Draw Things model chosen while its server is off still says which it is.
@Observable
final class LocalAppCatalog {
    static let shared = LocalAppCatalog()

    enum Status: Equatable {
        /// Not asked yet, or being asked again after a change of address.
        case unknown
        case reachable
        case unreachable
    }

    private(set) var status: [LocalApp: Status] = [:]
    /// LM Studio's language models: those it answered with, or those last seen while it is off.
    private(set) var textModels: [ServerTextModel] = []
    /// The model selected in Draw Things, as its file is named; the last seen while it is off.
    private(set) var drawThingsModel: String?
    /// Which of its two protocols Draw Things answered with last, and where its gRPC server is
    /// (the address's host over TLS, at its port or at gRPC's own).
    private(set) var drawThingsProtocol: DrawThingsProtocol = .http
    private(set) var drawThingsCalls: URL?
    /// The models Draw Things' gRPC server lists as downloaded (Enable Model Browsing on); the
    /// last seen while it is off, or while it lists none.
    private(set) var drawThingsModels: [DrawThingsModel] = []
    /// The LoRAs Draw Things' gRPC server lists with its models; the last seen while it is off.
    private(set) var drawThingsLoRAs: [DrawThingsLoRA] = []
    /// The LoRAs selected in Draw Things, as its HTTP server said them last (over HTTP the picture
    /// is made with them).
    private(set) var drawThingsSelectedLoRAs: [LoRAChoice] = []
    /// The gRPC server listed its models when last asked.
    private(set) var drawThingsLists = false
    /// The gRPC server wants a shared secret, and Settings has none, or another.
    private(set) var drawThingsNeedsSecret = false
    /// The addresses typed in Settings; an app without one is at its default.
    private var addresses: [LocalApp: String] = [:]
    @ObservationIgnored private var asking: [LocalApp: Task<Void, Never>] = [:]
    @ObservationIgnored private let kept = UserDefaults.standard

    private init() {
        for app in LocalApp.allCases {
            if let typed = kept.string(forKey: app.addressKey), !typed.isEmpty { addresses[app] = typed }
        }
        if let data = kept.data(forKey: LocalApp.lmStudio.seenKey), let seen = try? JSONDecoder().decode([ServerTextModel].self, from: data) {
            textModels = seen
        }
        drawThingsModel = kept.string(forKey: LocalApp.drawThings.seenKey)
        if let data = kept.data(forKey: LocalApp.drawThings.listKey), let seen = try? JSONDecoder().decode([DrawThingsModel].self, from: data) {
            drawThingsModels = seen
        }
        if let data = kept.data(forKey: LocalApp.drawThings.lorasKey), let seen = try? JSONDecoder().decode([DrawThingsLoRA].self, from: data) {
            drawThingsLoRAs = seen
        }
        // A server started meanwhile shows up when the app comes back to the front.
        NotificationCenter.default.addObserver(forName: NSApplication.didBecomeActiveNotification, object: nil, queue: .main) { _ in
            MainActor.assumeIsolated { LocalAppCatalog.shared.refreshAll() }
        }
        refreshAll()
    }

    // MARK: Addresses

    /// The address as Settings shows it.
    func address(of app: LocalApp) -> String {
        ProcessInfo.processInfo.environment[app.environmentName] ?? addresses[app] ?? app.defaultAddress
    }

    /// The address is the app's own default.
    func isDefaultAddress(_ app: LocalApp) -> Bool { addresses[app] == nil }

    /// Sets where the app's server is (empty, or its default: the default again), and asks it.
    func setAddress(_ typed: String, of app: LocalApp) {
        let cleaned = typed.trimmingCharacters(in: .whitespacesAndNewlines)
        let new = cleaned.isEmpty || Self.url(cleaned) == Self.url(app.defaultAddress) ? nil : cleaned
        guard new != addresses[app] else { return }
        addresses[app] = new
        kept.set(new, forKey: app.addressKey)
        status[app] = .unknown
        refresh(app)
    }

    /// The server's base URL, without a slash at its end; nil for an address that is not one.
    func base(of app: LocalApp) -> URL? { Self.url(address(of: app)) }

    /// "127.0.0.1:1234", "localhost:1234" and "http://192.168.1.20:7860/" alike: http unless said.
    nonisolated static func url(_ typed: String) -> URL? {
        var text = typed.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return nil }
        if !text.contains("://") { text = "http://" + text }
        while text.hasSuffix("/") { text.removeLast() }
        guard let url = URL(string: text), let scheme = url.scheme, scheme == "http" || scheme == "https", url.host?.isEmpty == false else { return nil }
        return url
    }

    /// The server is on this Mac, where it shares the memory and the graphics chip with the engine.
    func isOnThisMac(_ app: LocalApp) -> Bool {
        guard let host = base(of: app)?.host else { return false }
        return ["127.0.0.1", "localhost", "::1"].contains(host)
    }

    // MARK: Secrets

    func secret(of app: LocalApp) -> String? { AppSecret.value(for: app) }

    func setSecret(_ secret: String?, of app: LocalApp) throws {
        try AppSecret.set(secret, for: app)
        refresh(app)
    }

    // MARK: Draw Things' models

    /// A model of Draw Things by its file: as its server listed it, or by its file's name alone.
    func drawThingsModel(file: String) -> DrawThingsModel {
        drawThingsModels.first { $0.file == file } ?? DrawThingsModel(file: file, name: DrawThings.modelName(file), version: nil)
    }

    /// The model a generation on `modelID` is made with over gRPC: the one it names, or the one
    /// last seen selected in Draw Things; nil while none is known.
    func drawThingsModel(of modelID: String) -> DrawThingsModel? {
        (DrawThings.file(of: modelID) ?? drawThingsModel).map { drawThingsModel(file: $0) }
    }

    /// How a model of Draw Things is sampled where nothing is set here: over gRPC, where each request
    /// tells everything, as its family is usually run (or as a LoRA of `loras` that makes the
    /// picture in a few steps asks); over HTTP nothing is told and Draw Things runs as it is set
    /// there (nil), as with no model known to name.
    func drawThingsOwnSampling(of modelID: String, loras: [LoRAChoice] = []) -> DrawThingsSampling? {
        guard drawThingsProtocol == .grpc, let model = drawThingsModel(of: modelID) else { return nil }
        return drawThingsSampling(of: model, loras: loras)
    }

    /// How `model` is sampled over gRPC with `loras`: as its family is usually run; with a LoRA
    /// that makes the picture in a few steps (Lightning, Hyper, "4-Step"), distilled to run
    /// without guidance, at guidance 1 (FLUX's is the model's own, read by it, and stays) and at
    /// the steps its name says.
    func drawThingsSampling(of model: DrawThingsModel, loras: [LoRAChoice]) -> DrawThingsSampling {
        var sampling = DrawThingsSampling.of(file: model.file, version: model.version)
        if let fast = loras.map({ drawThingsLoRA(file: $0.file) }).first(where: \.speedsUp) {
            if let steps = fast.steps { sampling.steps = steps }
            if model.version?.hasPrefix("flux") != true { sampling.guidance = 1 }
        }
        return sampling
    }

    // MARK: Draw Things' LoRAs

    /// Where the settings keep the LoRA chosen for a model of Draw Things: by the family of models
    /// its list gives the model ("drawthings:qwen_image"), so that each family keeps its own and a
    /// model of another family starts at None; "drawthings" for a model whose family is not known.
    func drawThingsLoRAKey(of modelID: String) -> String {
        let family = drawThingsModel(of: modelID)?.version.flatMap { $0.isEmpty ? nil : $0 }
        return LocalApp.drawThings.rawValue + (family.map { ":" + $0 } ?? "")
    }

    /// A LoRA of Draw Things by its file: as its server listed it, or by its file's name alone.
    func drawThingsLoRA(file: String) -> DrawThingsLoRA {
        drawThingsLoRAs.first { $0.file == file } ?? DrawThingsLoRA(file: file, name: DrawThings.loraName(file), version: nil)
    }

    /// The name of the models' family a version of Draw Things' list stands for: as known, else
    /// the name of a model it lists of that family, else the version as it is written.
    func drawThingsFamily(_ version: String?) -> String? {
        guard let version, !version.isEmpty else { return nil }
        return DrawThings.families[version] ?? drawThingsModels.first { $0.version == version }?.name ?? version
    }

    /// Why the LoRA chosen for a generation on `modelID` cannot go to Draw Things: its gRPC server,
    /// which lists its LoRAs, does not list it; or it was made for another family of models.
    func drawThingsLoRARefusal(_ choice: LoRAChoice, modelID: String) -> String? {
        let lora = drawThingsLoRA(file: choice.file)
        if drawThingsLists, !drawThingsLoRAs.contains(where: { $0.file == lora.file }) {
            return "Draw Things doesn’t have the LoRA \(lora.name) any more: choose another one, or None."
        }
        if let model = drawThingsModel(of: modelID), lora.fits(model) == false {
            return "The LoRA \(lora.name) is for \(drawThingsFamily(lora.version) ?? "another model"), not \(model.name): choose another one, or None."
        }
        return nil
    }

    // MARK: Asking the servers

    func refreshAll() {
        LocalApp.allCases.forEach { refresh($0) }
    }

    /// Asks the app's server what it offers; one question at a time for each.
    @discardableResult
    func refresh(_ app: LocalApp) -> Task<Void, Never> {
        if let under = asking[app] { return under }
        let task = Task { @MainActor in
            await ask(app)
            asking[app] = nil
        }
        asking[app] = task
        return task
    }

    /// The app's server answers, asked now.
    func reaches(_ app: LocalApp) async -> Bool {
        await refresh(app).value
        return status[app] == .reachable
    }

    private func ask(_ app: LocalApp) async {
        guard let base = base(of: app) else { return set(.unreachable, for: app) }
        switch app {
        case .lmStudio:
            let token = secret(of: app)
            // Its own list says which models are language models, which read pictures and which
            // are loaded; a server that only speaks the plain API lists its models' names.
            if let own = await ServerHTTP.json(base.appending(path: "api/v1/models"), token: token), own.status == 200,
               let models = (own.body as? [String: Any])?["models"] as? [[String: Any]] {
                let listed = models.compactMap { m -> ServerTextModel? in
                    guard let key = m["key"] as? String, !key.isEmpty, (m["type"] as? String ?? "llm") == "llm" else { return nil }
                    let loaded = (m["loaded_instances"] as? [Any]).map { !$0.isEmpty }
                    return ServerTextModel(key: key, name: (m["display_name"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? key,
                                           vision: (m["capabilities"] as? [String: Any])?["vision"] as? Bool, loaded: loaded)
                }
                return found(listed)
            }
            if let plain = await ServerHTTP.json(base.appending(path: "v1/models"), token: token), plain.status == 200,
               let models = (plain.body as? [String: Any])?["data"] as? [[String: Any]] {
                return found(models.compactMap { m in
                    (m["id"] as? String).flatMap { $0.isEmpty ? nil : ServerTextModel(key: $0, name: $0, vision: nil, loaded: nil) }
                })
            }
            set(.unreachable, for: app)
        case .drawThings:
            // Its HTTP server: its settings as they are now, the model selected among them.
            if let now = await ServerHTTP.json(base), now.status == 200, let settings = now.body as? [String: Any] {
                let model = (settings["model"] as? String).flatMap { $0.isEmpty ? nil : $0 }
                if model != drawThingsModel {
                    drawThingsModel = model
                    kept.set(model, forKey: app.seenKey)
                }
                // And the LoRAs selected there, each its file and its weight.
                let selected = (settings["loras"] as? [[String: Any]] ?? []).compactMap { entry -> LoRAChoice? in
                    guard let file = entry["file"] as? String, !file.isEmpty else { return nil }
                    return LoRAChoice(file: file, scale: (entry["weight"] as? NSNumber)?.doubleValue ?? 1)
                }
                if selected != drawThingsSelectedLoRAs { drawThingsSelectedLoRAs = selected }
                drawThingsProtocol = .http
                drawThingsCalls = nil
                drawThingsNeedsSecret = false
                return set(.reachable, for: app)
            }
            // Its gRPC server, the other protocol of the same switch: a hello, and its models.
            for calls in DrawThingsGRPC.bases(from: base) {
                guard let hello = await DrawThingsGRPC.hello(at: calls, secret: secret(of: app)) else { continue }
                drawThingsProtocol = .grpc
                drawThingsCalls = calls
                drawThingsNeedsSecret = hello.needsSecret
                drawThingsLists = !hello.models.isEmpty
                if !hello.models.isEmpty, hello.models != drawThingsModels {
                    drawThingsModels = hello.models
                    kept.set(try? JSONEncoder().encode(hello.models), forKey: app.listKey)
                }
                // Its LoRAs come with its models: none listed with them is none there.
                if !hello.models.isEmpty, hello.loras != drawThingsLoRAs {
                    drawThingsLoRAs = hello.loras
                    kept.set(try? JSONEncoder().encode(hello.loras), forKey: app.lorasKey)
                }
                return set(.reachable, for: app)
            }
            set(.unreachable, for: app)
        }
    }

    private func found(_ models: [ServerTextModel]) {
        if models != textModels {
            textModels = models
            kept.set(try? JSONEncoder().encode(models), forKey: LocalApp.lmStudio.seenKey)
        }
        set(.reachable, for: .lmStudio)
    }

    private func set(_ new: Status, for app: LocalApp) {
        if status[app] != new { status[app] = new }
    }

    func isReachable(_ app: LocalApp) -> Bool { status[app] == .reachable }
}

// MARK: - Draw Things' models, as the picker has them

extension ModelCatalog {
    /// Draw Things' models for the picker: over gRPC, each one its server lists; over HTTP, the one
    /// selected there. With `holding`, the model chosen is among them even when the server no
    /// longer lists it (it went off, or it speaks the other protocol now).
    static func drawThingsModels(holding id: String? = nil) -> [ModelDescriptor] {
        let apps = LocalAppCatalog.shared
        var models = apps.drawThingsProtocol == .grpc && !apps.drawThingsModels.isEmpty
            ? apps.drawThingsModels.map { drawThingsModel(named: $0) }
            : [drawThingsCurrent]
        if let id, LocalApp.drawThings.owns(id), !models.contains(where: { $0.id == id }), let own = drawThingsModel(id: id) {
            models.append(own)
        }
        return models
    }

    /// The model a Draw Things id names: always one, whether its server answers or not, so that a
    /// generation made with it never passes for one of another model.
    static func drawThingsModel(id: String) -> ModelDescriptor? {
        guard LocalApp.drawThings.owns(id) else { return nil }
        guard let file = DrawThings.file(of: id) else { return drawThingsCurrent }
        return drawThingsModel(named: LocalAppCatalog.shared.drawThingsModel(file: file))
    }

    /// Whatever model is selected in Draw Things, by its name (`DrawThings.modelName`), the app's
    /// own with none seen selected. Over HTTP the image is made with it and with the settings
    /// chosen there, but for the prompt, the negative prompt, the size, the seed, and the steps and
    /// the Strength when they are set here.
    static var drawThingsCurrent: ModelDescriptor {
        let apps = LocalAppCatalog.shared
        return drawThingsEntry(
            id: DrawThings.modelId, name: apps.drawThingsModel.map(DrawThings.modelName) ?? LocalApp.drawThings.title,
            detail: "Made in Draw Things with the model and the settings selected there; the prompt, the size, the seed and, when set, the steps come from here."
        )
    }

    /// One of the models Draw Things' gRPC server lists, by the name Draw Things gives it: each
    /// request names it, and it is sampled the way its family usually is (`DrawThingsSampling`)
    /// unless the steps are set under Advanced.
    static func drawThingsModel(named model: DrawThingsModel) -> ModelDescriptor {
        drawThingsEntry(
            id: model.modelId, name: model.name,
            detail: "Made in Draw Things with this model, its steps, guidance and sampler as it is usually run, unless the steps are set under Advanced."
        )
    }

    private static func drawThingsEntry(id: String, name: String, detail: String) -> ModelDescriptor {
        ModelDescriptor(name: name, detail: detail, family: .drawThings, source: .drawThings(id: id), isBuiltIn: true)
    }
}
