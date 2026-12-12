#if !SEALED
import Foundation
import Network
import Observation

/// Lets agents on this Mac (Claude, Codex, an editor's assistant) use the app through the Model
/// Context Protocol. An assistant starts `turbo-mlx-mcp`, inside the app, which speaks MCP with it
/// on its stdin and stdout and carries each message here: Streamable HTTP on 127.0.0.1, at a port
/// the system gives, behind a token made new at every start. The helper finds both in
/// `~/.cache/turbo-mlx/mcp.json`, which only this user can read. The server runs while an assistant
/// is connected in Settings › Agents (`MCPClients`); the tools are in `MCPTools`.
@Observable
final class MCPServer {
    static let name = "turbo-mlx"
    /// The versions of MCP the server speaks, newest first.
    static let protocolVersions = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]

    private(set) var port: UInt16?
    private(set) var isRunning = false
    /// The last thing that went wrong, for Settings › Agents.
    private(set) var problem: String?

    @ObservationIgnored private(set) var token = MCPServer.newToken()
    @ObservationIgnored private var listener: NWListener?
    @ObservationIgnored private weak var app: AppModel?
    /// The jobs agents queued, so that one that left the queue without a file can still say why;
    /// the latest 200.
    @ObservationIgnored private var jobs: [UUID: GenerationJob] = [:]
    @ObservationIgnored private var jobOrder: [UUID] = []

    /// `~/.cache/turbo-mlx`: a folder both the app (a temporary exception of its sandbox) and the
    /// helper, which has none, reach. `TURBO_MLX_MCP_FOLDER` puts it elsewhere (tests).
    nonisolated static var folder: URL {
        if let path = ProcessInfo.processInfo.environment["TURBO_MLX_MCP_FOLDER"], !path.isEmpty {
            return URL(fileURLWithPath: (path as NSString).expandingTildeInPath, isDirectory: true)
        }
        return ModelFolder.realHome.appending(path: ".cache/turbo-mlx", directoryHint: .isDirectory)
    }

    /// Where the running app is: its port, the token of this run, its process.
    nonisolated static var discoveryFile: URL { folder.appending(path: "mcp.json") }
    /// What the helper answers while the app is closed: the handshake's instructions and the tools.
    nonisolated static var toolsFile: URL { folder.appending(path: "mcp-tools.json") }

    /// Starts or stops the server as it is wanted: an assistant connected in Settings › Agents,
    /// other agents let in there, or `TURBO_MLX_MCP=1`.
    func update(for app: AppModel) {
        self.app = app
        if MCPClients.anyConnected || MCPClients.othersAllowed || ProcessInfo.processInfo.environment["TURBO_MLX_MCP"] == "1" {
            start()
        } else {
            stop()
        }
    }

    private func start() {
        guard listener == nil else { return }
        do {
            let parameters = NWParameters.tcp
            parameters.requiredLocalEndpoint = .hostPort(host: .ipv4(.loopback), port: .any)
            parameters.allowLocalEndpointReuse = true
            let listener = try NWListener(using: parameters)
            listener.newConnectionHandler = { [weak self] connection in
                let server = self
                connection.start(queue: .global(qos: .userInitiated))
                Self.read(connection, buffer: Data()) { request in
                    await server?.answer(request) ?? Response(status: 503)
                }
            }
            listener.stateUpdateHandler = { [weak self] state in
                let server = self
                Task { @MainActor in server?.listener(listener, changedTo: state) }
            }
            token = Self.newToken()
            listener.start(queue: .global(qos: .userInitiated))
            self.listener = listener
        } catch {
            problem = error.localizedDescription
        }
    }

    private func listener(_ listener: NWListener, changedTo state: NWListener.State) {
        guard self.listener === listener else { return }
        switch state {
        case .ready:
            port = listener.port?.rawValue
            isRunning = true
            problem = nil
            writeFiles()
        case .failed(let error), .waiting(let error):
            problem = error.localizedDescription
            stop()
        default:
            break
        }
    }

    func stop() {
        listener?.cancel()
        listener = nil
        isRunning = false
        port = nil
        try? FileManager.default.removeItem(at: Self.discoveryFile)
    }

    private static func newToken() -> String {
        (0..<32).map { _ in String(format: "%02x", UInt8.random(in: 0...255)) }.joined()
    }

    private func writeFiles() {
        guard let port else { return }
        let fileManager = FileManager.default
        try? fileManager.createDirectory(at: Self.folder, withIntermediateDirectories: true)
        let version = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0"
        let discovery: [String: Any] = [
            "port": Int(port), "url": "http://127.0.0.1:\(port)/mcp", "token": token,
            "pid": Int(getpid()), "version": version, "app": Bundle.main.bundlePath,
        ]
        // Only this user may read it: it holds the token.
        if let data = try? JSONSerialization.data(withJSONObject: discovery, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]) {
            try? fileManager.removeItem(at: Self.discoveryFile)
            fileManager.createFile(atPath: Self.discoveryFile.path, contents: data, attributes: [.posixPermissions: 0o600])
        }
        let offline: [String: Any] = ["version": version, "instructions": MCPTools.instructions, "tools": MCPTools.list]
        if let data = try? JSONSerialization.data(withJSONObject: offline, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]) {
            try? data.write(to: Self.toolsFile, options: .atomic)
        }
    }

    // MARK: Jobs

    /// Keeps a job an agent knows of, one it queued or saw in the queue, until it is long gone: how it
    /// ended can still be told.
    func remember(_ job: GenerationJob) {
        guard jobs[job.id] == nil else { return }
        jobs[job.id] = job
        jobOrder.append(job.id)
        while jobOrder.count > 200 { jobs[jobOrder.removeFirst()] = nil }
    }

    func rememberedJob(_ id: UUID) -> GenerationJob? { jobs[id] }

    // MARK: HTTP

    nonisolated struct Request: Sendable {
        var method: String
        var path: String
        var headers: [String: String]
        var body: Data
    }

    nonisolated struct Response: Sendable {
        var status: Int
        var headers: [String: String] = [:]
        var body = Data()

        static func json(_ status: Int, _ object: Any) -> Response {
            let body = (try? JSONSerialization.data(withJSONObject: object, options: [.withoutEscapingSlashes])) ?? Data()
            return Response(status: status, headers: ["Content-Type": "application/json"], body: body)
        }
    }

    /// The largest request read: a reference picture the helper sends inline, in base 64.
    nonisolated private static let largestRequest = 160 << 20

    /// Reads one request (its head, then as much body as it says), answers it, and closes.
    nonisolated private static func read(_ connection: NWConnection, buffer: Data,
                                         handler: @escaping @Sendable (Request) async -> Response) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { data, _, complete, error in
            var buffer = buffer
            if let data { buffer.append(data) }
            switch parse(buffer) {
            case .request(let request):
                Task {
                    let response = await handler(request)
                    send(response, on: connection)
                }
            case .invalid(let status):
                send(Response(status: status), on: connection)
            case .incomplete:
                if complete || error != nil {
                    connection.cancel()
                } else {
                    read(connection, buffer: buffer, handler: handler)
                }
            }
        }
    }

    nonisolated private enum Parsed {
        case request(Request)
        case incomplete
        case invalid(Int)
    }

    nonisolated private static func parse(_ buffer: Data) -> Parsed {
        guard let end = buffer.range(of: Data("\r\n\r\n".utf8)) else {
            return buffer.count > 64 << 10 ? .invalid(431) : .incomplete
        }
        guard let head = String(data: buffer[buffer.startIndex..<end.lowerBound], encoding: .utf8) else { return .invalid(400) }
        let lines = head.components(separatedBy: "\r\n")
        let first = lines.first?.split(separator: " ") ?? []
        guard first.count == 3 else { return .invalid(400) }
        var headers: [String: String] = [:]
        for line in lines.dropFirst() {
            guard let colon = line.firstIndex(of: ":") else { return .invalid(400) }
            headers[line[..<colon].lowercased()] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        // A body in chunks has no length to wait for: the helper never sends one.
        guard headers["transfer-encoding"] == nil else { return .invalid(400) }
        let length = headers["content-length"].map { Int($0) ?? -1 } ?? 0
        guard length >= 0 else { return .invalid(400) }
        guard length <= largestRequest else { return .invalid(413) }
        let body = buffer[end.upperBound...]
        guard body.count >= length else { return .incomplete }
        let path = first[1].split(separator: "?", maxSplits: 1, omittingEmptySubsequences: false)[0]
        return .request(Request(method: String(first[0]), path: String(path), headers: headers, body: Data(body.prefix(length))))
    }

    nonisolated private static func send(_ response: Response, on connection: NWConnection) {
        let reasons = [200: "OK", 202: "Accepted", 400: "Bad Request", 401: "Unauthorized", 403: "Forbidden", 404: "Not Found",
                       405: "Method Not Allowed", 413: "Content Too Large", 431: "Request Header Fields Too Large", 503: "Service Unavailable"]
        var head = "HTTP/1.1 \(response.status) \(reasons[response.status] ?? "Status")\r\n"
        for (name, value) in response.headers { head += "\(name): \(value)\r\n" }
        head += "Content-Length: \(response.body.count)\r\nConnection: close\r\n\r\n"
        connection.send(content: Data(head.utf8) + response.body, completion: .contentProcessed { _ in connection.cancel() })
    }

    /// One request: the token first, then `POST /mcp` (JSON-RPC) or `GET /files/<job_id>` (the
    /// file of a finished job, which the helper copies where the agent asked).
    private func answer(_ request: Request) async -> Response {
        guard isRunning else { return Response(status: 503) }
        // A web page must not reach the server through the browser, even one that guessed the token.
        if let origin = request.headers["origin"], !["localhost", "127.0.0.1", "[::1]", "::1"].contains(URLComponents(string: origin)?.host ?? "") {
            return Response(status: 403)
        }
        guard let bearer = request.headers["authorization"], Self.matches(bearer, "Bearer \(token)") else {
            return .json(401, ["jsonrpc": "2.0", "id": NSNull(), "error": ["code": -32001, "message": "Unauthorized"]])
        }
        if request.path.hasPrefix("/files/") {
            guard request.method == "GET" else { return Response(status: 405, headers: ["Allow": "GET"]) }
            return file(UUID(uuidString: String(request.path.dropFirst("/files/".count))))
        }
        guard request.path == "/mcp" else { return Response(status: 404) }
        switch request.method {
        case "POST": break
        // No session to end, and no stream: everything the server says is an answer.
        case "DELETE": return Response(status: 200)
        default: return Response(status: 405, headers: ["Allow": "POST, DELETE"])
        }
        guard let message = try? JSONSerialization.jsonObject(with: request.body) else {
            return .json(400, ["jsonrpc": "2.0", "id": NSNull(), "error": ["code": -32700, "message": "Parse error"]])
        }
        if let batch = message as? [Any] {
            var replies: [Any] = []
            for item in batch {
                if let reply = await handle(item) { replies.append(reply) }
            }
            return replies.isEmpty ? Response(status: 202) : .json(200, replies)
        }
        guard let reply = await handle(message) else { return Response(status: 202) }
        return .json(200, reply)
    }

    /// The same text, compared in a time that does not tell how much of it was right.
    private static func matches(_ given: String, _ expected: String) -> Bool {
        let a = Array(given.utf8), b = Array(expected.utf8)
        guard a.count == b.count else { return false }
        return zip(a, b).reduce(0) { $0 | ($1.0 ^ $1.1) } == 0
    }

    private func file(_ id: UUID?) -> Response {
        guard let id, let app, let item = app.history.item(withID: id),
              let data = try? Data(contentsOf: app.url(for: item)) else { return Response(status: 404) }
        return Response(status: 200, headers: ["Content-Type": "application/octet-stream"], body: data)
    }

    // MARK: JSON-RPC

    /// What the app calls an agent that gave itself this name on connecting (`turbo-mlx-mcp` passes
    /// it on): the assistants of Settings › Agents by theirs, another by its own, kept to a line.
    private static func agentName(_ client: String?) -> String {
        let name = (client ?? "").components(separatedBy: .newlines).joined(separator: " ").trimmingCharacters(in: .whitespaces)
        guard !name.isEmpty else { return "An agent" }
        let known = [("claude-code", "Claude Code"), ("claude code", "Claude Code"), ("claude", "Claude"), ("codex", "Codex"),
                     ("cursor", "Cursor"), ("windsurf", "Windsurf"), ("gemini", "Gemini CLI")]
        return known.first { name.lowercased().contains($0.0) }?.1 ?? String(name.prefix(40))
    }

    /// One message: its answer, or nil for a notification or a client's own answer.
    private func handle(_ message: Any) async -> [String: Any]? {
        guard let request = message as? [String: Any] else {
            return ["jsonrpc": "2.0", "id": NSNull(), "error": ["code": -32600, "message": "Invalid request"]]
        }
        guard let method = request["method"] as? String, let id = request["id"], !(id is NSNull) else { return nil }
        let params = request["params"] as? [String: Any] ?? [:]
        func result(_ value: [String: Any]) -> [String: Any] { ["jsonrpc": "2.0", "id": id, "result": value] }
        switch method {
        case "initialize":
            let asked = params["protocolVersion"] as? String ?? ""
            return result([
                "protocolVersion": Self.protocolVersions.contains(asked) ? asked : Self.protocolVersions[0],
                "capabilities": ["tools": ["listChanged": false]],
                "serverInfo": ["name": Self.name, "title": "Turbo MLX",
                               "version": Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0"],
                "instructions": MCPTools.instructions,
            ])
        case "ping":
            return result([:])
        case "tools/list":
            return result(["tools": MCPTools.list])
        case "tools/call":
            guard let name = params["name"] as? String, MCPTools.list.contains(where: { $0["name"] as? String == name }) else {
                return ["jsonrpc": "2.0", "id": id, "error": ["code": -32602, "message": "Unknown tool: \(params["name"] as? String ?? "(none)")"]]
            }
            guard let app else { return result(MCPTools.failure("Turbo MLX is still starting: try again in a moment.")) }
            let client = (params["_meta"] as? [String: Any])?["io.github.rinste.TurboMLX/client"] as? String
            return result(await MCPTools.call(name, params["arguments"] as? [String: Any] ?? [:], agent: Self.agentName(client), app: app, server: self))
        default:
            return ["jsonrpc": "2.0", "id": id, "error": ["code": -32601, "message": "Method not found: \(method)"]]
        }
    }
}
#endif
