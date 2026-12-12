// turbo-mlx-mcp: what an agent (Claude, Codex, an editor's assistant) starts to use Turbo MLX. It
// speaks MCP on stdin and stdout, one JSON message a line, and carries each message to the app's
// MCP server (Streamable HTTP on 127.0.0.1), which it finds through ~/.cache/turbo-mlx/mcp.json
// (TURBO_MLX_MCP_FOLDER elsewhere): its port, the token of this run, its process.
//
// It runs as the agent's own tool, without the app's sandbox, so it does for the app what the
// sandbox keeps the app from doing: it reads the pictures an agent names by their path
// (reference_image, more_reference_images, last_frame_image), and copies a finished result where the agent asked
// (save_to). While the app is closed it answers the handshake and the list of tools from what the
// app left in mcp-tools.json, and a tool called opens the app in the background.
//
// Built and signed into the app's Contents/MacOS by scripts/embed-engine.sh.
import Foundation

typealias JSON = [String: Any]

let environment = ProcessInfo.processInfo.environment
let folder = environment["TURBO_MLX_MCP_FOLDER"].map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
    ?? FileManager.default.homeDirectoryForCurrentUser.appending(path: ".cache/turbo-mlx")
let discoveryFile = folder.appending(path: "mcp.json")
let toolsFile = folder.appending(path: "mcp-tools.json")
let versions = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]

/// The app this helper is part of: three folders up from Contents/MacOS/turbo-mlx-mcp.
let appBundle: URL? = {
    let app = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath()
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    return app.pathExtension == "app" ? app : nil
}()

struct Server {
    var url: URL
    var token: String
}

/// The running app's server, from its mcp.json: nil when there is none, or its process is gone.
func discover() -> Server? {
    guard let data = try? Data(contentsOf: discoveryFile), let info = (try? JSONSerialization.jsonObject(with: data)) as? JSON,
          let port = info["port"] as? Int, let token = info["token"] as? String, let pid = info["pid"] as? Int,
          kill(pid_t(pid), 0) == 0 || errno == EPERM else { return nil }
    return Server(url: URL(string: "http://127.0.0.1:\(port)")!, token: token)
}

/// What the app left for when it is closed: its instructions and its tools.
func offline() -> JSON {
    ((try? Data(contentsOf: toolsFile)).flatMap { try? JSONSerialization.jsonObject(with: $0) } as? JSON) ?? [:]
}

struct Unreachable: Error {}

/// One HTTP request to the app; the body of a 2xx answer (nil when it has none).
func request(_ server: Server, path: String, method: String = "POST", body: Data? = nil, timeout: TimeInterval) throws -> Data? {
    var request = URLRequest(url: server.url.appending(path: path), timeoutInterval: timeout)
    request.httpMethod = method
    request.setValue("Bearer \(server.token)", forHTTPHeaderField: "Authorization")
    if let body {
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("application/json, text/event-stream", forHTTPHeaderField: "Accept")
        request.httpBody = body
    }
    nonisolated(unsafe) var result: (Data?, URLResponse?, Error?)
    let done = DispatchSemaphore(value: 0)
    URLSession.shared.dataTask(with: request) { data, response, error in
        result = (data, response, error)
        done.signal()
    }.resume()
    done.wait()
    if result.2 != nil { throw Unreachable() }
    let status = (result.1 as? HTTPURLResponse)?.statusCode ?? 0
    guard (200..<300).contains(status) else { throw Unreachable() }
    guard status != 202, let data = result.0, !data.isEmpty else { return nil }
    return data
}

final class Bridge: @unchecked Sendable {
    private let lock = NSLock()
    private let output = NSLock()
    private var server: Server?
    /// The agent's name, as it gave it on connecting: the app shows who is generating.
    private var client: String?
    /// Where each job's result goes once done (save_to), by job_id.
    private var destinations: [String: URL] = [:]
    private let workingDirectory = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)

    // MARK: To the agent

    func write(_ message: Any) {
        guard var data = try? JSONSerialization.data(withJSONObject: message, options: [.withoutEscapingSlashes]) else { return }
        data.append(0x0A)
        output.withLock { FileHandle.standardOutput.write(data) }
    }

    func reply(_ id: Any, _ result: Any) { write(["jsonrpc": "2.0", "id": id, "result": result]) }

    func fail(_ id: Any, _ code: Int, _ message: String) {
        write(["jsonrpc": "2.0", "id": id, "error": ["code": code, "message": message]])
    }

    func toolError(_ id: Any, _ text: String) {
        reply(id, ["content": [["type": "text", "text": text]], "isError": true])
    }

    // MARK: To the app

    /// Posts a message to the app, finding it again once if the one known has gone.
    func forward(_ message: JSON, timeout: TimeInterval = 60) throws -> JSON? {
        let body = try JSONSerialization.data(withJSONObject: message, options: [.withoutEscapingSlashes])
        for attempt in 0..<2 {
            let known: Server? = lock.withLock {
                if server == nil || attempt == 1 { server = discover() }
                return server
            }
            guard let known else { break }
            do {
                return try request(known, path: "/mcp", body: body, timeout: timeout)
                    .flatMap { try? JSONSerialization.jsonObject(with: $0) as? JSON }
            } catch {
                continue
            }
        }
        lock.withLock { server = nil }
        throw Unreachable()
    }

    /// The app's server, opening the app in the background if need be.
    func reachApp() -> Bool {
        if lock.withLock({ server }) != nil || discover() != nil { return true }
        let open = Process()
        open.executableURL = URL(fileURLWithPath: "/usr/bin/open")
        open.arguments = appBundle.map { ["-g", $0.path] } ?? ["-g", "-b", "io.github.rinste.TurboMLX"]
        // Its output must not mix with the replies on stdout.
        open.standardOutput = FileHandle.nullDevice
        open.standardError = FileHandle.nullDevice
        guard (try? open.run()) != nil else { return false }
        open.waitUntilExit()
        let deadline = Date().addingTimeInterval(45)
        while Date() < deadline {
            if discover() != nil { return true }
            Thread.sleep(forTimeInterval: 0.25)
        }
        return false
    }

    // MARK: Messages

    func handle(_ message: JSON) {
        let method = message["method"] as? String ?? ""
        guard let id = message["id"], !(id is NSNull) else {
            // A notification, or an answer to nothing the server asked: to the app if it is there.
            _ = try? forward(message, timeout: 10)
            return
        }
        let params = message["params"] as? JSON ?? [:]
        switch method {
        case "initialize":
            let asked = params["protocolVersion"] as? String ?? ""
            let info = params["clientInfo"] as? JSON
            lock.withLock { client = info?["title"] as? String ?? info?["name"] as? String }
            var result: JSON = [
                "protocolVersion": versions.contains(asked) ? asked : versions[0],
                "capabilities": ["tools": ["listChanged": false]],
                "serverInfo": ["name": "turbo-mlx", "title": "Turbo MLX", "version": offline()["version"] as? String ?? "0"],
            ]
            if let instructions = offline()["instructions"] as? String { result["instructions"] = instructions }
            reply(id, result)
        case "ping":
            reply(id, [:] as JSON)
        case "tools/list":
            if let answer = try? forward(message), answer["result"] != nil { return write(answer) }
            reply(id, ["tools": offline()["tools"] as? [Any] ?? []])
        case "tools/call":
            call(id, message, params)
        default:
            if let answer = try? forward(message) { return write(answer) }
            fail(id, -32601, "Method not found: \(method)")
        }
    }

    private func call(_ id: Any, _ message: JSON, _ params: JSON) {
        let tool = params["name"] as? String ?? ""
        var arguments = params["arguments"] as? JSON ?? [:]
        var saveTo: URL?
        if tool == "generate" {
            do {
                var room = Self.largestPictures
                for key in ["reference_image", "last_frame_image"] {
                    guard let data = try picture(arguments[key], key: key, room: &room) else { continue }
                    arguments.removeValue(forKey: key)
                    arguments["\(key)_data"] = data
                }
                // The further pictures keep their order: each one read takes its path's place in the list.
                if let more = arguments["more_reference_images"] as? [Any] {
                    arguments["more_reference_images"] = try more.enumerated().map { index, value -> Any in
                        try picture(value, key: "more_reference_images, picture \(index + 1)", room: &room).map { ["data": $0] } ?? value
                    }
                }
            } catch {
                return toolError(id, "\(error)")
            }
            if let path = arguments.removeValue(forKey: "save_to") as? String, !path.isEmpty {
                var isFolder: ObjCBool = false
                let url = resolve(path)
                saveTo = path.hasSuffix("/") || (FileManager.default.fileExists(atPath: url.path, isDirectory: &isFolder) && isFolder.boolValue)
                    ? URL(fileURLWithPath: url.path, isDirectory: true) : url
            }
        }
        var forwarded = message
        var forwardedParams = params
        forwardedParams["arguments"] = arguments
        if let client = lock.withLock({ client }) {
            var meta = params["_meta"] as? JSON ?? [:]
            meta["io.github.rinste.TurboMLX/client"] = client
            forwardedParams["_meta"] = meta
        }
        forwarded["params"] = forwardedParams

        guard reachApp() else {
            return toolError(id, "Turbo MLX did not open, or its agents are off: in Turbo MLX, Settings › Agents turns them on. Try again once it is open.")
        }
        let wait = (arguments["wait_seconds"] as? NSNumber)?.doubleValue ?? 0
        guard var answer = try? forward(forwarded, timeout: min(max(wait, 0), 300) + 60) else {
            return toolError(id, "Turbo MLX closed before answering; ask again and it opens.")
        }
        if var result = answer["result"] as? JSON, result["isError"] as? Bool != true,
           var content = result["content"] as? [JSON], let text = content.first?["text"] as? String,
           var body = (try? JSONSerialization.jsonObject(with: Data(text.utf8))) as? JSON {
            if let saveTo, let jobs = body["jobs"] as? [JSON] {
                let ids = jobs.compactMap { $0["job_id"] as? String }
                lock.withLock {
                    for (index, job) in ids.enumerated() { destinations[job] = numbered(saveTo, index: index, of: ids.count) }
                }
            }
            if tool == "get_job", body["status"] as? String == "done", let job = body["job_id"] as? String,
               let destination = lock.withLock({ destinations[job] }) {
                do {
                    body["saved_to"] = try save(job, from: body["path"] as? String, to: destination).path
                    lock.withLock { destinations[job] = nil }
                } catch {
                    body["save_error"] = "\(error)"
                }
                if let data = try? JSONSerialization.data(withJSONObject: body, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]) {
                    content[0]["text"] = String(decoding: data, as: UTF8.self)
                    result["content"] = content
                    answer["result"] = result
                }
            }
        }
        write(answer)
    }

    // MARK: Files

    struct Problem: Error, CustomStringConvertible {
        let description: String
    }

    /// A path as the agent gave it: from its home with ~, from its working folder when relative.
    private func resolve(_ path: String) -> URL {
        let expanded = (path as NSString).expandingTildeInPath
        return expanded.hasPrefix("/") ? URL(fileURLWithPath: expanded)
            : URL(fileURLWithPath: expanded, relativeTo: workingDirectory).absoluteURL.standardizedFileURL
    }

    /// The most the pictures of one request may weigh together, as the app takes it (`MCPServer.largestRequest`).
    private static let largestPictures = 100 << 20

    /// A picture given by its path goes to the app as its bytes, in base 64: the app's sandbox
    /// could not read it. Nil for a job_id, or a result's number ("3", "#3"), which are left for the app.
    private func picture(_ given: Any?, key: String, room: inout Int) throws -> String? {
        guard let value = given as? String, !value.isEmpty, UUID(uuidString: value) == nil,
              value.range(of: "^\\s*#?[0-9]+\\s*$", options: .regularExpression) == nil else { return nil }
        let url = resolve(value)
        // A clip stands for its first frame, which only a clip of the app's own gives (by its job_id).
        guard !["mp4", "mov", "m4v"].contains(url.pathExtension.lowercased()) else {
            throw Problem(description: "\(key): give a picture; for a clip Turbo MLX made, its number or job_id.")
        }
        guard FileManager.default.isReadableFile(atPath: url.path) else {
            throw Problem(description: "\(key): there is no file at \(url.path).")
        }
        guard let size = (try? FileManager.default.attributesOfItem(atPath: url.path))?[.size] as? NSNumber,
              size.intValue <= Self.largestPictures else {
            throw Problem(description: "\(key): \(url.lastPathComponent) is larger than 100 MB.")
        }
        guard size.intValue <= room else {
            throw Problem(description: "\(key): the pictures are larger than 100 MB together.")
        }
        room -= size.intValue
        guard let data = try? Data(contentsOf: url) else { throw Problem(description: "\(key): \(url.path) could not be read.") }
        return data.base64EncodedString()
    }

    /// The file the nth of `count` results goes to: inside a folder under the app's name, or the
    /// file named, numbered from the second on.
    private func numbered(_ target: URL, index: Int, of count: Int) -> URL {
        guard !target.hasDirectoryPath, count > 1, index > 0 else { return target }
        let base = target.deletingPathExtension().lastPathComponent
        let named = target.deletingLastPathComponent().appending(path: "\(base)-\(index + 1)")
        return target.pathExtension.isEmpty ? named : named.appendingPathExtension(target.pathExtension)
    }

    /// Copies a finished job's file, fetched from the app, to where the agent asked.
    private func save(_ job: String, from path: String?, to target: URL) throws -> URL {
        guard let server = lock.withLock({ server }) ?? discover(),
              let data = try? request(server, path: "/files/\(job)", method: "GET", timeout: 120) else {
            throw Problem(description: "the file could not be fetched from Turbo MLX")
        }
        let fileName = path.map { URL(fileURLWithPath: $0).lastPathComponent } ?? job
        var destination = target.hasDirectoryPath ? target.appending(path: fileName) : target
        if destination.pathExtension.isEmpty, case let ext = URL(fileURLWithPath: fileName).pathExtension, !ext.isEmpty {
            destination.appendPathExtension(ext)
        }
        do {
            try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: destination, options: .atomic)
        } catch {
            throw Problem(description: "\(destination.path) could not be written: \(error.localizedDescription)")
        }
        return destination
    }
}

setvbuf(stdout, nil, _IONBF, 0)
signal(SIGPIPE, SIG_IGN)
let bridge = Bridge()
// Each request on its own thread: one waiting for a job (get_job) holds up no other.
let requests = DispatchQueue(label: "turbo-mlx-mcp", attributes: .concurrent)
while let line = readLine(strippingNewline: true) {
    guard !line.trimmingCharacters(in: .whitespaces).isEmpty else { continue }
    guard let parsed = try? JSONSerialization.jsonObject(with: Data(line.utf8)) else {
        bridge.write(["jsonrpc": "2.0", "id": NSNull(), "error": ["code": -32700, "message": "Parse error"]])
        continue
    }
    let messages = (parsed as? [Any] ?? [parsed]).compactMap { $0 as? JSON }
    for message in messages {
        nonisolated(unsafe) let message = message
        requests.async { bridge.handle(message) }
    }
}
// The agent has gone, and nobody is left to read an answer.
exit(0)
