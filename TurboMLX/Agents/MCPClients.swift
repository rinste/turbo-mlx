#if !SEALED
import Foundation

/// The assistants Settings › Agents connects, each through its own configuration file: an entry
/// named `turbo-mlx` that starts `turbo-mlx-mcp`, inside this app. A file is copied into the app's
/// folder before every change (`Agent files`), and one that does not read is not touched. The
/// sandbox lets the app into these files alone, not the folders around them, which also hold the
/// assistants' sign-ins (temporary exceptions in TurboMLX.entitlements).
enum MCPClients {
    static let entryName = MCPServer.name

    struct Client: Identifiable {
        let id: String
        let label: String
        /// Codex keeps its servers in TOML, the others in JSON under `mcpServers`.
        let toml: Bool
        let path: (URL) -> URL
        let detect: (URL) -> Bool
        let restartNote: String
    }

    /// Whose files: this user's, or `TURBO_MLX_MCP_HOME` (tests).
    static var home: URL {
        ProcessInfo.processInfo.environment["TURBO_MLX_MCP_HOME"].map { URL(fileURLWithPath: $0, isDirectory: true) }
            ?? ModelFolder.realHome
    }

    private static func exists(_ url: URL) -> Bool { FileManager.default.fileExists(atPath: url.path) }

    private static func app(_ name: String, _ home: URL) -> Bool {
        exists(URL(fileURLWithPath: "/Applications").appending(path: name)) || exists(home.appending(path: "Applications/\(name)"))
    }

    static let all: [Client] = [
        Client(id: "claude-desktop", label: "Claude Desktop", toml: false,
               path: { $0.appending(path: "Library/Application Support/Claude/claude_desktop_config.json") },
               detect: { app("Claude.app", $0) }, restartNote: "Quit and reopen Claude."),
        Client(id: "claude-code", label: "Claude Code", toml: false, path: { $0.appending(path: ".claude.json") },
               detect: { exists($0.appending(path: ".claude.json")) },
               restartNote: "Start a new Claude Code session, or reconnect the server with /mcp."),
        Client(id: "codex", label: "Codex", toml: true, path: { $0.appending(path: ".codex/config.toml") },
               detect: { app("Codex.app", $0) || exists($0.appending(path: ".codex/config.toml")) }, restartNote: "Restart Codex."),
        Client(id: "cursor", label: "Cursor", toml: false, path: { $0.appending(path: ".cursor/mcp.json") },
               detect: { app("Cursor.app", $0) }, restartNote: "Cursor picks it up when it starts again."),
        Client(id: "windsurf", label: "Windsurf", toml: false, path: { $0.appending(path: ".codeium/windsurf/mcp_config.json") },
               detect: { app("Windsurf.app", $0) }, restartNote: "Restart Windsurf."),
        Client(id: "gemini-cli", label: "Gemini CLI", toml: false, path: { $0.appending(path: ".gemini/settings.json") },
               detect: { exists($0.appending(path: ".gemini/settings.json")) }, restartNote: "Restart Gemini CLI."),
    ]

    /// What the assistants start: `turbo-mlx-mcp`, beside the app's own executable.
    static var command: String {
        Bundle.main.bundleURL.appending(path: "Contents/MacOS/turbo-mlx-mcp").path
    }

    // MARK: Other agents

    private static let othersKey = "mcpOtherAgents"

    /// The server also runs for agents set up by hand with `command` (Settings › Agents › Other agents).
    static var othersAllowed: Bool {
        get { UserDefaults.standard.bool(forKey: othersKey) }
        set { UserDefaults.standard.set(newValue, forKey: othersKey) }
    }

    // MARK: Reading

    /// The command the assistant's entry starts, nil without one.
    static func entryCommand(_ client: Client) -> String? {
        let file = client.path(home)
        if client.toml {
            guard let text = try? String(contentsOf: file, encoding: .utf8) else { return nil }
            let lines = table(text).split(separator: "\n")
            guard !lines.isEmpty else { return nil }
            let line = lines.first { $0.trimmingCharacters(in: .whitespaces).hasPrefix("command") } ?? ""
            guard let start = line.firstIndex(of: "\""), let end = line.lastIndex(of: "\""), start < end else { return "" }
            return String(line[line.index(after: start)..<end]).replacingOccurrences(of: "\\\\", with: "\\")
        }
        guard let entry = ((try? readJSON(file))?["mcpServers"] as? [String: Any])?[entryName] as? [String: Any] else { return nil }
        return entry["command"] as? String ?? ""
    }

    static func isConnected(_ client: Client) -> Bool { entryCommand(client) != nil }

    static var anyConnected: Bool { all.contains(where: isConnected) }

    struct Unreadable: LocalizedError {
        let file: URL
        var errorDescription: String? { "\(file.lastPathComponent) does not read as JSON, so it was left as it is." }
    }

    private static func readJSON(_ file: URL) throws -> [String: Any] {
        guard let data = try? Data(contentsOf: file),
              !(String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        else { return [:] }
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { throw Unreadable(file: file) }
        return object
    }

    // MARK: Writing

    /// Puts the app's entry in the assistant's file, or brings it to this copy of the app.
    static func connect(_ client: Client) throws {
        let file = client.path(home)
        if client.toml {
            let text = exists(file) ? (try? String(contentsOf: file, encoding: .utf8)) ?? "" : ""
            let base = strip(text).trimmingCharacters(in: .whitespacesAndNewlines)
            let block = "[mcp_servers.\(entryName)]\ncommand = \(quoted(command))\nargs = []\n"
            try write(Data(((base.isEmpty ? "" : base + "\n\n") + block).utf8), to: file, client: client)
            return
        }
        var config = try readJSON(file)
        var servers = config["mcpServers"] as? [String: Any] ?? [:]
        servers[entryName] = ["command": command, "args": [String]()] as [String: Any]
        config["mcpServers"] = servers
        try writeJSON(config, to: file, client: client)
    }

    /// Takes the app's entry out of the assistant's file.
    static func disconnect(_ client: Client) throws {
        let file = client.path(home)
        guard exists(file) else { return }
        if client.toml {
            let text = (try? String(contentsOf: file, encoding: .utf8)) ?? ""
            let stripped = strip(text)
            guard stripped != text else { return }
            try write(Data((stripped.trimmingCharacters(in: .whitespacesAndNewlines) + "\n").utf8), to: file, client: client)
            return
        }
        var config = try readJSON(file)
        guard var servers = config["mcpServers"] as? [String: Any], servers[entryName] != nil else { return }
        servers[entryName] = nil
        // An "mcpServers" left empty goes too: most often it was the app's to begin with.
        config["mcpServers"] = servers.isEmpty ? nil : servers
        try writeJSON(config, to: file, client: client)
    }

    private static func writeJSON(_ object: [String: Any], to file: URL, client: Client) throws {
        let data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .withoutEscapingSlashes, .sortedKeys])
        try write(data + Data("\n".utf8), to: file, client: client)
    }

    /// Writes `data` over `file` in one go: written in the app's own temporary folder, then moved
    /// over it (the sandbox lets the app into the file, not the folder around it), with the file's
    /// permissions. The file as it was is kept in the app's folder first.
    private static func write(_ data: Data, to file: URL, client: Client) throws {
        let fileManager = FileManager.default
        if exists(file) {
            let backups = BackendController.supportDirectory.appending(path: "Agent files", directoryHint: .isDirectory)
            try? fileManager.createDirectory(at: backups, withIntermediateDirectories: true)
            let backup = backups.appending(path: "\(client.id) \(file.lastPathComponent).bak")
            try? fileManager.removeItem(at: backup)
            try? fileManager.copyItem(at: file, to: backup)
        } else {
            try fileManager.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        }
        let permissions = (try? fileManager.attributesOfItem(atPath: file.path))?[.posixPermissions] as? NSNumber
        let temporary = fileManager.temporaryDirectory.appending(path: "turbo-mlx-\(UUID().uuidString)")
        try data.write(to: temporary)
        if let permissions { try? fileManager.setAttributes([.posixPermissions: permissions], ofItemAtPath: temporary.path) }
        if rename(temporary.path, file.path) != 0 {
            // Another volume: written in place.
            try? fileManager.removeItem(at: temporary)
            try data.write(to: file)
        }
    }

    private static func quoted(_ text: String) -> String {
        "\"" + text.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"") + "\""
    }

    /// A TOML file without the app's tables.
    private static func strip(_ text: String) -> String {
        var kept: [Substring] = []
        var skipping = false
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("[") { skipping = isOurs(trimmed) }
            if !skipping { kept.append(line) }
        }
        return kept.joined(separator: "\n").replacingOccurrences(of: "\n{3,}", with: "\n\n", options: .regularExpression)
    }

    /// The lines of the app's table in a TOML file.
    private static func table(_ text: String) -> String {
        var lines: [Substring] = []
        var inside = false
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("[") { inside = trimmed == "[mcp_servers.\(entryName)]" }
            if inside { lines.append(line) }
        }
        return lines.joined(separator: "\n")
    }

    /// `[mcp_servers.turbo-mlx]` and its subtables (`[mcp_servers.turbo-mlx.env]`).
    private static func isOurs(_ header: String) -> Bool {
        header == "[mcp_servers.\(entryName)]" || header.hasPrefix("[mcp_servers.\(entryName).")
    }
}
#endif
