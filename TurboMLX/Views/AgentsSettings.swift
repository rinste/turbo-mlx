#if !SEALED
import AppKit
import SwiftUI

/// Settings › Agents: the assistants that may use the app through its MCP server (`MCPServer`),
/// each switched on in its own configuration file (`MCPClients`), and agents set up by hand.
struct AgentsSettings: View {
    @Environment(AppModel.self) private var app
    /// Each assistant: whether it is on this Mac, and the command its entry starts, if it has one.
    @State private var rows: [(client: MCPClients.Client, detected: Bool, command: String?)] = []
    @State private var notes: [String: (text: String, problem: Bool)] = [:]
    @State private var others = MCPClients.othersAllowed

    var body: some View {
        let server = app.mcp
        Form {
            Section {
                ForEach(rows, id: \.client.id) { row in
                    Toggle(isOn: Binding(get: { row.command != nil }, set: { flip(row.client, on: $0) })) {
                        Text(row.client.label)
                        if let note = notes[row.client.id] {
                            Text(note.text).foregroundStyle(note.problem ? Color.red : Color.secondary)
                        } else if let command = row.command, command != MCPClients.command {
                            Text("Set up for another copy of Turbo MLX: turn it off and on to use this one.")
                        } else if !row.detected {
                            Text("Not installed")
                        }
                    }
                    .disabled(!row.detected && row.command == nil)
                }
                Toggle(isOn: $others) {
                    Text("Other agents")
                    Text("Any MCP client, set up by hand to start this command")
                }
                if others {
                    LabeledContent("Command") {
                        HStack {
                            Text(MCPClients.command)
                                .lineLimit(1)
                                .truncationMode(.head)
                                .foregroundStyle(.secondary)
                                .textSelection(.enabled)
                            Button("Copy") {
                                NSPasteboard.general.clearContents()
                                NSPasteboard.general.setString(MCPClients.command, forType: .string)
                            }
                        }
                    }
                }
            } header: {
                HStack {
                    Text("MCP Server")
                    Spacer()
                    if server.isRunning {
                        Label("Running", systemImage: "circle.fill").foregroundStyle(.green)
                    } else {
                        Label("Off", systemImage: "circle.fill").foregroundStyle(.secondary)
                    }
                }
                .font(.callout)
            } footer: {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Let Claude, Codex or your editor’s assistant make images, clips, songs and sounds with the models you downloaded, and get the files. What an agent queues runs after your own generations and shows in the history. The server runs inside the app, on this Mac only, while an agent is connected; agents list it as “\(MCPServer.name)”.")
                    if let problem = server.problem {
                        Text("The server could not start: \(problem)").foregroundStyle(.red)
                    }
                }
                .foregroundStyle(.secondary)
            }
            if let turbo = Self.turboLink {
                Section {
                    LabeledContent("turbo") {
                        HStack {
                            Text(turbo)
                                .lineLimit(1)
                                .truncationMode(.middle)
                                .foregroundStyle(.secondary)
                                .textSelection(.enabled)
                            Button("Copy") {
                                NSPasteboard.general.clearContents()
                                NSPasteboard.general.setString(turbo, forType: .string)
                            }
                        }
                    }
                } header: {
                    Text("Command Line").font(.callout)
                } footer: {
                    Text("Makes the same things from the Terminal, a script or an agent that works there, with the models you downloaded and also when the app is closed; the files go where you say, not in the history. Paste this in the Terminal once to add it, then type “turbo help”.")
                        .foregroundStyle(.secondary)
                }
            }
        }
        .formStyle(.grouped)
        .onAppear(perform: reload)
        .onChange(of: others) {
            MCPClients.othersAllowed = others
            app.mcp.update(for: app)
        }
    }

    /// What puts the command-line tool of this copy of the app on the PATH (`turbo link`), as the Terminal takes it.
    private static var turboLink: String? {
        let tool = Bundle.main.bundleURL.appending(path: "Contents/MacOS/turbo").path(percentEncoded: false)
        guard FileManager.default.isExecutableFile(atPath: tool) else { return nil }
        return "'\(tool.replacingOccurrences(of: "'", with: "'\\''"))' link"
    }

    private func reload() {
        let home = MCPClients.home
        rows = MCPClients.all.map { ($0, $0.detect(home), MCPClients.entryCommand($0)) }
    }

    private func flip(_ client: MCPClients.Client, on: Bool) {
        do {
            if on {
                try MCPClients.connect(client)
                notes[client.id] = ("Connected. \(client.restartNote)", false)
            } else {
                try MCPClients.disconnect(client)
                notes[client.id] = nil
            }
        } catch {
            notes[client.id] = (error.localizedDescription, true)
        }
        reload()
        app.mcp.update(for: app)
    }
}
#endif
