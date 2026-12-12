import SwiftUI

/// LM Studio writes the prompt from what the blocks say, with the language model chosen in the
/// menu beside: the reply takes the blocks' place as it comes, ⌘Z brings them back.
struct PromptWriterButton: View {
    @Environment(AppModel.self) private var app
    @Environment(\.undoManager) private var undoManager
    @Environment(\.openSettings) private var openSettings

    var body: some View {
        let writer = app.promptWriter
        let apps = LocalAppCatalog.shared
        Group {
            if writer.isWriting {
                Button {
                    writer.stop()
                } label: {
                    Label("Stop", systemImage: "stop.circle")
                }
                .buttonStyle(.borderless)
                .help("Stop LM Studio: what it wrote so far stays, and ⌘Z brings the blocks back.")
            } else {
                Menu {
                    if !apps.textModels.isEmpty {
                        Picker("Writes with", selection: Binding(get: { writer.writer?.key ?? "" }, set: { writer.modelKey = $0 })) {
                            ForEach(apps.textModels) { model in
                                Text(model.name).tag(model.key)
                            }
                        }
                        .pickerStyle(.inline)
                        Divider()
                    }
                    if !apps.isReachable(.lmStudio) {
                        Text("LM Studio isn’t running")
                    }
                    Button("LM Studio Settings…") { SettingsTab.open(.apps, with: openSettings) }
                } label: {
                    Label("Write", systemImage: "wand.and.sparkles")
                } primaryAction: {
                    write()
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
                // A picture's description is going into the prompt.
                .disabled(app.describing != nil)
                .help(help)
            }
        }
        .labelStyle(.titleAndIcon)
        .textCase(nil)
    }

    private var help: String {
        let name = app.promptWriter.writer.map { " (\($0.name))" } ?? ""
        return "LM Studio\(name) writes the prompt from what the blocks say, for the model chosen below; ⌘Z brings the blocks back. The menu chooses the language model."
    }

    private func write() {
        guard !app.settings.trimmedPrompt.isEmpty else {
            app.alert = AppAlert(title: "Nothing to write from",
                                 message: "Write the idea in the prompt first, a few words are enough: LM Studio writes the whole prompt from it.")
            return
        }
        app.promptWriter.write(in: app, undoManager: undoManager)
    }
}
