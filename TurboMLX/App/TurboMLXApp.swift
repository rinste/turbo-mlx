import AppKit
import SwiftUI

enum WindowID {
    static let main = "main"
    static let log = "log"
    static let acknowledgements = "acknowledgements"
    static let news = "news"
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    /// Before the model, which starts Sparkle (`NewsBoard.isNewCopy`).
    let news = NewsBoard()
    let model = AppModel()

    func applicationWillFinishLaunching(_ notification: Notification) {
        // Writing to a worker that just died must fail with an error, not kill the app.
        signal(SIGPIPE, SIG_IGN)
        // Before the windows open, so none shows in the other appearance first.
        AppAppearance.current.apply()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        let downloading = !model.downloads.active.isEmpty
        guard model.isBusy || downloading else { return .terminateNow }
        let alert = NSAlert()
        alert.messageText = "Quit Turbo MLX?"
        let family = model.activeJob?.model.family
        let media = family?.media ?? .image
        let noun = media == .audio && family?.isSong == false ? "sound" : media.noun
        alert.informativeText = model.isBusy
            ? (media == .video ? "A clip is being generated and will be stopped." : "A\(media == .image ? "n" : "") \(noun) is being generated and will be stopped.")
            : "A download is in progress. It will resume where it left off next time you open the app."
        alert.addButton(withTitle: "Quit")
        alert.addButton(withTitle: "Cancel")
        return alert.runModal() == .alertFirstButtonReturn ? .terminateNow : .terminateCancel
    }

    func applicationWillTerminate(_ notification: Notification) {
        model.shutdown()
    }
}

@main
struct TurboMLXApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate

    var body: some Scene {
        Window("Turbo MLX", id: WindowID.main) {
            ContentView()
                .environment(delegate.model)
                .environment(delegate.news)
                .frame(minWidth: 980, minHeight: 660)
                .task { await delegate.model.start() }
        }
        .defaultSize(width: 1320, height: 860)
        .commands {
            GenerationCommands(model: delegate.model)
            ZoomCommands()
        }

        Window("Engine Log", id: WindowID.log) {
            LogView()
                .environment(delegate.model)
                .frame(minWidth: 480, minHeight: 280)
        }
        .defaultSize(width: 780, height: 480)
        .keyboardShortcut("l", modifiers: [.command, .option])

        Window("Acknowledgements", id: WindowID.acknowledgements) {
            AcknowledgementsView()
                .frame(minWidth: 480, minHeight: 320)
        }
        .defaultSize(width: 640, height: 640)

        // Opened by ContentView after an update, when NewsBoard says so: never restored by macOS.
        Window("What’s New", id: WindowID.news) {
            NewsView()
                .environment(delegate.model)
                .environment(delegate.news)
                .frame(minWidth: 480, minHeight: 360)
        }
        .defaultSize(width: 640, height: 600)
        .defaultPosition(.center)
        .defaultLaunchBehavior(.suppressed)
        .restorationBehavior(.disabled)

        Settings {
            SettingsView()
                .environment(delegate.model)
        }
    }
}

private struct GenerationCommands: Commands {
    let model: AppModel
    @Environment(\.openWindow) private var openWindow

    var body: some Commands {
        CommandGroup(after: .appInfo) {
            Button("What’s New…") { openWindow(id: WindowID.news) }
        }
        #if !SEALED
        CommandGroup(after: .appInfo) {
            Button("Check for Updates…") { model.updater.checkForUpdates() }
                .disabled(!model.updater.canCheckForUpdates)
        }
        #endif
        CommandGroup(replacing: .newItem) {}

        CommandMenu("Generate") {
            Button(model.isBusy ? "Add to Queue" : "Generate") { model.generate() }
                .keyboardShortcut(.return, modifiers: .command)
                .disabled(model.blocker != nil)
            Button("Stop") {
                if let job = model.activeJob { model.cancel(job) }
            }
            .keyboardShortcut(".", modifiers: .command)
            .disabled(model.activeJob == nil)
            Button("Clear Queue") { model.cancelAll() }
                .disabled(!model.isBusy)

            Divider()

            let item = model.displayedItem
            Button("Copy \(item?.title ?? MediaKind.image.title)") {
                if let item { NSPasteboard.general.copyItem(item, at: model.url(for: item)) }
            }
            .keyboardShortcut("c", modifiers: [.command, .shift])
            .disabled(item == nil)
            Button("Show in Finder") {
                if let item { NSWorkspace.shared.activateFileViewerSelecting([model.url(for: item)]) }
            }
            .disabled(item == nil)
            // Safari's and Preview's shortcut for a bookmark.
            Button(item?.isFavorite == true ? "Remove from Favorites" : "Add to Favorites") {
                if let item { model.toggleFavorite(item) }
            }
            .keyboardShortcut("d", modifiers: .command)
            .disabled(item == nil)

            Divider()

            // As in the strip, by date or in the custom order: left, right, the queue last. Each loads
            // its settings.
            Button("Previous Image") { model.moveSelection(by: 1) }
                .keyboardShortcut("[", modifiers: .command)
                .disabled(model.history.items.isEmpty && !model.isBusy)
            Button("Next Image") { model.moveSelection(by: -1) }
                .keyboardShortcut("]", modifiers: .command)
                .disabled(model.history.items.isEmpty && !model.isBusy)
        }
    }
}

/// View menu, with Preview's shortcuts, and the comparison of an image with the picture it was
/// made from.
private struct ZoomCommands: Commands {
    @FocusedValue(\.imageZoom) private var zoom
    @FocusedBinding(\.imageComparison) private var isComparing

    var body: some Commands {
        CommandGroup(after: .toolbar) {
            Button("Actual Size") { zoom?.zoom(to: 1) }
                .keyboardShortcut("0")
                .disabled(zoom == nil)
            Button("Zoom to Fit") { zoom?.zoomToFit() }
                .keyboardShortcut("9")
                .disabled(zoom?.isZoomedIn != true)
            Button("Zoom In") { zoom?.zoomIn() }
                .keyboardShortcut("+")
                .disabled(zoom?.canZoomIn != true)
            Button("Zoom Out") { zoom?.zoomOut() }
                .keyboardShortcut("-")
                .disabled(zoom?.isZoomedIn != true)

            Divider()

            // An edit or an upscale, with the picture it came from.
            Toggle("Compare with Original", isOn: Binding(get: { isComparing == true }, set: { isComparing = $0 }))
                .keyboardShortcut("c", modifiers: [.command, .option])
                .disabled(isComparing == nil)
        }
    }
}
