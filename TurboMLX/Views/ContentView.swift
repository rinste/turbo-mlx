import SwiftUI

struct ContentView: View {
    @Environment(AppModel.self) private var app
    @Environment(NewsBoard.self) private var news
    @Environment(\.openWindow) private var openWindow
    @Environment(\.dismissWindow) private var dismissWindow

    var body: some View {
        NavigationSplitView {
            ControlPanel()
                .navigationSplitViewColumnWidth(min: 360, ideal: 470, max: 600)
        } detail: {
            OutputPanel()
        }
        .navigationTitle("Turbo MLX")
        // The name stays the window's (Window menu, Mission Control) but not in the toolbar.
        .toolbar(removing: .title)
        .task {
            if await news.opensAtLaunch() { openWindow(id: WindowID.news) }
        }
        // Closing this window quits the app, unless another is open: the news opened by themselves.
        .onDisappear { dismissWindow(id: WindowID.news) }
        .alert(
            app.alert?.title ?? "",
            isPresented: Binding(get: { app.alert != nil }, set: { if !$0 { app.alert = nil } }),
            presenting: app.alert
        ) { alert in
            if alert.offersLog {
                Button("Open Log") { openWindow(id: WindowID.log) }
            }
            Button("OK", role: .cancel) {}
        } message: { alert in
            Text(alert.message)
        }
    }
}
