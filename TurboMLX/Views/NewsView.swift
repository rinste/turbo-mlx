import SwiftUI
import WebKit

/// The What's New window: the page of `NewsBoard`, and under it whether it opens at startup.
struct NewsView: View {
    @Environment(NewsBoard.self) private var news
    @Environment(\.dismissWindow) private var dismissWindow

    var body: some View {
        @Bindable var news = news
        VStack(spacing: 0) {
            page
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Color(nsColor: .textBackgroundColor))
            Divider()
            HStack {
                Toggle("Show at startup", isOn: $news.showsAtLaunch)
                    .toggleStyle(.checkbox)
                    .help("The window also opens once after each update, whatever this says")
                Spacer()
                Button("Close", action: close)
                    .keyboardShortcut(.defaultAction)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 14)
        }
        .background {
            // Esc closes it too; a button has one shortcut only.
            Button("Close", action: close)
                .keyboardShortcut(.cancelAction)
                .opacity(0)
                .accessibilityHidden(true)
        }
        .task { await news.refresh() }
        .onChange(of: news.content, initial: true) {
            if case .page = news.content { news.markSeen() }
        }
    }

    @ViewBuilder
    private var page: some View {
        switch news.content {
        case .loading:
            ProgressView()
        case .page(let html):
            NewsPage(html: html)
        case .nothing:
            ContentUnavailableView("No News", systemImage: "newspaper", description: Text("There is nothing new to tell right now."))
        case .failed(let why):
            ContentUnavailableView {
                Label("News Unavailable", systemImage: "wifi.exclamationmark")
            } description: {
                Text(why)
            } actions: {
                Button("Try Again") { Task { await news.load() } }
            }
        }
    }

    private func close() {
        dismissWindow(id: WindowID.news)
    }
}

/// The page itself, shown and nothing more: no scripts, nothing kept on disk, and its links open in
/// the browser.
private struct NewsPage: NSViewRepresentable {
    let html: String

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> WKWebView {
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        configuration.defaultWebpagePreferences.allowsContentJavaScript = false
        let view = WKWebView(frame: .zero, configuration: configuration)
        view.navigationDelegate = context.coordinator
        // Until the page is there the view is white, in dark mode too.
        view.alphaValue = 0
        return view
    }

    func updateNSView(_ view: WKWebView, context: Context) {
        guard context.coordinator.html != html else { return }
        context.coordinator.html = html
        view.loadHTMLString(html, baseURL: NewsBoard.page)
    }

    final class Coordinator: NSObject, WKNavigationDelegate {
        var html: String?

        func webView(_ webView: WKWebView, didCommit navigation: WKNavigation!) {
            webView.alphaValue = 1
        }

        func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction) async -> WKNavigationActionPolicy {
            guard let url = action.request.url else { return .cancel }
            let isThisPage = url.absoluteString.prefix { $0 != "#" } == NewsBoard.page.absoluteString
            switch action.navigationType {
            case .other:
                // The page being shown; not a redirect, nor a file dropped on it.
                return isThisPage ? .allow : .cancel
            case .linkActivated:
                if isThisPage { return .allow }
                if ["https", "http", "mailto"].contains(url.scheme?.lowercased()) { NSWorkspace.shared.open(url) }
                return .cancel
            default:
                // Reload, in the context menu, would show the file's source as GitHub serves it.
                return .cancel
            }
        }
    }
}
