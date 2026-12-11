import Foundation
import Observation

/// What the What's New window shows: `news/index.html` of the repository, read from GitHub's main
/// branch, so that editing that file changes what every copy of the app shows, with no release.
/// The window opens at launch while *Show at startup* is on, and at the first launch of each new
/// build even when it is off.
@Observable
final class NewsBoard {
    enum Content: Equatable {
        case loading
        case page(String)
        /// The file is empty or missing: there is nothing to say.
        case nothing
        case failed(String)
    }

    /// `TURBO_MLX_NEWS` reads another page, to see one before it is pushed.
    static let page = ProcessInfo.processInfo.environment["TURBO_MLX_NEWS"].flatMap(URL.init(string:))
        ?? URL(string: "https://raw.githubusercontent.com/rinste/turbo-mlx/main/news/index.html")!

    private enum Keys {
        static let showsAtLaunch = "news.showsAtLaunch"
        static let seenBuild = "news.seenBuild"
    }

    private(set) var content = Content.loading

    var showsAtLaunch = UserDefaults.standard.object(forKey: Keys.showsAtLaunch) as? Bool ?? true {
        didSet { UserDefaults.standard.set(showsAtLaunch, forKey: Keys.showsAtLaunch) }
    }

    @ObservationIgnored private var launched = false
    @ObservationIgnored private var isLoading = false
    @ObservationIgnored private var loadedAt: Date?

    private static let build = Bundle.main.infoDictionary?["CFBundleVersion"] as? String

    /// Whether the window opens by itself, asked once per launch. The page is read first: offline
    /// the window stays shut, and the news of an update wait for the next launch.
    func opensAtLaunch() async -> Bool {
        guard !launched else { return false }
        launched = true
        guard showsAtLaunch || UserDefaults.standard.string(forKey: Keys.seenBuild) != Self.build else { return false }
        await load()
        if case .page = content { return true }
        return false
    }

    /// The page is on screen: this build's news no longer open the window by themselves.
    func markSeen() {
        UserDefaults.standard.set(Self.build, forKey: Keys.seenBuild)
    }

    /// Reads the page again, unless it was read a moment ago.
    func refresh() async {
        if let loadedAt, Date.now.timeIntervalSince(loadedAt) < 60 { return }
        await load()
    }

    /// Reads the page. A page already there stays when reading it again fails.
    func load() async {
        guard !isLoading else { return }
        isLoading = true
        defer { isLoading = false }
        if case .page = content {} else { content = .loading }
        do {
            let request = URLRequest(url: Self.page, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 10)
            let (data, response) = try await URLSession.shared.data(for: request)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 200
            guard status == 200 || status == 404 else { return fail("GitHub answered with error \(status).") }
            let html = status == 404 ? "" : String(decoding: data, as: UTF8.self)
            content = html.allSatisfy(\.isWhitespace) ? .nothing : .page(html)
            loadedAt = .now
        } catch {
            // Closing the window while it loads stops the request: not a failure to show.
            guard !Task.isCancelled else { return }
            fail(error.localizedDescription)
        }
    }

    private func fail(_ why: String) {
        if case .page = content { return }
        content = .failed(why)
    }
}
