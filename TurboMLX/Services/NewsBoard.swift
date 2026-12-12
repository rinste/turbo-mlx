import Foundation
import Observation

/// What the What's New window shows: `news/index.html` of the repository, read from GitHub's main
/// branch, so that editing that file changes what every copy of the app shows, with no release.
/// The window opens by itself once after each update, and from the menu at any time.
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
        static let seenBuild = "news.seenBuild"
        /// Sparkle's, there since a copy's first launch: it tells an update from 1.11 or earlier,
        /// which had no news, from a new copy.
        static let lastUpdateCheck = "SULastCheckTime"
    }

    private(set) var content = Content.loading

    /// This copy has never run on this Mac: there is no update to tell about. Read before Sparkle
    /// starts (AppDelegate makes this object first).
    @ObservationIgnored private let isNewCopy = UserDefaults.standard.string(forKey: Keys.seenBuild) == nil
        && UserDefaults.standard.object(forKey: Keys.lastUpdateCheck) == nil
    @ObservationIgnored private var launched = false
    @ObservationIgnored private var isLoading = false
    @ObservationIgnored private var loadedAt: Date?

    private static let build = Bundle.main.infoDictionary?["CFBundleVersion"] as? String
    private static let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String

    /// The page's title names a version newer than this one ("What’s new in Turbo MLX 1.12"): there
    /// is an update to offer. A message whose title names none is only a message.
    var announcesUpdate: Bool {
        guard case .page(let html) = content, let version = Self.version,
              let title = html.replacing(/(?s)<!--.*?-->/, with: "").firstMatch(of: /<h1[^>]*>[^<]*Turbo MLX (\d+(?:\.\d+)+)/)
        else { return false }
        return String(title.1).compare(version, options: .numeric) == .orderedDescending
    }

    /// Whether the window opens by itself, asked once per launch: after an update, until its news
    /// have been seen. The page is read first: offline the window stays shut, and the news wait for
    /// the next launch.
    func opensAtLaunch() async -> Bool {
        guard !launched else { return false }
        launched = true
        if isNewCopy { markSeen() }
        guard UserDefaults.standard.string(forKey: Keys.seenBuild) != Self.build else { return false }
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
