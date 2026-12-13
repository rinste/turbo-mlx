import Foundation

/// What the What's New sheet says: the news of a version, written here and shipped inside the app.
/// The sheet opens by itself once, at the first launch after an update that brings news (`areDue`);
/// Turbo MLX › What's New… opens it at any time.
///
/// At each release: the version going out in `version`, and what is new in it in `items`, a few of
/// them, a line or two each, naming only what can be done from the app's windows; in `earlier`, the
/// release before, or nil: all of it together fits the main window at its smallest. A release that
/// leaves them as they were opens no sheet to those who have seen them; scripts/release.sh says so
/// before it builds.
enum News {
    struct Item {
        /// An SF Symbol, of those macOS 15 has.
        let symbol: String
        let title: String
        let text: String
    }

    static let version = "1.13"

    static let items = [
        Item(symbol: "timer", title: "LTX-2.5 picks the length of the clip",
             text: "Duration from the prompt now works. If you already have LTX-2.5, it needs one small download first."),
    ]

    /// The release before, told again under this one's when that one brought much more.
    static let earlier: (version: String, items: [Item])? = ("1.12", [
        Item(symbol: "point.3.connected.trianglepath.dotted", title: "AI assistants can use the app",
             text: "Turn on Claude, Codex, Cursor, Windsurf or Gemini CLI in Settings › Agents, and ask for images, clips, songs or 3D objects."),
        Item(symbol: "textformat", title: "Ideogram 4.6",
             text: "Posters, logos and signs with exact lettering, and precise edits."),
        Item(symbol: "app.connected.to.app.below.fill", title: "LM Studio and Draw Things",
             text: "One writes your prompts, the other makes images: Settings › Apps."),
        Item(symbol: "photo.on.rectangle.angled", title: "Start from a picture",
             text: "A new image can keep the layout and colors of a Starting Image."),
        Item(symbol: "text.below.photo", title: "A prompt from a picture",
             text: "Describe writes the prompt that would make that picture again."),
        Item(symbol: "square.stack.3d.up", title: "Up to three LoRAs together",
             text: "A person and a style for instance, each with its own strength."),
        Item(symbol: "star", title: "Favorites, search, before and after",
             text: "Star and search your results, and compare an edit with its original."),
    ])

    private enum Keys {
        /// The version whose news were last shown on this Mac.
        static let seenVersion = "news.seenVersion"
        /// 1.12's, whose news were a page on GitHub: the build that had shown them.
        static let seenBuild = "news.seenBuild"
        /// Sparkle's, there since a copy's first launch.
        static let lastUpdateCheck = "SULastCheckTime"
    }

    /// Whether the app had run on this Mac before this launch. To be asked before Sparkle starts,
    /// which leaves its mark at once.
    static func isUpdate(defaults: UserDefaults = .standard) -> Bool {
        [Keys.seenVersion, Keys.seenBuild, Keys.lastUpdateCheck].contains { defaults.object(forKey: $0) != nil }
    }

    /// Whether the sheet opens by itself: this version's news have not been seen, and the app was
    /// updated. On a Mac where it is new (`isUpdate` false) everything is, so nothing is told, and
    /// the news it came with count as seen.
    static func areDue(version: String = version, isUpdate: Bool, defaults: UserDefaults = .standard) -> Bool {
        let seen = defaults.string(forKey: Keys.seenVersion)
            ?? (defaults.object(forKey: Keys.seenBuild) == nil ? nil : "1.12")
        guard seen != version else { return false }
        if !isUpdate { markSeen(version: version, defaults: defaults) }
        return isUpdate
    }

    static func markSeen(version: String = version, defaults: UserDefaults = .standard) {
        defaults.set(version, forKey: Keys.seenVersion)
    }
}
