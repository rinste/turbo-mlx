import Foundation

/// What the What's New sheet says: the news of a version, written here and shipped inside the app.
/// The sheet opens by itself once, at the first launch after an update that brings news (`areDue`);
/// Turbo MLX › What's New… opens it at any time.
///
/// At each release: the version going out in `version`, and what is new in it in `items`, a few of
/// them, a line or two each, naming only what can be done from the app's windows. A release that
/// leaves them as they were opens no sheet to those who have seen them; scripts/release.sh says so
/// before it builds.
enum News {
    struct Item {
        /// An SF Symbol, of those macOS 15 has.
        let symbol: String
        let title: String
        let text: String
    }

    static let version = "1.12"

    static let items = [
        Item(symbol: "point.3.connected.trianglepath.dotted", title: "AI assistants can use the app",
             text: "Turn on Claude, Codex, Cursor, Windsurf or Gemini CLI in Settings › Agents, then ask for images, clips, songs, sounds or 3D objects. What they make lands in your history."),
        Item(symbol: "textformat", title: "Ideogram 4.6",
             text: "Posters, logos and signs whose words come out right, and edits that leave the rest of a picture exactly as it was."),
        Item(symbol: "app.connected.to.app.below.fill", title: "LM Studio and Draw Things",
             text: "LM Studio writes a full prompt from a few words, Draw Things makes the image. Connect them in Settings › Apps."),
        Item(symbol: "photo.on.rectangle.angled", title: "Start from a picture",
             text: "With Z-Image Turbo, Qwen-Image and FLUX.2 Klein a new image can keep the layout and colors of a Starting Image. Change sets how far it may move away."),
        Item(symbol: "text.below.photo", title: "A prompt from a picture",
             text: "Describe, next to a reference image or in the menu of an image in the history, writes the prompt that would make that picture again."),
        Item(symbol: "square.stack.3d.up", title: "Up to three LoRAs together",
             text: "A person and a style for instance, each with its own strength. MOSS-Image takes LoRAs too."),
        Item(symbol: "star", title: "Favorites, search, before and after",
             text: "Star the results you want to find again, search the history, and compare an edit or an upscale with the picture it came from."),
    ]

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
