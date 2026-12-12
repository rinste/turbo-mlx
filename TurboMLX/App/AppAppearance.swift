import AppKit

/// How the whole app looks, chosen in Settings › General: dark unless the user picks another.
enum AppAppearance: String, CaseIterable, Identifiable {
    case dark, light, system

    static let key = "appearance"

    var id: Self { self }

    var name: String {
        switch self {
        case .dark: "Dark"
        case .light: "Light"
        case .system: "Same as macOS"
        }
    }

    static var current: AppAppearance {
        UserDefaults.standard.string(forKey: key).flatMap(AppAppearance.init) ?? .dark
    }

    /// Every window, sheet and alert follows the app's appearance, Sparkle's included; nil is macOS's.
    @MainActor func apply() {
        NSApp.appearance = switch self {
        case .dark: NSAppearance(named: .darkAqua)
        case .light: NSAppearance(named: .aqua)
        case .system: nil
        }
    }
}
