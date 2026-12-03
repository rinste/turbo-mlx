import Foundation

/// Where the files go: named as the app names its history (`yyyyMMdd-HHmmss-<seed>.png`), in the
/// current folder unless told otherwise, never over a file that is already there.
enum OutputPaths {
    static func urls(output: String?, directory: String?, currentDirectory: URL, seeds: [Int], fileExtension: String,
                     now: Date, timeZone: TimeZone = .current, exists: (URL) -> Bool) throws -> [URL] {
        func absolute(_ path: String) -> URL {
            let expanded = (path as NSString).expandingTildeInPath
            return expanded.hasPrefix("/") ? URL(fileURLWithPath: expanded) : currentDirectory.appending(path: expanded)
        }
        if let output {
            let url = absolute(output)
            guard url.pathExtension.lowercased() == fileExtension else {
                throw CLIError.usage("this model writes .\(fileExtension) files: --out \(url.deletingPathExtension().lastPathComponent).\(fileExtension)")
            }
            guard seeds.count > 1 else { return [url] }
            let stem = url.deletingPathExtension()
            return seeds.map { URL(fileURLWithPath: stem.path + "-\($0).\(fileExtension)") }
        }
        let folder = directory.map(absolute) ?? currentDirectory
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = timeZone
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        let stamp = formatter.string(from: now)
        var taken = Set<String>()
        return seeds.map { seed in
            var url = folder.appending(path: "\(stamp)-\(seed).\(fileExtension)")
            var copy = 2
            while exists(url) || taken.contains(url.path) {
                url = folder.appending(path: "\(stamp)-\(seed)-\(copy).\(fileExtension)")
                copy += 1
            }
            taken.insert(url.path)
            return url
        }
    }
}

/// The seeds of a batch, as the app draws them (GenerationSettings.nextSeeds): consecutive from a
/// given one, or fresh random ones.
enum Seeds {
    static func make(seed: Int?, count: Int, random: () -> Int) -> [Int] {
        if let seed { return (0..<count).map { seed + $0 } }
        return (0..<count).map { _ in random() }
    }
}

/// The Hugging Face hub cache the tool reads and downloads into: the app's, so a model downloaded
/// in one is there for the other.
struct ModelsFolder: Equatable {
    enum Source: String, Equatable {
        case flag, environment, appSettings = "app-settings", appDefault = "app-default"
    }

    var hub: URL
    var source: Source

    static let bundleIdentifier = "io.github.rinste.TurboMLX"

    /// `--models-dir`, then TURBO_MLX_MODELS_DIR (a Hugging Face home with `hub/` in it, or a hub
    /// itself), then the folder picked in the app's Settings → Models, then the app's default,
    /// `~/.cache/huggingface/hub`. Like the app, HF_HOME is not read: the point is the app's folder.
    static func resolve(flag: String?, variables: [String: String], home: URL, appPreferences: [String: Any]?) -> ModelsFolder {
        if let flag, !flag.isEmpty {
            return ModelsFolder(hub: hub(in: URL(fileURLWithPath: (flag as NSString).expandingTildeInPath)), source: .flag)
        }
        if let variable = variables["TURBO_MLX_MODELS_DIR"], !variable.isEmpty {
            return ModelsFolder(hub: hub(in: URL(fileURLWithPath: (variable as NSString).expandingTildeInPath)), source: .environment)
        }
        if let path = appPreferences?["modelFolderPath"] as? String, FileManager.default.fileExists(atPath: path) {
            let folder = URL(fileURLWithPath: path, isDirectory: true)
            let isHub = appPreferences?["modelFolderIsHub"] as? Bool ?? false
            return ModelsFolder(hub: isHub ? folder : folder.appending(path: "hub", directoryHint: .isDirectory), source: .appSettings)
        }
        return ModelsFolder(hub: home.appending(path: ".cache/huggingface/hub", directoryHint: .isDirectory), source: .appDefault)
    }

    /// A folder given by hand: a hub itself (named `hub`, or holding `models--…` folders), or a
    /// Hugging Face home whose `hub` is used.
    private static func hub(in folder: URL) -> URL {
        let entries = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
        if folder.lastPathComponent == "hub" || entries.contains(where: { $0.hasPrefix("models--") }) { return folder }
        return folder.appending(path: "hub", directoryHint: .isDirectory)
    }

    /// The sandboxed app keeps its preferences in its container.
    static func appPreferencesURL(home: URL) -> URL {
        home.appending(path: "Library/Containers/\(bundleIdentifier)/Data/Library/Preferences/\(bundleIdentifier).plist")
    }

    static func readAppPreferences(home: URL) -> [String: Any]? {
        guard let data = try? Data(contentsOf: appPreferencesURL(home: home)) else { return nil }
        return (try? PropertyListSerialization.propertyList(from: data, format: nil)) as? [String: Any]
    }
}
