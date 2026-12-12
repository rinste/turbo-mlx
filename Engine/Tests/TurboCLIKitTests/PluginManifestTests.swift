import Foundation
import Testing
@testable import TurboCLIKit

/// One plugin, described to every host that installs it from this repository: Claude Code, Codex,
/// GitHub Copilot (CLI and VS Code), Cursor and Antigravity each read their own manifest and
/// marketplace. They must name the same plugin, at the same version (turbo's: the skill documents
/// that tool), with the same description, and point at a folder that exists.
@Suite struct PluginManifestTests {
    static let root = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    static let plugin = root.appending(path: "plugins/turbo-mlx", directoryHint: .isDirectory)

    static func json(_ path: String, in folder: URL = root) throws -> [String: Any] {
        let data = try Data(contentsOf: folder.appending(path: path))
        return try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any], "\(path)")
    }

    /// The plugin's manifests, by host, and the keys each schema allows.
    static let manifests: [(path: String, allowed: Set<String>)] = [
        // agent-plugins.org 1.0 (Copilot, VS Code, Codex, Cursor): additionalProperties is false.
        ("plugin.json", ["$schema", "name", "version", "description", "author", "homepage", "repository", "license", "keywords", "extensions"]),
        (".claude-plugin/plugin.json", ["$schema", "name", "displayName", "version", "description", "author", "homepage", "repository", "license", "keywords"]),
        (".cursor-plugin/plugin.json", ["name", "displayName", "version", "description", "author", "homepage", "repository", "license", "keywords", "logo"]),
        (".antigravity-plugin/plugin.json", ["$schema", "name", "displayName", "version", "description", "author", "homepage", "repository", "license", "keywords", "suggestedPrompts", "logo"]),
    ]

    static let marketplaces = [".claude-plugin/marketplace.json", ".github/plugin/marketplace.json", ".cursor-plugin/marketplace.json"]

    /// The app's version (MARKETING_VERSION), which every release raises: the tool ships in the
    /// app, and an agent host keeps its users on a plugin's version until that version changes.
    static func appVersion() throws -> String {
        let project = try String(contentsOf: root.appending(path: "TurboMLX.xcodeproj/project.pbxproj"), encoding: .utf8)
        let match = try #require(project.firstMatch(of: /MARKETING_VERSION = ([0-9.]+);/))
        return String(match.1)
    }

    @Test func turboIsAtTheAppsVersion() throws {
        #expect(TurboCLI.version == (try Self.appVersion()))
    }

    @Test func everyManifestNamesTheSamePluginAtTurbosVersion() throws {
        let app = try Self.appVersion()
        let version = app.split(separator: ".").count == 2 ? app + ".0" : app
        let description = try Self.json("plugin.json", in: Self.plugin)["description"] as? String
        #expect(description?.isEmpty == false)
        for (path, allowed) in Self.manifests {
            let manifest = try Self.json(path, in: Self.plugin)
            #expect(manifest["name"] as? String == "turbo-mlx", "\(path)")
            #expect(manifest["version"] as? String == version, "\(path) must be at \(version)")
            #expect(manifest["description"] as? String == description, "\(path)")
            #expect(manifest["license"] as? String == "MIT AND LicenseRef-Commons-Clause-1.0", "\(path)")
            let extra = Set(manifest.keys).subtracting(allowed)
            #expect(extra.isEmpty, "\(path) has keys its schema does not allow: \(extra.sorted())")
            if let author = manifest["author"] as? [String: Any] {
                #expect(author["name"] as? String != nil, "\(path): author needs a name")
                #expect(Set(author.keys).isSubset(of: ["name", "email", "url"]), "\(path)")
            }
        }
        #expect(try Self.json("plugin.json", in: Self.plugin)["$schema"] as? String
            == "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json")
        #expect(try Self.json(".antigravity-plugin/plugin.json", in: Self.plugin)["$schema"] as? String
            == "https://antigravity.google/schemas/v1/plugin.json")
        let prompts = try Self.json(".antigravity-plugin/plugin.json", in: Self.plugin)["suggestedPrompts"] as? [String] ?? []
        #expect(prompts.count <= 3)
    }

    @Test func theMarketplacesOfClaudeCopilotAndCursorAreOneDocument() throws {
        let documents = try Self.marketplaces.map { try Self.json($0) }
        let texts = documents.map(Reports.json)
        #expect(Set(texts).count == 1, "the marketplaces differ")
        let marketplace = documents[0]
        #expect(marketplace["name"] as? String == "turbo-mlx")
        #expect((marketplace["owner"] as? [String: Any])?["name"] as? String != nil)
        let plugins = try #require(marketplace["plugins"] as? [[String: Any]])
        #expect(plugins.count == 1)
        let entry = plugins[0]
        #expect(entry["name"] as? String == "turbo-mlx")
        #expect(entry["source"] as? String == "./plugins/turbo-mlx")
        // The version lives in the plugin's manifests only: Claude Code warns when both carry one.
        #expect(entry["version"] == nil)
        #expect(entry["description"] as? String == (try Self.json("plugin.json", in: Self.plugin))["description"] as? String)
    }

    @Test func codexsMarketplacePointsAtThePluginWithItsPolicy() throws {
        let marketplace = try Self.json(".agents/plugins/marketplace.json")
        #expect(marketplace["name"] as? String == "turbo-mlx")
        let entry = try #require((marketplace["plugins"] as? [[String: Any]])?.first)
        #expect(entry["name"] as? String == "turbo-mlx")
        let source = entry["source"] as? [String: Any]
        #expect(source?["source"] as? String == "local")
        #expect(source?["path"] as? String == "./plugins/turbo-mlx")
        let policy = entry["policy"] as? [String: Any]
        #expect(policy?["installation"] as? String == "AVAILABLE")
        #expect(policy?["authentication"] as? String == "ON_INSTALL")
        #expect(entry["category"] as? String != nil)
    }

    @Test func everyMarketplaceSourceIsAFolderWithTheSkill() throws {
        let entries = try (Self.marketplaces + [".agents/plugins/marketplace.json"]).flatMap { path in
            try (Self.json(path)["plugins"] as? [[String: Any]] ?? []).map { entry in
                (entry["source"] as? String) ?? ((entry["source"] as? [String: Any])?["path"] as? String) ?? ""
            }
        }
        for source in entries {
            #expect(source.hasPrefix("./") && !source.contains(".."), "\(source)")
            let folder = Self.root.appending(path: String(source.dropFirst(2)), directoryHint: .isDirectory)
            #expect(FileManager.default.fileExists(atPath: folder.appending(path: "skills/turbo-mlx/SKILL.md").path), "\(source)")
        }
    }

    @Test func thePluginHasNoTopLevelBin() {
        // claude.ai and Cowork refuse a plugin with a top-level bin/ folder.
        #expect(!FileManager.default.fileExists(atPath: Self.plugin.appending(path: "bin").path))
    }
}
