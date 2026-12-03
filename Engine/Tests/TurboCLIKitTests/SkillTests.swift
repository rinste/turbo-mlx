import Foundation
import Testing
@testable import TurboCLIKit

/// The agent skill teaches commands from its examples: every `turbo …` line it shows must be one
/// the tool accepts, every model it names one the catalog has, or agents learn to type errors.
@Suite struct SkillTests {
    /// plugins/turbo-mlx/skills, from this file's place in Engine/Tests/TurboCLIKitTests.
    static let skills = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .appending(path: "plugins/turbo-mlx/skills", directoryHint: .isDirectory)

    static var documents: [URL] {
        let enumerator = FileManager.default.enumerator(at: skills, includingPropertiesForKeys: nil)
        return (enumerator?.allObjects as? [URL] ?? []).filter { $0.pathExtension == "md" }.sorted { $0.path < $1.path }
    }

    /// Each command shown in a fenced block, its `\` continuations joined, split as a shell would.
    static func commands(in text: String) -> [[String]] {
        var commands: [[String]] = []
        var inFence = false
        var pending = ""
        for line in text.components(separatedBy: "\n") {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("```") { inFence.toggle(); pending = ""; continue }
            guard inFence else { continue }
            let continued = trimmed.hasSuffix("\\")
            pending += (pending.isEmpty ? "" : " ") + (continued ? String(trimmed.dropLast()) : trimmed)
            if continued { continue }
            defer { pending = "" }
            // A comment, a pipe and what follows it, a redirection or a trailing `&` are the shell's.
            let command = (pending.components(separatedBy: " #").first ?? pending).components(separatedBy: " | ").first ?? pending
            var words = shellWords(command)
            if words.first == "$" { words.removeFirst() }
            guard words.first == "turbo" else { continue }
            var arguments: [String] = []
            var skipNext = false
            for word in words.dropFirst() {
                if skipNext { skipNext = false; continue }
                if [">", ">>", "2>", "2>>", "&>"].contains(word) { skipNext = true; continue }
                if word == "&" || word.hasPrefix(">") || word.hasPrefix("2>") || word.hasPrefix("&>") { continue }
                arguments.append(word)
            }
            commands.append(arguments)
        }
        return commands
    }

    static func shellWords(_ text: String) -> [String] {
        var words: [String] = []
        var current = ""
        var quote: Character?
        var started = false
        for character in text {
            if let open = quote {
                if character == open { quote = nil } else { current.append(character) }
            } else if character == "\"" || character == "'" {
                quote = character
                started = true
            } else if character == " " {
                if started || !current.isEmpty { words.append(current) }
                current = ""
                started = false
            } else {
                current.append(character)
            }
        }
        if started || !current.isEmpty { words.append(current) }
        return words
    }

    @Test func thereIsASkill() {
        #expect(!Self.documents.isEmpty, "no skill documents under \(Self.skills.path)")
        #expect(Self.documents.contains { $0.lastPathComponent == "SKILL.md" })
    }

    @Test func everyCommandInTheSkillIsOneTheToolAccepts() throws {
        var count = 0
        for document in Self.documents {
            let text = try String(contentsOf: document, encoding: .utf8)
            for command in Self.commands(in: text) {
                count += 1
                do {
                    let parsed = try Arguments.parse(command)
                    let model: String? = switch parsed.command {
                    case .generate(let options): options.model
                    case .download(let model, _, _), .remove(let model, _): model
                    default: nil
                    }
                    if let model, !model.hasPrefix("<") {
                        _ = try ModelResolver.resolve(model, in: ModelCatalog.builtIn)
                    }
                } catch {
                    Issue.record("\(document.lastPathComponent): turbo \(command.joined(separator: " ")) → \(error)")
                }
            }
        }
        #expect(count >= 10, "the skill shows only \(count) commands")
    }

    @Test func theSkillsFrontMatterFollowsTheStandard() throws {
        for document in Self.documents where document.lastPathComponent == "SKILL.md" {
            let text = try String(contentsOf: document, encoding: .utf8)
            #expect(text.hasPrefix("---\n"))
            let header = text.dropFirst(4).components(separatedBy: "\n---\n").first ?? ""
            let fields = Dictionary(header.components(separatedBy: "\n").compactMap { line -> (String, String)? in
                guard let colon = line.firstIndex(of: ":"), !line.hasPrefix(" ") else { return nil }
                return (String(line[..<colon]), line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces))
            }, uniquingKeysWith: { first, _ in first })
            let name = fields["name"] ?? ""
            #expect(name == document.deletingLastPathComponent().lastPathComponent, "name must be the folder's")
            #expect(name.range(of: "^[a-z0-9]+(-[a-z0-9]+)*$", options: .regularExpression) != nil && name.count <= 64)
            let description = fields["description"] ?? ""
            #expect(!description.isEmpty && description.count <= 1024)
            #expect(text.components(separatedBy: "\n").count <= 500, "SKILL.md should stay under 500 lines")
        }
    }
}
