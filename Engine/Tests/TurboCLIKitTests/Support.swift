import Foundation
@testable import TurboCLIKit

/// A folder of its own for one test, removed when the test is done with it.
final class Scratch {
    let url: URL

    init() {
        url = FileManager.default.temporaryDirectory.appending(path: "turbo-tests-\(UUID().uuidString)", directoryHint: .isDirectory)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    }

    deinit {
        try? FileManager.default.removeItem(at: url)
    }

    var hub: URL { url.appending(path: "hub", directoryHint: .isDirectory) }
}

/// Writes the files `ModelLocator` counts as a complete copy of `model` (and of its companion)
/// into `hub`, in the Hugging Face layout, at the revision the catalog pins.
func install(_ model: ModelDescriptor, in hub: URL) {
    let locator = ModelLocator(hubCache: hub)
    guard let repo = model.repo else { return }
    let snapshot = locator.repoFolder(repo).appending(path: "snapshots/\(model.revision ?? "main")", directoryHint: .isDirectory)
    var files = model.family.requiredFiles.map { $0.replacingOccurrences(of: "*", with: "1") }
    if let tokenizer = model.family.tokenizerFile { files.append(tokenizer) }
    for component in model.family.components {
        if component == "." {
            files.append("model-1.safetensors")
            write("{\"weight_map\": {\"a\": \"model-1.safetensors\"}}", to: snapshot.appending(path: "model.safetensors.index.json"))
        } else {
            files.append("\(component)/model.safetensors")
        }
    }
    for file in files where !FileManager.default.fileExists(atPath: snapshot.appending(path: file).path) {
        write("{}", to: snapshot.appending(path: file))
    }
    if let companion = model.family.companion {
        let folder = locator.repoFolder(companion.repo).appending(path: "snapshots/\(companion.revision)", directoryHint: .isDirectory)
        for file in companion.requiredFiles { write("{}", to: folder.appending(path: file)) }
    }
}

func write(_ text: String, to url: URL) {
    try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try? Data(text.utf8).write(to: url)
}

func catalogModel(_ id: String) -> ModelDescriptor {
    ModelCatalog.builtIn.first { $0.id == id }!
}

/// What a command printed, and to which stream.
final class Captured: @unchecked Sendable {
    private let lock = NSLock()
    private var outLines: [String] = []
    private var errLines: [String] = []

    var out: String { lock.withLock { outLines.joined() } }
    var err: String { lock.withLock { errLines.joined() } }

    var console: Console {
        Console(out: { text in self.lock.withLock { self.outLines.append(text) } },
                err: { text in self.lock.withLock { self.errLines.append(text) } },
                errIsTerminal: false)
    }

    /// stdout's lines, each decoded as a JSON object.
    var jsonLines: [[String: Any]] {
        out.split(separator: "\n").compactMap { line in
            (try? JSONSerialization.jsonObject(with: Data(line.utf8))) as? [String: Any]
        }
    }
}

/// An engine that answers from a script instead of a GPU, and keeps the commands it was sent.
final class FakeBackend: GenerationBackend, @unchecked Sendable {
    var commands: [[String: Any]] = []
    var cancelled: [String] = []
    /// The events a command produces; by default a `done` for its output, as the engine reports one.
    var script: ([String: Any]) -> [(String, [String: Any])] = { command in
        let params = command["params"] as? [String: Any] ?? [:]
        let id = command["id"] as? String ?? ""
        let output = params["output"] as? String ?? ""
        FileManager.default.createFile(atPath: output, contents: Data("x".utf8))
        return [
            ("phase", ["id": id, "phase": "denoising", "total": 2]),
            ("progress", ["id": id, "step": 1, "total": 2]),
            ("progress", ["id": id, "step": 2, "total": 2]),
            ("done", ["id": id, "path": output, "seed": params["seed"] ?? 0, "width": params["width"] ?? 0,
                      "height": params["height"] ?? 0, "seconds": 1.5, "peak_memory": 1 << 30]),
        ]
    }

    var engineDescription: String { "turbo-engine test" }
    var families: [String] { ModelFamily.allCases.map(\.rawValue) }
    var diagnostics: [String: Any] { ["metal": "test"] }

    func generate(commandLine: String, onEvent: (String, [String: Any]) -> Void) {
        let command = (try? JSONSerialization.jsonObject(with: Data(commandLine.utf8))) as? [String: Any] ?? [:]
        commands.append(command)
        for (event, fields) in script(command) { onEvent(event, fields) }
    }

    func cancel(id: String) {
        cancelled.append(id)
    }
}

/// A downloader that writes a complete copy at once, and keeps what it was asked for.
final class FakeFetcher: ModelFetching, @unchecked Sendable {
    var requests: [[DownloadPart]] = []
    var failure: CLIError?

    func fetch(_ model: ModelDescriptor, parts: [DownloadPart], hubCache: URL, progress: @escaping @Sendable (Int64, Int64) -> Void) throws {
        requests.append(parts)
        if let failure { throw failure }
        install(model, in: hubCache)
        // And the files asked for by name, beyond those a complete copy must have.
        for part in parts {
            let folder = ModelLocator(hubCache: hubCache).repoFolder(part.repo).appending(path: "snapshots/\(part.revision)", directoryHint: .isDirectory)
            for file in part.patterns where !file.contains("*") && !FileManager.default.fileExists(atPath: folder.appending(path: file).path) {
                write("{}", to: folder.appending(path: file))
            }
        }
        progress(10, 10)
    }
}

/// A Mac with `memory` GB, a fixed clock and fixed random seeds, its models in `scratch`.
func environment(_ scratch: Scratch, memory: Double = 64, variables: [String: String] = [:]) -> CLIEnvironment {
    var environment = CLIEnvironment(
        variables: variables,
        home: scratch.url.appending(path: "home", directoryHint: .isDirectory),
        currentDirectory: scratch.url.appending(path: "work", directoryHint: .isDirectory),
        physicalMemory: UInt64(memory * Double(1 << 30))
    )
    environment.hubOverride = scratch.hub
    environment.lockURL = scratch.url.appending(path: "turbo-mlx.lock")
    environment.now = { Date(timeIntervalSince1970: 1_780_000_000) }
    environment.randomSeed = { 1234 }
    environment.appHub = { nil }
    environment.freeDiskBytes = { _ in 1 << 40 }
    try? FileManager.default.createDirectory(at: environment.currentDirectory, withIntermediateDirectories: true)
    return environment
}

/// Runs `turbo` with these arguments against the fakes.
@discardableResult
func run(_ arguments: [String], _ environment: CLIEnvironment, backend: FakeBackend = FakeBackend(),
         fetcher: FakeFetcher = FakeFetcher(), captured: Captured) -> Int32 {
    TurboCLI.run(arguments, environment: environment, console: captured.console, backend: { backend }, fetcher: fetcher)
}
