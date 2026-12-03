import Foundation

/// Where the tool writes: stdout for results only (paths, or JSON), stderr for everything else.
public struct Console: Sendable {
    public var out: @Sendable (String) -> Void
    public var err: @Sendable (String) -> Void
    /// Whether stderr is a terminal: progress then redraws one line instead of printing many.
    public var errIsTerminal: Bool

    public init(out: @escaping @Sendable (String) -> Void, err: @escaping @Sendable (String) -> Void, errIsTerminal: Bool) {
        self.out = out
        self.err = err
        self.errIsTerminal = errIsTerminal
    }

    public static var standard: Console {
        Console(out: { text in FileHandle.standardOutput.write(Data(text.utf8)) },
                err: { text in FileHandle.standardError.write(Data(text.utf8)) },
                errIsTerminal: isatty(STDERR_FILENO) == 1)
    }

    func line(_ text: String) { out(text + "\n") }
    func note(_ text: String) { err(text + "\n") }
}

/// The engine, behind the one call the tool makes: `turbo` runs TurboEngineCore in-process, the
/// tests a script.
public protocol GenerationBackend: AnyObject {
    /// "turbo-engine 0.4 (mlx-swift 0.32.3)".
    var engineDescription: String { get }
    var families: [String] { get }
    /// What `turbo doctor` adds about the engine's side: the GPU, the Metal library it found.
    var diagnostics: [String: Any] { get }
    /// Runs one `generate` line of the engine's protocol to its end, reporting its events.
    func generate(commandLine: String, onEvent: (String, [String: Any]) -> Void)
}

/// The machine the tool runs on, gathered once so that the tests can stand in for it.
struct CLIEnvironment {
    var variables: [String: String]
    var home: URL
    var currentDirectory: URL
    var physicalMemory: UInt64
    var executablePath: String
    /// Set by the tests: the hub cache, in place of the app's.
    var hubOverride: URL?
    var lockURL: URL
    var now: () -> Date = { Date() }
    var randomSeed: () -> Int = { Int.random(in: 0..<1_000_000_000) }
    var appPreferences: () -> [String: Any]?
    var freeDiskBytes: (URL) -> Int64?

    init(variables: [String: String], home: URL, currentDirectory: URL, physicalMemory: UInt64, executablePath: String = "") {
        self.variables = variables
        self.home = home
        self.currentDirectory = currentDirectory
        self.physicalMemory = physicalMemory
        self.executablePath = executablePath
        lockURL = home.appending(path: ".cache/huggingface/turbo-mlx.lock")
        appPreferences = { ModelsFolder.readAppPreferences(home: home) }
        freeDiskBytes = Bytes.free(at:)
    }

    static var current: CLIEnvironment {
        let info = ProcessInfo.processInfo
        return CLIEnvironment(
            variables: info.environment,
            home: ModelFolder.realHome,
            currentDirectory: URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true),
            physicalMemory: info.physicalMemory,
            executablePath: CommandLine.arguments.first.map { URL(fileURLWithPath: $0).resolvingSymlinksInPath().path } ?? ""
        )
    }

    /// The Mac's memory in GB, as MemoryEstimate counts it.
    var memory: Double { Double(physicalMemory) / Double(1 << 30) }

    func modelsFolder(flag: String?) -> ModelsFolder {
        if flag == nil, let hubOverride { return ModelsFolder(hub: hubOverride, source: .flag) }
        return ModelsFolder.resolve(flag: flag, variables: variables, home: home, appPreferences: appPreferences())
    }
}
