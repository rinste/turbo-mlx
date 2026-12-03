import Foundation
#if canImport(Darwin)
import Darwin
#endif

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

    /// stdout and stderr. A reader that went away (`turbo models | head -1`) is not an error:
    /// `write(_:)` would raise on the closed pipe and stop the process, `write(contentsOf:)` throws.
    public static var standard: Console {
        Console(out: { text in try? FileHandle.standardOutput.write(contentsOf: Data(text.utf8)) },
                err: { text in try? FileHandle.standardError.write(contentsOf: Data(text.utf8)) },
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
    /// The hub the app uses, from its note (ModelsFolder.readAppHub).
    var appHub: () -> String?
    /// GB the app's engine holds now (`turbo` gets it from the process table).
    var memoryHeldElsewhere: () -> Double = { 0 }
    var freeDiskBytes: (URL) -> Int64?

    init(variables: [String: String], home: URL, currentDirectory: URL, physicalMemory: UInt64, executablePath: String = "") {
        self.variables = variables
        self.home = home
        self.currentDirectory = currentDirectory
        self.physicalMemory = physicalMemory
        self.executablePath = executablePath
        lockURL = home.appending(path: ".cache/huggingface/turbo-mlx.lock")
        appHub = { ModelsFolder.readAppHub(home: home) }
        freeDiskBytes = Bytes.free(at:)
    }

    static var current: CLIEnvironment {
        let info = ProcessInfo.processInfo
        var environment = CLIEnvironment(
            variables: info.environment,
            home: ModelFolder.realHome,
            currentDirectory: URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true),
            physicalMemory: info.physicalMemory,
            executablePath: Self.executable()
        )
        environment.memoryHeldElsewhere = { EngineProcesses.footprintGigabytes(named: "turbo-engine") }
        return environment
    }

    /// This binary's real path, links resolved: argv[0] is only "turbo" when a shell found it on the PATH.
    static func executable() -> String {
        #if canImport(Darwin)
        var size: UInt32 = 0
        _NSGetExecutablePath(nil, &size)
        var buffer = [CChar](repeating: 0, count: Int(size))
        guard _NSGetExecutablePath(&buffer, &size) == 0 else { return "" }
        return URL(fileURLWithPath: String(cString: buffer)).resolvingSymlinksInPath().path
        #else
        return (try? FileManager.default.destinationOfSymbolicLink(atPath: "/proc/self/exe")) ?? ""
        #endif
    }

    /// The Mac's memory in GB, as MemoryEstimate counts it.
    var memory: Double { Double(physicalMemory) / Double(1 << 30) }

    func modelsFolder(flag: String?) -> ModelsFolder {
        if flag == nil, let hubOverride { return ModelsFolder(hub: hubOverride, source: .flag) }
        return ModelsFolder.resolve(flag: flag, variables: variables, home: home, appHub: appHub())
    }
}

/// The memory the app's engine holds: its last model stays loaded between jobs (and it preloads the
/// next while a prompt is typed), so that much is not free for this one's.
enum EngineProcesses {
    static func footprintGigabytes(named name: String) -> Double {
        #if os(macOS)
        let count = proc_listallpids(nil, 0)
        guard count > 0 else { return 0 }
        var pids = [pid_t](repeating: 0, count: Int(count) * 2)
        let listed = proc_listallpids(&pids, Int32(pids.count * MemoryLayout<pid_t>.size))
        var bytes: UInt64 = 0
        for pid in pids.prefix(Int(max(listed, 0))) where pid > 0 && pid != getpid() {
            var buffer = [CChar](repeating: 0, count: 256)
            guard proc_name(pid, &buffer, UInt32(buffer.count)) > 0, String(cString: buffer) == name else { continue }
            var usage = rusage_info_v4()
            let read = withUnsafeMutablePointer(to: &usage) { pointer in
                pointer.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(pid, RUSAGE_INFO_V4, $0) }
            }
            if read == 0 { bytes += usage.ri_phys_footprint }
        }
        return Double(bytes) / Double(1 << 30)
        #else
        return 0
        #endif
    }
}
