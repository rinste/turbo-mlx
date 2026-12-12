import Foundation
import Metal
import MLX
import TurboCLIKit
import TurboEngineCore

// turbo: Turbo MLX from the command line (TurboCLIKit), with the engine in this process.
//
//   turbo models [--installed] [--json]        the catalog, and what is downloaded
//   turbo download <model>                     downloads a model into the app's models folder
//   turbo generate <model> "prompt" [options]  images, clips, songs, sound effects, 3D objects
//   turbo upscale <image> [--scale 2|3|4]      SeedVR2
//   turbo remove <model> --yes | doctor | link [folder]
//
// Unlike turbo-engine, which only runs as the sandboxed app's child, it is signed without the
// sandbox (scripts/embed-engine.sh), so a terminal, a script or a coding agent can run it.

/// The path this process was started by, links as they are.
func launchPath() -> String {
    var size: UInt32 = 0
    _NSGetExecutablePath(nil, &size)
    var buffer = [CChar](repeating: 0, count: Int(size))
    return _NSGetExecutablePath(&buffer, &size) == 0 ? String(cString: buffer) : ""
}

/// Through a link (`turbo link` makes one on the PATH), the same process starts again by its real
/// path: MLX looks for its Metal library from the path the process was started by, and beside the
/// link there is none, so the first generation stopped the process.
func startByRealPath() {
    let path = launchPath()
    guard !path.isEmpty, let resolved = realpath(path, nil) else { return }
    defer { free(resolved) }
    guard String(cString: resolved) != path else { return }
    var arguments: [UnsafeMutablePointer<CChar>?] = [strdup(resolved)] + CommandLine.arguments.dropFirst().map { strdup($0) } + [nil]
    execv(resolved, &arguments)
    // Still here: it could not start again, and goes on as it is.
}

startByRealPath()
setvbuf(stdout, nil, _IOLBF, 0)
signal(SIGPIPE, SIG_IGN)
// As turbo-engine's main.swift: one frame per Winograd step keeps a clip's decode at 18 GB, not 30.
setenv("MLX_CONV_WINOGRAD_TILE_BATCH", "1", 0)

/// TurboEngineCore behind the tool's one call: a `generate` line of the engine's protocol, its
/// events passed on as they come. Ctrl-C cancels the generation (at the next step); a second one quits.
final class InProcessEngine: GenerationBackend {
    /// Made at the first generation: creating it starts MLX, which stops the process when its
    /// Metal library is missing, before `turbo doctor` could say so.
    private lazy var engine = Engine()
    private let lock = NSLock()
    private var running: String?
    private var interrupts = 0
    private var signals: DispatchSourceSignal?

    init() {
        signal(SIGINT, SIG_IGN)
        let source = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global())
        source.setEventHandler { [weak self] in self?.interrupt() }
        source.resume()
        signals = source
    }

    var engineDescription: String { "turbo-engine \(Engine.version) (mlx-swift \(Engine.mlxSwiftVersion))" }
    var families: [String] { Engine.families }

    var diagnostics: [String: Any] {
        var report: [String: Any] = ["device": Self.deviceName()]
        report["gpu"] = MTLCreateSystemDefaultDevice()?.name ?? "none: MLX needs Apple silicon's GPU"
        report["metal_library"] = Self.metalLibrary() ?? "not found next to turbo or in ../Resources: reinstall Turbo MLX"
        #if arch(arm64)
        report["arch"] = "arm64"
        #else
        report["arch"] = "x86_64 (MLX needs Apple silicon)"
        #endif
        return report
    }

    func generate(commandLine: String, onEvent: (String, [String: Any]) -> Void) {
        let command: Command
        do {
            command = try Wire.command(from: commandLine)
        } catch {
            onEvent("failed", ["message": "invalid request: \(error.localizedDescription)"])
            return
        }
        guard let id = command.id, let spec = command.model, let params = command.params else {
            onEvent("failed", ["message": "invalid request: it needs an id, a model and parameters"])
            return
        }
        // Made here, on this thread, before a Ctrl-C can name the job to cancel.
        let engine = self.engine
        lock.withLock { running = id }
        defer { lock.withLock { running = nil } }
        // The engine reports through its emitter; with a sink set, nothing reaches stdout.
        withoutActuallyEscaping(onEvent) { onEvent in
            Emitter.shared.sink = { event, fields in onEvent(event, fields) }
            engine.generate(id: id, spec: spec, params: params)
            Emitter.shared.sink = nil
        }
    }

    private func interrupt() {
        let (id, count): (String?, Int) = lock.withLock {
            interrupts += 1
            return (running, interrupts)
        }
        guard let id, count == 1 else { exit(130) }
        FileHandle.standardError.write(Data("\nturbo: stopping at the next step (Ctrl-C again to quit now)\n".utf8))
        engine.cancel(id: id)
    }

    /// "Apple M1 Max", as turbo-engine's `ready` event reports it.
    static func deviceName() -> String {
        var size = 0
        sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        guard size > 0 else { return "Apple Silicon" }
        var buffer = [CChar](repeating: 0, count: size)
        sysctlbyname("machdep.cpu.brand_string", &buffer, &size, nil, 0)
        return String(cString: buffer)
    }

    /// mlx-swift's Metal library, where MLX looks for it: from the path the process was started by
    /// (`startByRealPath`), next to the binary (a build folder), or in the app's Contents/Resources.
    static func metalLibrary() -> String? {
        let binary = URL(fileURLWithPath: launchPath()).deletingLastPathComponent()
        let candidates = [binary, binary.deletingLastPathComponent().appending(path: "Resources"), Bundle.main.resourceURL].compactMap(\.self)
        return candidates.map { $0.appending(path: "mlx-swift_Cmlx.bundle") }
            .first { FileManager.default.fileExists(atPath: $0.path) }?.path
    }
}

exit(TurboCLI.main(Array(CommandLine.arguments.dropFirst()), backend: { InProcessEngine() }))
