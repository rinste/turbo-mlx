import Foundation
import Testing
@testable import TurboCLIKit

/// Whole commands, against an engine and a downloader that answer from a script: what goes to
/// stdout (the output contract: paths, or JSON), what to stderr, and the exit code.
@Suite struct CommandTests {
    let zImage = catalogModel("mflux-community/z-image-turbo-mflux-q4")

    @Test func generatePrintsTheFileItMade() {
        let scratch = Scratch()
        install(zImage, in: scratch.hub)
        let captured = Captured()
        let backend = FakeBackend()
        let code = run(["generate", "z-image-turbo-mflux-q4", "a red fox", "--seed", "7"], environment(scratch), backend: backend, captured: captured)
        #expect(code == 0, "\(captured.err)")
        let work = environment(scratch).currentDirectory.path
        #expect(captured.out.hasPrefix(work + "/"))
        #expect(captured.out.hasSuffix("-7.png\n"))
        #expect(captured.out.split(separator: "\n").count == 1)
        #expect(captured.err.contains("seed 7"))
        let params = backend.commands.first?["params"] as? [String: Any]
        #expect(params?["prompt"] as? String == "a red fox")
        #expect((backend.commands.first?["model"] as? [String: Any])?["path"] as? String
            == ModelLocator(hubCache: scratch.hub).installedLocation(of: zImage)?.path)
    }

    @Test func jsonIsOneObjectPerFile() {
        let scratch = Scratch()
        install(zImage, in: scratch.hub)
        let captured = Captured()
        let code = run(["generate", "z-image-turbo-mflux-q4", "a red fox", "--seed", "7", "--count", "2", "--json"],
                       environment(scratch), captured: captured)
        #expect(code == 0, "\(captured.err)")
        let lines = captured.jsonLines
        #expect(lines.count == 2)
        #expect(lines.map { $0["seed"] as? Int } == [7, 8])
        #expect(lines.first?["model"] as? String == zImage.id)
        #expect(lines.first?["media"] as? String == "image")
        #expect(lines.first?["width"] as? Int == 1024)
        #expect(lines.first?["steps"] as? Int == 9)
        #expect(lines.first?["seconds"] as? Double == 1.5)
        #expect((lines.first?["path"] as? String)?.hasSuffix("-7.png") == true)
    }

    @Test func aRandomSeedIsReported() {
        let scratch = Scratch()
        install(zImage, in: scratch.hub)
        let captured = Captured()
        #expect(run(["generate", "z-image-turbo-mflux-q4", "a red fox", "--json"], environment(scratch), captured: captured) == 0)
        #expect(captured.jsonLines.first?["seed"] as? Int == 1234)
    }

    @Test func aModelNotDownloadedNamesTheCommandThatDownloadsIt() {
        let scratch = Scratch()
        let captured = Captured()
        let fetcher = FakeFetcher()
        let code = run(["generate", "z-image-turbo-mflux-q4", "a red fox"], environment(scratch), fetcher: fetcher, captured: captured)
        #expect(code == ExitCode.modelUnavailable.rawValue)
        #expect(captured.err.contains("turbo download \(zImage.id)"))
        #expect(captured.out.isEmpty)
        #expect(fetcher.requests.isEmpty)
    }

    @Test func yesDownloadsItFirst() {
        let scratch = Scratch()
        let captured = Captured()
        let fetcher = FakeFetcher()
        let code = run(["generate", "z-image-turbo-mflux-q4", "a red fox", "--yes"], environment(scratch), fetcher: fetcher, captured: captured)
        #expect(code == 0, "\(captured.err)")
        #expect(fetcher.requests.count == 1)
        #expect(fetcher.requests.first?.first?.repo == zImage.id)
        #expect(fetcher.requests.first?.first?.revision == zImage.revision)
    }

    @Test func aFailedGenerationExitsWithItsMessage() {
        let scratch = Scratch()
        install(zImage, in: scratch.hub)
        let captured = Captured()
        let backend = FakeBackend()
        backend.script = { command in [("failed", ["id": command["id"] ?? "", "message": "Metal ran out of memory"])] }
        let code = run(["generate", "z-image-turbo-mflux-q4", "a red fox"], environment(scratch), backend: backend, captured: captured)
        #expect(code == ExitCode.failure.rawValue)
        #expect(captured.err.contains("Metal ran out of memory"))
        #expect(captured.out.isEmpty)
    }

    @Test func aGenerationElsewhereIsBusyUnlessAskedToWait() {
        let scratch = Scratch()
        install(zImage, in: scratch.hub)
        let environment = environment(scratch)
        let other = GenerationLock(url: environment.lockURL)
        #expect(other.acquire() == .acquired)
        let captured = Captured()
        let code = run(["generate", "z-image-turbo-mflux-q4", "a red fox"], environment, captured: captured)
        #expect(code == ExitCode.busy.rawValue)
        #expect(captured.err.contains("--wait"))
        other.release()
    }

    @Test func notEnoughMemoryIsRefusedBeforeLoading() {
        let scratch = Scratch()
        let qwen = catalogModel("mflux-community/qwen-image-2512-mflux-q4")
        install(qwen, in: scratch.hub)
        let captured = Captured()
        let backend = FakeBackend()
        let code = run(["generate", "qwen-image-2512", "a red fox", "--no-save-memory"], environment(scratch, memory: 24),
                       backend: backend, captured: captured)
        #expect(code == ExitCode.notEnoughMemory.rawValue)
        #expect(backend.commands.isEmpty)
        #expect(captured.err.contains("--save-memory"))
    }

    @Test func aMissingInputPictureIsAUsageError() {
        let scratch = Scratch()
        let qwenEdit = catalogModel("mflux-community/qwen-image-edit-2511-mflux-q4")
        install(qwenEdit, in: scratch.hub)
        let captured = Captured()
        let code = run(["generate", "qwen-image-edit", "make it winter", "--image", "nowhere.png"], environment(scratch), captured: captured)
        #expect(code == ExitCode.usage.rawValue)
        #expect(captured.err.contains("nowhere.png"))
    }

    @Test func aSongsLyricsComeFromTheirFile() {
        let scratch = Scratch()
        let song = catalogModel("mlx-community/MiniMax-Music3-4bit")
        install(song, in: scratch.hub)
        let environment = environment(scratch)
        write("[verse]\nla la la\n", to: environment.currentDirectory.appending(path: "song.txt"))
        let backend = FakeBackend()
        let captured = Captured()
        let code = run(["generate", "MiniMax-Music3-4bit", "indie pop", "--lyrics-file", "song.txt"], environment,
                       backend: backend, captured: captured)
        #expect(code == 0, "\(captured.err)")
        #expect((backend.commands.first?["params"] as? [String: Any])?["lyrics"] as? String == "[verse]\nla la la")
        #expect(run(["generate", "MiniMax-Music3-4bit", "indie pop", "--lyrics-file", "gone.txt"], environment,
                    captured: Captured()) == ExitCode.usage.rawValue)
    }

    /// Memory is judged before anything is downloaded: a request this Mac can never hold must not
    /// pull 30 GB first.
    @Test func notEnoughMemoryComesBeforeTheDownload() {
        let scratch = Scratch()
        let fetcher = FakeFetcher()
        let captured = Captured()
        let code = run(["generate", "ltx-2.3-mlx-q8", "waves", "--yes"], environment(scratch, memory: 16), fetcher: fetcher, captured: captured)
        #expect(code == ExitCode.notEnoughMemory.rawValue, "\(captured.err)")
        #expect(fetcher.requests.isEmpty)
    }

    /// The app's engine keeps its last model in memory between jobs: that memory is not this one's.
    /// While the app generates, --wait queues behind it: the memory its engine holds then is the
    /// generation's, judged once the lock is ours, not a reason to give up first.
    @Test func busyComesBeforeTheMemoryTheAppHolds() {
        let scratch = Scratch()
        install(zImage, in: scratch.hub)
        var environment = environment(scratch, memory: 24)
        environment.memoryHeldElsewhere = { 18 }
        let other = GenerationLock(url: environment.lockURL)
        #expect(other.acquire() == .acquired)
        let captured = Captured()
        #expect(run(["generate", "z-image-turbo-mflux-q4", "a fox"], environment, captured: captured) == ExitCode.busy.rawValue)
        other.release()
    }

    @Test func theAppsResidentModelCountsAgainstTheMemory() {
        let scratch = Scratch()
        install(zImage, in: scratch.hub)
        var environment = environment(scratch, memory: 24)
        environment.memoryHeldElsewhere = { 18 }
        let backend = FakeBackend()
        let captured = Captured()
        let code = run(["generate", "z-image-turbo-mflux-q4", "a fox"], environment, backend: backend, captured: captured)
        #expect(code == ExitCode.notEnoughMemory.rawValue)
        #expect(backend.commands.isEmpty)
    }

    /// --quality on a clip model not downloaded yet fetches the model, its companion and the
    /// Quality file, not the Quality file alone (which can never complete the model).
    @Test func downloadQualityOfAModelNotDownloadedFetchesItAll() {
        let scratch = Scratch()
        let ltx = catalogModel("dgrauet/ltx-2.3-mlx-q4")
        let fetcher = FakeFetcher()
        let captured = Captured()
        #expect(run(["download", "ltx-2.3-mlx-q4", "--quality"], environment(scratch), fetcher: fetcher, captured: captured) == 0,
                "\(captured.err)")
        let patterns = fetcher.requests.flatMap { $0.flatMap(\.patterns) }
        #expect(patterns.contains("transformer-dev.safetensors"))
        #expect(fetcher.requests.flatMap { $0.map(\.repo) }.contains(ltx.family.companion!.repo))
        #expect(fetcher.requests.flatMap { $0.flatMap(\.patterns) }.contains { $0.contains("distilled") })
    }

    /// LTX-2.5 picks a clip's length with a file the app up to 1.12 did not download: a copy without
    /// it is still complete, `--auto-duration` says what it needs, and only that file is missing.
    @Test func autoDurationNeedsTheFileOlderCopiesLack() {
        let scratch = Scratch()
        let ltx = catalogModel("dgrauet/ltx-2.5-mlx-q4")
        install(ltx, in: scratch.hub)
        let clip = ["generate", "ltx-2.5-mlx-q4", "a chef flips a pancake", "--duration", "2"]

        let backend = FakeBackend()
        #expect(run(clip, environment(scratch), backend: backend, captured: Captured()) == 0)
        #expect(backend.commands.count == 1)

        let refused = Captured()
        #expect(run(clip + ["--auto-duration"], environment(scratch), backend: backend, captured: refused) == ExitCode.modelUnavailable.rawValue)
        #expect(refused.err.contains("turbo download \(ltx.id)"), "\(refused.err)")
        #expect(backend.commands.count == 1)

        let fetcher = FakeFetcher()
        let fetched = Captured()
        #expect(run(clip + ["--auto-duration", "--yes"], environment(scratch), backend: backend, fetcher: fetcher, captured: fetched) == 0,
                "\(fetched.err)")
        #expect(fetcher.requests.flatMap { $0.flatMap(\.patterns) }.contains("duration_head.safetensors"))
        #expect(fetched.err.contains("(4 MB)"), "\(fetched.err)")
        #expect(backend.commands.count == 2)

        // Now it is there: nothing more to fetch.
        #expect(run(["download", "ltx-2.5-mlx-q4"], environment(scratch), fetcher: fetcher, captured: Captured()) == 0)
        #expect(fetcher.requests.count == 1)
    }

    @Test func downloadCompletesACopyWithoutItsDurationFile() {
        let scratch = Scratch()
        install(catalogModel("dgrauet/ltx-2.5-mlx-q4"), in: scratch.hub)
        let fetcher = FakeFetcher()
        #expect(run(["download", "ltx-2.5-mlx-q4"], environment(scratch), fetcher: fetcher, captured: Captured()) == 0)
        #expect(fetcher.requests.count == 1)
    }

    @Test func modelsListsTheCatalogWithWhatIsInstalled() {
        let scratch = Scratch()
        install(zImage, in: scratch.hub)
        let captured = Captured()
        #expect(run(["models", "--json"], environment(scratch, memory: 16), captured: captured) == 0)
        let rows = (try? JSONSerialization.jsonObject(with: Data(captured.out.utf8))) as? [[String: Any]] ?? []
        #expect(rows.count == ModelCatalog.builtIn.count)
        let row = rows.first { $0["id"] as? String == zImage.id }
        #expect(row?["installed"] as? Bool == true)
        #expect(row?["path"] as? String != nil)
        #expect(row?["family"] as? String == "z-image-turbo")
        #expect(row?["media"] as? String == "image")
        #expect(row?["ram_gb"] as? Int == 16)
        #expect(row?["fits"] as? Bool == true)
        #expect((row?["defaults"] as? [String: Any])?["steps"] as? Int == 9)
        #expect((row?["inputs"] as? [String: Any])?["prompt"] as? Bool == true)
        #expect((row?["download"] as? String) == "turbo download \(zImage.id)")
        let ltxQ8 = rows.first { $0["id"] as? String == "dgrauet/ltx-2.3-mlx-q8" }
        #expect(ltxQ8?["installed"] as? Bool == false)
        #expect(ltxQ8?["fits"] as? Bool == false)
    }

    @Test func modelsInstalledOnlyAndHumanReadable() {
        let scratch = Scratch()
        install(zImage, in: scratch.hub)
        let json = Captured()
        #expect(run(["models", "--installed", "--json"], environment(scratch), captured: json) == 0)
        let rows = (try? JSONSerialization.jsonObject(with: Data(json.out.utf8))) as? [[String: Any]] ?? []
        #expect(rows.map { $0["id"] as? String } == [zImage.id])
        let text = Captured()
        #expect(run(["models"], environment(scratch), captured: text) == 0)
        #expect(text.out.contains(zImage.id))
        #expect(text.out.contains("installed"))
    }

    @Test func downloadFetchesTheModelAndItsCompanion() {
        let scratch = Scratch()
        let captured = Captured()
        let fetcher = FakeFetcher()
        let ltx = catalogModel("dgrauet/ltx-2.3-mlx-q4")
        #expect(run(["download", "ltx-2.3-mlx-q4"], environment(scratch), fetcher: fetcher, captured: captured) == 0)
        let repos = fetcher.requests.first?.map(\.repo)
        #expect(repos == [ltx.id, ltx.family.companion!.repo])
        #expect(captured.out.trimmingCharacters(in: .whitespacesAndNewlines)
            == ModelLocator(hubCache: scratch.hub).installedLocation(of: ltx)?.path)
    }

    @Test func downloadOfAnInstalledModelDoesNothing() {
        let scratch = Scratch()
        install(zImage, in: scratch.hub)
        let fetcher = FakeFetcher()
        #expect(run(["download", zImage.id], environment(scratch), fetcher: fetcher, captured: Captured()) == 0)
        #expect(fetcher.requests.isEmpty)
    }

    @Test func aGatedModelSaysWhatToDo() {
        let scratch = Scratch()
        let captured = Captured()
        let fetcher = FakeFetcher()
        fetcher.failure = CLIError(.notAuthorized, "dgrauet/ltx-2.5-mlx-q4 is gated: accept its terms")
        #expect(run(["download", "ltx-2.5"], environment(scratch), fetcher: fetcher, captured: captured) == ExitCode.notAuthorized.rawValue)
        #expect(captured.err.contains("gated"))
    }

    @Test func removeNeedsYesThenDeletesTheRepo() {
        let scratch = Scratch()
        install(zImage, in: scratch.hub)
        let folder = ModelLocator(hubCache: scratch.hub).repoFolder(zImage.id)
        #expect(run(["remove", zImage.id], environment(scratch), captured: Captured()) == ExitCode.usage.rawValue)
        #expect(FileManager.default.fileExists(atPath: folder.path))
        #expect(run(["remove", zImage.id, "--yes"], environment(scratch), captured: Captured()) == 0)
        #expect(!FileManager.default.fileExists(atPath: folder.path))
    }

    @Test func doctorReportsTheMacAndTheFolder() {
        let scratch = Scratch()
        install(zImage, in: scratch.hub)
        let captured = Captured()
        #expect(run(["doctor", "--json"], environment(scratch, memory: 32), captured: captured) == 0)
        let report = (try? JSONSerialization.jsonObject(with: Data(captured.out.utf8))) as? [String: Any]
        #expect(report?["memory_gb"] as? Int == 32)
        #expect(report?["models_dir"] as? String == scratch.hub.path)
        #expect(report?["installed"] as? [String] == [zImage.id])
        #expect(report?["engine"] as? String == "turbo-engine test")
        #expect(report?["busy"] as? Bool == false)
        #expect(report?["metal"] as? String == "test")
        #expect((report?["fits"] as? [String])?.contains(zImage.id) == true)
    }

    @Test func usageErrorsExitWith2AndPrintNothingOnStdout() {
        let captured = Captured()
        #expect(run(["generate"], environment(Scratch()), captured: captured) == ExitCode.usage.rawValue)
        #expect(captured.out.isEmpty)
        #expect(captured.err.contains("turbo generate"))
    }

    @Test func helpAndVersionGoToStdout() {
        let help = Captured()
        #expect(run(["--help"], environment(Scratch()), captured: help) == 0)
        #expect(help.out.contains("turbo generate"))
        let version = Captured()
        #expect(run(["--version"], environment(Scratch()), captured: version) == 0)
        #expect(version.out.contains("turbo"))
    }

    @Test func linkPutsTurboOnThePath() throws {
        let scratch = Scratch()
        var environment = environment(scratch)
        let binary = scratch.url.appending(path: "Turbo MLX.app/Contents/MacOS/turbo")
        write("#!/bin/sh", to: binary)
        environment.executablePath = binary.path
        let bin = scratch.url.appending(path: "bin", directoryHint: .isDirectory)
        let captured = Captured()
        #expect(run(["link", bin.path], environment, captured: captured) == 0, "\(captured.err)")
        let link = bin.appending(path: "turbo")
        #expect(try FileManager.default.destinationOfSymbolicLink(atPath: link.path) == binary.path)
        // Again is fine: the link is replaced, not duplicated.
        #expect(run(["link", bin.path], environment, captured: Captured()) == 0)
    }

    /// A link to another Turbo MLX turbo (a build folder's, beside its turbo-engine) is replaced.
    @Test func linkReplacesALinkToAnotherBuildOfTurbo() throws {
        let scratch = Scratch()
        var environment = environment(scratch)
        let binary = scratch.url.appending(path: "Turbo MLX.app/Contents/MacOS/turbo")
        write("#!/bin/sh", to: binary)
        environment.executablePath = binary.path
        let built = scratch.url.appending(path: "build/bin/turbo")
        write("#!/bin/sh", to: built)
        write("#!/bin/sh", to: built.deletingLastPathComponent().appending(path: "turbo-engine"))
        let bin = scratch.url.appending(path: "bin", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(atPath: bin.appending(path: "turbo").path, withDestinationPath: built.path)
        let captured = Captured()
        #expect(run(["link", bin.path], environment, captured: captured) == 0, "\(captured.err)")
        #expect(try FileManager.default.destinationOfSymbolicLink(atPath: bin.appending(path: "turbo").path) == binary.path)
    }

    /// A relative link is read from the link's folder, wherever turbo runs from.
    @Test func linkReadsARelativeLinkFromItsFolder() throws {
        let scratch = Scratch()
        var environment = environment(scratch)
        let binary = scratch.url.appending(path: "Turbo MLX.app/Contents/MacOS/turbo")
        write("#!/bin/sh", to: binary)
        environment.executablePath = binary.path
        let built = scratch.url.appending(path: "build/bin/turbo")
        write("#!/bin/sh", to: built)
        write("#!/bin/sh", to: built.deletingLastPathComponent().appending(path: "turbo-engine"))
        let bin = scratch.url.appending(path: "bin", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(atPath: bin.appending(path: "turbo").path, withDestinationPath: "../build/bin/turbo")
        let captured = Captured()
        #expect(run(["link", bin.path], environment, captured: captured) == 0, "\(captured.err)")
    }

    /// LTX's Quality mode has its own steps and guidance: --json says so.
    @Test func modelsJSONDescribesQualityMode() {
        let scratch = Scratch()
        let captured = Captured()
        #expect(run(["models", "--json"], environment(scratch), captured: captured) == 0)
        let rows = (try? JSONSerialization.jsonObject(with: Data(captured.out.utf8))) as? [[String: Any]] ?? []
        let ltx = rows.first { $0["id"] as? String == "dgrauet/ltx-2.3-mlx-q4" }
        let quality = (ltx?["defaults"] as? [String: Any])?["quality"] as? [String: Any]
        #expect(quality?["steps"] as? Int == 30)
        #expect(quality?["guidance_range"] as? [Double] == [1, 7])
        let zImage = rows.first { $0["id"] as? String == "mflux-community/z-image-turbo-mflux-q4" }
        #expect((zImage?["defaults"] as? [String: Any])?["quality"] == nil)
    }

    /// Another program called turbo (Turborepo's) is never replaced.
    @Test func linkLeavesAnotherTurboAlone() throws {
        let scratch = Scratch()
        var environment = environment(scratch)
        let binary = scratch.url.appending(path: "Turbo MLX.app/Contents/MacOS/turbo")
        write("#!/bin/sh", to: binary)
        environment.executablePath = binary.path
        let bin = scratch.url.appending(path: "bin", directoryHint: .isDirectory)
        let other = bin.appending(path: "turbo")
        write("#!/bin/sh\necho turborepo", to: other)
        let captured = Captured()
        #expect(run(["link", bin.path], environment, captured: captured) == ExitCode.usage.rawValue)
        #expect(captured.err.contains(other.path))
        #expect((try? String(contentsOf: other, encoding: .utf8))?.contains("turborepo") == true)
    }

    /// `turbo --version` says what it is: a script can tell it from another `turbo` (Turborepo's).
    @Test func versionNamesTurboMLX() {
        let captured = Captured()
        #expect(run(["--version"], environment(Scratch()), captured: captured) == 0)
        #expect(captured.out.contains("Turbo MLX"))
    }
}
