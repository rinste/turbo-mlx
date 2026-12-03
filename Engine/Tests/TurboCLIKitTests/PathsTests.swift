import Foundation
import Testing
@testable import TurboCLIKit

@Suite struct OutputPathTests {
    let directory = URL(fileURLWithPath: "/work", isDirectory: true)
    let now = Date(timeIntervalSince1970: 1_780_000_000)

    @Test func namedAsTheAppNamesItsHistoryInTheCurrentFolder() throws {
        let urls = try OutputPaths.urls(output: nil, directory: nil, currentDirectory: directory, seeds: [7, 8],
                                        fileExtension: "png", now: now, timeZone: TimeZone(identifier: "UTC")!, exists: { _ in false })
        #expect(urls.map(\.path) == ["/work/20260528-202640-7.png", "/work/20260528-202640-8.png"])
    }

    @Test func anOutDirRelativeToTheCurrentFolder() throws {
        let urls = try OutputPaths.urls(output: nil, directory: "renders", currentDirectory: directory, seeds: [7],
                                        fileExtension: "mp4", now: now, timeZone: TimeZone(identifier: "UTC")!, exists: { _ in false })
        #expect(urls.map(\.path) == ["/work/renders/20260528-202640-7.mp4"])
    }

    @Test func anExistingFileIsNeverOverwritten() throws {
        let taken = "/work/20260528-202640-7.png"
        let urls = try OutputPaths.urls(output: nil, directory: nil, currentDirectory: directory, seeds: [7],
                                        fileExtension: "png", now: now, timeZone: TimeZone(identifier: "UTC")!, exists: { $0.path == taken })
        #expect(urls.map(\.path) == ["/work/20260528-202640-7-2.png"])
    }

    @Test func oneOutForOneFileEachSeedForSeveral() throws {
        let one = try OutputPaths.urls(output: "hero.png", directory: nil, currentDirectory: directory, seeds: [7],
                                       fileExtension: "png", now: now, timeZone: .current, exists: { _ in false })
        #expect(one.map(\.path) == ["/work/hero.png"])
        let several = try OutputPaths.urls(output: "/tmp/hero.png", directory: nil, currentDirectory: directory, seeds: [7, 9],
                                           fileExtension: "png", now: now, timeZone: .current, exists: { _ in false })
        #expect(several.map(\.path) == ["/tmp/hero-7.png", "/tmp/hero-9.png"])
    }

    @Test func theExtensionIsTheMediasOwn() {
        #expect(throws: CLIError.self) {
            try OutputPaths.urls(output: "hero.jpg", directory: nil, currentDirectory: directory, seeds: [7],
                                 fileExtension: "png", now: now, timeZone: .current, exists: { _ in false })
        }
    }
}

@Suite struct SeedTests {
    @Test func consecutiveFromAGivenSeedOrRandom() {
        #expect(Seeds.make(seed: 41, count: 3, random: { 0 }) == [41, 42, 43])
        var next = 10
        #expect(Seeds.make(seed: nil, count: 2, random: { next += 1; return next }) == [11, 12])
    }
}

@Suite struct ModelsFolderTests {
    let home = URL(fileURLWithPath: "/Users/me", isDirectory: true)

    @Test func byDefaultTheAppsDefaultTheHuggingFaceCache() {
        let folder = ModelsFolder.resolve(flag: nil, variables: [:], home: home, appPreferences: nil)
        #expect(folder.hub.path == "/Users/me/.cache/huggingface/hub")
        #expect(folder.source == .appDefault)
    }

    @Test func theFolderChosenInTheAppsSettings() {
        let home = FileManager.default.temporaryDirectory
        let preferences: [String: Any] = ["modelFolderPath": home.path, "modelFolderIsHub": true]
        let folder = ModelsFolder.resolve(flag: nil, variables: [:], home: home, appPreferences: preferences)
        #expect(folder.hub.standardizedFileURL.path == home.standardizedFileURL.path)
        #expect(folder.source == .appSettings)
        let notHub = ModelsFolder.resolve(flag: nil, variables: [:], home: home, appPreferences: ["modelFolderPath": home.path])
        #expect(notHub.hub.lastPathComponent == "hub")
    }

    @Test func aChosenFolderThatIsGoneFallsBackToTheDefault() {
        let preferences: [String: Any] = ["modelFolderPath": "/Volumes/Unplugged/models", "modelFolderIsHub": true]
        #expect(ModelsFolder.resolve(flag: nil, variables: [:], home: home, appPreferences: preferences).source == .appDefault)
    }

    @Test func theFlagThenTheVariableWin() {
        let preferences: [String: Any] = ["modelFolderPath": "/tmp", "modelFolderIsHub": true]
        let variable = ModelsFolder.resolve(flag: nil, variables: ["TURBO_MLX_MODELS_DIR": "/srv/models"], home: home, appPreferences: preferences)
        #expect(variable.hub.path == "/srv/models/hub")
        #expect(variable.source == .environment)
        let flag = ModelsFolder.resolve(flag: "/fast/hub", variables: ["TURBO_MLX_MODELS_DIR": "/srv/models"], home: home, appPreferences: preferences)
        #expect(flag.source == .flag)
        #expect(flag.hub.path == "/fast/hub")
    }

    @Test func theAppsPreferencesLiveInItsContainer() {
        #expect(ModelsFolder.appPreferencesURL(home: home).path
            == "/Users/me/Library/Containers/io.github.rinste.TurboMLX/Data/Library/Preferences/io.github.rinste.TurboMLX.plist")
    }
}

@Suite struct GenerationLockTests {
    @Test func oneHolderAtATime() {
        let scratch = Scratch()
        let url = scratch.url.appending(path: "turbo-mlx.lock")
        let first = GenerationLock(url: url)
        let second = GenerationLock(url: url)
        #expect(first.acquire() == .acquired)
        #expect(first.acquire() == .acquired)
        #expect(second.acquire() == .busy)
        #expect(second.isBusy)
        first.release()
        #expect(!second.isBusy)
        #expect(second.acquire() == .acquired)
        second.release()
    }

    @Test func aFolderThatCannotBeWrittenIsNotABlocker() {
        #expect(GenerationLock(url: URL(fileURLWithPath: "/dev/null/turbo-mlx.lock")).acquire() == .unavailable)
    }
}
