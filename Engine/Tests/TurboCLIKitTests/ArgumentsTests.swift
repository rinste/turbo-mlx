import Foundation
import Testing
@testable import TurboCLIKit

@Suite struct ArgumentsTests {
    @Test func generateTakesTheModelThePromptAndEveryOption() throws {
        let parsed = try Arguments.parse([
            "generate", "z-image-turbo-mflux-q4", "a red fox in the snow",
            "--negative", "blurry", "--aspect", "16:9", "--resolution", "1024", "--steps", "8",
            "--guidance", "2.5", "--seed", "7", "--count", "3", "--image", "a.png", "--image", "b.png",
            "--last-image", "end.png", "--lora", "style.safetensors", "--lora-scale", "0.8",
            "--duration", "5", "--fps", "25", "--save-memory", "--out-dir", "renders", "--json", "--yes", "--wait",
        ])
        guard case .generate(let options) = parsed.command else { Issue.record("not a generate: \(parsed.command)"); return }
        #expect(options.model == "z-image-turbo-mflux-q4")
        #expect(options.prompt == "a red fox in the snow")
        #expect(options.negativePrompt == "blurry")
        #expect(options.aspect == .landscape16x9)
        #expect(options.resolution == 1024)
        #expect(options.steps == 8)
        #expect(options.guidance == 2.5)
        #expect(options.seed == 7)
        #expect(options.count == 3)
        #expect(options.images == ["a.png", "b.png"])
        #expect(options.lastImage == "end.png")
        #expect(options.loras == [LoRAOption(path: "style.safetensors", scale: 0.8)])
        #expect(options.duration == 5)
        #expect(options.fps == 25)
        #expect(options.saveMemory == true)
        #expect(options.outDirectory == "renders")
        #expect(options.json && options.yes && options.wait)
    }

    /// Files are read when the command runs, not when it is parsed: `--help` and a typo must not
    /// depend on them.
    @Test func lyricsFileIsAPathUntilTheCommandRuns() throws {
        let parsed = try Arguments.parse(["generate", "MiniMax-Music3-4bit", "pop", "--lyrics-file", "/nowhere/song.txt"])
        guard case .generate(let options) = parsed.command else { Issue.record("not a generate"); return }
        #expect(options.lyricsFile == "/nowhere/song.txt")
        #expect(throws: CLIError.self) { try Arguments.parse(["generate", "m", "p", "--lyrics", "la", "--lyrics-file", "a.txt"]) }
    }

    @Test func sizeIsWidthByHeight() throws {
        let parsed = try Arguments.parse(["generate", "m", "p", "--size", "1280x720"])
        guard case .generate(let options) = parsed.command else { Issue.record("not a generate"); return }
        #expect(options.size == PixelSize(width: 1280, height: 720))
    }

    @Test func thePromptMayComeFromAFlagInstead() throws {
        let parsed = try Arguments.parse(["generate", "m", "--prompt", "a lighthouse", "--no-save-memory"])
        guard case .generate(let options) = parsed.command else { Issue.record("not a generate"); return }
        #expect(options.prompt == "a lighthouse")
        #expect(options.saveMemory == false)
    }

    @Test func upscaleIsAGenerationWithTheUpscaler() throws {
        let parsed = try Arguments.parse(["upscale", "photo.png", "--scale", "3", "--softness", "0.2", "--out", "big.png"])
        guard case .generate(let options) = parsed.command else { Issue.record("not a generate"); return }
        #expect(options.model == ModelCatalog.upscalerID)
        #expect(options.images == ["photo.png"])
        #expect(options.upscale == 3)
        #expect(options.softness == 0.2)
        #expect(options.output == "big.png")
    }

    @Test func modelsDirIsAcceptedBeforeOrAfterTheCommand() throws {
        #expect(try Arguments.parse(["--models-dir", "/m", "models"]).modelsDirectory == "/m")
        #expect(try Arguments.parse(["models", "--installed", "--models-dir", "/n"]).modelsDirectory == "/n")
        let parsed = try Arguments.parse(["models", "--installed", "--json"])
        #expect(parsed.command == .models(installedOnly: true, json: true))
    }

    @Test func theOtherCommands() throws {
        #expect(try Arguments.parse(["download", "x", "--json"]).command == .download(model: "x", quality: false, json: true))
        #expect(try Arguments.parse(["download", "x", "--quality"]).command == .download(model: "x", quality: true, json: false))
        #expect(try Arguments.parse(["remove", "x", "--yes"]).command == .remove(model: "x", yes: true))
        #expect(try Arguments.parse(["doctor", "--json"]).command == .doctor(json: true))
        #expect(try Arguments.parse(["link"]).command == .link(directory: nil))
        #expect(try Arguments.parse(["link", "/usr/local/bin"]).command == .link(directory: "/usr/local/bin"))
        #expect(try Arguments.parse(["--version"]).command == .version)
        #expect(try Arguments.parse([]).command == .help(nil))
        #expect(try Arguments.parse(["help", "generate"]).command == .help("generate"))
        #expect(try Arguments.parse(["generate", "--help"]).command == .help("generate"))
    }

    @Test func mistakesAreUsageErrors() {
        for arguments in [
            ["frobnicate"],
            ["generate"],
            ["generate", "m", "p", "--steps"],
            ["generate", "m", "p", "--steps", "many"],
            ["generate", "m", "p", "--size", "big"],
            ["generate", "m", "p", "--aspect", "5:1"],
            ["generate", "m", "p", "--bogus"],
            ["generate", "m", "p", "extra words"],
            ["generate", "m", "p", "--count", "0"],
            ["generate", "m", "p", "--size", "512x512", "--aspect", "1:1"],
            ["generate", "m", "p", "--out", "a.png", "--out-dir", "b"],
            ["upscale", "photo.png", "--scale", "5"],
            ["download"],
            ["models", "extra"],
        ] {
            #expect(throws: CLIError.self, "\(arguments)") { try Arguments.parse(arguments) }
            #expect((try? Arguments.parse(arguments)) == nil)
            do { _ = try Arguments.parse(arguments) } catch let error as CLIError {
                #expect(error.code == .usage, "\(arguments): \(error)")
            } catch {}
        }
    }

    @Test func everyCommandHasHelpWithAnExample() {
        for command in Arguments.commands {
            let help = Arguments.help(command)
            #expect(help.contains("turbo \(command)"), "\(command)")
            #expect(help.lowercased().contains("example"), "\(command)")
        }
    }

    /// Each --lora is followed by its own scale; one alone takes it from either side.
    @Test func everyLoRAHasItsScale() throws {
        func loras(_ words: [String]) throws -> [LoRAOption] {
            guard case .generate(let options) = try Arguments.parse(["generate", "m", "p"] + words).command else { return [] }
            return options.loras
        }
        #expect(try loras(["--lora", "a", "--lora-scale", "0.8", "--lora", "b", "--lora", "c", "--lora-scale", "0.5"])
            == [LoRAOption(path: "a", scale: 0.8), LoRAOption(path: "b", scale: 1), LoRAOption(path: "c", scale: 0.5)])
        #expect(try loras(["--lora-scale", "0.6", "--lora", "a", "--lora", "b"]) == [LoRAOption(path: "a", scale: 0.6), LoRAOption(path: "b", scale: 1)])
        #expect(throws: CLIError.self) { try loras(["--lora-scale", "0.6"]) }
    }

    @Test func strengthIsWithinTheAppsRange() throws {
        guard case .generate(let options) = try Arguments.parse(["generate", "m", "p", "--image", "a.png", "--strength", "0.4"]).command else {
            Issue.record("not a generation")
            return
        }
        #expect(options.strength == 0.4)
        #expect(throws: CLIError.self) { try Arguments.parse(["generate", "m", "p", "--image", "a.png", "--strength", "1.5"]) }
    }
}
