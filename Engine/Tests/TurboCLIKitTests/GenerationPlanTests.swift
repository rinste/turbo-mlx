import Foundation
import Testing
@testable import TurboCLIKit

/// The requests must be the ones the app sends for the same settings (AppModel.generate,
/// WorkerCommand.params): the engine has no defaults of its own.
@Suite struct GenerationPlanTests {
    let path = URL(fileURLWithPath: "/models/snapshot")
    let output = URL(fileURLWithPath: "/out/a.png")

    func options(_ model: String, _ prompt: String? = "a red fox", configure: (inout GenerateOptions) -> Void = { _ in }) -> GenerateOptions {
        var options = GenerateOptions(model: model)
        options.prompt = prompt
        configure(&options)
        return options
    }

    func plan(_ id: String, memory: Double = 64, _ configure: (inout GenerateOptions) -> Void = { _ in }) throws -> GenerationPlan {
        try GenerationPlan(options: options(id, configure: configure), model: catalogModel(id), memory: memory,
                           pictureSize: { _ in PixelSize(width: 1000, height: 800) })
    }

    @Test func aTextToImageGetsTheModelsDefaults() throws {
        let plan = try plan("mflux-community/z-image-turbo-mflux-q4")
        let request = plan.request(seed: 7, output: output, modelPath: path, textEncoderPath: nil)
        #expect(request.model["family"] as? String == "z-image-turbo")
        #expect(request.model["path"] as? String == "/models/snapshot")
        #expect(request.model["name"] as? String == "mflux-community/z-image-turbo-mflux-q4")
        #expect(request.model["variant"] as? String == "")
        #expect(request.model["low_ram"] as? Bool == false)
        #expect(request.params["prompt"] as? String == "a red fox")
        #expect(request.params["seed"] as? Int == 7)
        #expect(request.params["steps"] as? Int == 9)
        #expect(request.params["guidance"] as? Double == 1)
        #expect(request.params["width"] as? Int == 1024)
        #expect(request.params["height"] as? Int == 1024)
        #expect(request.params["flatten_alpha"] as? Bool == true)
        #expect(request.params["output"] as? String == "/out/a.png")
        #expect(request.params["upcoming_prompts"] as? [String] == [])
        #expect(request.params["negative_prompt"] == nil)
        #expect(plan.fileExtension == "png")
    }

    @Test func saveMemoryDefaultsOnBelow64GBAsTheAppsFirstLaunch() throws {
        #expect(try plan("mflux-community/z-image-turbo-mflux-q4", memory: 32).lowMemory)
        #expect(try !plan("mflux-community/z-image-turbo-mflux-q4", memory: 64).lowMemory)
        #expect(try !plan("mflux-community/z-image-turbo-mflux-q4", memory: 32) { $0.saveMemory = false }.lowMemory)
    }

    @Test func anAspectKeepsAboutTheResolutionSquared() throws {
        let plan = try plan("mflux-community/z-image-turbo-mflux-q4") { $0.aspect = .landscape16x9; $0.resolution = 1024 }
        #expect(plan.size == AspectRatio.landscape16x9.size(base: 1024))
    }

    @Test func aSizeIsSnappedToTheFamilysMultiple() throws {
        #expect(try plan("mflux-community/z-image-turbo-mflux-q4") { $0.size = PixelSize(width: 1000, height: 700) }.size
            == PixelSize(width: 1008, height: 704))
        #expect(try plan("mlx-community/SenseNova-U1.5-8B-MoT-8step-4bit") { $0.size = PixelSize(width: 1000, height: 700) }.size
            == PixelSize(width: 992, height: 704))
    }

    @Test func stepsOutsideTheModelsRangeAreRefusedWithTheRange() {
        #expect(throws: CLIError.self) { try plan("mflux-community/z-image-turbo-mflux-q4") { $0.steps = 50 } }
        do { _ = try plan("mflux-community/z-image-turbo-mflux-q4") { $0.steps = 50 } } catch let error as CLIError {
            #expect(error.code == .usage)
            #expect(error.message.contains("4…20") || error.message.contains("4-20"))
        } catch {}
    }

    @Test func guidanceAndTheNegativePromptOnlyWhereTheModelHasThem() throws {
        #expect(throws: CLIError.self) { try plan("mflux-community/z-image-turbo-mflux-q4") { $0.guidance = 4 } }
        let qwen = try plan("mflux-community/qwen-image-2512-mflux-q4") { $0.negativePrompt = "blurry" }
        let request = qwen.request(seed: 1, output: output, modelPath: path, textEncoderPath: nil)
        #expect(request.params["guidance"] as? Double == 4)
        #expect(request.params["steps"] as? Int == 20)
        #expect(request.params["negative_prompt"] as? String == "blurry")
        // Guidance 1 has no unconditional pass for the negative prompt to steer.
        let off = try plan("mflux-community/qwen-image-2512-mflux-q4") { $0.negativePrompt = "blurry"; $0.guidance = 1 }
        #expect(off.request(seed: 1, output: output, modelPath: path, textEncoderPath: nil).params["negative_prompt"] == nil)
    }

    @Test func anEditSendsItsPictures() throws {
        let one = try plan("mflux-community/qwen-image-edit-2511-mflux-q4") { $0.images = ["/in/a.png"] }
        #expect(one.request(seed: 1, output: output, modelPath: path, textEncoderPath: nil).params["image"] as? String == "/in/a.png")
        let two = try plan("mflux-community/flux2-klein-4b-mflux-q4") { $0.images = ["/in/a.png", "/in/b.png"] }
        let params = two.request(seed: 1, output: output, modelPath: path, textEncoderPath: nil).params
        #expect(params["images"] as? [String] == ["/in/a.png", "/in/b.png"])
        #expect(params["image"] == nil)
    }

    @Test func aModelThatNeedsAPictureRefusesToRunWithout() {
        for id in ["mflux-community/qwen-image-edit-2511-mflux-q4", "numz/SeedVR2_comfyUI", "ddalcu/Idol-MLX-Serve-8bit"] {
            #expect(throws: CLIError.self, "\(id)") { try plan(id) }
        }
        #expect(throws: CLIError.self) { try plan("joeynyc/Ming-Image-0.1-Design-mflux-q8-te5") { $0.images = ["/in/a.png"] } }
        #expect(throws: CLIError.self) { try plan("mflux-community/z-image-turbo-mflux-q4") { $0.prompt = nil } }
    }

    @Test func aLoRAOnlyOnTheFamiliesThatTakeOne() throws {
        let lora = try plan("mflux-community/z-image-turbo-mflux-q4") { $0.loras = [LoRAOption(path: "/l/style.safetensors", scale: 0.7)] }
        let loras = lora.request(seed: 1, output: output, modelPath: path, textEncoderPath: nil).params["loras"] as? [[String: Any]]
        #expect(loras?.first?["path"] as? String == "/l/style.safetensors")
        #expect(loras?.first?["scale"] as? Double == 0.7)
        #expect(throws: CLIError.self) {
            try plan("joeynyc/Ming-Image-0.1-Design-mflux-q8-te5") { $0.loras = [LoRAOption(path: "/l/style.safetensors", scale: 1)] }
        }
    }

    /// Three at most go together, as in the app (ModelFamily.maxLoRAs), in the order given.
    @Test func upToThreeLoRAsGoTogether() throws {
        let some = (1...4).map { LoRAOption(path: "/l/\($0).safetensors", scale: Double($0) / 4) }
        let three = try plan("mflux-community/z-image-turbo-mflux-q4") { $0.loras = Array(some.prefix(3)) }
        let sent = three.request(seed: 1, output: output, modelPath: path, textEncoderPath: nil).params["loras"] as? [[String: Any]]
        #expect(sent?.compactMap { $0["path"] as? String } == ["/l/1.safetensors", "/l/2.safetensors", "/l/3.safetensors"])
        #expect(sent?.compactMap { $0["scale"] as? Double } == [0.25, 0.5, 0.75])
        #expect(throws: CLIError.self) { try self.plan("mflux-community/z-image-turbo-mflux-q4") { $0.loras = some } }
    }

    /// Z-Image and Qwen-Image start from the picture; FLUX.2 Klein edits it unless given a strength
    /// (GenerationSettings.startsFromImage). The engine takes the part kept.
    @Test func anImageStartsFromAPictureByItsStrength() throws {
        func params(_ id: String, _ configure: (inout GenerateOptions) -> Void) throws -> [String: Any] {
            try plan(id, configure).request(seed: 1, output: output, modelPath: path, textEncoderPath: nil).params
        }
        let zImage = try params("mflux-community/z-image-turbo-mflux-q4") { $0.images = ["/in/a.png"] }
        #expect(zImage["image"] as? String == "/in/a.png")
        #expect(zImage["image_strength"] as? Double == 0.25)
        #expect(try params("mflux-community/z-image-turbo-mflux-q4") { $0.images = ["/in/a.png"]; $0.strength = 0.3 }["image_strength"] as? Double == 0.7)
        #expect(try params("mflux-community/flux2-klein-4b-mflux-q4") { $0.images = ["/in/a.png"] }["image_strength"] == nil)
        #expect(try params("mflux-community/flux2-klein-4b-mflux-q4") { $0.images = ["/in/a.png"]; $0.strength = 0.5 }["image_strength"] as? Double == 0.5)
        #expect(throws: CLIError.self) { try self.plan("mflux-community/z-image-turbo-mflux-q4") { $0.strength = 0.5 } }
        #expect(throws: CLIError.self) { try self.plan("black-forest-labs/flux-3-image-klein") { $0.images = ["/in/a.png"]; $0.strength = 0.5 } }
        #expect(throws: CLIError.self) {
            try self.plan("mflux-community/flux2-klein-4b-mflux-q4") { $0.images = ["/in/a.png", "/in/b.png"]; $0.strength = 0.5 }
        }
    }

    /// Without a size or an aspect, an edit and a clip keep their picture's shape (1000 × 800 here).
    @Test func theShapeIsThePicturesUnlessAsked() throws {
        let klein = "mflux-community/flux2-klein-4b-mflux-q4"
        #expect(try plan(klein).size == PixelSize(width: 1024, height: 1024))
        #expect(try plan(klein) { $0.images = ["/in/a.png"] }.size == PixelSize.fitting(ratio: 1.25, base: 1024))
        #expect(try plan(klein) { $0.images = ["/in/a.png"]; $0.aspect = .square }.size == PixelSize(width: 1024, height: 1024))
        #expect(try plan(klein) { $0.images = ["/in/a.png"]; $0.size = PixelSize(width: 512, height: 768) }.size == PixelSize(width: 512, height: 768))
        #expect(try plan("dgrauet/ltx-2.5-mlx-q4") { $0.images = ["/in/a.png"] }.size == PixelSize(width: 704, height: 576))
    }

    /// 1080p, 1440p and 4K name the short side; LTX makes the clip on its grid of 64 and the engine
    /// cuts it back, as the app asks it to (WorkerCommand.params).
    @Test func aLargeClipIsMadeOnTheGridAndCutBack() throws {
        func params(_ configure: (inout GenerateOptions) -> Void) throws -> [String: Any] {
            try plan("dgrauet/ltx-2.5-mlx-q4", configure).request(seed: 1, output: output, modelPath: path, textEncoderPath: nil).params
        }
        let hd = try params { $0.resolution = 1080; $0.aspect = .landscape16x9; $0.duration = 1 }
        #expect([hd["width"], hd["height"], hd["video_width"], hd["video_height"]].compactMap { $0 as? Int } == [1920, 1088, 1920, 1080])
        let tall = try params { $0.resolution = 2160; $0.aspect = .portrait9x16; $0.duration = 1 }
        #expect([tall["video_width"], tall["video_height"]].compactMap { $0 as? Int } == [2160, 3840])
        let custom = try params { $0.size = PixelSize(width: 700, height: 500) }
        #expect([custom["width"], custom["height"], custom["video_width"], custom["video_height"]].compactMap { $0 as? Int } == [704, 512, 700, 500])
        let usual = try params { $0.resolution = 768; $0.aspect = .landscape16x9 }
        #expect(usual["video_width"] == nil)
        #expect(try plan("dgrauet/ltx-2.5-mlx-q4") { $0.resolution = 1080; $0.duration = 1 }.size.isExperimentalClip)
        #expect(throws: CLIError.self) { try self.plan("dgrauet/ltx-2.5-mlx-q4") { $0.resolution = 1200 } }
    }

    @Test func aClipHas8kPlus1FramesSidesOf64AndItsTextEncoder() throws {
        let plan = try plan("dgrauet/ltx-2.3-mlx-q4") {
            $0.duration = 5; $0.fps = 24; $0.aspect = .square; $0.images = ["/in/first.png"]; $0.lastImage = "/in/last.png"
        }
        let request = plan.request(seed: 3, output: URL(fileURLWithPath: "/out/a.mp4"), modelPath: path,
                                   textEncoderPath: URL(fileURLWithPath: "/models/gemma"))
        #expect(request.params["frames"] as? Int == 121)
        #expect(request.params["fps"] as? Double == 24)
        #expect(request.params["width"] as? Int == 640)
        #expect(request.params["image"] as? String == "/in/first.png")
        #expect(request.params["last_image"] as? String == "/in/last.png")
        #expect(request.params["steps"] as? Int == 8)
        #expect(request.model["text_encoder_path"] as? String == "/models/gemma")
        #expect(plan.fileExtension == "mp4")
    }

    @Test func ltxQualityModeHasItsOwnStepsAndGuidance() throws {
        let plan = try plan("dgrauet/ltx-2.3-mlx-q4") { $0.quality = true }
        let params = plan.request(seed: 3, output: output, modelPath: path, textEncoderPath: nil).params
        #expect(params["quality"] as? Bool == true)
        #expect(params["steps"] as? Int == 30)
        #expect(params["guidance"] as? Double == 3)
        #expect(throws: CLIError.self) { try self.plan("mflux-community/z-image-turbo-mflux-q4") { $0.quality = true } }
    }

    @Test func ltx25PicksItsOwnLength() throws {
        let plan = try plan("dgrauet/ltx-2.5-mlx-q4") { $0.autoDuration = true }
        #expect(plan.request(seed: 3, output: output, modelPath: path, textEncoderPath: nil).params["auto_duration"] as? Bool == true)
        #expect(throws: CLIError.self) { try self.plan("dgrauet/ltx-2.3-mlx-q4") { $0.autoDuration = true } }
    }

    @Test func anUpscaleSendsItsPictureFactorAndNoPrompt() throws {
        let plan = try GenerationPlan(
            options: options("numz/SeedVR2_comfyUI", nil) { $0.images = ["/in/photo.png"]; $0.upscale = 3; $0.softness = 0.25 },
            model: catalogModel("numz/SeedVR2_comfyUI"), memory: 64, pictureSize: { _ in PixelSize(width: 1000, height: 800) })
        let params = plan.request(seed: 1, output: output, modelPath: path, textEncoderPath: nil).params
        #expect(params["prompt"] as? String == "")
        #expect(params["image"] as? String == "/in/photo.png")
        #expect(params["upscale"] as? Double == 3)
        #expect(params["softness"] as? Double == 0.25)
        #expect(params["steps"] as? Int == 1)
        #expect(plan.size == Upscale.outputSize(of: PixelSize(width: 1000, height: 800), factor: 3))
    }

    /// The engine refuses a song without a description of the music (Music3Error.noCaption), as
    /// the app does: lyrics or --instrumental do not replace it.
    @Test func aSongNeedsAPromptEvenInstrumental() {
        #expect(throws: CLIError.self) { try plan("mlx-community/MiniMax-Music3-4bit") { $0.prompt = nil; $0.instrumental = true } }
    }

    /// Ideogram puts back the pixels an edit did not change when the image lines up with its picture, so an edit
    /// with no size of its own takes the picture's, or its proportions where it is much larger than the resolution.
    @Test func anIdeogramEditLinesUpWithItsPicture() throws {
        let id = "mlx-community/Ideogram-4.6-dev-8bit"
        func size(_ picture: PixelSize, _ configure: (inout GenerateOptions) -> Void = { _ in }) throws -> PixelSize {
            try GenerationPlan(options: options(id) { $0.images = ["/in/a.png"]; configure(&$0) }, model: catalogModel(id), memory: 64,
                               pictureSize: { _ in picture }).size
        }
        #expect(try size(PixelSize(width: 1000, height: 750)) == PixelSize(width: 1008, height: 752))
        #expect(try size(PixelSize(width: 600, height: 450)) == PixelSize(width: 608, height: 448))
        for picture in [PixelSize(width: 4032, height: 3024), PixelSize(width: 3024, height: 4032), PixelSize(width: 1920, height: 1080)] {
            let made = try size(picture)
            #expect(made.width < picture.width && EditSize.linesUp(made, with: picture), "\(picture.width) × \(picture.height)")
        }
        // A format asked for is the one made.
        #expect(try size(PixelSize(width: 1000, height: 750)) { $0.aspect = .square } == PixelSize(width: 1024, height: 1024))
        #expect(!EditSize.linesUp(PixelSize(width: 1024, height: 1024), with: PixelSize(width: 1000, height: 750)))
    }

    /// Ideogram's reference tokens cover 32 × 32 pixels, a quarter of the others'.
    @Test func ideogramsPicturesWeighAQuarter() throws {
        let id = "mlx-community/Ideogram-4.6-dev-8bit"
        let plan = try GenerationPlan(options: options(id) { $0.images = ["/in/a.png"]; $0.size = PixelSize(width: 512, height: 512) },
                                      model: catalogModel(id), memory: 64, pictureSize: { _ in PixelSize(width: 2048, height: 1024) })
        #expect(abs(plan.references - 2.097152 / 4) < 0.001)
    }

    /// FLUX 3 reads up to ten references, FLUX.2 Klein four, Qwen-Image Edit three
    /// (ModelFamily.maxReferenceImages); the rest one.
    @Test func severalReferencesWhereTheEngineReadsThem() throws {
        let three = ["/in/a.png", "/in/b.png", "/in/c.png"]
        _ = try plan("black-forest-labs/flux-3-image-klein") { $0.images = three }
        #expect(throws: CLIError.self) {
            try self.plan("black-forest-labs/flux-3-image-klein") { $0.images = (0..<11).map { "/in/\($0).png" } }
        }
        #expect(throws: CLIError.self) { try self.plan("mlx-community/SenseNova-U1.5-8B-MoT-8step-4bit") { $0.images = three } }
        _ = try plan("mflux-community/flux2-klein-4b-mflux-q4") { $0.images = three }
        #expect(throws: CLIError.self) { try self.plan("mflux-community/flux2-klein-4b-mflux-q4") { $0.images = three + three } }
    }

    /// Guidance goes from 1 to 7, as the app's slider (GenerationSettings.guidanceRange).
    @Test func guidanceIsWithinTheAppsRange() throws {
        _ = try plan("mflux-community/qwen-image-2512-mflux-q4") { $0.guidance = 7 }
        #expect(throws: CLIError.self) { try self.plan("mflux-community/qwen-image-2512-mflux-q4") { $0.guidance = 25 } }
        #expect(throws: CLIError.self) { try self.plan("mflux-community/qwen-image-2512-mflux-q4") { $0.guidance = 0.5 } }
    }

    /// Idol makes a multiple of 32 Gaussians (IdolError.validate).
    @Test func gaussiansAreAMultipleOf32() {
        #expect(throws: CLIError.self) {
            try GenerationPlan(options: self.options("ddalcu/Idol-MLX-Serve-8bit", nil) { $0.images = ["/in/toy.png"]; $0.gaussians = 100_010 },
                               model: catalogModel("ddalcu/Idol-MLX-Serve-8bit"), memory: 64, pictureSize: { _ in nil })
        }
    }

    @Test func aSongNeedsLyricsOrInstrumental() throws {
        #expect(throws: CLIError.self) { try plan("mlx-community/MiniMax-Music3-4bit") }
        let song = try plan("mlx-community/MiniMax-Music3-4bit") { $0.instrumental = true; $0.duration = 30 }
        let params = song.request(seed: 1, output: output, modelPath: path, textEncoderPath: nil).params
        #expect(params["lyrics"] as? String == "[instrumental]")
        #expect(params["duration"] as? Double == 30)
        #expect(params["width"] as? Int == 0)
        #expect(song.fileExtension == "wav")
    }

    @Test func aSoundEffectsLengthIsInTenths() throws {
        let plan = try plan("mlx-community/MOSS-SoundEffect-v2.0-bf16") { $0.duration = 2.34 }
        #expect(plan.request(seed: 1, output: output, modelPath: path, textEncoderPath: nil).params["duration"] as? Double == 2.3)
        #expect(throws: CLIError.self) { try self.plan("mlx-community/MOSS-SoundEffect-v2.0-bf16") { $0.duration = 60 } }
    }

    @Test func a3DObjectTakesAPictureAndItsDetail() throws {
        let plan = try GenerationPlan(
            options: options("ddalcu/Idol-MLX-Serve-8bit", nil) { $0.images = ["/in/toy.png"]; $0.gaussians = 131_072; $0.objectMode = "real" },
            model: catalogModel("ddalcu/Idol-MLX-Serve-8bit"), memory: 64, pictureSize: { _ in nil })
        let params = plan.request(seed: 1, output: output, modelPath: path, textEncoderPath: nil).params
        #expect(params["num_gaussians"] as? Int == 131_072)
        #expect(params["mode"] as? String == "real")
        #expect(params["image"] as? String == "/in/toy.png")
        #expect(plan.fileExtension == "glb")
    }

    @Test func transparencyIsMingsAndHalfPrecisionTheFamiliesThatHaveIt() throws {
        let ming = try plan("joeynyc/Ming-Image-0.1-Design-mflux-q8-te5") { $0.transparent = true }
        #expect(ming.request(seed: 1, output: output, modelPath: path, textEncoderPath: nil).params["flatten_alpha"] as? Bool == false)
        #expect(throws: CLIError.self) { try self.plan("mflux-community/z-image-turbo-mflux-q4") { $0.transparent = true } }
        let half = try plan("mflux-community/z-image-turbo-mflux-q4") { $0.halfPrecision = true }
        #expect(half.request(seed: 1, output: output, modelPath: path, textEncoderPath: nil).params["precision"] as? String == "bf16")
        #expect(throws: CLIError.self) { try self.plan("joeynyc/Ming-Image-0.1-Design-mflux-q8-te5") { $0.halfPrecision = true } }
    }

    @Test func quantizeAndVariantGoWithTheModel() throws {
        let flux3 = try plan("black-forest-labs/flux-3-image-klein")
        let model = flux3.request(seed: 1, output: output, modelPath: path, textEncoderPath: nil).model
        #expect(model["quantize"] as? Int == 8)
        #expect(model["variant"] as? String == "flux3-image-klein")
    }

    @Test func theCommandLineIsTheWiresJSON() throws {
        let request = try plan("mflux-community/z-image-turbo-mflux-q4").request(seed: 7, output: output, modelPath: path, textEncoderPath: nil)
        let line = request.commandLine(id: "job-1")
        #expect(!line.contains("\n"))
        let decoded = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any]
        #expect(decoded?["cmd"] as? String == "generate")
        #expect(decoded?["id"] as? String == "job-1")
        #expect((decoded?["params"] as? [String: Any])?["output"] as? String == "/out/a.png")
    }
}

@Suite struct MemoryCheckTests {
    @Test func aRequestTheMacCannotHoldIsRefusedWithARemedy() throws {
        let qwen = catalogModel("mflux-community/qwen-image-2512-mflux-q4")
        var options = GenerateOptions(model: qwen.id)
        options.prompt = "x"
        options.saveMemory = false
        let plan = try GenerationPlan(options: options, model: qwen, memory: 24, pictureSize: { _ in nil })
        let blocker = plan.memoryBlocker(memory: 24, models: ModelCatalog.builtIn)
        #expect(blocker?.contains("--save-memory") == true)
        #expect(plan.memoryBlocker(memory: 128, models: ModelCatalog.builtIn) == nil)
    }

    /// What another engine already holds (the app's, with its last model resident) is not available.
    @Test func memoryHeldByAnotherEngineCounts() throws {
        let zImage = catalogModel("mflux-community/z-image-turbo-mflux-q4")
        var options = GenerateOptions(model: zImage.id)
        options.prompt = "x"
        let plan = try GenerationPlan(options: options, model: zImage, memory: 24, pictureSize: { _ in nil })
        #expect(plan.memoryBlocker(memory: 24, models: ModelCatalog.builtIn) == nil)
        let blocker = plan.memoryBlocker(memory: 24, models: ModelCatalog.builtIn, heldElsewhere: 18)
        #expect(blocker?.contains("Turbo MLX") == true)
        #expect(blocker?.contains("18 GB") == true)
    }

    /// An idle engine's own footprint (Metal, MLX: a few hundred MB) is not a model in the way.
    @Test func aSmallFootprintElsewhereIsIgnored() throws {
        let zImage = catalogModel("mflux-community/z-image-turbo-mflux-q4")
        var options = GenerateOptions(model: zImage.id)
        options.prompt = "x"
        options.saveMemory = false
        // A Mac where the request fits with 0.2 GB to spare.
        let peak = try #require(MemoryEstimate.peak(model: zImage, size: PixelSize(width: 1024, height: 1024), frames: nil, lowMemory: false, memory: 32))
        let memory = peak + 2.5 + 0.2
        let plan = try GenerationPlan(options: options, model: zImage, memory: memory, pictureSize: { _ in nil })
        #expect(plan.memoryBlocker(memory: memory, models: ModelCatalog.builtIn) == nil)
        #expect(plan.memoryBlocker(memory: memory, models: ModelCatalog.builtIn, heldElsewhere: 0.4) == nil)
    }

    /// The remedies are judged against what is really left: Save memory before "quit the app" when it fits.
    @Test func theRemedyFitsWhatTheAppLeaves() throws {
        let qwen = catalogModel("mflux-community/qwen-image-2512-mflux-q4")
        var options = GenerateOptions(model: qwen.id)
        options.prompt = "x"
        options.saveMemory = false
        let plan = try GenerationPlan(options: options, model: qwen, memory: 64, pictureSize: { _ in nil })
        let blocker = plan.memoryBlocker(memory: 64, models: ModelCatalog.builtIn, heldElsewhere: 30)
        #expect(blocker?.contains("--save-memory") == true)
    }

    /// A picture's tokens go through every pass: ten of them weigh on a Mac the image alone fits.
    @Test func referencePicturesAndLoRAsWeighOnTheMemory() throws {
        let klein = catalogModel("mflux-community/flux2-klein-4b-mflux-q4")
        var options = GenerateOptions(model: klein.id)
        options.prompt = "x"
        options.size = PixelSize(width: 512, height: 512)
        options.images = (1...4).map { "/in/\($0).png" }
        let plan = try GenerationPlan(options: options, model: klein, memory: 16, pictureSize: { _ in PixelSize(width: 2048, height: 2048) })
        #expect(abs(plan.references - 4 * 1.048576) < 0.001)
        let alone = try #require(MemoryEstimate.peak(model: klein, size: plan.size, frames: nil, lowMemory: true))
        // Room for the image alone, not for its pictures.
        let memory = alone + 2.5 + 0.1
        #expect(plan.memoryBlocker(memory: memory, models: ModelCatalog.builtIn)?.contains("fewer --image") == true)
        options.images = []
        options.loras = [LoRAOption(path: "/l/a", scale: 1), LoRAOption(path: "/l/b", scale: 1)]
        let styled = try GenerationPlan(options: options, model: klein, memory: 16, pictureSize: { _ in nil })
        #expect(styled.memoryBlocker(memory: memory, models: ModelCatalog.builtIn) == nil)
        #expect(styled.memoryBlocker(memory: memory, models: ModelCatalog.builtIn, loraGigabytes: 1)?.contains("fewer LoRAs") == true)
    }

    @Test func aModelNoSizeFitsSaysSo() throws {
        let ltx = catalogModel("dgrauet/ltx-2.3-mlx-q8")
        var options = GenerateOptions(model: ltx.id)
        options.prompt = "x"
        let plan = try GenerationPlan(options: options, model: ltx, memory: 8, pictureSize: { _ in nil })
        #expect(plan.memoryBlocker(memory: 8, models: ModelCatalog.builtIn) != nil)
    }
}
