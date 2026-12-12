import Foundation
import Testing
import TurboEngineCore
@testable import TurboCLIKit

/// The app's catalog, which the tool shares, against the engine the tool runs in-process.
@Suite struct EngineCatalogTests {
    @Test func everyFamilyOfTheCatalogIsOneTheEngineRuns() {
        let engine = Set(Engine.families)
        // But Draw Things' models, which run there.
        let families = ModelFamily.allCases.filter(\.runsInEngine).map(\.rawValue)
        for family in families {
            #expect(engine.contains(family), "\(family) is in the catalog, not in the engine")
        }
        #expect(engine == Set(families))
    }

    /// Every request the tool can build for a catalog model decodes as the engine's wire command.
    @Test func everyCatalogModelsRequestDecodesOnTheWire() throws {
        for model in ModelCatalog.builtIn {
            var options = GenerateOptions(model: model.id)
            if model.family.takesPrompt { options.prompt = "a lighthouse at dusk" }
            if model.family.requiresReferenceImage { options.images = ["/tmp/picture.png"] }
            if model.family.isSong { options.instrumental = true }
            let plan = try GenerationPlan(options: options, model: model, memory: 128, pictureSize: { _ in PixelSize(width: 1024, height: 768) })
            let output = URL(fileURLWithPath: "/tmp/out.\(plan.fileExtension)")
            let line = plan.request(seed: 1, output: output, modelPath: URL(fileURLWithPath: "/tmp/model"),
                                    textEncoderPath: URL(fileURLWithPath: "/tmp/encoder")).commandLine(id: "x")
            let command = try Wire.command(from: line)
            #expect(command.cmd == "generate")
            #expect(command.model?.family == model.family.rawValue)
            #expect(command.params?.output == output.path)
        }
    }

    /// The app knows which edits Ideogram lines up with their picture by the engine's own rule.
    @Test func editsLineUpAsTheEngineSays() {
        let sizes = [(1000, 750), (1008, 752), (992, 736), (1024, 768), (1024, 1024), (512, 384), (4032, 3024), (3024, 4032), (333, 1000), (2048, 1536)]
        for picture in sizes {
            for asked in sizes {
                let engine = IdeogramReferences.alignedSize(picture: picture, width: asked.0, height: asked.1) != nil
                let app = EditSize.linesUp(PixelSize(width: asked.0, height: asked.1), with: PixelSize(width: picture.0, height: picture.1))
                #expect(engine == app, "\(asked) from \(picture)")
            }
        }
    }

    /// The keys of what the app and the tool added since the wire was first written are the engine's.
    @Test func strengthLoRAsAndLargeClipsReachTheEngine() throws {
        func params(_ id: String, _ configure: (inout GenerateOptions) -> Void) throws -> GenerationParams? {
            var options = GenerateOptions(model: id)
            options.prompt = "a lighthouse at dusk"
            configure(&options)
            let model = try #require(ModelCatalog.builtIn.first { $0.id == id })
            let plan = try GenerationPlan(options: options, model: model, memory: 128, pictureSize: { _ in nil })
            return try Wire.command(from: plan.request(seed: 1, output: URL(fileURLWithPath: "/tmp/o"), modelPath: URL(fileURLWithPath: "/tmp/m"),
                                                       textEncoderPath: nil).commandLine(id: "x")).params
        }
        let image = try params("mflux-community/z-image-turbo-mflux-q4") {
            $0.images = ["/tmp/a.png"]
            $0.strength = 0.4
            $0.loras = [LoRAOption(path: "/tmp/a", scale: 0.5), LoRAOption(path: "/tmp/b", scale: 1)]
        }
        #expect(image?.imageStrength == 0.6)
        #expect(image?.loras?.count == 2)
        let clip = try params("dgrauet/ltx-2.5-mlx-q4") { $0.resolution = 1080; $0.aspect = .landscape16x9; $0.duration = 1 }
        #expect(clip?.height == 1088)
        #expect(clip?.videoHeight == 1080)
    }
}
