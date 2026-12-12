import Foundation
import Testing
import TurboEngineCore
@testable import TurboCLIKit

/// The app's catalog, which the tool shares, against the engine the tool runs in-process.
@Suite struct EngineCatalogTests {
    @Test func everyFamilyOfTheCatalogIsOneTheEngineRuns() {
        let engine = Set(Engine.families)
        for family in ModelFamily.allCases {
            #expect(engine.contains(family.rawValue), "\(family.rawValue) is in the catalog, not in the engine")
        }
        #expect(engine == Set(ModelFamily.allCases.map(\.rawValue)))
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
}
