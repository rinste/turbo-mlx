import Foundation
import Testing
@testable import TurboCLIKit

@Suite struct ModelResolverTests {
    let models = ModelCatalog.builtIn

    @Test func theRepoIdTheNameAfterTheSlashOrAnyCase() throws {
        let id = "mflux-community/z-image-turbo-mflux-q4"
        #expect(try ModelResolver.resolve(id, in: models).id == id)
        #expect(try ModelResolver.resolve("z-image-turbo-mflux-q4", in: models).id == id)
        #expect(try ModelResolver.resolve("Z-IMAGE-TURBO-MFLUX-Q4", in: models).id == id)
    }

    @Test func aPartThatNamesOneModel() throws {
        #expect(try ModelResolver.resolve("seedvr2", in: models).family == .seedVR2)
        #expect(try ModelResolver.resolve("ltx-2.5", in: models).family == .ltx25)
    }

    @Test func aPartThatNamesSeveralListsThem() {
        do {
            _ = try ModelResolver.resolve("z-image-turbo", in: models)
            Issue.record("resolved an ambiguous name")
        } catch let error as CLIError {
            #expect(error.code == .usage)
            #expect(error.message.contains("mflux-community/z-image-turbo-mflux-q4"))
            #expect(error.message.contains("mflux-community/z-image-turbo-mflux-q8"))
        } catch { Issue.record("\(error)") }
    }

    @Test func anUnknownModelPointsAtTheList() {
        do {
            _ = try ModelResolver.resolve("stable-diffusion-xl", in: models)
            Issue.record("resolved an unknown model")
        } catch let error as CLIError {
            #expect(error.code == .modelUnavailable)
            #expect(error.message.contains("turbo models"))
        } catch { Issue.record("\(error)") }
    }

    @Test func everyCatalogModelResolvesByItsShortName() throws {
        for model in models {
            #expect(try ModelResolver.resolve(model.shortID, in: models).id == model.id)
        }
    }
}
