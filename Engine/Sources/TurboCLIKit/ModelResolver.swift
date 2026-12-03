import Foundation

extension ModelCatalog {
    /// SeedVR2 3B, what `turbo upscale` runs.
    static let upscalerID = "numz/SeedVR2_comfyUI"
}

extension ModelFamily {
    /// The input pictures the engine reads: FLUX 3 up to ten (Flux3References.maxReferences),
    /// FLUX.2 Klein and Qwen-Image Edit any number (nil), the others one.
    var referenceLimit: Int? {
        switch self {
        case .flux3Klein: 10
        case .flux2Klein, .qwenImageEdit: nil
        default: 1
        }
    }
}

extension ModelDescriptor {
    /// The repository's name without its owner (`z-image-turbo-mflux-q4`): enough on the command line.
    var shortID: String {
        id.split(separator: "/").last.map(String.init) ?? id
    }
}

/// Finds the catalog model a command names: its id, the part after the slash, or any part of the
/// id that only one model has, in any case.
enum ModelResolver {
    static func resolve(_ query: String, in models: [ModelDescriptor]) throws -> ModelDescriptor {
        let wanted = query.lowercased()
        if let exact = models.first(where: { $0.id.lowercased() == wanted || $0.shortID.lowercased() == wanted }) {
            return exact
        }
        let matches = models.filter { $0.id.lowercased().contains(wanted) || $0.shortName.lowercased() == wanted }
        if matches.count == 1 { return matches[0] }
        if matches.isEmpty {
            throw CLIError(.modelUnavailable, "no model \(query) in the catalog: turbo models lists them")
        }
        throw CLIError.usage("\(query) names \(matches.count) models; say which:\n" + matches.map { "  \($0.id)" }.joined(separator: "\n"))
    }
}
