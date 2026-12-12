import Foundation

/// The tokens reference images add to each pass of a model that reads them beside its image: they
/// take time (`TimeEstimate`) and memory (`MemoryEstimate`), in the app and in `turbo`.
nonisolated enum ReferenceTokens {
    /// Those of `pictures`, in order, for an image of `size`.
    static func count(of pictures: [PixelSize], family: ModelFamily, size: PixelSize) -> Double {
        switch family {
        case .flux3Klein where pictures.count == 1: Double(flux3Single(pictures[0]))
        case .flux2Klein, .flux3Klein: Double(pictures.map(klein).reduce(0, +))
        // Each at about the image's size; it always has one.
        case .qwenImageEdit: Double(size.width * size.height) / 256 * Double(max(pictures.count, 1))
        case .ideogram46: Double(ideogram(pictures, size: size))
        default: 0
        }
    }

    /// The megapixels they count as in `MemoryEstimate.peak`. Qwen-Image Edit's figures were
    /// measured with a picture: only those after it count.
    static func megapixels(of pictures: [PixelSize], family: ModelFamily, size: PixelSize) -> Double {
        let counted = family == .qwenImageEdit ? Array(pictures.dropFirst()) : pictures
        return counted.isEmpty ? 0 : count(of: counted, family: family, size: size) * 256 / 1_000_000
    }

    /// FLUX.2 Klein, as the engine encodes a picture (`KleinReference`): in its own proportions at most
    /// about a megapixel, sides cut to multiples of 16, a token per 16 × 16 pixels. FLUX 3 reads each
    /// of several pictures the same way (`Flux3References.prepareMultiReference`).
    private static func klein(_ picture: PixelSize) -> Int {
        let width = Double(picture.width), height = Double(picture.height)
        guard width > 0, height > 0 else { return 0 }
        let scale = min(1, (1_048_576 / (width * height)).squareRoot())
        return (Int((width * scale).rounded()) / 16) * (Int((height * scale).rounded()) / 16)
    }

    /// FLUX 3 reads a single picture whole, on a canvas of up to 4 MP (`Flux3References`).
    private static func flux3Single(_ picture: PixelSize) -> Int {
        let width = Double(picture.width), height = Double(picture.height)
        guard width > 0, height > 0 else { return 0 }
        let scale = min(1, (4_194_304 / (width * height)).squareRoot(), 4096 / max(width, height))
        func canvas(_ side: Double) -> Int { min(4096, max(64, (Int((side * scale).rounded()) + 15) / 16 * 16)) }
        return (canvas(width) / 16) * (canvas(height) / 16)
    }

    /// Ideogram, a token per 32 × 32 pixels: a single picture at up to 4 MP, each of several at up to one; the
    /// first, when the image lines up with it, at the image's size (`IdeogramReferences.plan`).
    private static func ideogram(_ pictures: [PixelSize], size: PixelSize) -> Int {
        pictures.enumerated().map { index, picture in
            guard picture.width > 0, picture.height > 0 else { return 0 }
            let aligned = index == 0 && EditSize.linesUp(size, with: picture)
            let width = Double(picture.width), height = Double(picture.height)
            let limit = aligned ? Double(size.width * size.height) : pictures.count == 1 ? 4_194_304 : 1_048_576
            let scale = min(1, (limit / (width * height)).squareRoot())
            return max(1, Int(width * scale) / 32) * max(1, Int(height * scale) / 32)
        }.reduce(0, +)
    }
}
