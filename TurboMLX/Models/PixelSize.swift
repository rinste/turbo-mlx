import Foundation

nonisolated struct PixelSize: Hashable, Codable, Sendable {
    var width: Int
    var height: Int

    var megapixels: Double { Double(width * height) / 1_000_000 }

    /// Ming-Image (like most DiTs) needs both sides to be multiples of 16; LTX-2's two stages, 64.
    static func snapped(_ value: Double, multiple: Int = 16) -> Int {
        max(256, min(4096, Int((value / Double(multiple)).rounded()) * multiple))
    }

    /// A clip of this size as LTX makes it, sides rounded up to multiples of 64; the engine cuts the
    /// frames back to this size, at their middle, before writing them.
    var ltxRenderSize: PixelSize {
        PixelSize(width: ((width + 63) / 64) * 64, height: ((height + 63) / 64) * 64)
    }

    /// About `base`² pixels at this proportion (width over height), the way the models' aspect-ratio
    /// buckets were built.
    static func fitting(ratio: Double, base: Int, multiple: Int = 16) -> PixelSize {
        let area = Double(base * base)
        return PixelSize(width: snapped((area * ratio).squareRoot(), multiple: multiple),
                         height: snapped((area / ratio).squareRoot(), multiple: multiple))
    }

    /// Clips, experimental: the short side, in pixels, as 1080p, 1440p and 4K are named. Far above
    /// the sizes LTX-2 was made for, so slow, and not always as good.
    static let hdVideoResolutions = [1080, 1440, 2160]

    /// A clip's size at this proportion: about `resolution`² pixels, its sides multiples of 64, or,
    /// for the large ones, `resolution` on the short side and the other even.
    static func clip(ratio: Double, resolution: Int) -> PixelSize {
        guard hdVideoResolutions.contains(resolution) else { return fitting(ratio: ratio, base: resolution, multiple: 64) }
        let longSide = snapped(Double(resolution) * max(ratio, 1 / ratio), multiple: 2)
        return ratio >= 1 ? PixelSize(width: longSide, height: resolution) : PixelSize(width: resolution, height: longSide)
    }

    /// Whether a clip of this size is larger than those LTX-2 is at ease with: a large resolution, or
    /// any size of more than a megapixel.
    var isExperimentalClip: Bool { ltxRenderSize.megapixels > 1.1 }
}

/// The size of an edit that lines up with its picture, for the models that then put back the pixels they did
/// not change (`ModelFamily.restoresPicture`; the engine's `IdeogramReferences.alignedSize`, whose rule this is).
nonisolated enum EditSize {
    /// Whether an edit asked for at `size` lines up with `picture`: its own size, but for the rounding to
    /// multiples of 16, or the picture scaled down.
    static func linesUp(_ size: PixelSize, with picture: PixelSize) -> Bool {
        guard picture.width > 0, picture.height > 0 else { return false }
        if abs(size.width - picture.width) < 16, abs(size.height - picture.height) < 16 { return true }
        // The scales each side rounds from, which must have one in common, below 1.
        func scales(_ asked: Int, _ own: Int) -> (low: Double, high: Double) {
            ((Double(asked) - 8) / Double(own), (Double(asked) + 8) / Double(own))
        }
        let (width, height) = (scales(size.width, picture.width), scales(size.height, picture.height))
        let low = max(width.low, height.low)
        return low <= min(width.high, height.high) && low < 1
    }

    /// The size to ask an edit of `picture` at: its own where that is not much more than `base`², else its
    /// proportions at about `base`².
    static func matching(_ picture: PixelSize, base: Int, multiple: Int = 16) -> PixelSize {
        guard Double(picture.width * picture.height) > 1.25 * Double(base * base) else {
            return PixelSize(width: PixelSize.snapped(Double(picture.width), multiple: multiple),
                             height: PixelSize.snapped(Double(picture.height), multiple: multiple))
        }
        return PixelSize.fitting(ratio: Double(picture.width) / Double(picture.height), base: base, multiple: multiple)
    }
}

nonisolated enum AspectRatio: String, CaseIterable, Codable, Identifiable, Sendable {
    case square = "1:1"
    case portrait4x5 = "4:5"
    case portrait3x4 = "3:4"
    case portrait2x3 = "2:3"
    case portrait9x16 = "9:16"
    case landscape4x3 = "4:3"
    case landscape3x2 = "3:2"
    case landscape16x9 = "16:9"

    var id: String { rawValue }

    var ratio: Double {
        let parts = rawValue.split(separator: ":").compactMap { Double($0) }
        return parts[0] / parts[1]
    }

    var usage: String {
        switch self {
        case .square: "Square"
        case .portrait4x5: "Social, portrait"
        case .portrait3x4: "Portrait"
        case .portrait2x3: "Poster"
        case .portrait9x16: "Stories, phone"
        case .landscape4x3: "Landscape"
        case .landscape3x2: "Card, photo"
        case .landscape16x9: "Banner, screen"
        }
    }

    /// Keeps roughly `base`² pixels, the way the model's aspect-ratio buckets were built.
    func size(base: Int, multiple: Int = 16) -> PixelSize {
        PixelSize.fitting(ratio: ratio, base: base, multiple: multiple)
    }
}

/// The size an upscale comes out at, as the engine computes it (mflux's `ScaleFactor` and
/// `SeedVR2Util.preprocess_image`): the shorter side times the factor, cut down to a multiple of
/// 16, the other side in proportion, both even.
nonisolated enum Upscale {
    /// The largest result: 4096 × 4096 takes about 2 minutes on an M1 Max and peaks at 18 GB.
    static let maxMegapixels = 16.8

    static func outputSize(of picture: PixelSize, factor: Double) -> PixelSize {
        let shorter = Double(min(picture.width, picture.height))
        let product = factor * shorter
        let scale = (product - product.truncatingRemainder(dividingBy: 16)).rounded(.towardZero) / shorter
        return PixelSize(width: Int(Double(picture.width) * scale) / 2 * 2, height: Int(Double(picture.height) * scale) / 2 * 2)
    }
}
