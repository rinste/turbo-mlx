import Foundation
import MLX

/// The pictures an Ideogram image is edited from. Each is scaled (bicubic) to multiples of 32 pixels, the
/// side of a reference token, as `_snap_reference_size` does, and joins the sequence as it is.
///
/// An edit asked for in its first picture's own proportions lines up with it: it is made on the picture's
/// grid, brought to the picture's exact size and the pixels it did not change are put back
/// (`IdeogramSnapback`), what the reference does when it is given no size. Any other size is made as asked.
public enum IdeogramReferences {
    public typealias Picture = Flux3References.Picture
    public typealias Size = (width: Int, height: Int)

    /// The pixels a reference token covers along a side.
    static let side = 32
    /// The most pixels a picture is read at: alone, or next to others. The reference goes up to 16 MP, which
    /// costs minutes a step on a Mac.
    static let maxPixels = 4 * 1024 * 1024
    static let maxPixelsAmongSeveral = 1024 * 1024
    public static let maxReferences = 10

    public enum ReferenceError: LocalizedError {
        case tooMany(Int)

        public var errorDescription: String? {
            switch self {
            case .tooMany(let count): "Ideogram reads at most \(IdeogramReferences.maxReferences) reference images, not \(count)."
            }
        }
    }

    /// What an edit is made from and at.
    public struct Plan {
        /// The pictures as they are encoded, sides multiples of 32.
        public let pictures: [Picture]
        /// The size the image is generated at.
        public let canvas: Size
        /// The picture the edit lines up with, at the size it is brought to; nil when it does not.
        public let aligned: Picture?
    }

    /// `_snap_reference_size`: scaled down to `maxPixels`, then each side cut to a multiple of 32.
    public static func snapped(width: Int, height: Int, maxPixels: Int) -> Size {
        let scale = min(1, (Double(maxPixels) / Double(width * height)).squareRoot())
        func snap(_ value: Int) -> Int { max(side, Int(Double(value) * scale) / side * side) }
        return (snap(width), snap(height))
    }

    /// The size an edit comes out at when it lines up with a `picture`: the picture's own when the size asked
    /// for is that one (but for the multiples of 16 an app may round it to), the size asked for when it is the
    /// picture scaled down (each side within the same rounding); nil when the proportions are others.
    public static func alignedSize(picture: Size, width: Int, height: Int) -> Size? {
        if abs(width - picture.width) < 16, abs(height - picture.height) < 16 { return picture }
        // The scales that round to each side, which must have one in common, below 1.
        func scales(_ asked: Int, _ own: Int) -> (low: Double, high: Double) {
            ((Double(asked) - 8) / Double(own), (Double(asked) + 8) / Double(own))
        }
        let (w, h) = (scales(width, picture.width), scales(height, picture.height))
        let (low, high) = (max(w.low, h.low), min(w.high, h.high))
        return low <= high && low < 1 ? (width, height) : nil
    }

    static func resized(_ picture: Picture, to size: Size, filter: PILResample.Filter) -> Picture {
        guard size != (picture.width, picture.height) else { return picture }
        return Picture(rgb: PILResample.resize(picture.rgb, width: picture.width, height: picture.height,
                                               toWidth: size.width, toHeight: size.height, filter: filter),
                       width: size.width, height: size.height)
    }

    /// Prepares `pictures` for an image asked for at `width` × `height` (multiples of 16 unless they are the
    /// first picture's own).
    public static func plan(_ pictures: [Picture], width: Int, height: Int) throws -> Plan {
        guard let first = pictures.first else { throw GenerationError.referenceRequired }
        guard pictures.count <= maxReferences else { throw ReferenceError.tooMany(pictures.count) }
        var pictures = pictures
        var canvas: Size = (16 * (width / 16), 16 * (height / 16))
        var aligned: Picture?
        var limits = [Int](repeating: pictures.count == 1 ? maxPixels : maxPixelsAmongSeveral, count: pictures.count)
        if let size = alignedSize(picture: (first.width, first.height), width: width, height: height) {
            // Scaled down once, with the filter for it; from there on the smaller picture is the one edited.
            let picture = resized(first, to: size, filter: .lanczos)
            aligned = picture
            pictures[0] = picture
            limits[0] = size.width * size.height
            canvas = snapped(width: size.width, height: size.height, maxPixels: limits[0])
        }
        let encoded = zip(pictures, limits).map { picture, limit in
            resized(picture, to: snapped(width: picture.width, height: picture.height, maxPixels: limit), filter: .bicubic)
        }
        return Plan(pictures: encoded, canvas: canvas, aligned: aligned)
    }
}
