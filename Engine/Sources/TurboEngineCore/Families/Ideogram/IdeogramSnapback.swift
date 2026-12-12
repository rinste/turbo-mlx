import Accelerate
import Foundation

/// Ideogram's `diff_snapback` (`snapback.py` in ideogram-oss/ideogram4.6), without OpenCV: the pixels an edit
/// did not change come back from the picture it started from, byte for byte, instead of through the autoencoder.
/// Where the edit and the picture differ (their difference blurred, above a threshold) the edit stays, and
/// around it the two fade into each other over `feather` pixels. First the edit's colours are moved, as a
/// whole, to the picture's along that edge, so the fade does not show a step.
public enum IdeogramSnapback {
    static let threshold: Float = 15
    static let blur = 8.0
    static let feather = 60

    /// `edited` and `picture`: RGB bytes, `width` × `height`, row after row.
    public static func restore(edited: [UInt8], picture: [UInt8], width: Int, height: Int) -> [UInt8] {
        let count = width * height
        var out = edited
        let core = changed(edited: edited, picture: picture, width: width, height: height)
        let distances = distance(to: core, width: width, height: height)
        if core.contains(true) { matchShade(&out, to: picture, core: core, width: width, height: height) }

        var result = [UInt8](repeating: 0, count: count * 3)
        for i in 0 ..< count {
            let ramp = min(max(1 - distances[i] / Float(feather), 0), 1)
            let a = ramp * ramp * (3 - 2 * ramp)
            for c in i * 3 ..< i * 3 + 3 {
                result[c] = UInt8(min(max(Float(picture[c]) * (1 - a) + Float(out[c]) * a, 0), 255))
            }
        }
        return result
    }

    /// Where the edit counts: the mean difference of the three channels, blurred, reaches the threshold.
    static func changed(edited: [UInt8], picture: [UInt8], width: Int, height: Int) -> [Bool] {
        var difference = [Float](repeating: 0, count: width * height)
        for i in 0 ..< width * height {
            var sum = 0
            for c in i * 3 ..< i * 3 + 3 { sum += abs(Int(edited[c]) - Int(picture[c])) }
            difference[i] = Float(sum) / 3
        }
        return gaussianBlur(difference, width: width, height: height, sigma: blur).map { $0 >= threshold }
    }

    /// `cv2.GaussianBlur(x, (0, 0), sigma)` on float32: a kernel of `round(8 · sigma + 1)` taps (made odd), the
    /// edges mirrored around their last pixel (`BORDER_REFLECT_101`).
    static func gaussianBlur(_ x: [Float], width: Int, height: Int, sigma: Double) -> [Float] {
        let size = Int((sigma * 8 + 1).rounded(.toNearestOrEven)) | 1
        let radius = size / 2
        let weights = (0 ..< size).map { exp(-pow(Double($0 - radius), 2) / (2 * sigma * sigma)) }
        let total = weights.reduce(0, +)
        let kernel = weights.map { Float($0 / total) }
        func mirrored(_ index: Int, _ count: Int) -> Int {
            guard count > 1 else { return 0 }
            let period = 2 * (count - 1)
            let i = abs(index) % period
            return i < count ? i : period - i
        }
        // Across each row, then down the columns a row at a time.
        var rows = [Float](repeating: 0, count: x.count)
        var line = [Float](repeating: 0, count: width + 2 * radius)
        for y in 0 ..< height {
            for i in 0 ..< line.count { line[i] = x[y * width + mirrored(i - radius, width)] }
            rows.withUnsafeMutableBufferPointer { buffer in
                vDSP_conv(line, 1, kernel, 1, buffer.baseAddress! + y * width, 1, vDSP_Length(width), vDSP_Length(size))
            }
        }
        var result = [Float](repeating: 0, count: x.count)
        result.withUnsafeMutableBufferPointer { out in
            rows.withUnsafeBufferPointer { input in
                for y in 0 ..< height {
                    let row = out.baseAddress! + y * width
                    for k in 0 ..< size {
                        var weight = kernel[k]
                        vDSP_vsma(input.baseAddress! + mirrored(y + k - radius, height) * width, 1, &weight, row, 1, row, 1, vDSP_Length(width))
                    }
                }
            }
        }
        return result
    }

    /// `cv2.distanceTransform(_, DIST_L2, 5)`: how far each pixel is from the nearest one that is true,
    /// Borgefors' two passes with the steps 1, 1.4 and 2.1969 in OpenCV's 16-bit fixed point.
    static func distance(to core: [Bool], width: Int, height: Int) -> [Float] {
        let (straight, diagonal, knight) = (UInt32(65536), UInt32(91750), UInt32(143976))
        let far = UInt32(Int32.max >> 2)
        let border = 2
        let stride = width + 2 * border
        var d = [UInt32](repeating: far, count: stride * (height + 2 * border))
        d.withUnsafeMutableBufferPointer { d in
            for y in 0 ..< height {
                for x in 0 ..< width {
                    let p = (y + border) * stride + x + border
                    if core[y * width + x] { d[p] = 0; continue }
                    var t = min(d[p - 2 * stride - 1], d[p - 2 * stride + 1], d[p - stride - 2], d[p - stride + 2]) + knight
                    t = min(t, min(d[p - stride - 1], d[p - stride + 1]) + diagonal)
                    t = min(t, min(d[p - stride], d[p - 1]) + straight)
                    d[p] = min(t, far)
                }
            }
            for y in (0 ..< height).reversed() {
                for x in (0 ..< width).reversed() {
                    let p = (y + border) * stride + x + border
                    guard d[p] > straight else { continue }
                    var t = min(d[p + 2 * stride + 1], d[p + 2 * stride - 1], d[p + stride + 2], d[p + stride - 2]) + knight
                    t = min(t, min(d[p + stride + 1], d[p + stride - 1]) + diagonal)
                    t = min(t, min(d[p + stride], d[p + 1]) + straight)
                    d[p] = min(d[p], t)
                }
            }
        }
        var result = [Float](repeating: 0, count: width * height)
        for y in 0 ..< height {
            for x in 0 ..< width { result[y * width + x] = Float(d[(y + border) * stride + x + border]) / 65536 }
        }
        return result
    }

    /// The pixels within an ellipse of `2 · radius + 1` pixels around a true one, as `cv2.dilate` with
    /// `getStructuringElement(MORPH_ELLIPSE)` marks them.
    static func dilated(_ core: [Bool], width: Int, height: Int, radius: Int) -> [Bool] {
        // How far along its row the nearest true pixel is, for every pixel.
        let none = Int32(width + height + radius)
        var nearest = [Int32](repeating: none, count: width * height)
        for y in 0 ..< height {
            var last = -none
            for x in 0 ..< width {
                if core[y * width + x] { last = Int32(x) }
                nearest[y * width + x] = min(none, Int32(x) - last)
            }
            last = 2 * none
            for x in (0 ..< width).reversed() {
                if core[y * width + x] { last = Int32(x) }
                nearest[y * width + x] = min(nearest[y * width + x], last - Int32(x))
            }
        }
        let reaches = (-radius ... radius).map { dy in
            Int32((Double(radius) * (Double(radius * radius - dy * dy) / Double(radius * radius)).squareRoot()).rounded(.toNearestOrEven))
        }
        var result = [Bool](repeating: false, count: width * height)
        result.withUnsafeMutableBufferPointer { out in
            nearest.withUnsafeBufferPointer { near in
                for y in 0 ..< height {
                    for dy in max(-radius, -y) ... min(radius, height - 1 - y) {
                        let reach = reaches[dy + radius]
                        let (row, from) = (y * width, (y + dy) * width)
                        for x in 0 ..< width { out[row + x] = out[row + x] || near[from + x] <= reach }
                    }
                }
            }
        }
        return result
    }

    /// Moves the edit's colours, in Lab, by the mean difference from the picture's in the ring around what
    /// changed (the pixels the edit did not touch but the autoencoder shifted), when it is wide enough to tell.
    static func matchShade(_ edited: inout [UInt8], to picture: [UInt8], core: [Bool], width: Int, height: Int) {
        let dilated = dilated(core, width: width, height: height, radius: feather)
        var (mine, theirs, count) = (SIMD3<Double>.zero, SIMD3<Double>.zero, 0)
        for i in 0 ..< width * height where dilated[i] && !core[i] {
            mine += lab(edited, i)
            theirs += lab(picture, i)
            count += 1
        }
        guard count > 50 else { return }
        let shift = (theirs - mine) / Double(count)
        for i in 0 ..< width * height {
            let rgb = rgb(lab(edited, i) + shift)
            for c in 0 ..< 3 { edited[i * 3 + c] = UInt8((min(max(rgb[c], 0), 1) * 255).rounded(.toNearestOrEven)) }
        }
    }

    // MARK: sRGB ↔ CIE Lab (D65), with OpenCV's constants

    private static let white = SIMD3(0.950456, 1.0, 1.088754)

    /// sRGB's curve for the 256 bytes.
    private static let linear: [Double] = (0 ..< 256).map {
        let v = Double($0) / 255
        return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4)
    }

    static func lab(_ rgb: [UInt8], _ pixel: Int) -> SIMD3<Double> {
        let (r, g, b) = (linear[Int(rgb[pixel * 3])], linear[Int(rgb[pixel * 3 + 1])], linear[Int(rgb[pixel * 3 + 2])])
        let x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / white.x
        let y = 0.212671 * r + 0.715160 * g + 0.072169 * b
        let z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / white.z
        func f(_ t: Double) -> Double { t > 0.008856 ? cbrt(t) : 7.787 * t + 16.0 / 116 }
        return SIMD3(y > 0.008856 ? 116 * cbrt(y) - 16 : 903.3 * y, 500 * (f(x) - f(y)), 200 * (f(y) - f(z)))
    }

    static func rgb(_ lab: SIMD3<Double>) -> SIMD3<Double> {
        let fy = lab.x <= 8 ? 7.787 * (lab.x / 903.3) + 16.0 / 116 : (lab.x + 16) / 116
        let y = lab.x <= 8 ? lab.x / 903.3 : fy * fy * fy
        func inverse(_ f: Double) -> Double { f <= 7.787 * 0.008856 + 16.0 / 116 ? (f - 16.0 / 116) / 7.787 : f * f * f }
        let x = inverse(fy + lab.y / 500) * white.x
        let z = inverse(fy - lab.z / 200) * white.z
        func encoded(_ v: Double) -> Double { v <= 0.0031308 ? 12.92 * v : 1.055 * pow(v, 1 / 2.4) - 0.055 }
        return SIMD3(encoded(3.240479 * x - 1.53715 * y - 0.498535 * z),
                     encoded(-0.969256 * x + 1.875991 * y + 0.041556 * z),
                     encoded(0.055648 * x - 0.204043 * y + 1.057311 * z))
    }
}
