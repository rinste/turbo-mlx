import Foundation

/// The logit-normal schedule Ideogram samples on (`LogitNormalSchedule` and `get_schedule_for_resolution`):
/// the time goes from 0 (noise) to 1 (the image) through `steps` intervals, its median shifted towards the
/// noise as the image grows. In double precision until the last rounding, as the reference computes it.
public struct IdeogramSchedule: Equatable, Sendable {
    /// `steps + 1` times, the noisiest first.
    public let times: [Float]

    public var steps: Int { times.count - 1 }

    /// `V4_6_TURBO_12`'s parameters.
    static let mu = 1.25
    static let std = 2.25
    static let alpha = 0.25
    static let logSNRMin = -15.0
    static let logSNRMax = 18.0

    public init(steps: Int, width: Int, height: Int) {
        let mean = Self.mu + Self.alpha * log(Double(width * height) / Double(512 * 512))
        times = MossImageSchedule.linspace(0, 1, steps + 1).reversed().map { Self.time(Double($0), mean: mean) }
    }

    /// `1 − expit(mean + std · ndtri(u))`, kept within the log-SNR bounds.
    static func time(_ u: Double, mean: Double) -> Float {
        let y = mean + std * inverseNormal(u)
        let expit = y == .infinity ? 1 : y == -.infinity ? 0 : 1 / (1 + exp(-y))
        let lowest = 1 / (1 + exp(0.5 * logSNRMax))
        let highest = 1 / (1 + exp(0.5 * logSNRMin))
        return Float(min(max(1 - expit, lowest), highest))
    }

    /// The inverse of the normal distribution's cumulative function (`torch.special.ndtri`): Acklam's
    /// rational approximation, then two of Halley's steps against `erfc`, to double precision.
    static func inverseNormal(_ p: Double) -> Double {
        guard p > 0 else { return -.infinity }
        guard p < 1 else { return .infinity }
        let a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
        let b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01]
        let c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
        let d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
        func polynomial(_ coefficients: [Double], _ x: Double) -> Double { coefficients.reduce(0) { $0 * x + $1 } }
        func tail(_ q: Double) -> Double { polynomial(c, q) / (polynomial(d, q) * q + 1) }
        var x: Double
        if p < 0.02425 {
            x = tail((-2 * log(p)).squareRoot())
        } else if p > 1 - 0.02425 {
            x = -tail((-2 * log(1 - p)).squareRoot())
        } else {
            let q = p - 0.5
            let r = q * q
            x = polynomial(a, r) * q / (polynomial(b, r) * r + 1)
        }
        for _ in 0 ..< 2 {
            let error = 0.5 * erfc(-x / 2.0.squareRoot()) - p
            let u = error * (2 * Double.pi).squareRoot() * exp(x * x / 2)
            x -= u / (1 + x * u / 2)
        }
        return x
    }
}
