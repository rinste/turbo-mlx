import Foundation

/// The keyframes of a clip (`FamilyRequest.keyframes`): images bound to pixel frames between its
/// first and its last, each appended after the clip's tokens at its own time, as ltx-2-mlx's
/// `VideoConditionByKeyframeIndex` binds every image past frame 0 (`LTXVideoModel.appendingKeyframe`,
/// `keyframePositions(frame:)`). Any pixel frame will do: an appended image is not tied to the
/// latent grid as a replaced one is (frame 0, or 1 + 8k).
public enum LTXKeyframes {
    public enum Refusal: LocalizedError, Equatable {
        case outside(frame: Int, frames: Int)
        case strength(Double)

        public var errorDescription: String? {
            switch self {
            case .outside(let frame, let frames):
                "A keyframe at frame \(frame) is outside the clip's \(frames) frames: it goes from frame 1 to \(frames - 1) (frame 0 is the first frame's image)."
            case .strength(let value):
                "A keyframe's strength of \(value) is outside 0 to 1."
            }
        }
    }

    /// The frame count the two-stage pipeline runs, 8k + 1 (`LTXGeometry`).
    static func snapped(_ frames: Int) -> Int {
        max(1, ((frames - 1) / LTXConfig.temporalScale) * LTXConfig.temporalScale + 1)
    }

    /// The keyframes on the clip as it will be, `frames` long: each frame counted on the clip asked
    /// for (`asked`; `frames` when nil), back from its end when negative, then moved in proportion
    /// when the clip is another length (the model picked it from the prompt). In the order of their
    /// frames. Refused: a frame outside 1 … the last of the clip asked for, a strength outside 0 … 1.
    public static func resolved(_ keyframes: [KeyframeSpec], frames: Int, asked: Int?) throws -> [KeyframeSpec] {
        let count = snapped(frames)
        let askedCount = snapped(asked ?? frames)
        return try keyframes.map { key in
            let frame = key.frame < 0 ? askedCount + key.frame : key.frame
            guard frame >= 1, frame <= askedCount - 1 else { throw Refusal.outside(frame: key.frame, frames: askedCount) }
            if let strength = key.strength, !(0...1).contains(strength) { throw Refusal.strength(strength) }
            var placed = frame
            if count != askedCount, askedCount > 1 {
                placed = Int((Double(frame) * Double(count - 1) / Double(askedCount - 1)).rounded())
            }
            return KeyframeSpec(path: key.path, frame: min(max(placed, 1), max(1, count - 1)), strength: key.strength)
        }
        .enumerated().sorted { ($0.element.frame, $0.offset) < ($1.element.frame, $1.offset) }.map(\.element)
    }
}
