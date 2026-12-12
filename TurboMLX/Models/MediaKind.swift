import Foundation

/// What a model produces, and what a history item holds.
nonisolated enum MediaKind: String, Codable, Hashable, Sendable {
    case image
    case video
    /// A 3D object (Idol): a GLB, with a PNG still the app draws of it.
    case model3D = "model3d"
    /// A song (MiniMax-Music3) or a sound effect (MOSS-SoundEffect): a WAV, with a PNG of its waveform the app draws.
    case audio

    /// What menus and tooltips call it: "image", "video", "3D object", "song".
    var noun: String {
        switch self {
        case .image: "image"
        case .video: "video"
        case .model3D: "3D object"
        case .audio: "song"
        }
    }

    /// "Image", "Video", "3D Object", "Song".
    var title: String {
        switch self {
        case .image: "Image"
        case .video: "Video"
        case .model3D: "3D Object"
        case .audio: "Song"
        }
    }
}
