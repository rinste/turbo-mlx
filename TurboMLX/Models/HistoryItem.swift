import Foundation
import UniformTypeIdentifiers

/// A finished image (or clip) and the settings that produced it.
nonisolated struct HistoryItem: Identifiable, Hashable, Codable, Sendable {
    var id: UUID
    var createdAt: Date
    /// File name inside the history folder: a PNG, a movie for `.video`, a GLB for `.model3D`, a WAV for `.audio`.
    var fileName: String
    /// Absent in items saved before there were videos: an image.
    var media: MediaKind?
    /// A PNG frame of a video, a still of a 3D object or a song's waveform, for thumbnails and Quick Look.
    var posterFileName: String?
    var modelID: String
    var modelName: String
    var request: GenerationRequest
    var seconds: Double
    var peakMemory: Int64?
    /// Seconds per phase (load, encode, denoise, decode, save); older items have none.
    var timings: [String: Double]?

    var prompt: String { request.prompt }
    /// The prompt, or what an upscale did.
    var caption: String { request.caption }
    var size: PixelSize { request.size }
    var kind: MediaKind { media ?? .image }
    /// A sound without lyrics: a sound effect (MOSS-SoundEffect), not a song.
    var isSoundEffect: Bool { kind == .audio && request.lyrics == nil }
    /// What menus and tooltips call it: the kind's name, "sound" for a sound effect.
    var noun: String { isSoundEffect ? "sound" : kind.noun }
    var title: String { isSoundEffect ? "Sound" : kind.title }
}

/// How the strip arranges the history, left to right: by date, oldest first, or in the order the
/// user dragged the items into (the newer ones after it).
nonisolated enum HistoryOrder: String, CaseIterable, Identifiable, Sendable {
    case date
    case custom

    var id: Self { self }

    var title: String {
        switch self {
        case .date: "By Date"
        case .custom: "Custom Order"
        }
    }
}

extension UTType {
    /// A history item dragged inside the strip, to move it (declared in TurboMLX-Info.plist). The
    /// image or clip goes along as a file for other apps and the reference image.
    static let historyItem = UTType(exportedAs: "io.github.rinste.TurboMLX.history-item")
}
