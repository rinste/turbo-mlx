import AVFoundation
import CoreMedia
import Foundation
import MLX

// The clips LTX reads: an IC-LoRA's reference, the clip a retake regenerates part of, the clip an
// extension continues. ltx-2-mlx reads them with ffmpeg (`decode_video_by_frame`: from the first
// frame, at the clip's own rate, at its own size) and prepares them as its images
// (`video_preprocess`: each frame scaled to cover the size asked, its middle cut out, in [-1, 1]),
// here padded out to the latent's grid rather than cut to it, as Lightricks prepares them;
// the encoder then turns 8k + 1 frames into k + 1 latent frames, in tiles when the clip is large
// (`VideoEncoder.tiled_encode`).

public enum LTXVideoSourceError: LocalizedError {
    case unreadable(String, String)
    case noVideo(String)
    case tooShort(String, Int, Int)

    public var errorDescription: String? {
        switch self {
        case .unreadable(let path, let reason): "Could not read the clip \(path): \(reason)"
        case .noVideo(let path): "The file \(path) has no video track."
        case .tooShort(let path, let frames, let least): "The clip \(path) has \(frames) frames; at least \(least) are needed."
        }
    }
}

/// A clip on disk: its upright size, its frame rate, about how many frames it has, whether it has
/// sound. Its frames are read as RGB bytes, turned by the track's transform: the reference keeps a
/// phone's portrait clip on its side (`-noautorotate`), the engine shows it the way it plays.
public struct LTXVideoSource {
    public let path: String
    public let width: Int
    public let height: Int
    public let fps: Double
    /// The frames the track's length holds at its rate (the reader may give one or two fewer).
    public let frameCount: Int
    public let hasAudio: Bool
    /// Quarter turns clockwise that make the stored frames upright (0 to 3).
    let quarterTurns: Int

    public init(path: String) throws {
        let url = URL(fileURLWithPath: path)
        guard FileManager.default.fileExists(atPath: path) else { throw LTXVideoSourceError.unreadable(path, "no such file") }
        let asset = AVURLAsset(url: url)
        guard let track = asset.tracks(withMediaType: .video).first else { throw LTXVideoSourceError.noVideo(path) }
        let size = track.naturalSize
        let transform = track.preferredTransform
        let angle = atan2(Double(transform.b), Double(transform.a)) * 180 / .pi
        quarterTurns = ((Int((angle / 90).rounded()) % 4) + 4) % 4
        let (storedWidth, storedHeight) = (Int(size.width.rounded()), Int(size.height.rounded()))
        (width, height) = quarterTurns % 2 == 1 ? (storedHeight, storedWidth) : (storedWidth, storedHeight)
        let rate = Double(track.nominalFrameRate)
        fps = rate > 0 ? rate : 24
        let seconds = CMTimeGetSeconds(track.timeRange.duration)
        frameCount = seconds.isFinite ? max(1, Int((seconds * fps).rounded())) : 1
        hasAudio = !asset.tracks(withMediaType: .audio).isEmpty
        self.path = path
    }

    /// The largest frame count the encoder takes (8k + 1, k at least 1) within `frames`.
    public static func encodable(_ frames: Int) -> Int { 1 + 8 * max(1, (frames - 1) / 8) }

    /// The first `count` frames (fewer if the clip ends sooner), upright: [F, H, W, 3] uint8.
    public func frames(count: Int) throws -> MLXArray {
        let asset = AVURLAsset(url: URL(fileURLWithPath: path))
        guard let track = asset.tracks(withMediaType: .video).first else { throw LTXVideoSourceError.noVideo(path) }
        let reader: AVAssetReader
        do { reader = try AVAssetReader(asset: asset) } catch { throw LTXVideoSourceError.unreadable(path, error.localizedDescription) }
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        ])
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else {
            throw LTXVideoSourceError.unreadable(path, reader.error?.localizedDescription ?? "the reader did not start")
        }
        defer { reader.cancelReading() }
        var chunks: [MLXArray] = []
        var pending: [UInt8] = []
        var pendingFrames = 0
        var size = (width: 0, height: 0)
        var read = 0
        // Eight frames at a time go to MLX, so the bytes held in Swift stay small.
        func flush() {
            guard pendingFrames > 0 else { return }
            let bgra = MLXArray(pending, [pendingFrames, size.height, size.width, 4])
            let rgb = bgra.take(MLXArray([Int32(2), 1, 0]), axis: 3)
            let upright = Self.turned(rgb, quarterTurns: quarterTurns)
            eval(upright)
            chunks.append(upright)
            pending.removeAll(keepingCapacity: true)
            pendingFrames = 0
        }
        while read < count, let sample = output.copyNextSampleBuffer() {
            guard let buffer = CMSampleBufferGetImageBuffer(sample) else { continue }
            CVPixelBufferLockBaseAddress(buffer, .readOnly)
            let w = CVPixelBufferGetWidth(buffer)
            let h = CVPixelBufferGetHeight(buffer)
            let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
            if (w, h) != (size.width, size.height) {
                flush()
                if !chunks.isEmpty {
                    CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
                    throw LTXVideoSourceError.unreadable(path, "its frames change size")
                }
                size = (w, h)
            }
            if let base = CVPixelBufferGetBaseAddress(buffer)?.assumingMemoryBound(to: UInt8.self) {
                if rowBytes == w * 4 {
                    pending.append(contentsOf: UnsafeBufferPointer(start: base, count: w * h * 4))
                } else {
                    for y in 0 ..< h { pending.append(contentsOf: UnsafeBufferPointer(start: base + y * rowBytes, count: w * 4)) }
                }
                pendingFrames += 1
                read += 1
            }
            CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
            if pendingFrames == 8 { flush() }
        }
        flush()
        if reader.status == .failed { throw LTXVideoSourceError.unreadable(path, reader.error?.localizedDescription ?? "decoding failed") }
        guard !chunks.isEmpty else { throw LTXVideoSourceError.tooShort(path, 0, 1) }
        return chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: 0)
    }

    /// Frames [F, H, W, C] turned `quarterTurns` quarter turns clockwise.
    static func turned(_ frames: MLXArray, quarterTurns: Int) -> MLXArray {
        func reversed(_ x: MLXArray, axis: Int) -> MLXArray {
            x.take(MLXArray(Array((0 ..< Int32(x.dim(axis))).reversed())), axis: axis)
        }
        switch quarterTurns {
        case 1: return reversed(frames.transposed(0, 2, 1, 3), axis: 2)
        case 2: return reversed(reversed(frames, axis: 1), axis: 2)
        case 3: return reversed(frames.transposed(0, 2, 1, 3), axis: 1)
        default: return frames
        }
    }

    /// `video_preprocess` on a canvas: every frame through `resize_and_center_crop` (scaled on float
    /// values with PyTorch's bilinear interpolation to cover `width` × `height`, rows first, the
    /// middle cut out: nothing is cut from a clip of that shape), as `LTXReferenceImage.pixels`
    /// prepares a picture; its last row and column then repeated out to `canvasWidth` ×
    /// `canvasHeight` (the latent's grid: Lightricks pads its IC-LoRAs' clips there rather than
    /// stretch them), its last frame repeated out to `frames`, and `x / 127.5 − 1`.
    /// [1, 3, frames, canvasHeight, canvasWidth] bfloat16.
    public static func prepared(
        _ frames: MLXArray, width: Int, height: Int, canvasWidth: Int? = nil, canvasHeight: Int? = nil, frames total: Int? = nil
    ) -> MLXArray {
        let (count, sourceHeight, sourceWidth) = (frames.dim(0), frames.dim(1), frames.dim(2))
        let (fullWidth, fullHeight) = (max(width, canvasWidth ?? width), max(height, canvasHeight ?? height))
        let scale = max(Double(height) / Double(sourceHeight), Double(width) / Double(sourceWidth))
        let scaledWidth = Int((Double(sourceWidth) * scale).rounded(.up))
        let scaledHeight = Int((Double(sourceHeight) * scale).rounded(.up))
        let top = (scaledHeight - height) / 2
        let left = (scaledWidth - width) / 2
        let rows = LTXReferenceImage.bilinearTaps(from: sourceHeight, to: scaledHeight, keeping: top ..< top + height)
        let columns = LTXReferenceImage.bilinearTaps(from: sourceWidth, to: scaledWidth, keeping: left ..< left + width)
        let rowFirst = MLXArray(rows.map { Int32($0.first) })
        let rowSecond = MLXArray(rows.map { Int32($0.second) })
        let rowWeight = MLXArray(rows.map(\.weight)).reshaped([1, height, 1, 1])
        let rowKeep = MLXArray(rows.map { 1 - $0.weight }).reshaped([1, height, 1, 1])
        let columnFirst = MLXArray(columns.map { Int32($0.first) })
        let columnSecond = MLXArray(columns.map { Int32($0.second) })
        let columnWeight = MLXArray(columns.map(\.weight)).reshaped([1, 1, width, 1])
        let columnKeep = MLXArray(columns.map { 1 - $0.weight }).reshaped([1, 1, width, 1])
        var out: [MLXArray] = []
        for start in stride(from: 0, to: count, by: 8) {
            let chunk = frames[start ..< min(start + 8, count)].asType(.float32)
            let tall = chunk.take(rowFirst, axis: 1) * rowKeep + chunk.take(rowSecond, axis: 1) * rowWeight
            var wide = tall.take(columnFirst, axis: 2) * columnKeep + tall.take(columnSecond, axis: 2) * columnWeight
            if fullWidth > width || fullHeight > height {
                wide = padded(wide, widths: [0, [0, fullHeight - height], [0, fullWidth - width], 0], mode: .edge)
            }
            let normalized = (wide / Float(127.5) - Float(1)).asType(.bfloat16)
            eval(normalized)
            out.append(normalized)
        }
        var video = out.count == 1 ? out[0] : concatenated(out, axis: 0)
        if let total, total > count {
            video = concatenated([video, repeated(video[(count - 1) ..< count], count: total - count, axis: 0)], axis: 0)
        }
        return video.transposed(3, 0, 1, 2).expandedDimensions(axis: 0)
    }

    /// The clip's sound from `start` for `seconds`, mixed to stereo at `rate`: [2, samples]
    /// float32, nil when it has none.
    public func sound(from start: Double = 0, seconds: Double, rate: Int = 48000) throws -> MLXArray? {
        let asset = AVURLAsset(url: URL(fileURLWithPath: path))
        let tracks = asset.tracks(withMediaType: .audio)
        guard !tracks.isEmpty, seconds > 0 else { return nil }
        let reader: AVAssetReader
        do { reader = try AVAssetReader(asset: asset) } catch { throw LTXVideoSourceError.unreadable(path, error.localizedDescription) }
        reader.timeRange = CMTimeRange(start: CMTime(seconds: max(0, start), preferredTimescale: 48000),
                                       duration: CMTime(seconds: seconds, preferredTimescale: 48000))
        let output = AVAssetReaderAudioMixOutput(audioTracks: tracks, audioSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: rate,
            AVNumberOfChannelsKey: 2,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsNonInterleaved: false,
            AVLinearPCMIsBigEndianKey: false,
        ])
        reader.add(output)
        guard reader.startReading() else {
            throw LTXVideoSourceError.unreadable(path, reader.error?.localizedDescription ?? "the sound could not be read")
        }
        defer { reader.cancelReading() }
        var samples: [Float] = []
        let wanted = Int(seconds * Double(rate)) * 2
        while samples.count < wanted, let buffer = output.copyNextSampleBuffer() {
            guard let block = CMSampleBufferGetDataBuffer(buffer) else { continue }
            let length = CMBlockBufferGetDataLength(block)
            var chunk = [Float](repeating: 0, count: length / 4)
            chunk.withUnsafeMutableBytes { _ = CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: length, destination: $0.baseAddress!) }
            samples.append(contentsOf: chunk)
        }
        if reader.status == .failed { throw LTXVideoSourceError.unreadable(path, reader.error?.localizedDescription ?? "decoding failed") }
        let frames = min(samples.count, wanted) / 2
        guard frames > 0 else { return nil }
        return MLXArray(Array(samples[0 ..< frames * 2]), [frames, 2]).transposed(1, 0)
    }
}

/// `VideoEncoder.tiled_encode` with `TilingConfig.default()` (tiles of 768 pixels overlapping by 64,
/// of 80 frames overlapping by 24): each tile encoded alone, the latents blended with rectangular
/// masks. A clip that fits one tile is encoded whole, which is the same computation.
enum LTXEncodeTiling {
    static let tilePixels = 768
    static let overlapPixels = 64
    static let tileFrames = 80
    static let overlapFrames = 24

    /// Pixels [1, 3, F, H, W] (F = 8k + 1, H and W multiples of 32) → normalized latent
    /// [1, 128, k + 1, H/32, W/32], evaluated: bfloat16, as `encode_video_tensor` casts it back.
    static func encode(_ video: MLXArray, encoder: LTXVideoEncoder) -> MLXArray {
        let (frames, height, width) = (video.dim(2), video.dim(3), video.dim(4))
        let frameSplit = Self.frameSplit(frames)
        let rowSplit = LTXDecodeTiling.symmetricSplit(height, size: tilePixels, overlap: overlapPixels)
        let columnSplit = LTXDecodeTiling.symmetricSplit(width, size: tilePixels, overlap: overlapPixels)
        if frameSplit.starts.count == 1, rowSplit.starts.count == 1, columnSplit.starts.count == 1 {
            let latent = encoder.encode(video)
            eval(latent)
            return latent
        }
        let (latentFrames, latentHeight, latentWidth) = ((frames - 1) / 8 + 1, height / 32, width / 32)
        let buffer = MLXArray.zeros([1, 128, latentFrames, latentHeight, latentWidth])
        let weights = MLXArray.zeros([1, 128, latentFrames, latentHeight, latentWidth])
        for fi in frameSplit.starts.indices {
            let (frameIn, frameOut, frameMask) = temporalMapping(frameSplit, fi)
            for ri in rowSplit.starts.indices {
                let (rowIn, rowOut, rowMask) = spatialMapping(rowSplit, ri)
                for ci in columnSplit.starts.indices {
                    let (columnIn, columnOut, columnMask) = spatialMapping(columnSplit, ci)
                    let latent = encoder.encode(video[0..., 0..., frameIn, rowIn, columnIn])
                    let mask = MLXArray(frameMask).reshaped([1, 1, frameMask.count, 1, 1])
                        * MLXArray(rowMask).reshaped([1, 1, 1, rowMask.count, 1])
                        * MLXArray(columnMask).reshaped([1, 1, 1, 1, columnMask.count])
                    buffer[0..., 0..., frameOut, rowOut, columnOut] = buffer[0..., 0..., frameOut, rowOut, columnOut] + latent * mask
                    weights[0..., 0..., frameOut, rowOut, columnOut] = weights[0..., 0..., frameOut, rowOut, columnOut] + mask
                    eval(buffer, weights)
                    Memory.clearCache()
                }
            }
        }
        let latent = (buffer / maximum(weights, MLXArray(Float(1e-8)))).asType(.bfloat16)
        eval(latent)
        return latent
    }

    /// `split_temporal_frames`: overlapping tiles of frames, each but the last one frame longer
    /// (so it holds 8k + 1), none ramping out on its right.
    static func frameSplit(_ frames: Int) -> LTXDecodeTiling.Interval {
        var interval = LTXDecodeTiling.symmetricSplit(frames, size: tileFrames, overlap: overlapFrames)
        guard interval.starts.count > 1 else { return interval }
        for i in 0 ..< interval.ends.count - 1 { interval.ends[i] += 1 }
        interval.rightRamps = Array(repeating: 0, count: interval.rightRamps.count)
        return interval
    }

    /// `map_temporal_interval_to_latent` with `compute_rectangular_mask_1d`.
    static func temporalMapping(_ interval: LTXDecodeTiling.Interval, _ i: Int) -> (Range<Int>, Range<Int>, [Float]) {
        let (begin, end, leftRamp) = (interval.starts[i], interval.ends[i], interval.leftRamps[i])
        let start = begin / 8
        let stop = (end - 1) / 8 + 1
        let left = leftRamp == 0 ? 0 : 1 + (leftRamp - 1) / 8
        return (begin ..< end, start ..< stop, rectangle(length: stop - start, left: left, right: 0))
    }

    /// `map_spatial_interval_to_latent` with `compute_rectangular_mask_1d`.
    static func spatialMapping(_ interval: LTXDecodeTiling.Interval, _ i: Int) -> (Range<Int>, Range<Int>, [Float]) {
        let (begin, end) = (interval.starts[i], interval.ends[i])
        let start = begin / 32
        let stop = end / 32
        let left = max(0, interval.leftRamps[i] / 32 - 1)
        let right = interval.rightRamps[i] == 0 ? 0 : 1
        return (begin ..< end, start ..< stop, rectangle(length: stop - start, left: left, right: right))
    }

    /// `compute_rectangular_mask_1d`: ones, the first `left` and the last `right` zero.
    static func rectangle(length: Int, left: Int, right: Int) -> [Float] {
        var mask = [Float](repeating: 1, count: length)
        for i in 0 ..< min(left, length) { mask[i] = 0 }
        for i in max(0, length - right) ..< length { mask[i] = 0 }
        return mask
    }
}
