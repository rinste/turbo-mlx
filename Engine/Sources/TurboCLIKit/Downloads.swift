import Foundation

/// One repository to fetch for a model: the model's own, or its companion (LTX-2.3's Gemma 3).
struct DownloadPart: Equatable, Sendable {
    var repo: String
    var revision: String
    var patterns: [String]

    /// What the app's DownloadCenter fetches for `model`: its files at the commit the catalog
    /// checked, then the companion's; with `quality`, LTX's Quality-mode transformer instead.
    static func parts(for model: ModelDescriptor, quality: Bool = false) -> [DownloadPart] {
        guard let repo = model.repo else { return [] }
        let revision = model.revision ?? "main"
        if quality { return [DownloadPart(repo: repo, revision: revision, patterns: model.family.qualityFiles)] }
        var parts = [DownloadPart(repo: repo, revision: revision, patterns: model.family.downloadPatterns)]
        if let companion = model.family.companion {
            parts.append(DownloadPart(repo: companion.repo, revision: companion.revision, patterns: companion.patterns))
        }
        return parts
    }
}

/// Fetches a model's parts into a hub cache; `progress` gets the bytes on disk and the total.
protocol ModelFetching {
    func fetch(_ model: ModelDescriptor, parts: [DownloadPart], hubCache: URL, progress: @escaping @Sendable (Int64, Int64) -> Void) throws
}

/// The app's own downloader (HubDownloader): resumable, from the pinned commit, four files at a
/// time, the token from HF_TOKEN or `hf auth login`.
struct HubFetcher: ModelFetching {
    /// Free space left to the system after a download, as the app leaves it.
    static let reserve: Int64 = 2 << 30

    func fetch(_ model: ModelDescriptor, parts: [DownloadPart], hubCache: URL, progress: @escaping @Sendable (Int64, Int64) -> Void) throws {
        try blocking {
            let downloaders = parts.map { HubDownloader(repo: $0.repo, hubCache: hubCache, revision: $0.revision) }
            var listings: [HubDownloader.Listing] = []
            for (downloader, part) in zip(downloaders, parts) {
                listings.append(try await downloader.list(matching: part.patterns))
            }
            let total = listings.reduce(Int64(0)) { $0 + $1.totalBytes }
            let missing = zip(downloaders, listings).reduce(Int64(0)) { $0 + $1.0.bytesMissing(from: $1.1) }
            try? FileManager.default.createDirectory(at: hubCache, withIntermediateDirectories: true)
            if missing > 0, let free = Bytes.free(at: hubCache), free < missing + Self.reserve {
                throw CLIError(.failure, "not enough space: \(Bytes.format(missing)) to download, \(Bytes.format(free)) free in \(hubCache.path)")
            }
            var base: Int64 = 0
            for (downloader, listing) in zip(downloaders, listings) {
                let offset = base
                _ = try await downloader.download(listing) { bytes in progress(offset + bytes, total) }
                base += listing.totalBytes
            }
        }
    }

    /// Runs `work` to its end from synchronous code, mapping Hugging Face's refusals to exit codes.
    private func blocking(_ work: @escaping @Sendable () async throws -> Void) throws {
        let box = ResultBox()
        let done = DispatchSemaphore(value: 0)
        Task.detached {
            do { try await work() } catch { box.error = error }
            done.signal()
        }
        done.wait()
        guard let error = box.error else { return }
        if let error = error as? CLIError { throw error }
        if case HubDownloader.DownloadError.http(let status, _) = error, status == 401 || status == 403 {
            throw CLIError(.notAuthorized, error.localizedDescription)
        }
        throw CLIError(.failure, error.localizedDescription)
    }

    private final class ResultBox: @unchecked Sendable {
        var error: (any Error)?
    }
}

enum Bytes {
    /// The space left on the volume holding `url` (or its nearest existing parent) for a download.
    static func free(at url: URL) -> Int64? {
        var folder = url
        while !FileManager.default.fileExists(atPath: folder.path), folder.path != "/" { folder.deleteLastPathComponent() }
        #if os(macOS)
        return (try? folder.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?.volumeAvailableCapacityForImportantUsage
        #else
        return (try? FileManager.default.attributesOfFileSystem(forPath: folder.path)[.systemFreeSize] as? NSNumber)?.int64Value
        #endif
    }

    static func format(_ bytes: Int64) -> String {
        let gigabytes = Double(bytes) / 1e9
        if gigabytes >= 1 { return String(format: "%.1f GB", gigabytes) }
        return String(format: "%.0f MB", Double(bytes) / 1e6)
    }
}
