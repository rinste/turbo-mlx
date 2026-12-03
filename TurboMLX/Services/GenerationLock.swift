import Foundation

/// One generation at a time on this Mac. The app and the `turbo` command-line tool each run their
/// own engine, and two models generating at once share one unified memory and one GPU: the
/// second would push the first into swap or out of memory. Whichever generates holds an exclusive
/// `flock` on one file; the other waits for it, or (the tool, unless asked to wait) says so and
/// stops. The kernel drops the lock with its process, so a crash or a kill never leaves it held.
nonisolated final class GenerationLock: @unchecked Sendable {
    enum Outcome: Equatable, Sendable {
        /// This process holds the lock (it already did, or just took it).
        case acquired
        /// Another process holds it: it is generating.
        case busy
        /// The file cannot be opened (the sealed build's sandbox has no way out of its container):
        /// there is nothing to coordinate with, so the caller goes ahead.
        case unavailable
    }

    /// `~/.cache/huggingface/turbo-mlx.lock`: the one folder both the GitHub build's sandbox
    /// (TurboMLX.entitlements) and the tool reach.
    static var defaultURL: URL {
        ModelFolder.realHome.appending(path: ".cache/huggingface/turbo-mlx.lock")
    }

    let url: URL
    private var descriptor: Int32 = -1
    private let mutex = NSLock()

    init(url: URL = GenerationLock.defaultURL) {
        self.url = url
    }

    deinit {
        release()
    }

    /// Takes the lock, waiting for the process that holds it when `wait` is set.
    func acquire(wait: Bool = false) -> Outcome {
        mutex.lock()
        defer { mutex.unlock() }
        if descriptor >= 0 { return .acquired }
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let opened = open(url.path, O_RDWR | O_CREAT | O_CLOEXEC, 0o644)
        guard opened >= 0 else { return .unavailable }
        guard flock(opened, LOCK_EX | (wait ? 0 : LOCK_NB)) == 0 else {
            close(opened)
            return .busy
        }
        descriptor = opened
        return .acquired
    }

    func release() {
        mutex.lock()
        defer { mutex.unlock() }
        guard descriptor >= 0 else { return }
        flock(descriptor, LOCK_UN)
        close(descriptor)
        descriptor = -1
    }

    /// Whether another process is generating now, without keeping the lock.
    var isBusy: Bool {
        mutex.lock()
        let holding = descriptor >= 0
        mutex.unlock()
        guard !holding else { return false }
        let outcome = acquire()
        if outcome == .acquired { release() }
        return outcome == .busy
    }
}
