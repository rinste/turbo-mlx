import Foundation

/// `turbo`'s exit codes: what a script or an agent branches on without reading the message.
enum ExitCode: Int32, Sendable {
    case ok = 0
    /// The generation (or the download) failed: the message says why.
    case failure = 1
    /// The command line is wrong: an unknown option, a value out of range, a missing input.
    case usage = 2
    /// The model is not in the catalog, or not downloaded (the message names the command that downloads it).
    case modelUnavailable = 3
    /// This Mac cannot hold the request: the message names the change that would make it fit.
    case notEnoughMemory = 4
    /// Hugging Face refused the download: the model is gated, or needs a token.
    case notAuthorized = 5
    /// Another generation is running (the app, or another `turbo`).
    case busy = 6
    /// Interrupted (Ctrl-C), as shells report SIGINT.
    case cancelled = 130
}

/// A failure the tool reports on stderr, with the exit code it ends with.
struct CLIError: Error, LocalizedError, Equatable, Sendable {
    let code: ExitCode
    let message: String

    init(_ code: ExitCode, _ message: String) {
        self.code = code
        self.message = message
    }

    static func usage(_ message: String) -> CLIError { CLIError(.usage, message) }

    var errorDescription: String? { message }
}
