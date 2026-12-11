import AppKit
import Foundation
import Observation

/// One image being generated (or waiting in the queue).
@Observable
final class GenerationJob: Identifiable {
    enum Phase: Equatable {
        case queued
        case starting
        case loadingModel
        case encodingPrompt
        /// A song's language models writing it frame by frame (`step` of `composeTotal`).
        case composing
        case denoising
        case decoding
        case encodingVideo
        case saving

        func label(video: Bool) -> String {
            switch self {
            case .queued: "Queued"
            case .starting: "Starting…"
            case .loadingModel: "Loading the model…"
            case .encodingPrompt: "Reading the prompt…"
            case .composing: "Composing…"
            case .denoising: "Generating"
            case .decoding: video ? "Decoding the video and sound…" : "Decoding the image…"
            case .encodingVideo: "Encoding the video…"
            case .saving: "Saving…"
            }
        }
    }

    let id = UUID()
    let model: ModelDescriptor
    private(set) var request: GenerationRequest
    let outputURL: URL
    /// A clip whose length the model picks: whether the engine has said which (until then
    /// `request.frames` is the longest it may be).
    private(set) var framesSettled = false

    var phase = Phase.queued {
        didSet { if phase == .decoding, oldValue != .decoding { decodeStartedAt = Date() } }
    }
    var step = 0
    /// A song: the most frames its language models may write (they may end it sooner), 25 a second.
    private(set) var composeTotal = 0
    private(set) var composeStartedAt: Date?
    /// The steps the engine says it will count (LTX-2 adds its refining steps to the ones asked).
    var reportedTotal: Int?
    var startedAt: Date?
    var isCancelling = false
    /// The agent that asked for it through MCP ("Claude Code"), nil for the user's own: the left
    /// column, whose controls are not its settings, says so while it runs.
    var agent: String?
    /// Why it ended without a file, once it has: the engine's or Draw Things' error, or the one that
    /// dropped it from the queue. A job stopped by hand has none.
    var failure: String?
    /// Its expected seconds step by step (TimeEstimate), set when it is queued.
    var plan: TimeEstimate.Plan?
    private(set) var denoiseStartedAt: Date?
    private(set) var lastStepAt: Date?
    private(set) var decodeStartedAt: Date?
    private(set) var secondsPerStep: Double?
    /// This run's time against the plan's, from the steps done so far.
    private(set) var pace = 1.0
    /// The image as it forms: the last preview the engine wrote, and the step it shows.
    private(set) var preview: NSImage?
    private(set) var previewStep = 0
    /// Draw Things' generation of it, under way: cancelled to stop it.
    @ObservationIgnored var serverTask: Task<Void, Never>?

    init(model: ModelDescriptor, request: GenerationRequest, outputURL: URL) {
        self.model = model
        self.request = request
        self.outputURL = outputURL
    }

    var totalSteps: Int { reportedTotal ?? request.steps }

    var statusLabel: String {
        if isCancelling { return "Stopping…" }
        // Draw Things over HTTP says nothing until its picture is made; over gRPC it counts its steps.
        if !model.family.runsInEngine {
            switch phase {
            case .starting: return "Generating in Draw Things…"
            case .encodingPrompt: return "Draw Things is reading the prompt…"
            case .decoding: return "Draw Things is decoding the image…"
            default: break
            }
        }
        // An upscale has one step and no prompt: its picture is what is read first.
        if model.family.isUpscaler, phase == .encodingPrompt { return "Reading the picture…" }
        if model.family.isUpscaler, phase == .denoising { return "Upscaling…" }
        // A 3D object: the picture cut out and read, then the object's steps, then its Gaussians and the GLB.
        if model.family.media == .model3D {
            switch phase {
            case .encodingPrompt: return "Reading the picture…"
            case .decoding: return "Making the Gaussians…"
            case .saving: return "Writing the object…"
            default: break
            }
        }
        // A song: written, then its sound made window by window, then decoded. A sound effect: its description read,
        // then made and decoded.
        if model.family.media == .audio {
            switch phase {
            case .encodingPrompt: return model.family.isSong ? "Reading the lyrics…" : "Reading the description…"
            case .composing: return "Composing: \(Format.songDuration(Double(step) / 25)) of up to \(Format.songDuration(Double(composeTotal) / 25))"
            case .denoising: return "Making the sound: step \(step) of \(totalSteps)"
            case .decoding: return "Decoding the sound…"
            default: break
            }
        }
        if phase == .denoising { return "Step \(step) of \(totalSteps)" }
        return phase.label(video: model.family.media == .video)
    }

    /// Progress in 0...1, or nil while the current phase cannot be measured. Steps count by their
    /// expected time where there is a plan: a clip's last three take most of it.
    var fraction: Double? {
        switch phase {
        case .denoising:
            if let plan, plan.steps.count == totalSteps, case let total = plan.steps.reduce(0, +), total > 0 {
                return plan.steps.prefix(step).reduce(0, +) / total
            }
            return Double(step) / Double(max(totalSteps, 1))
        case .composing: return composeTotal > 0 ? Double(step) / Double(composeTotal) : nil
        case .decoding, .encodingVideo, .saving: return 1
        default: return nil
        }
    }

    /// `fraction`, except for an upscale: its single step and its decode, about half of its time,
    /// would fill the bar at once, so it moves with the time the plan expects instead.
    func fraction(at now: Date) -> Double? {
        guard model.family.isUpscaler, phase == .denoising || phase == .decoding, let plan, let denoiseStartedAt,
              case let total = (plan.steps.reduce(0, +) + plan.decode) * pace, total > 0
        else { return fraction }
        return min(now.timeIntervalSince(denoiseStartedAt) / total, 0.98)
    }

    /// Seconds left at `now`: the plan's steps and decode at this run's pace, counting down within
    /// a step and through the decode. Without a plan, an image's average step.
    func secondsRemaining(at now: Date = Date()) -> Double? {
        switch phase {
        case .denoising:
            guard let plan, plan.steps.count == totalSteps else {
                guard model.family.media == .image, let secondsPerStep else { return nil }
                return Double(totalSteps - step) * secondsPerStep
            }
            let current = step < plan.steps.count ? plan.steps[step] * pace : 0
            let sinceStep = now.timeIntervalSince(lastStepAt ?? denoiseStartedAt ?? now)
            let after = plan.steps.dropFirst(step + 1).reduce(0, +) + plan.decode
            return max(current - sinceStep, 0) + after * pace
        case .decoding:
            guard let plan, let decodeStartedAt else { return nil }
            return max(plan.decode * pace - now.timeIntervalSince(decodeStartedAt), 0)
        // A song's frames at the pace they have come so far, then the flow and the decode as planned.
        case .composing:
            guard let plan, composeTotal > 0, step >= 25, let composeStartedAt else { return nil }
            let perFrame = now.timeIntervalSince(composeStartedAt) / Double(step)
            return Double(composeTotal - step) * perFrame + plan.steps.reduce(0, +) + plan.decode
        default:
            return nil
        }
    }

    /// Shows the preview the engine wrote at `url` for `step` (the same file every time), read
    /// off the main thread; one from an earlier step that comes in late is dropped.
    func showPreview(at url: URL, step: Int) {
        Task { [weak self] in
            guard let image = await ImageLoader.fresh(url), let self, step >= previewStep else { return }
            preview = image
            previewStep = step
        }
    }

    /// What Draw Things says as it works (gRPC): its phases, and its steps out of `total`.
    func apply(_ event: DrawThingsEvent) {
        switch event {
        case .phase("encoding"):
            phase = .encodingPrompt
        case .phase("decoding"):
            phase = .decoding
        case .phase:
            break
        case .progress(let step, let total):
            if phase != .denoising {
                reportedTotal = total
                beginDenoising()
            }
            advance(to: step)
        }
    }

    /// The steps a run in Draw Things made, as its history item keeps them (0: as set there).
    func settle(steps: Int) {
        request.steps = steps
    }

    func settleFrames(_ frames: Int) {
        request.frames = frames
        framesSettled = true
    }

    /// A clip whose length the model has yet to pick: its frames are only the longest it may be.
    var framesAreLongest: Bool { request.autoDuration == true && !framesSettled }

    func beginComposing(frames: Int) {
        phase = .composing
        step = 0
        composeTotal = frames
        composeStartedAt = Date()
    }

    func advanceComposing(to frames: Int) {
        step = frames
    }

    func beginDenoising() {
        phase = .denoising
        step = 0
        denoiseStartedAt = Date()
        lastStepAt = nil
    }

    func advance(to step: Int) {
        let now = Date()
        self.step = step
        lastStepAt = now
        guard let denoiseStartedAt, step > 0 else { return }
        let elapsed = now.timeIntervalSince(denoiseStartedAt)
        secondsPerStep = elapsed / Double(step)
        // After two steps the pace means something (the first one also warms up).
        if step >= 2, let plan, case let planned = plan.steps.prefix(step).reduce(0, +), planned > 0 {
            pace = min(max(elapsed / planned, 0.5), 3)
        }
    }
}
