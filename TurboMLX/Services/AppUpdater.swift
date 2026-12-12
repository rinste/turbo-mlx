// Not in the sealed build (the SEALED condition of the "TurboMLX Sealed" target), which does not
// link Sparkle and does not update itself.
#if !SEALED
import Foundation
import Observation
import Sparkle

/// Updates Turbo MLX from its GitHub releases with Sparkle. The feed is the `appcast.xml` attached
/// to the latest release (`SUFeedURL` in TurboMLX-Info.plist); an update is installed only when
/// its EdDSA signature matches `SUPublicEDKey` and it is signed by the same Developer ID, and
/// Sparkle's installer service, outside the sandbox, replaces the app and relaunches it. Checks run
/// once a day while they are on; scripts/release.sh writes and signs each release's feed.
@Observable
final class AppUpdater {
    @ObservationIgnored private let controller: SPUStandardUpdaterController
    /// Sparkle holds its delegate weakly.
    @ObservationIgnored private let offer = UpdateOffer()
    @ObservationIgnored private var observations: [NSKeyValueObservation] = []

    /// False while a check or an update is under way.
    private(set) var canCheckForUpdates = false
    /// Sparkle's settings, mirrored here: its own windows change them too.
    private(set) var checksAutomatically = true
    private(set) var installsAutomatically = false

    init() {
        controller = SPUStandardUpdaterController(startingUpdater: true, updaterDelegate: offer, userDriverDelegate: nil)
        let updater = controller.updater
        let changed: @Sendable () -> Void = { [weak self] in Task { @MainActor in self?.refresh() } }
        observations = [
            updater.observe(\.canCheckForUpdates) { _, _ in changed() },
            updater.observe(\.automaticallyChecksForUpdates) { _, _ in changed() },
            updater.observe(\.automaticallyDownloadsUpdates) { _, _ in changed() },
        ]
        refresh()
    }

    /// Turbo MLX → Check for Updates, and Check Now: Sparkle says what it found, "up to date" too.
    func checkForUpdates() {
        controller.checkForUpdates(nil)
    }

    /// The What's New window tells about a newer version: Sparkle's window opens on it, if it can be
    /// had. Nothing shows otherwise: its news may come out before its release, the user may have
    /// skipped it, the Mac may be offline.
    func offerUpdate() {
        guard !controller.updater.sessionInProgress else { return }
        controller.updater.checkForUpdateInformation()
    }

    func setChecksAutomatically(_ on: Bool) {
        controller.updater.automaticallyChecksForUpdates = on
        refresh()
    }

    /// With it, an update is downloaded and installed when the app quits, without asking.
    func setInstallsAutomatically(_ on: Bool) {
        controller.updater.automaticallyDownloadsUpdates = on
        refresh()
    }

    func refresh() {
        let updater = controller.updater
        canCheckForUpdates = updater.canCheckForUpdates
        checksAutomatically = updater.automaticallyChecksForUpdates
        installsAutomatically = updater.automaticallyDownloadsUpdates
    }
}

/// Turns a silent check that found an update into one the user sees.
private final class UpdateOffer: NSObject, SPUUpdaterDelegate {
    func updater(_ updater: SPUUpdater, didFinishUpdateCycleFor updateCheck: SPUUpdateCheck, error: (any Error)?) {
        // Finding nothing is an error too.
        if updateCheck == .updateInformation, error == nil { updater.checkForUpdates() }
    }
}
#endif
