import AppKit
import Foundation
import Observation

struct AppAlert: Identifiable {
    let id = UUID()
    var title: String
    var message: String
    var offersLog = false
}

/// App-wide state: model catalog, generation settings, the job queue and the history.
@Observable
final class AppModel {
    /// What the image viewer shows: the job in progress / latest result, a picked history item, a
    /// picked job (running or queued), or the frame of the next generation (the "+" after the history).
    enum ViewerSelection: Hashable {
        case live
        case item(HistoryItem.ID)
        case job(GenerationJob.ID)
        case draft
    }

    /// Why "Generate" is not available right now.
    enum Blocker: Equatable {
        case noModel
        case modelNotDownloaded
        case modelDownloading
        case missingReference
        case emptyPrompt
        case emptyLyrics
        case upscaleTooLarge
        /// LTX's Quality mode needs its dev transformer, downloaded apart (`ModelFamily.qualityFiles`).
        case qualityNotDownloaded
        case qualityDownloading
        /// LTX-2.5 picks the clip's length with a file that packs downloaded up to 1.12 lack
        /// (`ModelFamily.durationFiles`).
        case durationFileMissing
        /// A LoRA chosen for the model is not in the library any more, or not for this model.
        case loraMissing(String)
        case loraMismatch(String, base: String)
        /// A LoRA chosen for a model of Draw Things is not among those it lists, or not for the
        /// model: what to do about it.
        case drawThingsLoRA(String)
        /// The generation should need more memory than this Mac can give (`MemoryEstimate`):
        /// about `needed` GB, and what would bring it within reach.
        case notEnoughMemory(needed: Int, remedy: String)
        /// The model is another app's (Draw Things), whose server does not answer.
        case appNotRunning(LocalApp)
        /// LM Studio is writing the prompt (`PromptWriter`).
        case writingPrompt
        /// A picture's description is being written into the prompt (Describe Image).
        case describingPicture

        var hint: String {
            switch self {
            case .noModel: "Choose a model."
            case .modelNotDownloaded: "Download the model to get started."
            case .modelDownloading: "Waiting for the download to finish."
            case .missingReference: "Add the picture to edit."
            case .emptyPrompt: "Write a prompt."
            case .emptyLyrics: "Write the lyrics, or turn on Instrumental."
            case .upscaleTooLarge: "Choose a smaller scale: at most 4096 × 4096 pixels."
            case .qualityNotDownloaded: "Quality runs the full model: download its files once."
            case .qualityDownloading: "Waiting for the Quality files to download."
            case .durationFileMissing: "Duration from the prompt needs a small file this copy of the model lacks: download it once, or turn it off."
            case .loraMissing(let name): "The LoRA \(name) is no longer among your LoRAs: add it again, or choose None."
            case .loraMismatch(let name, let base): "The LoRA \(name) is for \(base), not this model: choose another one, or None."
            case .drawThingsLoRA(let why): why
            case .notEnoughMemory(let needed, let remedy):
                "Needs about \(needed) GB of memory, more than this Mac’s \(MemoryEstimate.installed) GB can give: \(remedy)."
            case .appNotRunning(let app): app.unreachable(at: LocalAppCatalog.shared.address(of: app))
            case .writingPrompt: "Waiting for LM Studio to finish the prompt."
            case .describingPicture: "Waiting for the picture’s description to finish."
            }
        }
    }

    let backend = BackendController()
    let downloads = DownloadCenter()
    let history = HistoryStore()
    let loraLibrary = LoRALibrary()
    let promptWriter = PromptWriter()
    /// This launch is not the app's first on this Mac (`News`). Above the updater, which starts Sparkle.
    let isUpdate = News.isUpdate()
    #if !SEALED
    let updater = AppUpdater()
    /// Agents' way in (Settings › Agents).
    let mcp = MCPServer()
    #endif

    private(set) var models: [ModelDescriptor]
    private(set) var installed: [String: URL] = [:]
    /// Bytes each Hugging Face repository of the list (companions too) takes in the cache, partial
    /// downloads included: what moving a model to the Trash frees. Measured with `installed`.
    private(set) var bytesOnDisk: [String: Int64] = [:]
    /// Installed models that also have the Quality mode's files (`ModelFamily.qualityFiles`).
    private(set) var qualityInstalled: Set<String> = []
    /// Installed models that can pick a clip's length (`ModelFamily.durationFiles`).
    private(set) var durationInstalled: Set<String> = []
    /// Model to generate with once its Quality files are downloaded.
    @ObservationIgnored private var generateAfterQuality: String?
    let locator = ModelLocator()
    /// The hub cache the models are kept in (Settings → Models), as `ModelFolder` has it.
    private(set) var modelsFolder = ModelFolder.hubCache

    var selectedModelID: String {
        didSet {
            UserDefaults.standard.set(selectedModelID, forKey: Keys.selectedModel)
            if controlsSource == .draft { storeDraft() }
            if selectedModelID != oldValue {
                preloadDeclined = false
                preloadIfUseful()
            }
            guard selectedModelID != oldValue, let model = selectedModel,
                  let previous = self.model(id: oldValue),
                  previous.family != model.family
                    || previous.defaultSteps(quality: settings.fullPipeline(for: previous)) != model.defaultSteps(quality: settings.fullPipeline(for: model))
            else { return }
            // Steps and guidance mean different things across families: start from the new defaults.
            let quality = settings.fullPipeline(for: model)
            settings.steps = model.defaultSteps(quality: quality)
            settings.guidance = model.defaultGuidance(quality: quality)
        }
    }

    var settings: GenerationSettings {
        didSet {
            guard settings != oldValue else { return }
            if let data = try? JSONEncoder().encode(settings) {
                UserDefaults.standard.set(data, forKey: Keys.settings)
            }
            if controlsSource == .draft { storeDraft() }
            preloadIfUseful()
        }
    }

    /// Where the controls' settings come from: the draft behind the "+", which keeps every change
    /// made to it, or a history item being looked at, whose settings are only shown.
    enum ControlsSource: Equatable {
        case draft
        case item
    }

    private(set) var controlsSource = ControlsSource.draft

    /// The settings and model the "+" brings back, as last changed there (saved across launches).
    @ObservationIgnored private var draft: (settings: GenerationSettings, modelID: String)?

    private func storeDraft() { storeDraft(settings, modelID: selectedModelID) }

    private func storeDraft(_ settings: GenerationSettings, modelID: String) {
        draft = (settings, modelID)
        let defaults = UserDefaults.standard
        if let data = try? JSONEncoder().encode(settings) { defaults.set(data, forKey: Keys.draftSettings) }
        defaults.set(modelID, forKey: Keys.draftModel)
    }

    /// Model path the worker was asked to load ahead of time, so the request is not repeated.
    private var preloadRequested: String?
    /// Set when the user frees the memory: no preloading until the model changes or an image runs.
    @ObservationIgnored private var preloadDeclined = false
    @ObservationIgnored private var preloadScheduled = false

    private(set) var queue: [GenerationJob] = []
    private(set) var activeJob: GenerationJob? {
        didSet { releaseLockWhenIdle() }
    }
    /// Held while the engine works (a job, a picture's description), so that the `turbo` command-line
    /// tool never generates at the same time (and waits, or says so); the app waits for the tool's
    /// generation the same way.
    private let generationLock = GenerationLock()
    /// `turbo` is generating, and what is asked of the engine starts when it is done.
    private(set) var waitsForTool = false
    @ObservationIgnored private var toolRetry: Task<Void, Never>?
    var viewer = ViewerSelection.live
    var alert: AppAlert?
    /// The What's New sheet.
    var showsNews = false

    /// A picture being described into the prompt (Describe Image).
    struct Description: Equatable {
        let id = UUID()
        let picture: URL
        /// LM Studio writes it, not the engine.
        var byLMStudio = false
        /// Sent to the engine (an engine that starts again has lost it).
        var sent = false
        /// The engine's phase: nil while it finishes what it was doing, then "loading", "encoding", "writing"
        /// (LM Studio's: the last two).
        var phase: String?
        /// The prompt block the text goes into, once the first words have come.
        var block: PromptBlock.ID?
    }

    private(set) var describing: Description? {
        didSet { releaseLockWhenIdle() }
    }
    /// Where the describer is on disk, when it is downloaded (`ModelCatalog.describer`).
    private(set) var describerLocation: URL?
    /// A picture to describe once the user agrees to download the describer: the question shows while it is set.
    var describerOffer: URL?
    /// The picture to describe once the describer's download has finished.
    private(set) var describeAfterDownload: URL?
    /// LM Studio's description under way.
    @ObservationIgnored private var describeTask: Task<Void, Never>?
    /// What describes pictures, chosen in Settings → Apps: one of LM Studio's models that read them, by its key;
    /// `builtInDescriber`; or nil, LM Studio while its server runs and the built-in one otherwise.
    var describerChoice: String? = UserDefaults.standard.string(forKey: "describer") {
        didSet { UserDefaults.standard.set(describerChoice, forKey: "describer") }
    }
    /// `describerChoice` for `ModelCatalog.describer`, which the engine runs.
    static let builtInDescriber = "builtIn"

    /// LM Studio's model that describes pictures, among those that read them: the one chosen, else the one that
    /// writes the prompts, else one already in its memory, else its first. Nil when there is none, or when the
    /// built-in describer is chosen.
    var lmStudioDescriber: ServerTextModel? {
        guard describerChoice != Self.builtInDescriber else { return nil }
        let models = LocalAppCatalog.shared.textModels.filter { $0.vision == true }
        return models.first { $0.key == describerChoice } ?? models.first { $0.key == promptWriter.modelKey }
            ?? models.first { $0.loaded == true } ?? models.first
    }

    /// The undo manager of the view that asked for the description, where ⌘Z finds the prompt it replaced.
    @ObservationIgnored private weak var describeUndoManager: UndoManager?

    /// Model to generate with as soon as its download completes ("Download and Generate").
    private(set) var generateAfterDownload: String?
    @ObservationIgnored private var started = false
    /// A queue left running when the user walks away finishes instead of waiting for the Mac to wake.
    @ObservationIgnored private let awake = KeepAwake(reason: "Generating images and videos")

    private enum Keys {
        static let settings = "generationSettings"
        static let selectedModel = "selectedModelID"
        static let customModels = "customModels"
        static let draftSettings = "draftSettings"
        static let draftModel = "draftModelID"
        static let historyOrder = "historyOrder"
    }

    /// How the strip arranges the history: by date, or as the user dragged it.
    var historyOrder: HistoryOrder = HistoryOrder(rawValue: UserDefaults.standard.string(forKey: Keys.historyOrder) ?? "") ?? .date {
        didSet { UserDefaults.standard.set(historyOrder.rawValue, forKey: Keys.historyOrder) }
    }

    /// The history item under the pointer in the strip, which a drag there moves.
    @ObservationIgnored var pointedHistoryItem: HistoryItem.ID?

    /// The search and Favorites Only in the strip's header.
    var historyFilter = HistoryFilter() {
        didSet { if historyFilter != oldValue { madeWhileFiltered = [] } }
    }

    /// The items made since the filter last changed, which the strip shows whatever they are: a
    /// generation that went out of sight as it finished would look lost.
    private var madeWhileFiltered: Set<HistoryItem.ID> = []

    /// The history left to right, as the strip shows it and ⌘[ ⌘] walk it: what the filter lets through.
    var arrangedHistory: [HistoryItem] {
        let arranged = history.arranged(historyOrder)
        guard historyFilter.isActive else { return arranged }
        return arranged.filter(stripShows)
    }

    private func stripShows(_ item: HistoryItem) -> Bool {
        madeWhileFiltered.contains(item.id)
            || historyFilter.admits(item, number: history.number(of: item), loraNames: loraNames(of: item))
    }

    /// The names of an item's LoRAs, as the app shows them: one of Draw Things' as Draw Things names it.
    func loraNames(of item: HistoryItem) -> [String] {
        (item.request.loras ?? []).map {
            LocalApp.drawThings.owns(item.modelID) ? LocalAppCatalog.shared.drawThingsLoRA(file: $0.file).name : $0.name
        }
    }

    /// A drag in the strip: `id` goes where `target` is, and the strip keeps the custom order from
    /// then on (a first drag starts it from the order by date). The move is made in the whole
    /// history, filtered or not: the item lands right next to `target`, as the strip shows it, and
    /// the items a search or Favorites Only hides keep their places. A custom order of the shown
    /// items alone would have sent the hidden ones after them all, by date, so dragging stays on.
    func moveHistoryItem(_ id: HistoryItem.ID, to target: HistoryItem.ID) {
        history.move(id, to: target, in: history.arranged(historyOrder))
        historyOrder = .custom
    }

    /// Stars the item or takes its star away: its menu, its star in the strip, the toolbar's, ⌘D.
    func toggleFavorite(_ item: HistoryItem) {
        history.toggleFavorite(item.id)
    }

    init() {
        let defaults = UserDefaults.standard
        let custom = defaults.data(forKey: Keys.customModels)
            .flatMap { try? JSONDecoder().decode([ModelDescriptor].self, from: $0) } ?? []
        let catalog = ModelCatalog.builtIn + custom
        let selectedID = defaults.string(forKey: Keys.selectedModel) ?? ModelCatalog.defaultModelID
        models = catalog
        selectedModelID = selectedID

        if let data = defaults.data(forKey: Keys.settings),
           let saved = try? JSONDecoder().decode(GenerationSettings.self, from: data) {
            settings = saved
        } else {
            settings = Self.initialSettings(for: catalog.first { $0.id == selectedID })
        }
        // The controls open on the draft, as the "+" left it.
        if let data = defaults.data(forKey: Keys.draftSettings),
           let saved = try? JSONDecoder().decode(GenerationSettings.self, from: data),
           let modelID = defaults.string(forKey: Keys.draftModel),
           catalog.contains(where: { $0.id == modelID }) || LocalApp.drawThings.owns(modelID) {
            settings = saved
            selectedModelID = modelID
        }
        draft = (settings, selectedModelID)

        backend.onReady = { [weak self] in
            self?.preloadRequested = nil
            // A description sent to the engine before it started again is lost; one waiting for it goes now.
            if let current = self?.describing, current.sent, !current.byLMStudio { self?.describing = nil }
            self?.sendDescription()
            self?.pump()
            self?.preloadIfUseful()
        }
        backend.onEvent = { [weak self] in self?.handle($0) }
        backend.onCrash = { [weak self] in self?.backendCrashed($0) }
        downloads.onFinish = { [weak self] in self?.downloadFinished($0) }
        downloads.onQualityFinish = { [weak self] in self?.qualityDownloadFinished($0) }
        downloads.onHelperFinish = { [weak self] _ in self?.describerDownloadFinished() }
        refreshInstalled()
    }

    func start() async {
        guard !started else { return }
        started = true
        history.load()
        history.pruneReferences(keeping: [settings.referenceImage, settings.lastFrameImage].compactMap { $0 } + settings.moreReferenceImages)
        loraLibrary.refresh()
        // The models folder and local model folders before the engine, which inherits the access
        // they open.
        ModelFolder.restore()
        modelsFolder = locator.hubCache
        FolderAccess.restore()
        refreshInstalled()
        backend.ensureWorker()
        #if !SEALED
        mcp.update(for: self)
        #endif
    }

    func shutdown() {
        #if !SEALED
        mcp.stop()
        #endif
        downloads.cancelAll()
        backend.stopWorker()
    }

    // MARK: Models

    var selectedModel: ModelDescriptor? {
        model(id: selectedModelID) ?? models.first
    }

    /// A model of the list, or one of Draw Things' (which are not kept in it: its server says which).
    func model(id: String) -> ModelDescriptor? {
        models.first { $0.id == id } ?? ModelCatalog.drawThingsModel(id: id)
    }

    /// Draw Things' models, as the picker lists them.
    var drawThingsModels: [ModelDescriptor] { ModelCatalog.drawThingsModels(holding: selectedModelID) }

    /// Downloaded; for one of Draw Things' models, its server answers.
    func isInstalled(_ model: ModelDescriptor) -> Bool {
        model.family.runsInEngine ? installed[model.id] != nil : LocalAppCatalog.shared.isReachable(.drawThings)
    }

    /// The model the engine holds in memory, if it is one of the catalog's.
    var loadedModel: ModelDescriptor? {
        guard let path = backend.loadedModelPath else { return nil }
        return models.first { installed[$0.id]?.path == path }
    }

    /// The model being loaded ahead of time, until it is in memory (or the load fails).
    var loadingModel: ModelDescriptor? {
        guard let path = preloadRequested, path != backend.loadedModelPath else { return nil }
        return models.first { installed[$0.id]?.path == path }
    }

    func isLoaded(_ model: ModelDescriptor) -> Bool {
        guard let path = backend.loadedModelPath else { return false }
        return installed[model.id]?.path == path
    }

    /// Keeps the models in `folder` from now on (nil: the default one). The models are looked for
    /// there, and the engine starts again so that it inherits the access to the folder.
    func useModelsFolder(_ folder: URL?) throws {
        if let folder { try ModelFolder.choose(folder) } else { ModelFolder.useDefault() }
        modelsFolder = locator.hubCache
        refreshInstalled()
        if backend.isRunning { backend.restartWorker() }
    }

    func refreshInstalled() {
        var found: [String: URL] = [:]
        var bytes: [String: Int64] = [:]
        for model in models {
            if let url = locator.installedLocation(of: model) { found[model.id] = url }
            for repo in [model.repo, model.family.companion?.repo].compactMap(\.self) where bytes[repo] == nil {
                bytes[repo] = locator.bytesOnDisk(of: repo)
            }
        }
        bytes[ModelCatalog.describer.repo] = locator.bytesOnDisk(of: ModelCatalog.describer.repo)
        describerLocation = locator.location(of: ModelCatalog.describer)
        installed = found
        bytesOnDisk = bytes
        qualityInstalled = Set(models.filter { Self.has($0.family.qualityFiles, in: found[$0.id]) }.map(\.id))
        durationInstalled = Set(models.filter { Self.has($0.family.durationFiles, in: found[$0.id]) }.map(\.id))
    }

    /// Whether an installed model's folder has the files of one of its modes, if it has such a mode.
    private static func has(_ files: [String], in folder: URL?) -> Bool {
        guard let folder, !files.isEmpty else { return false }
        return ModelLocator.hasFiles(files, in: folder)
    }

    func hasQualityFiles(_ model: ModelDescriptor) -> Bool { qualityInstalled.contains(model.id) }

    /// Downloads the Quality mode's files of the selected model, then generates with the current
    /// prompt unless it is empty.
    func downloadQuality(generating: Bool = true) {
        guard let model = selectedModel else { return }
        generateAfterQuality = generating && !settings.trimmedPrompt.isEmpty ? model.id : nil
        downloads.startQuality(model, locator: locator)
    }

    func cancelQualityDownload(_ model: ModelDescriptor) {
        if generateAfterQuality == model.id { generateAfterQuality = nil }
        downloads.cancelQuality(model)
        refreshInstalled()
    }

    /// Downloads the model (checking the disk has room for what is still missing first).
    func download(_ model: ModelDescriptor) {
        downloads.start(model, locator: locator)
    }

    /// Downloads the selected model, or the files it lacks, then generates with the current prompt.
    func downloadAndGenerate() {
        guard let model = selectedModel else { return }
        let isEmpty = model.family.takesPrompt ? settings.trimmedPrompt.isEmpty : !hasReferenceImage
        generateAfterDownload = isEmpty ? nil : model.id
        download(model)
        if !downloads.isDownloading(model) { generateAfterDownload = nil }
    }

    func cancelDownload(_ model: ModelDescriptor) {
        if generateAfterDownload == model.id { generateAfterDownload = nil }
        downloads.cancel(model)
        // What arrived stays, to resume from or to move to the Trash.
        refreshInstalled()
    }

    private func qualityDownloadFinished(_ model: ModelDescriptor) {
        refreshInstalled()
        let generateNow = generateAfterQuality == model.id && hasQualityFiles(model)
        generateAfterQuality = nil
        if let failure = downloads.qualityFailure(model) {
            alert = AppAlert(title: "Couldn’t download the Quality files of \(model.name)", message: failure, offersLog: true)
        } else if generateNow, selectedModelID == model.id {
            generate()
        }
        if !NSApp.isActive { NSApp.requestUserAttention(.informationalRequest) }
    }

    private func downloadFinished(_ model: ModelDescriptor) {
        refreshInstalled()
        let generateNow = generateAfterDownload == model.id
        if generateNow { generateAfterDownload = nil }
        if let failure = downloads.failures[model.id] {
            alert = AppAlert(title: "Couldn’t download \(model.name)", message: failure, offersLog: true)
        } else if generateNow, selectedModelID == model.id {
            generate()
        } else {
            preloadIfUseful()
        }
        if !NSApp.isActive { NSApp.requestUserAttention(.informationalRequest) }
    }

    /// Frees the loaded model and stops loading it ahead of time until the model changes or an
    /// image is generated.
    func freeMemory() {
        preloadDeclined = true
        preloadRequested = nil
        backend.unloadModel()
    }

    /// Loads the selected model as soon as a prompt is being written, so that the first image
    /// starts at the prompt instead of at a 5–40 s load. Nothing happens while the worker is
    /// busy, when the model is already in memory, or after "Free Memory". An engine that is not
    /// running (stopped, or crashed) is brought up first.
    ///
    /// At most once every 1.5 s, for the model selected by then: clicking through the history
    /// switches models, and each switch would otherwise start loading one.
    private func preloadIfUseful() {
        guard !preloadScheduled else { return }
        preloadScheduled = true
        Task { [weak self] in
            try? await Task.sleep(for: .seconds(1.5))
            self?.preloadScheduled = false
            self?.preloadNow()
        }
    }

    private func preloadNow() {
        guard !preloadDeclined, activeJob == nil, queue.isEmpty, !settings.trimmedPrompt.isEmpty,
              let model = selectedModel, let location = installed[model.id]
        else { return }
        if !backend.isRunning {
            switch backend.status {
            case .stopped, .failed: backend.ensureWorker() // onReady comes back here
            default: break
            }
            return
        }
        // Nor while `turbo` generates: the model would take its memory.
        guard backend.status == .ready, backend.loadedModelPath != location.path, preloadRequested != location.path,
              !generationLock.isBusy
        else { return }
        preloadRequested = location.path
        try? backend.send(.load(model: model, modelPath: location.path, textEncoderPath: locator.companionLocation(of: model)?.path,
                                lowMemory: settings.lowMemory))
    }

    /// What moving a model to the Trash takes away: its repository in the Hugging Face cache and,
    /// when no other downloaded model needs it, its companion. Nil for a local folder, or when
    /// nothing of the model is on disk (a download stopped halfway counts).
    func downloadFiles(of model: ModelDescriptor) -> (repos: [String], bytes: Int64)? {
        guard let repo = model.repo, bytesOnDisk[repo, default: 0] > 0 else { return nil }
        var repos = [repo]
        if let companion = model.family.companion,
           !models.contains(where: { $0.id != model.id && $0.family.companion?.repo == companion.repo && isInstalled($0) }) {
            repos.append(companion.repo)
        }
        return (repos, repos.reduce(0) { $0 + bytesOnDisk[$1, default: 0] })
    }

    /// Not while the model is downloading or has images waiting to be generated.
    func canTrash(_ model: ModelDescriptor) -> Bool {
        !downloads.isDownloading(model) && !pendingJobs.contains { $0.model.id == model.id } && downloadFiles(of: model) != nil
    }

    /// Moves the model's files to the Trash, where they can still be put back until it is
    /// emptied; the model stays in the list, to be downloaded again.
    func trashDownload(of model: ModelDescriptor) {
        guard canTrash(model), let files = downloadFiles(of: model) else { return }
        if isLoaded(model) || loadingModel?.id == model.id {
            preloadRequested = nil
            backend.unloadModel()
        }
        var failure: String?
        for repo in files.repos {
            do {
                try FileManager.default.trashItem(at: locator.repoFolder(repo), resultingItemURL: nil)
            } catch {
                failure = failure ?? error.localizedDescription
            }
        }
        downloads.clearFailure(model)
        refreshInstalled()
        if let failure {
            alert = AppAlert(title: "Couldn’t move \(model.name) to the Trash", message: failure)
        }
    }

    func addCustomModel(_ model: ModelDescriptor) {
        models.removeAll { $0.id == model.id && !$0.isBuiltIn }
        guard !models.contains(where: { $0.id == model.id }) else {
            selectedModelID = model.id
            return
        }
        models.append(model)
        saveCustomModels()
        refreshInstalled()
        // A folder picked just now: the running engine started before its access was opened.
        // Restarted first, so the model is preloaded once, when the new engine is ready.
        if case .local = model.source, backend.isRunning, !isBusy { backend.restartWorker() }
        selectedModelID = model.id
    }

    func removeCustomModel(_ model: ModelDescriptor) {
        guard !model.isBuiltIn else { return }
        cancelDownload(model)
        if case .local(let path) = model.source { FolderAccess.forget(path) }
        models.removeAll { $0.id == model.id }
        saveCustomModels()
        if selectedModelID == model.id { selectedModelID = ModelCatalog.defaultModelID }
    }

    private func saveCustomModels() {
        let custom = models.filter { !$0.isBuiltIn }
        UserDefaults.standard.set(try? JSONEncoder().encode(custom), forKey: Keys.customModels)
    }

    // MARK: Generation

    var blocker: Blocker? {
        guard let model = selectedModel else { return .noModel }
        if promptWriter.isWriting { return .writingPrompt }
        if describing?.block != nil { return .describingPicture }
        return blocker(for: model, with: settings)
    }

    /// What keeps `settings` from being generated with `model`: the controls' settings, or those an
    /// agent asks for (`MCPServer`), which LM Studio writing the controls' prompt does not hold up.
    func blocker(for model: ModelDescriptor, with settings: GenerationSettings) -> Blocker? {
        if !model.family.runsInEngine {
            if !isInstalled(model) { return .appNotRunning(.drawThings) }
            for choice in drawThingsLoRAs(for: model, with: settings) {
                if let why = LocalAppCatalog.shared.drawThingsLoRARefusal(choice, modelID: model.id) { return .drawThingsLoRA(why) }
            }
            return model.family.takesPrompt && settings.trimmedPrompt.isEmpty ? .emptyPrompt : nil
        }
        if downloads.isDownloading(model) { return .modelDownloading }
        if !isInstalled(model) { return .modelNotDownloaded }
        if settings.fullPipeline(for: model), !hasQualityFiles(model) {
            return downloads.qualityProgress(model) != nil ? .qualityDownloading : .qualityNotDownloaded
        }
        if settings.autoDuration(for: model.family), !durationInstalled.contains(model.id) { return .durationFileMissing }
        if model.family.requiresReferenceImage, !hasReferenceImage(in: settings) { return .missingReference }
        if model.family.takesPrompt, settings.trimmedPrompt.isEmpty { return .emptyPrompt }
        if model.family.isSong, settings.songLyrics.isEmpty { return .emptyLyrics }
        if model.family.isUpscaler, let size = settings.upscaledSize, size.megapixels > Upscale.maxMegapixels { return .upscaleTooLarge }
        for state in loraStates(for: model, with: settings) {
            switch state {
            case .missing(let choice): return .loraMissing(choice.name)
            case .mismatch(let choice, let base): return .loraMismatch(choice.name, base: base.displayName)
            case .ready: break
            }
        }
        return memoryBlocker(for: model, with: settings)
    }

    /// Puts a word (a LoRA's trigger word) at the start of the prompt's first block.
    func addToPrompt(_ word: String) {
        guard !settings.trimmedPrompt.localizedCaseInsensitiveContains(word) else { return }
        if settings.blocks.isEmpty { settings.blocks = PromptBlock.defaults() }
        let text = settings.blocks[0].text.trimmingCharacters(in: .whitespacesAndNewlines)
        settings.blocks[0].text = text.isEmpty ? word : "\(word), \(text)"
    }

    /// A LoRA chosen for a model, as the library has it.
    enum LoRAState: Equatable {
        case ready(LoRAChoice, LoRALibrary.Entry)
        case missing(LoRAChoice)
        case mismatch(LoRAChoice, LoRABase)
    }

    /// The LoRAs' matrices, all of them, as large as their files.
    private func loraGigabytes(for model: ModelDescriptor, with settings: GenerationSettings) -> Double {
        loraStates(for: model, with: settings).reduce(0) { total, state in
            guard case .ready(_, let entry) = state else { return total }
            return total + Double(entry.bytes) / Double(1 << 30)
        }
    }

    /// Each LoRA chosen for the model, in order.
    func loraStates(for model: ModelDescriptor, with settings: GenerationSettings) -> [LoRAState] {
        settings.loras(for: model.family).map { loraState(of: $0, for: model) }
    }

    func loraState(of choice: LoRAChoice, for model: ModelDescriptor) -> LoRAState {
        guard let entry = loraLibrary.entry(choice.file) else { return .missing(choice) }
        if let base = entry.info?.base, base.fits(model) == false { return .mismatch(choice, base) }
        return .ready(choice, entry)
    }

    /// The LoRAs a generation on a model of Draw Things names: those chosen for the model's family,
    /// over gRPC, where each request says its LoRAs (over HTTP those selected in Draw Things apply).
    func drawThingsLoRAs(for model: ModelDescriptor) -> [LoRAChoice] { drawThingsLoRAs(for: model, with: settings) }

    func drawThingsLoRAs(for model: ModelDescriptor, with settings: GenerationSettings) -> [LoRAChoice] {
        let apps = LocalAppCatalog.shared
        guard model.family == .drawThings, apps.drawThingsProtocol == .grpc else { return [] }
        return settings.drawThingsLoRAs(key: apps.drawThingsLoRAKey(of: model.id))
    }

    /// A generation this Mac cannot hold: the engine would run out of memory and die with it, so
    /// it is refused, with the change that would make it fit.
    private func memoryBlocker(for model: ModelDescriptor, with settings: GenerationSettings) -> Blocker? {
        let size = settings.size(for: model.family)
        let frames = model.family.media == .video ? settings.videoFrames
            : model.family.isSong ? Int(settings.songSeconds * 25)
            : model.family.media == .audio ? Int(settings.soundSeconds * 50) : nil
        // An image that starts from its picture reads it once, before the passes.
        let given = settings.startsFromImage(for: model.family) ? [] : settings.referenceImages(for: model.family)
        let references = ReferenceTokens.megapixels(of: given.map(ReferencePicture.sizeOrEmpty), family: model.family, size: size)
        func estimate(lowMemory: Bool, references: Double) -> Double? {
            MemoryEstimate.peak(model: model, size: size, frames: frames, references: references, lowMemory: lowMemory)
        }
        guard let peak = estimate(lowMemory: settings.lowMemory, references: references) else { return nil }
        // The LoRAs' matrices stay in memory beside the model's, each as large as its file.
        let loras = loraGigabytes(for: model, with: settings)
        let needed = peak + loras
        guard needed > MemoryEstimate.available() else { return nil }
        let fitsAtAll = { (candidate: ModelDescriptor) in
            MemoryEstimate.smallestPeak(model: candidate).map { $0 <= MemoryEstimate.available() } ?? false
        }
        let remedy = if MemoryEstimate.smallestPeak(model: model) != nil, !fitsAtAll(model) {
            models.contains(where: fitsAtAll) ? "choose another model" : "the models need a Mac with more memory"
        } else if !settings.lowMemory,
                  let saving = estimate(lowMemory: true, references: references),
                  saving + loras <= MemoryEstimate.available() {
            "turn on Save memory"
        } else if loras > 0, peak <= MemoryEstimate.available() {
            settings.loras(for: model.family).count > 1 ? "use fewer LoRAs" : "generate without the LoRA"
        } else if given.count > 1, let fewer = estimate(lowMemory: settings.lowMemory, references: 0), fewer + loras <= MemoryEstimate.available() {
            "use fewer reference images"
        } else if model.family.isUpscaler {
            "choose a smaller scale"
        } else if model.family.media == .video {
            "choose a smaller size or a shorter clip"
        } else {
            "choose a smaller size"
        }
        return .notEnoughMemory(needed: Int(needed.rounded(.up)), remedy: remedy)
    }

    /// The settings name a reference image whose file is still there.
    var hasReferenceImage: Bool { hasReferenceImage(in: settings) }

    func hasReferenceImage(in settings: GenerationSettings) -> Bool {
        settings.referenceImage.map { FileManager.default.fileExists(atPath: HistoryStore.referenceURL($0).path) } ?? false
    }

    /// The running job first, then the queue.
    var pendingJobs: [GenerationJob] {
        (activeJob.map { [$0] } ?? []) + queue
    }

    var isBusy: Bool { activeJob != nil || !queue.isEmpty }

    func generate() {
        guard blocker == nil, let model = selectedModel else { return }
        viewer = .live
        enqueue(model, with: settings)
    }

    /// Queues what `settings` ask of `model`, a job a seed, and starts on the first: what Generate
    /// does with the controls' settings, and an agent's request with its own (`MCPServer`). The
    /// caller has checked `blocker(for:with:)`.
    @discardableResult
    func enqueue(_ model: ModelDescriptor, with settings: GenerationSettings, agent: String? = nil) -> [GenerationJob] {
        preloadDeclined = false
        var jobs: [GenerationJob] = []
        let isVideo = model.family.media == .video
        let isObject = model.family.media == .model3D
        let isSound = model.family.media == .audio
        let upscales = model.family.isUpscaler
        let quality = settings.fullPipeline(for: model)
        // The reference images the model reads; one whose file is gone (a history folder emptied by
        // hand) is dropped.
        let references = settings.referenceImages(for: model.family).filter { name in
            FileManager.default.fileExists(atPath: HistoryStore.referenceURL(name).path)
        }
        let lastFrame = settings.lastFrameImage.flatMap { name in
            FileManager.default.fileExists(atPath: HistoryStore.referenceURL(name).path) ? name : nil
        }
        // Every LoRA chosen for the model, each at its strength (the engine sums their adapters).
        let loras = model.family.takesLoRAs ? settings.loras(for: model.family) : drawThingsLoRAs(for: model, with: settings)
        for seed in settings.nextSeeds() {
            // An upscale and a 3D object have no prompt: the picture (and the factor, the detail) say it all.
            let takesPrompt = model.family.takesPrompt
            var request = GenerationRequest(
                prompt: takesPrompt ? settings.trimmedPrompt : "",
                blocks: takesPrompt ? settings.blocks.filter { !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty } : nil,
                negativePrompt: settings.negativePrompt(for: model),
                seed: seed,
                size: settings.size(for: model.family),
                steps: min(max(settings.steps, model.stepRange(quality: quality).lowerBound), model.stepRange(quality: quality).upperBound),
                guidance: upscales ? 1 : settings.guidance,
                transparentBackground: settings.transparentBackground && model.family.producesAlpha,
                lowMemory: settings.lowMemory,
                frames: isVideo ? settings.videoFrames : nil,
                fps: isVideo ? settings.videoFrameRate : nil,
                autoDuration: isVideo && settings.autoDuration(for: model.family) ? true : nil,
                referenceImage: references.first,
                moreReferenceImages: references.count > 1 ? Array(references.dropFirst()) : nil,
                lastFrameImage: model.family.takesLastFrame ? lastFrame : nil,
                upscale: upscales ? settings.upscale : nil,
                softness: upscales ? settings.softness : nil,
                halfPrecision: model.family.supportsHalfPrecision && settings.halfPrecision ? true : nil,
                loras: loras.isEmpty ? nil : loras,
                quality: quality ? true : nil
            )
            if model.family == .drawThings, request.referenceImage != nil {
                request.strength = settings.strength
            }
            // Image to image: what the image keeps of the picture it starts from.
            if request.referenceImage != nil { request.imageStrength = settings.imageStrength(for: model.family) }
            if isObject {
                request.numGaussians = settings.gaussians
                request.objectMode = settings.objectMode.rawValue
            }
            if model.family.isSong {
                request.lyrics = settings.songLyrics
                request.duration = min(max(settings.songSeconds, GenerationSettings.songDurations.lowerBound),
                                       GenerationSettings.songDurations.upperBound)
            } else if isSound {
                // A sound effect's length, in the tenths the model reads.
                request.duration = (min(max(settings.soundSeconds, GenerationSettings.soundDurations.lowerBound),
                                        GenerationSettings.soundDurations.upperBound) * 10).rounded() / 10
            }
            let output = isVideo ? history.newVideoURL(seed: seed) : isObject ? history.newObjectURL(seed: seed)
                : isSound ? history.newSongURL(seed: seed) : history.newImageURL(seed: seed)
            let job = GenerationJob(model: model, request: request, outputURL: output)
            job.agent = agent
            // Draw Things' times are its own: no plan to count down from.
            job.plan = model.family.runsInEngine ? TimeEstimate.plan(model: model, request: request, history: history.items, models: models) : nil
            queue.append(job)
            jobs.append(job)
        }
        pump()
        return jobs
    }

    /// What the "+" after the history starts from: the last generation queued, running or finished.
    var lastGeneration: (model: ModelDescriptor, request: GenerationRequest)? {
        if let job = queue.last ?? activeJob { return (job.model, job.request) }
        guard let item = history.items.first, let model = self.model(id: item.modelID) else { return nil }
        return (model, item.request)
    }

    /// The "+": the draft on the left, as last changed there, and the frame of the next generation
    /// on the right, for Generate to start. Without a draft yet, the last generation's settings.
    func startDraft(undoManager: UndoManager? = nil) {
        var target = draft ?? (settings, selectedModelID)
        if draft == nil, let (model, request) = lastGeneration {
            target = controls(from: request, modelID: model.id, media: model.family.media)
        }
        replaceControls(with: target.settings, modelID: target.modelID, viewer: .draft, source: .draft, actionName: "New",
                        undoManager: undoManager)
    }

    var showsDraft: Bool { viewer == .draft }

    func cancel(_ job: GenerationJob) {
        if let index = queue.firstIndex(where: { $0 === job }) {
            queue.remove(at: index)
            queueChanged()
            return
        }
        guard job === activeJob else { return }
        // Draw Things: the call is dropped, which over gRPC stops the generation there.
        if !job.model.family.runsInEngine {
            job.isCancelling = true
            job.serverTask?.cancel()
            return
        }
        if job.isCancelling {
            // Asked twice: the worker is inside a step that cannot be interrupted (loading,
            // prompt encoding, decoding). Restart it; the model will be reloaded next time.
            activeJob = nil
            backend.restartWorker()
            queueChanged()
        } else {
            job.isCancelling = true
            try? backend.send(.cancel(jobID: job.id))
        }
    }

    /// Puts jobs that are waiting together at `place` among those waiting (0: the next to start), in
    /// the order given. The running one stays first.
    func moveInQueue(_ jobs: [GenerationJob], to place: Int) {
        var others = queue.filter { job in !jobs.contains { $0 === job } }
        others.insert(contentsOf: jobs, at: min(max(place, 0), others.count))
        queue = others
    }

    func cancelAll() {
        queue.removeAll()
        if let activeJob { cancel(activeJob) }
        queueChanged()
    }

    /// Takes the engine's turn on this Mac, or false while the command-line tool is generating: two
    /// models at once would share the memory. What waits for it is tried again every two seconds.
    private func takesLock() -> Bool {
        guard generationLock.acquire() == .busy else {
            waitsForTool = false
            return true
        }
        waitsForTool = true
        if toolRetry == nil {
            toolRetry = Task { [weak self] in
                try? await Task.sleep(for: .seconds(2))
                guard let self else { return }
                toolRetry = nil
                waitsForTool = false
                sendDescription()
                pump()
            }
        }
        return false
    }

    private func releaseLockWhenIdle() {
        if activeJob == nil, describing?.sent != true { generationLock.release() }
    }

    private func pump() {
        defer { queueChanged() }
        guard activeJob == nil, let job = queue.first else { return }
        if !job.model.family.runsInEngine { return start(drawThings: job) }
        switch backend.status {
        case .ready:
            break
        case .starting, .checking:
            return // onReady pumps again
        case .stopped, .failed:
            // Not running, or crashed: bring it up; onReady pumps.
            backend.ensureWorker()
            return
        }
        guard takesLock() else { return }
        queue.removeFirst()
        guard let location = installed[job.model.id] else {
            job.failure = "\(job.model.name) is no longer on disk."
            releaseLockWhenIdle()
            alert = AppAlert(title: "Model not found", message: "\(job.model.name) is no longer on disk.")
            pump()
            return
        }
        activeJob = job
        job.phase = .starting
        job.startedAt = Date()
        // Prompts and negative prompts of the images queued behind this one, for the same model
        // and memory mode, so the worker can encode them while the text encoder is in memory.
        var upcoming: [String] = []
        let current = [job.request.prompt, job.request.negativePrompt].compactMap(\.self)
        for queued in queue where queued.model.id == job.model.id && queued.request.lowMemory == job.request.lowMemory {
            for prompt in [queued.request.prompt, queued.request.negativePrompt].compactMap(\.self)
            where !current.contains(prompt) && !upcoming.contains(prompt) {
                upcoming.append(prompt)
            }
        }
        do {
            try backend.send(.generate(
                jobID: job.id,
                model: job.model,
                modelPath: location.path,
                textEncoderPath: locator.companionLocation(of: job.model)?.path,
                request: job.request,
                output: job.outputURL,
                upcomingPrompts: Array(upcoming.prefix(8)),
                preview: settings.livePreview && job.model.family.showsPreview
            ))
        } catch {
            activeJob = nil
            job.failure = error.localizedDescription
            alert = AppAlert(title: "Couldn’t start generating", message: error.localizedDescription, offersLog: true)
        }
    }

    /// A generation in Draw Things: the queue's job runs there, in turn with the engine's, and lands
    /// in the history as theirs do.
    private func start(drawThings job: GenerationJob) {
        queue.removeFirst()
        // On a Mac below 64 GB that Draw Things shares, the engine's model leaves its memory to it,
        // unless the engine has images of its own waiting (as Save memory is on by default there).
        if LocalAppCatalog.shared.isOnThisMac(.drawThings), ProcessInfo.processInfo.physicalMemory < 64 << 30,
           backend.loadedModelPath != nil, !queue.contains(where: { $0.model.family.runsInEngine }) {
            freeMemory()
        }
        activeJob = job
        job.phase = .starting
        job.startedAt = Date()
        job.serverTask = Task { [weak self] in
            let outcome = await DrawThingsRun.generate(job) { job.apply($0) }
            self?.finish(drawThings: job, outcome)
        }
    }

    private func finish(drawThings job: GenerationJob, _ outcome: DrawThingsRun.Outcome) {
        job.serverTask = nil
        guard activeJob === job else { return }
        switch outcome {
        case .done(let width, let height, let seconds, let steps):
            job.settle(steps: steps)
            complete(job, with: WorkerEvent(event: "done", id: job.id.uuidString, width: width, height: height, seconds: seconds))
        case .cancelled:
            activeJob = nil
            pump()
        case .failed(let message):
            activeJob = nil
            job.failure = message
            dropQueue(after: job)
            let dropped = queue.count
            queue.removeAll()
            alert = AppAlert(
                title: "Draw Things didn’t make the image",
                message: message + (dropped > 0 ? "\n\nThe \(dropped) queued images were cancelled." : "")
            )
            queueChanged()
        }
    }

    private func handle(_ event: WorkerEvent) {
        if event.event == "load_failed" {
            preloadRequested = nil
            return
        }
        if let describing, event.id == describing.id.uuidString {
            handleDescription(event)
            return
        }
        guard let job = activeJob, event.id == nil || event.id == job.id.uuidString else { return }
        if let total = event.total, (event.event == "progress" && job.phase != .composing) || event.phase == "denoising" {
            job.reportedTotal = Int(total)
        }
        switch event.event {
        case "phase":
            switch event.phase {
            case "loading": job.phase = .loadingModel
            // A 3D object's picture is cut out, then read: both "Reading the picture…".
            case "encoding", "segmenting": job.phase = .encodingPrompt
            // A song's frames, up to `total`.
            case "composing": job.beginComposing(frames: Int(event.total ?? 0))
            case "denoising":
                // A length the model picked: the clip it will make, planned again.
                if job.request.autoDuration == true, let frames = event.frames {
                    job.settleFrames(frames)
                    job.plan = TimeEstimate.plan(model: job.model, request: job.request, history: history.items, models: models)
                }
                job.beginDenoising()
            case "decoding": job.phase = .decoding
            case "encoding_video": job.phase = .encodingVideo
            case "saving": job.phase = .saving
            default: break
            }
        case "progress":
            if job.phase == .composing {
                job.advanceComposing(to: event.step ?? job.step)
            } else {
                job.advance(to: event.step ?? job.step)
            }
        case "preview":
            if let path = event.path { job.showPreview(at: URL(fileURLWithPath: path), step: event.step ?? job.step) }
        case "done":
            complete(job, with: event)
        case "cancelled":
            activeJob = nil
            pump()
        case "failed":
            activeJob = nil
            job.failure = event.message ?? "Unknown error"
            dropQueue(after: job)
            let dropped = queue.count
            queue.removeAll()
            alert = AppAlert(
                title: "Generation failed",
                message: (event.message ?? "Unknown error")
                    + (dropped > 0 ? "\n\nThe \(dropped) queued images were cancelled." : ""),
                offersLog: true
            )
            queueChanged()
        default:
            break
        }
    }

    private func complete(_ job: GenerationJob, with event: WorkerEvent) {
        var request = job.request
        if let width = event.width, let height = event.height {
            request.size = PixelSize(width: width, height: height)
        }
        if job.model.family.media == .video, let frames = event.frames {
            request.frames = frames
        }
        // A 3D object comes without a still: the app draws one of it, next to it.
        var poster = event.poster.map { URL(fileURLWithPath: $0).lastPathComponent }
        if job.model.family.media == .model3D {
            let still = job.outputURL.deletingPathExtension().appendingPathExtension("png")
            if (try? ObjectStill.write(of: job.outputURL, to: still)) != nil { poster = still.lastPathComponent }
        }
        // A song: the frames it came out at, 25 a second (the model may end it before `duration`, the longest asked);
        // a sound effect lasts its `duration`. Either way its waveform drawn.
        if job.model.family.media == .audio {
            if job.model.family.isSong, let frames = event.frames { request.frames = frames }
            let still = job.outputURL.deletingPathExtension().appendingPathExtension("png")
            if (try? SongWaveform.write(of: job.outputURL, to: still)) != nil { poster = still.lastPathComponent }
        }
        if historyFilter.isActive { madeWhileFiltered.insert(job.id) }
        // The job's ID, so that a job being looked at stays in view as its image or clip.
        history.add(HistoryItem(
            id: job.id,
            createdAt: Date(),
            fileName: job.outputURL.lastPathComponent,
            media: job.model.family.media,
            posterFileName: poster,
            modelID: job.model.id,
            // Draw Things' selected model as it was when the image was made.
            modelName: ModelCatalog.drawThingsModel(id: job.model.id)?.name ?? job.model.name,
            request: request,
            seconds: event.seconds ?? job.startedAt.map { Date().timeIntervalSince($0) } ?? 0,
            peakMemory: event.peakMemory,
            timings: event.timings
        ))
        if viewer == .job(job.id) { viewer = .item(job.id) }
        activeJob = nil
        if queue.isEmpty, !NSApp.isActive {
            NSApp.requestUserAttention(.informationalRequest)
        }
        pump()
    }

    /// The jobs queued behind one that failed are dropped with it: each says why.
    private func dropQueue(after failed: GenerationJob) {
        for job in queue { job.failure = "Not started: the \(failed.model.family.media.noun) queued before it failed." }
    }

    private func backendCrashed(_ message: String) {
        if let current = describing, !current.byLMStudio {
            describing = nil
            if !isBusy { alert = AppAlert(title: "The engine stopped", message: message, offersLog: true) }
        }
        guard isBusy else { return }
        for job in pendingJobs { job.failure = message }
        activeJob = nil
        queue.removeAll()
        queueChanged()
        alert = AppAlert(title: "The engine stopped", message: message, offersLog: true)
    }

    /// The Dock badge counts what is left, and the Mac stays awake until it is done. A job being
    /// looked at that was stopped, removed or dropped gives way to the live view.
    private func queueChanged() {
        let count = pendingJobs.count
        NSApp?.dockTile.badgeLabel = count > 0 ? "\(count)" : nil
        awake.isOn = count > 0
        if case .job(let id) = viewer, job(withID: id) == nil { viewer = .live }
    }

    private func job(withID id: GenerationJob.ID) -> GenerationJob? {
        pendingJobs.first { $0.id == id }
    }

    // MARK: History

    /// The history item the viewer shows, if it shows one.
    var displayedItem: HistoryItem? {
        switch viewer {
        case .item(let id): history.item(withID: id) ?? history.items.first
        case .live: activeJob == nil ? history.items.first : nil
        case .job, .draft: nil
        }
    }

    /// The job the viewer shows instead: one picked in the strip, or the running one live.
    var displayedJob: GenerationJob? {
        switch viewer {
        case .job(let id): job(withID: id)
        case .live: activeJob
        case .item, .draft: nil
        }
    }

    /// Shows a history item and puts its prompt, model and settings in the controls on the left.
    /// `undoManager` is the window's, where ⌘Z finds what they replaced.
    func select(_ item: HistoryItem, undoManager: UndoManager? = nil) {
        let controls = controls(from: item.request, modelID: item.modelID, media: item.kind)
        replaceControls(with: controls.settings, modelID: controls.modelID,
                        viewer: item.id == history.items.first?.id && activeJob == nil ? .live : .item(item.id),
                        source: .item, actionName: "Load Settings", undoManager: undoManager)
    }

    /// The same for a job running or waiting in the queue: once done, its image or clip stays in view.
    func select(_ job: GenerationJob, undoManager: UndoManager? = nil) {
        let controls = controls(from: job.request, modelID: job.model.id, media: job.model.family.media)
        replaceControls(with: controls.settings, modelID: controls.modelID, viewer: .job(job.id),
                        source: .item, actionName: "Load Settings", undoManager: undoManager)
    }

    func isSelected(_ item: HistoryItem) -> Bool {
        displayedItem?.id == item.id
    }

    func isSelected(_ job: GenerationJob) -> Bool {
        displayedJob === job
    }

    /// Moves through the strip, loading each item's or job's settings as a click would; `offset` -1
    /// is to the right (newer, by date), +1 to the left.
    func moveSelection(by offset: Int, undoManager: UndoManager? = nil) {
        // Left to right, as in the strip: the history as arranged, then the running and queued jobs.
        let entries: [ViewerSelection] = arrangedHistory.map { .item($0.id) } + pendingJobs.map { .job($0.id) }
        guard !entries.isEmpty else { return }
        // The draft sits after them all: left of it is the last one, right of it nothing.
        if viewer == .draft, offset < 0 { return }
        let shown = displayedJob.map { ViewerSelection.job($0.id) } ?? displayedItem.map { .item($0.id) }
        var current = viewer == .draft ? entries.count : shown.flatMap { entries.firstIndex(of: $0) } ?? entries.count
        // An item the filter hides, still on show (picked before the search): a step goes to the
        // nearest one the strip shows on that side, and none past the ends.
        if let item = displayedItem, !entries.contains(.item(item.id)) {
            let before = history.arranged(historyOrder).prefix { $0.id != item.id }.filter(stripShows).count
            current = offset > 0 ? before : before - 1
            guard entries.indices.contains(current - offset) else { return }
        }
        switch entries[min(max(current - offset, 0), entries.count - 1)] {
        case .item(let id):
            if let item = history.item(withID: id) { select(item, undoManager: undoManager) }
        case .job(let id):
            if let job = job(withID: id) { select(job, undoManager: undoManager) }
        case .live, .draft:
            break
        }
    }

    /// Moves items to the Trash. The one on show gives way to its neighbor in the strip: the one on
    /// its right, which slides into its place, or else the one on its left. The controls on the left
    /// stay as they are. One the filter hides gives way to the nearest one the strip shows.
    func delete(_ items: [HistoryItem]) {
        let ids = Set(items.map(\.id))
        let arranged = history.arranged(historyOrder)
        if let shown = displayedItem, ids.contains(shown.id),
           let index = arranged.firstIndex(where: { $0.id == shown.id }) {
            let right = arranged[(index + 1)...].first { !ids.contains($0.id) && stripShows($0) }
            let left = arranged[..<index].last { !ids.contains($0.id) && stripShows($0) }
            viewer = (right ?? left).map { .item($0.id) } ?? .live
        }
        history.remove(ids)
    }

    /// What Clear History moves to the Trash: all but the favorites, starred not to be lost.
    var clearableHistory: [HistoryItem] {
        history.items.filter { !$0.isFavorite }
    }

    /// All but the favorites goes, what the filter hides included (the dialog counts it all), and
    /// the filter with it.
    func clearHistory() {
        if displayedItem?.isFavorite != true { viewer = .live }
        historyFilter = HistoryFilter()
        history.remove(Set(clearableHistory.map(\.id)))
    }

    /// A generation's prompt blocks, model and settings, as the controls should show them. Its seed
    /// goes in the seed field with Random on, as always by default: Generate makes a variation, and
    /// turning Random off makes the same one again.
    private func controls(from request: GenerationRequest, modelID: String, media: MediaKind)
        -> (settings: GenerationSettings, modelID: String) {
        let model = self.model(id: modelID)
        var updated = settings
        let isVideo = media == .video
        if model?.family.isUpscaler == true {
            // An upscale has neither prompt nor format: those stay as they are for the next image.
            updated.upscale = request.upscale ?? updated.upscale
            updated.softness = request.softness ?? updated.softness
        } else if media == .model3D {
            // A 3D object: its detail and its picture's kind; the prompt and the format stay as they are.
            updated.gaussians = request.numGaussians ?? updated.gaussians
            updated.objectMode = request.objectMode.flatMap(ObjectMode.init(rawValue:)) ?? updated.objectMode
        } else if media == .audio, model?.family.isSong == false {
            // A sound effect: its description, what guidance kept out of it, its length; the format stays as it is.
            updated.blocks = request.blocks.flatMap { $0.isEmpty ? nil : $0 } ?? PromptBlock.defaults(subject: request.prompt)
            if request.guidance > 1 { updated.negativePrompt = request.negativePrompt ?? "" }
            updated.soundSeconds = request.duration ?? updated.soundSeconds
        } else if media == .audio {
            // A song: its description, its lyrics (none for an instrumental) and the longest it was asked to last;
            // the format stays as it is.
            updated.blocks = request.blocks.flatMap { $0.isEmpty ? nil : $0 } ?? PromptBlock.defaults(subject: request.prompt)
            if let lyrics = request.lyrics {
                updated.instrumental = lyrics.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == GenerationSettings.instrumentalTag
                updated.lyrics = updated.instrumental ? "" : lyrics
            }
            updated.songSeconds = request.duration ?? updated.songSeconds
        } else {
            if let blocks = request.blocks, !blocks.isEmpty {
                updated.blocks = blocks
            } else {
                updated.blocks = PromptBlock.defaults(subject: request.prompt)
            }
            // Only a generation that ran guidance on a model that takes a negative prompt says
            // which it had, none included; the others leave the field as it is.
            if model?.supportsNegativePrompt(quality: request.quality == true) == true,
               request.guidance > 1 || request.quality == true || model?.family == .drawThings {
                updated.negativePrompt = request.negativePrompt ?? ""
            }
            // Draw Things: how far the picture was changed.
            if let strength = request.strength { updated.strength = strength }
            // LTX: the mode the clip was made in.
            if model?.family.isLTX == true {
                updated.videoQuality = request.quality ?? false
            }
            // Sides in the family's multiple: SenseNova's 16:9 at 2048 is 2720 wide (32), not 2736
            // (16), and must not turn Custom size on, which locks the resolution.
            updated.apply(size: request.size, video: isVideo, multiple: model?.family.sizeMultiple ?? 16)
        }
        if isVideo, let frames = request.frames, let fps = request.fps, fps > 0 {
            updated.videoFrameRate = fps
            updated.videoAutoDuration = request.autoDuration ?? false
            updated.videoSeconds = min(max((Double(frames - 1) / Double(fps)).rounded(), GenerationSettings.videoDurations.lowerBound),
                                       GenerationSettings.videoDurations.upperBound)
        }
        // A model that takes a reference image gets the generation's (all of them), or none; the
        // others leave it.
        if model?.family.takesReferenceImage == true {
            let references = request.referenceImages.filter { name in
                FileManager.default.fileExists(atPath: HistoryStore.referenceURL(name).path)
            }
            updated.referenceImage = references.first
            updated.moreReferenceImages = Array(references.dropFirst())
        }
        // An image that started from a picture: how much it was let change; FLUX.2 Klein's picture,
        // whether it was started from or edited.
        if let family = model?.family, family.startsFromImage, request.referenceImage != nil {
            if let strength = request.imageStrength { updated.imageChange = ((1 - strength) * 100).rounded() / 100 }
            if family.editsReference { updated.startsFromReference = request.imageStrength != nil }
        }
        if model?.family.takesLastFrame == true {
            updated.lastFrameImage = request.lastFrameImage.flatMap { name in
                FileManager.default.fileExists(atPath: HistoryStore.referenceURL(name).path) ? name : nil
            }
        }
        updated.steps = request.steps
        updated.guidance = request.guidance
        updated.seed = request.seed
        updated.randomSeed = true
        // Only a model that makes transparent images says which background was chosen: the
        // others always save false, which would turn the choice off for the next Ming image.
        if model?.family.producesAlpha == true {
            updated.transparentBackground = request.transparentBackground
        }
        // Likewise the precision: only the families with the option say which was chosen.
        if model?.family.supportsHalfPrecision == true {
            updated.halfPrecision = request.halfPrecision ?? false
        }
        // And the LoRAs: the generation's, or none, for a family that takes them.
        if let model, model.family.takesLoRAs {
            updated.setLoRAs(request.loras ?? [], for: model.family)
        } else if let model, model.family == .drawThings {
            updated.setDrawThingsLoRAs(request.loras ?? [], key: LocalAppCatalog.shared.drawThingsLoRAKey(of: model.id))
        }
        return (updated, model?.id ?? selectedModelID)
    }

    /// Reset: the model and settings of a first launch, as a new draft, with the prompt down to one
    /// empty block without a name instead of the subject and the style.
    func resetControls(undoManager: UndoManager? = nil) {
        let model = models.first { $0.id == ModelCatalog.defaultModelID } ?? models.first
        var initial = Self.initialSettings(for: model)
        initial.blocks = [PromptBlock(name: "")]
        replaceControls(with: initial, modelID: model?.id ?? selectedModelID, viewer: .draft,
                        source: .draft, overwritesDraft: true, actionName: "Reset", undoManager: undoManager)
    }

    /// Settings for a first launch: the model's steps and guidance, Save memory below 64 GB.
    static func initialSettings(for model: ModelDescriptor?) -> GenerationSettings {
        var initial = GenerationSettings()
        // At 1024 px with everything resident Ming-Image peaks at ~35 GB and Qwen-Image at
        // ~43 GB (~15 and ~21 GB with Save memory): below 64 GB the full-speed mode would swap.
        initial.lowMemory = ProcessInfo.processInfo.physicalMemory < 64 << 30
        if let model {
            initial.steps = model.defaultSteps
            initial.guidance = model.defaultGuidance
        }
        return initial
    }

    /// Puts other settings and another model in the controls, and shows `newViewer`, so that ⌘Z
    /// brings back what they replaced and what was shown: a click in the history, the "+" or Reset
    /// does not lose a prompt being written. Without the view's undo manager (a menu command), the
    /// main window's, which exists while the app is active. `overwritesDraft`: the settings take the
    /// place of the draft while a history item's are in the controls (Describe Image, Upscale,
    /// Reset), so ⌘Z puts back the draft behind the "+" too.
    private func replaceControls(
        with new: GenerationSettings, modelID: String, viewer newViewer: ViewerSelection? = nil,
        source newSource: ControlsSource? = nil, overwritesDraft: Bool = false, actionName: String, undoManager: UndoManager?
    ) {
        let previous = (settings: settings, modelID: selectedModelID, viewer: viewer, source: controlsSource)
        var shown = newViewer ?? viewer
        // A job brought back by ⌘Z may have finished since (its image has its ID) or been stopped.
        if case .job(let id) = shown, job(withID: id) == nil {
            shown = history.item(withID: id) == nil ? .live : .item(id)
        }
        let source = newSource ?? controlsSource
        guard new != previous.settings || modelID != previous.modelID || shown != previous.viewer || source != previous.source
        else { return }
        let previousDraft = overwritesDraft && source == .draft && previous.source != .draft ? draft : nil
        if let undoManager = undoManager ?? NSApp.mainWindow?.undoManager {
            undoManager.registerUndo(withTarget: self) { model in
                MainActor.assumeIsolated {
                    model.replaceControls(with: previous.settings, modelID: previous.modelID, viewer: previous.viewer,
                                          source: previous.source, overwritesDraft: overwritesDraft, actionName: actionName,
                                          undoManager: undoManager)
                    if let previousDraft { model.storeDraft(previousDraft.settings, modelID: previousDraft.modelID) }
                }
            }
            undoManager.setActionName(actionName)
        }
        // The source first, so that a history item's settings do not land in the draft; then the
        // model: switching family resets steps and guidance, which `new` then sets.
        controlsSource = source
        selectedModelID = modelID
        settings = new
        viewer = shown
    }

    /// Puts `blocks` in the prompt in place of those of `before` as one step of Undo (LM Studio's
    /// prompt, written into the controls as it came): ⌘Z brings the blocks back, the rest of the
    /// settings staying as they are now.
    func commitPrompt(_ blocks: [PromptBlock], replacing before: [PromptBlock], actionName: String, undoManager: UndoManager?) {
        var restored = settings
        restored.blocks = before
        settings = restored
        var new = settings
        new.blocks = blocks
        replaceControls(with: new, modelID: selectedModelID, actionName: actionName, undoManager: undoManager)
    }

    /// The upscaler, when the list has one.
    var upscaler: ModelDescriptor? { models.first { $0.family.isUpscaler } }

    /// Sets up an upscale of a generated image (a clip's first frame): the upscaler, the image as
    /// its picture, in the draft for Generate to start; ⌘Z brings back the controls.
    func upscale(_ item: HistoryItem, undoManager: UndoManager? = nil) {
        guard let model = upscaler else { return }
        let url = url(for: item)
        Task {
            do {
                var new = settings
                new.referenceImage = try await HistoryStore.importReference(from: url)
                replaceControls(with: new, modelID: model.id, viewer: .draft, source: .draft, overwritesDraft: true,
                                actionName: "Upscale", undoManager: undoManager)
            } catch {
                alert = AppAlert(title: "Couldn’t use the image", message: error.localizedDescription)
            }
        }
    }

    /// Makes a generated image (a clip's first frame) the reference image of the next clip, or
    /// with `lastFrame` the image it ends on.
    func useAsReference(_ item: HistoryItem, lastFrame: Bool = false) {
        let url = url(for: item)
        Task {
            do {
                let name = try await HistoryStore.importReference(from: url)
                if lastFrame { settings.lastFrameImage = name } else { settings.referenceImage = name }
            } catch {
                alert = AppAlert(title: "Couldn’t use the image", message: error.localizedDescription)
            }
        }
    }

    func url(for item: HistoryItem) -> URL { history.url(for: item) }
    func posterURL(for item: HistoryItem) -> URL { history.posterURL(for: item) }

    // MARK: Describe Image

    /// Writes a prompt that describes the picture at `url` in place of the prompt, as A1111's Interrogate and
    /// InvokeAI's Image to Prompt do: one block, its text coming in as the describer writes it, in the draft; ⌘Z brings
    /// back what it replaced. LM Studio writes it while its server runs with a model that reads pictures, unless
    /// Settings → Apps says otherwise; else the engine, with Qwen2.5-VL.
    func describe(_ url: URL, undoManager: UndoManager? = nil) {
        // LM Studio has the prompt until it is done.
        guard !promptWriter.isWriting else { return }
        describeUndoManager = undoManager
        cancelDescription()
        guard lmStudioDescriber != nil else { return describeInEngine(url) }
        describeWithLMStudio(url)
    }

    /// LM Studio's description, its text coming in as it is written. Its server, seen before, may be off now: then
    /// the engine describes the picture.
    private func describeWithLMStudio(_ url: URL) {
        let current = Description(picture: url, byLMStudio: true, phase: "encoding")
        describing = current
        describeTask = Task {
            let answers = await LocalAppCatalog.shared.reaches(.lmStudio)
            guard describing?.id == current.id else { return }
            guard answers, let model = lmStudioDescriber else {
                describing = nil
                return describeInEngine(url)
            }
            var failure: String?
            do {
                var shownAt = Date.distantPast
                let text = try await PromptWriter.describe(url, with: model) { [weak self] partial in
                    // Ten times a second at most: each change of the settings is saved.
                    guard let self, describing?.id == current.id, Date().timeIntervalSince(shownAt) >= 0.1 else { return }
                    describing?.phase = "writing"
                    writeDescription(partial)
                    shownAt = Date()
                }
                if describing?.id == current.id { writeDescription(text) }
            } catch is CancellationError {
            } catch let error as URLError where error.code == .cancelled {
            } catch {
                failure = error.localizedDescription
            }
            // Stopped, or another description has taken its place.
            guard describing?.id == current.id else { return }
            describing = nil
            describeTask = nil
            if let failure { alert = AppAlert(title: "LM Studio didn’t describe the picture", message: failure) }
        }
    }

    /// The engine's description, by Qwen2.5-VL. When it is not on the Mac yet, the user is asked to download it
    /// first. A generation under way goes on: the engine describes the picture after it, and a generation started
    /// meanwhile waits the second or two a description takes.
    private func describeInEngine(_ url: URL) {
        guard MemoryEstimate.describerPeak <= MemoryEstimate.available() else {
            alert = AppAlert(
                title: "Not enough memory to describe pictures",
                message: "\(ModelCatalog.describer.name) needs about \(Int(MemoryEstimate.describerPeak)) GB of memory, more than this Mac’s \(MemoryEstimate.installed) GB can give."
            )
            return
        }
        guard describerLocation != nil else {
            if downloads.progress(of: ModelCatalog.describer) != nil {
                describeAfterDownload = url
            } else {
                describerOffer = url
            }
            return
        }
        describing = Description(picture: url)
        sendDescription()
    }

    /// A generated image, or a clip's first frame.
    func describe(_ item: HistoryItem, undoManager: UndoManager? = nil) {
        describe(item.kind == .image ? url(for: item) : posterURL(for: item), undoManager: undoManager)
    }

    /// Sends the description waiting for the engine, starting the engine if it is not running.
    private func sendDescription() {
        guard var current = describing, !current.sent, !current.byLMStudio else { return }
        switch backend.status {
        case .ready:
            break
        case .starting, .checking:
            return // onReady sends it
        case .stopped, .failed:
            backend.ensureWorker()
            return
        }
        guard let location = describerLocation else {
            describing = nil
            return
        }
        guard takesLock() else { return }
        do {
            try backend.send(.describe(id: current.id, describerPath: location.path, image: current.picture))
            current.sent = true
            describing = current
        } catch {
            describing = nil
            alert = AppAlert(title: "Couldn’t describe the picture", message: error.localizedDescription, offersLog: true)
        }
    }

    /// Stops the description; what it wrote stays in the prompt, for ⌘Z to take back.
    func cancelDescription() {
        guard let describing else { return }
        self.describing = nil
        describeTask?.cancel()
        describeTask = nil
        if describing.sent { try? backend.send(.cancel(jobID: describing.id)) }
    }

    private func handleDescription(_ event: WorkerEvent) {
        switch event.event {
        case "phase":
            describing?.phase = event.phase
        case "text":
            if let text = event.text { writeDescription(text) }
        case "done":
            if let text = event.text { writeDescription(text) }
            describing = nil
        case "cancelled":
            describing = nil
        case "failed":
            describing = nil
            alert = AppAlert(title: "Couldn’t describe the picture", message: event.message ?? "Unknown error", offersLog: true)
        default:
            break
        }
    }

    /// The description so far, in the prompt. The first words replace the prompt with a block of their own, in the
    /// draft, as one change that ⌘Z takes back; the next ones go into that block, as long as it is there: when other
    /// settings took its place (an item of the history, ⌘Z), the description stops.
    private func writeDescription(_ text: String) {
        guard var current = describing, !text.isEmpty else { return }
        guard let block = current.block else {
            let block = PromptBlock(name: "", text: text)
            current.block = block.id
            describing = current
            var new = settings
            new.blocks = [block]
            replaceControls(with: new, modelID: selectedModelID, viewer: .draft, source: .draft, overwritesDraft: true,
                            actionName: "Describe Image", undoManager: describeUndoManager)
            return
        }
        guard controlsSource == .draft, let index = settings.blocks.firstIndex(where: { $0.id == block }) else {
            cancelDescription()
            return
        }
        settings.blocks[index].text = text
    }

    /// The user agreed to download the describer: it downloads, then describes `picture`.
    func downloadDescriber(then picture: URL?) {
        describeAfterDownload = picture
        describerOffer = nil
        downloads.start(helper: ModelCatalog.describer, bytes: ModelCatalog.describerBytes, locator: locator)
    }

    func cancelDescriberDownload() {
        describeAfterDownload = nil
        downloads.cancel(helper: ModelCatalog.describer)
        // What arrived stays, to resume from or to move to the Trash.
        refreshInstalled()
    }

    private func describerDownloadFinished() {
        refreshInstalled()
        let picture = describeAfterDownload
        describeAfterDownload = nil
        if let failure = downloads.failure(of: ModelCatalog.describer) {
            alert = AppAlert(title: "Couldn’t download \(ModelCatalog.describer.name)", message: failure, offersLog: true)
        } else if let picture {
            describe(picture, undoManager: describeUndoManager)
        }
    }

    /// What the describer takes in the Hugging Face cache, partial downloads included.
    var describerBytesOnDisk: Int64 { bytesOnDisk[ModelCatalog.describer.repo, default: 0] }

    /// Moves the describer to the Trash (Settings → Models): the next description downloads it again.
    func trashDescriber() {
        guard downloads.progress(of: ModelCatalog.describer) == nil, describing == nil else { return }
        do {
            try FileManager.default.trashItem(at: locator.repoFolder(ModelCatalog.describer.repo), resultingItemURL: nil)
        } catch {
            alert = AppAlert(title: "Couldn’t move \(ModelCatalog.describer.name) to the Trash", message: error.localizedDescription)
        }
        refreshInstalled()
    }
}
