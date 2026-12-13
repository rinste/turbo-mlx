import SwiftUI
import UniformTypeIdentifiers

/// Left column: model, prompt and generation settings.
struct ControlPanel: View {
    @Environment(AppModel.self) private var app
    @FocusState private var focusedBlock: PromptBlock.ID?
    /// Size, seed, outputs and memory: most images don't need them.
    @AppStorage("showsAdvancedSettings") private var showsAdvanced = false

    var body: some View {
        @Bindable var app = app
        Form {
            if let model = app.selectedModel {
                if model.family.takesReferenceImage {
                    ReferenceImageSection(settings: $app.settings)
                }
                if model.family.isUpscaler {
                    // No prompt and no format: the picture, and how much larger.
                    UpscaleSection(settings: $app.settings)
                } else if model.family.media == .model3D {
                    // No prompt and no format: the picture, the object's detail, the picture's kind.
                    ObjectSection(settings: $app.settings)
                } else if model.family.isSong {
                    // No format: the music described, then the words and the length.
                    PromptSection(settings: $app.settings, focus: $focusedBlock, title: "Music")
                    SongSection(settings: $app.settings)
                } else if model.family.media == .audio {
                    // No format: the sound described, what to keep out of it, its length and the guidance.
                    PromptSection(settings: $app.settings, focus: $focusedBlock, title: "Sound")
                    NegativePromptSection(settings: $app.settings, sound: true)
                    SoundSection(settings: $app.settings)
                    ParametersSection(settings: $app.settings, model: model)
                } else {
                    let quality = app.settings.fullPipeline(for: model)
                    PromptSection(settings: $app.settings, focus: $focusedBlock)
                    if model.supportsNegativePrompt(quality: quality) {
                        NegativePromptSection(settings: $app.settings, hasOwnDefault: quality,
                                              guided: model.supportsGuidance(quality: quality))
                    }
                    FormatSection(settings: $app.settings, family: model.family)
                    if model.family.media == .video {
                        ClipSection(settings: $app.settings, model: model)
                    }
                    if model.supportsGuidance(quality: quality) {
                        ParametersSection(settings: $app.settings, model: model)
                    }
                }
                AdvancedSection(isExpanded: $showsAdvanced, settings: $app.settings, model: model)
            }
        }
        .formStyle(.grouped)
        // Air around the sections: the grouped style alone leaves them close to the edge and,
        // with a mouse, right under the scroll bar.
        .contentMargins(.leading, 6, for: .scrollContent)
        .contentMargins(.trailing, 14, for: .scrollContent)
        .safeAreaInset(edge: .bottom, spacing: 0) {
            GenerateBar()
        }
        // Reset again at the top right of the column, for a window whose tray is far below.
        .toolbar {
            ToolbarItem {
                ResetButton()
            }
        }
        .onAppear { focusedBlock = app.settings.blocks.first?.id }
    }
}

// MARK: - Reset

/// Back to the model and settings of a first launch, with an empty prompt; ⌘Z brings them back.
/// Next to the model, in the tray, as a word; at the top of the column, by the sidebar button, as
/// an icon.
private struct ResetButton: View {
    @Environment(AppModel.self) private var app
    @Environment(\.undoManager) private var undoManager

    var body: some View {
        Button {
            app.resetControls(undoManager: undoManager)
        } label: {
            Label("Reset", systemImage: "arrow.counterclockwise")
        }
        .help("Reset the prompt, the model and the settings to their defaults (⌘Z undoes it)")
    }
}

// MARK: - Model

/// The model the main button generates with, right above it: the picker, the LoRAs under it, what
/// the model is for, and whether it's downloaded and in memory.
private struct ModelSelection: View {
    @Environment(AppModel.self) private var app
    @State private var showsAddModel = false

    var body: some View {
        @Bindable var app = app
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Text("Model:")
                // Upscalers, image models, then video models; within each, the names say the family
                // and the memory.
                ModelPopUp(
                    sections: [
                        section("Upscale") { $0.family.isUpscaler },
                        section("Image") { $0.family.media == .image && !$0.family.isUpscaler },
                        section("Video") { $0.family.media == .video },
                        section("3D") { $0.family.media == .model3D },
                        section("Music") { $0.family.isSong },
                        section("Sound Effects") { $0.family.media == .audio && !$0.family.isSong },
                        drawThingsSection,
                    ].filter { !$0.entries.isEmpty },
                    selection: $app.selectedModelID,
                    help: "A picture: the model also takes a reference image. Lines: it works from the prompt alone. A small arrow: not downloaded yet. Draw Things’ models are grey while its API Server is off."
                )
                .frame(maxWidth: .infinity, alignment: .leading)
                ResetButton()
                    .labelStyle(.titleOnly)
                ModelMenu(showsAddModel: $showsAddModel)
            }

            if let model = app.selectedModel {
                // The LoRAs go with the model, right under its picker.
                if model.family.takesLoRAs {
                    LoRARows(model: model)
                } else if model.family == .drawThings {
                    DrawThingsLoRARows(model: model)
                }
                // A line limit, not fixedSize: this bar does not scroll, and a text sized for any
                // width asks for one character per line when the window measures its minimum
                // height, which then pushes the whole window's content past its edges.
                Text(model.detail)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .lineLimit(3)
                if let notice = model.family.usageNotice {
                    Label(notice, systemImage: "exclamationmark.shield")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(4)
                }
                ModelStatusRow(model: model)
                MemoryWarning(model: model)
            }
        }
        .sheet(isPresented: $showsAddModel) {
            AddModelSheet()
        }
    }

    private func section(_ title: String, including: (ModelDescriptor) -> Bool) -> ModelPopUp.Section {
        let entries = app.models.filter(including).map { model in
            ModelPopUp.Entry(
                id: model.id, name: model.shortName != model.name ? model.shortName : model.name,
                badge: model.shortName != model.name ? model.memoryLabel : nil,
                // Starting from a picture is an option of models made for text: they keep the text icon.
                icon: ModelIcon.image(takesPicture: model.family.takesReferenceImage
                                          && (model.family.editsReference || !model.family.startsFromImage),
                                      installed: app.isInstalled(model)),
                installed: app.isInstalled(model)
            )
        }
        return ModelPopUp.Section(title: title, entries: entries)
    }

    /// Draw Things' models, by the app's name: grey, without the arrow of a download, while its
    /// server does not answer.
    private var drawThingsSection: ModelPopUp.Section {
        let reachable = LocalAppCatalog.shared.isReachable(.drawThings)
        let entries = app.drawThingsModels.map { model in
            ModelPopUp.Entry(id: model.id, name: model.name, badge: nil,
                             icon: ModelIcon.image(takesPicture: true, installed: reachable, downloads: false), installed: reachable)
        }
        return ModelPopUp.Section(title: LocalApp.drawThings.title, entries: entries)
    }
}

/// The model picker: a pop-up button whose menu opens whole above it, out of the tray at the bottom
/// of the window. A standard pop-up would center the chosen model on the button, and on a short
/// screen the models below it then went off the edge, behind a scroll arrow. Each model shows its
/// icon, its name and its memory on a badge centered on the name, dimmed while it is not downloaded.
private struct ModelPopUp: NSViewRepresentable {
    struct Entry {
        let id: String
        let name: String
        let badge: String?
        let icon: NSImage
        let installed: Bool
    }

    struct Section {
        let title: String
        let entries: [Entry]
    }

    let sections: [Section]
    @Binding var selection: String
    let help: String

    func makeCoordinator() -> Coordinator { Coordinator(selection: $selection) }

    func makeNSView(context: Context) -> UpwardPopUpButton {
        let button = UpwardPopUpButton(frame: .zero, pullsDown: false)
        button.setContentHuggingPriority(.defaultLow, for: .horizontal)
        button.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        button.lineBreakMode = .byTruncatingTail
        button.setAccessibilityLabel("Model")
        return button
    }

    func updateNSView(_ button: UpwardPopUpButton, context: Context) {
        context.coordinator.selection = $selection
        let font = NSFont.menuFont(ofSize: NSFont.systemFontSize)
        let menu = NSMenu()
        menu.font = font
        var chosen: NSMenuItem?
        for (index, section) in sections.enumerated() {
            if index > 0 { menu.addItem(.separator()) }
            menu.addItem(.sectionHeader(title: section.title))
            for entry in section.entries {
                let item = NSMenuItem(title: entry.name, action: #selector(Coordinator.choose(_:)), keyEquivalent: "")
                item.target = context.coordinator
                item.representedObject = entry.id
                item.image = entry.icon
                if entry.badge != nil || !entry.installed {
                    item.attributedTitle = Self.title(entry.name, badge: entry.badge, font: font, dimmed: !entry.installed)
                }
                menu.addItem(item)
                if entry.id == selection { chosen = item }
            }
        }
        button.menu = menu
        if let chosen { button.select(chosen) }
        button.toolTip = help
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView: UpwardPopUpButton, context: Context) -> CGSize? {
        CGSize(width: proposal.width ?? nsView.intrinsicContentSize.width, height: nsView.intrinsicContentSize.height)
    }

    /// The name, then the badge, lowered from the baseline (where a picture in a text stands) so
    /// its middle meets the middle of the capitals; both in grey for a model not downloaded.
    static func title(_ name: String, badge: String?, font: NSFont, dimmed: Bool) -> NSAttributedString {
        var attributes: [NSAttributedString.Key: Any] = [.font: font]
        if dimmed { attributes[.foregroundColor] = NSColor.secondaryLabelColor }
        let text = NSMutableAttributedString(string: name + (badge == nil ? "" : "  "), attributes: attributes)
        guard let badge else { return text }
        let image = MemoryBadge.image(badge, dimmed: dimmed)
        let attachment = NSTextAttachment()
        attachment.image = image
        attachment.bounds = CGRect(x: 0, y: ((font.capHeight - image.size.height) / 2).rounded(), width: image.size.width, height: image.size.height)
        text.append(NSAttributedString(attachment: attachment))
        return text
    }

    final class Coordinator: NSObject {
        var selection: Binding<String>

        init(selection: Binding<String>) {
            self.selection = selection
        }

        @objc func choose(_ item: NSMenuItem) {
            if let id = item.representedObject as? String { selection.wrappedValue = id }
        }
    }
}

/// A pop-up button that opens its menu above itself, whole, at least as wide as the button.
final class UpwardPopUpButton: NSPopUpButton {
    override func mouseDown(with event: NSEvent) {
        guard isEnabled, let menu else { return super.mouseDown(with: event) }
        popUpAbove(menu)
    }

    override func performClick(_ sender: Any?) {
        guard isEnabled, let menu else { return super.performClick(sender) }
        popUpAbove(menu)
    }

    private func popUpAbove(_ menu: NSMenu) {
        menu.minimumWidth = bounds.width
        // The menu's top left corner, in this view's coordinates: its whole height above the button.
        let gap: CGFloat = 4
        let top = isFlipped ? -(menu.size.height + gap) : bounds.height + menu.size.height + gap
        highlight(true)
        menu.popUp(positioning: nil, at: NSPoint(x: 0, y: top), in: self)
        highlight(false)
    }
}

/// A model's icon in the picker: what it reads, a picture as well as the prompt or the prompt
/// alone, with a small arrow while it is not downloaded. One template image of a fixed width, so the
/// names line up and the menu tints it like its own symbols.
private enum ModelIcon {
    private static var cache: [String: NSImage] = [:]

    /// `downloads` false: a model of another app, grey while that app does not answer, with no arrow.
    static func image(takesPicture: Bool, installed: Bool, downloads: Bool = true) -> NSImage {
        let key = "\(takesPicture)-\(installed)-\(downloads)"
        if let cached = cache[key] { return cached }
        func symbol(_ name: String, size: CGFloat, weight: NSFont.Weight = .regular) -> NSImage {
            let configuration = NSImage.SymbolConfiguration(pointSize: size, weight: weight)
            return NSImage(systemSymbolName: name, accessibilityDescription: nil)?.withSymbolConfiguration(configuration) ?? NSImage()
        }
        let base = symbol(takesPicture ? "photo" : "text.alignleft", size: 13)
        let slot = max(symbol("photo", size: 13).size.width, symbol("text.alignleft", size: 13).size.width)
        let badge = symbol("arrow.down.circle.fill", size: 8, weight: .bold)
        let size = NSSize(width: slot + 4, height: max(base.size.height, 16))
        let image = NSImage(size: size, flipped: false) { rect in
            base.draw(in: NSRect(x: (slot - base.size.width) / 2, y: (rect.height - base.size.height) / 2,
                                 width: base.size.width, height: base.size.height))
            if !installed, !downloads {
                NSColor.secondaryLabelColor.set()
                rect.fill(using: .sourceAtop)
            } else if !installed {
                // The arrow in the lower right corner, cut out of the symbol under it.
                let corner = NSRect(x: rect.maxX - badge.size.width, y: 0, width: badge.size.width, height: badge.size.height)
                NSGraphicsContext.current?.compositingOperation = .clear
                NSBezierPath(ovalIn: corner.insetBy(dx: -1.5, dy: -1.5)).fill()
                NSGraphicsContext.current?.compositingOperation = .sourceOver
                badge.draw(in: corner)
                // In the grey of the name beside it, not the menu's tint.
                NSColor.secondaryLabelColor.set()
                rect.fill(using: .sourceAtop)
            }
            return true
        }
        // A downloaded model's icon is a template, tinted by the menu like its own symbols.
        image.isTemplate = installed
        image.accessibilityDescription = (takesPicture ? "Takes a reference image" : "Prompt only")
            + (installed ? "" : downloads ? ", not downloaded" : ", not running")
        cache[key] = image
        return image
    }
}

/// "24 GB RAM" in small white letters on a dark pill, drawn once as an image so a menu item can
/// carry it after the name. The capitals sit in the middle of the pill, with room around them.
private enum MemoryBadge {
    private static var cache: [String: NSImage] = [:]
    private static let height: CGFloat = 15

    static func image(_ text: String, dimmed: Bool = false) -> NSImage {
        let key = dimmed ? "dimmed:" + text : text
        if let cached = cache[key] { return cached }
        if dimmed {
            // The badge faded, as the name next to it is.
            let solid = image(text)
            let faded = NSImage(size: solid.size, flipped: false) { rect in
                solid.draw(in: rect, from: .zero, operation: .sourceOver, fraction: 0.5)
                return true
            }
            faded.accessibilityDescription = text
            cache[key] = faded
            return faded
        }
        let font = NSFont.systemFont(ofSize: 8, weight: .semibold)
        let attributes: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: NSColor.white, .kern: 0.3]
        let textWidth = ceil((text as NSString).size(withAttributes: attributes).width)
        let size = NSSize(width: textWidth + 14, height: height)
        let image = NSImage(size: size, flipped: false) { rect in
            let pill = NSBezierPath(roundedRect: rect.insetBy(dx: 0.5, dy: 0.5), xRadius: rect.height / 2 - 0.5, yRadius: rect.height / 2 - 0.5)
            NSColor(white: 0.08, alpha: 0.9).setFill()
            pill.fill()
            NSColor(white: 1, alpha: 0.18).setStroke()
            pill.lineWidth = 1
            pill.stroke()
            // The baseline where the capitals' middle is the pill's (the descender lies below the
            // point the text is drawn at).
            let baseline = rect.midY - font.capHeight / 2
            (text as NSString).draw(at: NSPoint(x: 7, y: baseline + font.descender), withAttributes: attributes)
            return true
        }
        image.accessibilityDescription = text
        cache[text] = image
        return image
    }
}

private struct ModelStatusRow: View {
    @Environment(AppModel.self) private var app
    let model: ModelDescriptor

    var body: some View {
        if !model.family.runsInEngine {
            DrawThingsStatusRow(model: model)
        } else if let progress = app.downloads.active[model.id] {
            DownloadProgressView(model: model, progress: progress)
        } else if app.isInstalled(model) {
            HStack(spacing: 8) {
                Label("Ready", systemImage: "checkmark.circle.fill")
                    .foregroundStyle(.green)
                if app.isLoaded(model) {
                    Label("In memory", systemImage: "memorychip")
                        .foregroundStyle(.secondary)
                        .help("The model is already loaded: the next image starts right away.")
                }
                Spacer()
                Text(footnote).foregroundStyle(.tertiary)
            }
            .font(.callout)
        } else {
            VStack(alignment: .leading, spacing: 6) {
                if let failure = app.downloads.failures[model.id] {
                    Text(failure)
                        .font(.caption)
                        .foregroundStyle(.red)
                        .lineLimit(3)
                        .textSelection(.enabled)
                } else if model.repo == nil {
                    Text("This folder doesn’t contain a complete model.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                } else if let license = model.license {
                    Text("\(license) license · downloaded once from Hugging Face")
                        .font(.caption)
                        .foregroundStyle(.tertiary)
                }
            }
        }
    }

    private var footnote: String {
        [model.sizeBytes.map(Format.bytes), model.license].compactMap(\.self).joined(separator: " · ")
    }
}

/// Whether Draw Things answers, by which protocol and where, and what to do when it does not.
private struct DrawThingsStatusRow: View {
    @Environment(\.openSettings) private var openSettings
    let model: ModelDescriptor

    var body: some View {
        let apps = LocalAppCatalog.shared
        let app = LocalApp.drawThings
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                switch apps.status[app] ?? .unknown {
                case .reachable:
                    Label("Draw Things is ready", systemImage: "checkmark.circle.fill")
                        .foregroundStyle(.green)
                case .unreachable:
                    Label("Draw Things isn’t running", systemImage: "exclamationmark.circle.fill")
                        .foregroundStyle(.orange)
                case .unknown:
                    Label("Looking for Draw Things…", systemImage: "circle.dotted")
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Settings…") { SettingsTab.open(.apps, with: openSettings) }
                    .help("Draw Things’ address and what to turn on there: Settings › Apps")
            }
            .font(.callout)
            if let note {
                Text(note)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(4)
            }
        }
    }

    private var note: String? {
        let apps = LocalAppCatalog.shared
        let address = apps.address(of: .drawThings)
        switch apps.status[.drawThings] ?? .unknown {
        case .unreachable:
            return "Turn on API Server in Draw Things’ settings (HTTP or gRPC), at \(address)."
        case .unknown:
            return nil
        case .reachable where apps.drawThingsProtocol == .grpc:
            if apps.drawThingsNeedsSecret { return "Its API Server asks for a shared secret: enter it in Settings › Apps." }
            return "Over gRPC at \(address): each step shows as it goes, and Stop ends the generation."
        case .reachable:
            if model.id == DrawThings.modelId, apps.drawThingsModel == nil { return DrawThings.noModel }
            return "Over HTTP at \(address), with the settings chosen in Draw Things. Its other protocol, gRPC, lists every model here."
        }
    }
}

/// Warns before a download that this Mac has less memory than the model wants.
private struct MemoryWarning: View {
    let model: ModelDescriptor

    var body: some View {
        let installedGB = Int(ProcessInfo.processInfo.physicalMemory >> 30)
        if let recommended = model.recommendedMemoryGB, installedGB < recommended {
            Label(
                "Made for Macs with at least \(recommended) GB of memory; this one has \(installedGB) GB. It may work, but slowly.",
                systemImage: "exclamationmark.triangle"
            )
            .font(.caption)
            .foregroundStyle(.orange)
            .lineLimit(3) // in the bar too: see ModelSelection
        }
    }
}

private struct DownloadProgressView: View {
    @Environment(AppModel.self) private var app
    let model: ModelDescriptor
    let progress: DownloadCenter.Progress

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 8) {
                if let fraction = progress.fraction {
                    ProgressView(value: fraction)
                } else {
                    ProgressView().progressViewStyle(.linear)
                }
                Button {
                    app.cancelDownload(model)
                } label: {
                    Image(systemName: "xmark.circle.fill")
                }
                .buttonStyle(.borderless)
                .foregroundStyle(.secondary)
                .help("Cancel the download (you can resume it later)")
            }
            HStack {
                Text("\(Format.bytes(progress.bytes)) of \(Format.bytes(progress.total))")
                Spacer()
                if progress.bytesPerSecond > 0 {
                    Text("\(Format.bytes(Int64(progress.bytesPerSecond)))/s")
                }
                if let remaining = progress.secondsRemaining {
                    Text("· \(Format.remaining(remaining))")
                }
            }
            .font(.caption.monospacedDigit())
            .foregroundStyle(.secondary)
            if app.generateAfterDownload == model.id {
                Label("The image will be generated as soon as the download finishes.", systemImage: "sparkles")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }
}

private struct ModelMenu: View {
    @Environment(AppModel.self) private var app
    @Environment(\.openSettings) private var openSettings
    @Binding var showsAddModel: Bool
    @State private var modelToTrash: ModelDescriptor?

    var body: some View {
        Menu {
            if let model = app.selectedModel, !model.family.runsInEngine {
                Button("Draw Things Settings…") { SettingsTab.open(.apps, with: openSettings) }
                Divider()
            } else if let model = app.selectedModel {
                if let url = model.webURL {
                    Link("Open on Hugging Face", destination: url)
                }
                if let location = app.installed[model.id] {
                    Button("Show in Finder") {
                        NSWorkspace.shared.activateFileViewerSelecting([location])
                    }
                }
                if app.downloadFiles(of: model) != nil {
                    Button("Move to Trash…") { modelToTrash = model }
                        .disabled(!app.canTrash(model))
                }
                if !model.isBuiltIn {
                    Button("Remove from List", role: .destructive) {
                        app.removeCustomModel(model)
                    }
                }
                Divider()
            }
            Button("Add Model…") { showsAddModel = true }
            Button("Refresh Model Status") {
                app.refreshInstalled()
                LocalAppCatalog.shared.refreshAll()
            }
        } label: {
            Image(systemName: "ellipsis.circle")
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .fixedSize()
        .textCase(nil)
        .confirmsTrashing($modelToTrash)
    }
}

// MARK: - LoRA

/// The label of a LoRA row: "LoRA:" on the first, as wide as "Model:" above so that the pickers
/// start together, and nothing on the rows after it.
private struct LoRALabel: View {
    let shown: Bool

    var body: some View {
        ZStack(alignment: .leading) {
            Text("Model:").hidden()
            if shown { Text("LoRA:") }
        }
    }
}

/// The LoRAs the model generates with, under it, up to `LoRAChoice.maxCount` together: a row each,
/// with its picker (one of the LoRAs added before, or a file added now) and how strongly it
/// applies, and under it the words its training captions used, which a click puts in the prompt;
/// then, while the model takes more, a row that adds one (None, while there is none). A file
/// dropped on the rows goes after the others.
private struct LoRARows: View {
    @Environment(AppModel.self) private var app
    let model: ModelDescriptor
    /// What adding a file came to, until the next choice.
    @State private var message: String?
    @State private var isAdding = false
    @State private var isTargeted = false

    var body: some View {
        let choices = app.settings.loras(for: model.family)
        VStack(alignment: .leading, spacing: 4) {
            ForEach(Array(choices.enumerated()), id: \.element.file) { index, choice in
                HStack(spacing: 8) {
                    LoRALabel(shown: index == 0)
                    LoRAMenu(model: model, current: choice, chosen: choices, add: { chooseFile(replacing: choice) }, use: use)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    LoRAStrength(choice: choice, set: setScale)
                }
                caption(app.loraState(of: choice, for: model))
            }
            if choices.count < LoRAChoice.maxCount {
                HStack(spacing: 8) {
                    LoRALabel(shown: choices.isEmpty)
                    LoRAMenu(model: model, current: nil, chosen: choices, add: { chooseFile(replacing: nil) }, use: use)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            Group {
                if isAdding {
                    Text("Adding the LoRA…")
                } else if let message {
                    Text(message)
                }
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            .lineLimit(2) // in the bar: see ModelSelection
        }
        .padding(isTargeted ? 4 : 0)
        .background {
            if isTargeted { RoundedRectangle(cornerRadius: 6).strokeBorder(Color.accentColor, lineWidth: 2) }
        }
        .onDrop(of: [.fileURL], isTargeted: $isTargeted) { providers in
            guard let provider = providers.first, provider.canLoadObject(ofClass: URL.self) else { return false }
            _ = provider.loadObject(ofClass: URL.self) { url, _ in
                guard let url else { return }
                Task { @MainActor in await add(url, replacing: nil) }
            }
            return true
        }
        .task(id: model.id) { app.loraLibrary.refresh() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            app.loraLibrary.refresh()
        }
    }

    /// What a LoRA's file says: the words it was trained on, or why it can't be used.
    @ViewBuilder
    private func caption(_ state: AppModel.LoRAState) -> some View {
        Group {
            switch state {
            case .ready(_, let entry):
                if let words = entry.info?.triggerWords, !words.isEmpty {
                    TriggerWords(words: words)
                }
            case .missing:
                Label("No longer among your LoRAs.", systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.orange)
            case .mismatch(_, let base):
                Label("Made for \(base.displayName), not this model.", systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.orange)
            }
        }
        .font(.caption)
        .lineLimit(2) // in the bar: see ModelSelection
    }

    /// Puts a LoRA of the library in place of `choice`, at its strength, or (no `choice`) after the
    /// others, as trained; no file takes `choice` off, and those after it move up.
    private func use(_ file: String?, replacing choice: LoRAChoice?) {
        message = nil
        var choices = app.settings.loras(for: model.family)
        let index = choice.flatMap { choice in choices.firstIndex { $0.file == choice.file } }
        if let file {
            let chosen = LoRAChoice(file: file, scale: choice?.scale ?? 1)
            if let index { choices[index] = chosen } else { choices.append(chosen) }
        } else if let index {
            choices.remove(at: index)
        }
        app.settings.setLoRAs(choices, for: model.family)
    }

    /// Keeps a LoRA at its new strength.
    private func setScale(_ updated: LoRAChoice) {
        var choices = app.settings.loras(for: model.family)
        guard let index = choices.firstIndex(where: { $0.file == updated.file }) else { return }
        choices[index] = updated
        app.settings.setLoRAs(choices, for: model.family)
    }

    private func chooseFile(replacing choice: LoRAChoice?) {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "safetensors") ?? .data]
        panel.allowsMultipleSelection = false
        panel.message = "Choose a LoRA for \(model.family.displayName) (a .safetensors file)"
        panel.prompt = "Add"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        Task { await add(url, replacing: choice) }
    }

    /// Adds the file to the LoRAs and, when it is for this model, puts it in place of `choice`, or
    /// after the others while the model takes more: once, a LoRA being on a model or not.
    private func add(_ url: URL, replacing choice: LoRAChoice?) async {
        let name = url.deletingPathExtension().lastPathComponent
        do {
            // A LoRA for a model the app does not run is not worth a copy.
            let info = try LoRAFileInfo.read(url)
            guard info.base.isSupported else {
                message = "\(name) is a LoRA for \(info.base.displayName), which Turbo MLX doesn’t run: it takes LoRAs for Z\u{2011}Image, FLUX.2 Klein, Qwen\u{2011}Image and LTX\u{2011}2."
                return
            }
            isAdding = true
            defer { isAdding = false }
            let entry = try await app.loraLibrary.add(url)
            if entry.info?.base.fits(model) == false, let base = entry.info?.base {
                message = "Added to your LoRAs. It’s for \(base.displayName): choose that model to use it."
                return
            }
            let choices = app.settings.loras(for: model.family)
            if entry.file != choice?.file, choices.contains(where: { $0.file == entry.file }) {
                message = "\(entry.name) is already one of this model’s LoRAs."
                return
            }
            if choice == nil, choices.count >= LoRAChoice.maxCount {
                message = "Added to your LoRAs. A model takes \(LoRAChoice.maxCount) at once: choose None on one to make room."
                return
            }
            use(entry.file, replacing: choice)
        } catch {
            message = "Couldn’t add \(name): \(error.localizedDescription)"
        }
    }
}

/// A LoRA row's picker: None (the row's LoRA taken off), the LoRAs this model can use (one already
/// on another row is not chosen twice), those for other models (shown, not chosen), then adding a
/// file and the folder they are kept in. On the row that adds one, None only while the model has
/// no LoRA.
private struct LoRAMenu: View {
    @Environment(AppModel.self) private var app
    let model: ModelDescriptor
    /// The row's LoRA; nil on the row that adds one.
    let current: LoRAChoice?
    /// The model's LoRAs, every row's.
    let chosen: [LoRAChoice]
    let add: () -> Void
    /// Puts a LoRA of the library (nil: none) in place of the row's, or after the others.
    let use: (_ file: String?, _ replacing: LoRAChoice?) -> Void
    @State private var toTrash: LoRALibrary.Entry?

    var body: some View {
        let entries = app.loraLibrary.entries
        let usable = entries.filter { $0.info?.base.fits(model) != false }
        let others = entries.filter { $0.info?.base.fits(model) == false }
        let elsewhere = Set(chosen.map(\.file)).subtracting([current?.file].compactMap { $0 })
        let offersNone = current != nil || chosen.isEmpty
        Menu {
            if offersNone {
                Toggle("None", isOn: Binding(get: { current == nil }, set: { if $0 { use(nil, current) } }))
            }
            if !usable.isEmpty {
                if offersNone { Divider() }
                ForEach(usable) { entry in
                    Toggle(isOn: Binding(get: { current?.file == entry.file }, set: { if $0 { use(entry.file, current) } })) {
                        Text(entry.name)
                    }
                    .disabled(elsewhere.contains(entry.file))
                }
            }
            if !others.isEmpty {
                Section("For Other Models") {
                    ForEach(others) { entry in
                        Text("\(entry.name) · \(entry.info?.base.displayName ?? "")")
                    }
                }
            }
            Divider()
            Button("Add LoRA File…", action: add)
            Button("Show LoRAs in Finder") {
                try? FileManager.default.createDirectory(at: LoRALibrary.directory, withIntermediateDirectories: true)
                if let entry = current.flatMap({ app.loraLibrary.entry($0.file) }) {
                    NSWorkspace.shared.activateFileViewerSelecting([LoRALibrary.url(entry.file)])
                } else {
                    NSWorkspace.shared.open(LoRALibrary.directory)
                }
            }
            if let entry = current.flatMap({ app.loraLibrary.entry($0.file) }) {
                Button("Move “\(entry.name)” to Trash…") { toTrash = entry }
            }
        } label: {
            Text(current?.name ?? (chosen.isEmpty ? "None" : "Add LoRA"))
                .foregroundStyle(current == nil ? .secondary : .primary)
                .lineLimit(1)
                .truncationMode(.middle)
        }
        .help(current == nil && !chosen.isEmpty
              ? "Another LoRA, on top of the others: each adds what it was trained on, at its own strength. Up to \(LoRAChoice.maxCount) at once."
              : "A LoRA adds what it was trained on (a person, an object, a style) to the model's images. Drop a .safetensors file here to add one.")
        .accessibilityLabel(current == nil && !chosen.isEmpty ? "Add LoRA" : "LoRA")
        .confirmationDialog(
            "Move “\(toTrash?.name ?? "")” to the Trash?", isPresented: Binding(get: { toTrash != nil }, set: { if !$0 { toTrash = nil } })
        ) {
            Button("Move to Trash", role: .destructive) {
                if let entry = toTrash {
                    try? app.loraLibrary.remove(entry.file)
                    for family in ModelFamily.allCases {
                        let kept = app.settings.loras(for: family)
                        if kept.contains(where: { $0.file == entry.file }) {
                            app.settings.setLoRAs(kept.filter { $0.file != entry.file }, for: family)
                        }
                    }
                }
                toTrash = nil
            }
        } message: {
            Text("Images made with it keep it in their settings, but can't be made again until it is added back.")
        }
    }
}

/// How strongly a LoRA applies: a slider and its value.
private struct LoRAStrength: View {
    let choice: LoRAChoice
    /// Keeps the LoRA at its new strength.
    let set: (LoRAChoice) -> Void

    var body: some View {
        Slider(value: scale, in: LoRAChoice.scaleRange)
            .controlSize(.small)
            .frame(width: 96)
            .help("How strongly the LoRA applies: 1 as it was trained, less to tone it down, more to push it further.")
            .accessibilityLabel("\(choice.name) strength")
        Text(choice.scale, format: .number.precision(.fractionLength(2)))
            .font(.callout.monospacedDigit())
            .foregroundStyle(.secondary)
            .frame(width: 34, alignment: .trailing)
    }

    private var scale: Binding<Double> {
        Binding {
            choice.scale
        } set: { value in
            var updated = choice
            updated.scale = (value * 20).rounded() / 20
            set(updated)
        }
    }
}

// MARK: - Draw Things' LoRA

/// The LoRAs a model of Draw Things makes the image with, under it. Over gRPC, where each request
/// names its LoRAs, up to `LoRAChoice.maxCount` of those downloaded in Draw Things (its server
/// lists them with its models), a row each with how strongly it applies and the words it was
/// trained on, then a row that adds one while there is room: each family of models keeps its
/// own, so a model of another family starts at None. Over HTTP, where the image is made with the
/// LoRAs selected in Draw Things, those, as its server says them.
private struct DrawThingsLoRARows: View {
    @Environment(AppModel.self) private var app
    let model: ModelDescriptor

    var body: some View {
        let apps = LocalAppCatalog.shared
        let choices = app.drawThingsLoRAs(for: model)
        VStack(alignment: .leading, spacing: 4) {
            if apps.drawThingsProtocol == .grpc {
                ForEach(Array(choices.enumerated()), id: \.element.file) { index, choice in
                    HStack(spacing: 8) {
                        LoRALabel(shown: index == 0)
                        DrawThingsLoRAMenu(model: model, current: choice, chosen: choices, use: use)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        LoRAStrength(choice: choice, set: setScale)
                    }
                    caption(choice)
                }
                if choices.count < LoRAChoice.maxCount {
                    HStack(spacing: 8) {
                        LoRALabel(shown: choices.isEmpty)
                        DrawThingsLoRAMenu(model: model, current: nil, chosen: choices, use: use)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
            } else {
                HStack(spacing: 8) {
                    LoRALabel(shown: true)
                    Text(selectedThere)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.tail)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .help("Over HTTP, Draw Things makes the image with the LoRAs selected in it. Turn its API Server to gRPC to choose them here.")
                }
            }
        }
    }

    /// "As set in Draw Things", then the LoRAs its HTTP server says are selected (a long name is
    /// cut at its end, the words before it stay).
    private var selectedThere: String {
        let apps = LocalAppCatalog.shared
        let selected = apps.drawThingsSelectedLoRAs.map { "\(apps.drawThingsLoRA(file: $0.file).name) \($0.scaleLabel)" }
        return selected.isEmpty ? "As set in Draw Things" : "As set in Draw Things: " + selected.joined(separator: ", ")
    }

    @ViewBuilder
    private func caption(_ choice: LoRAChoice) -> some View {
        let apps = LocalAppCatalog.shared
        let lora = apps.drawThingsLoRA(file: choice.file)
        Group {
            if apps.drawThingsLists, !apps.drawThingsLoRAs.contains(where: { $0.file == choice.file }) {
                Label("Draw Things doesn’t list it now.", systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.orange)
            } else if let own = apps.drawThingsModel(of: model.id), lora.fits(own) == false {
                Label("Made for \(apps.drawThingsFamily(lora.version) ?? "another model"), not this model.", systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.orange)
            } else if !lora.triggerWords.isEmpty {
                TriggerWords(words: lora.triggerWords)
            }
        }
        .font(.caption)
        .lineLimit(2) // in the bar: see ModelSelection
    }

    /// Puts a LoRA of Draw Things' in place of `choice`, at its strength, or (no `choice`) after
    /// the others, at the strength Draw Things gives it; none takes `choice` off.
    private func use(_ lora: DrawThingsLoRA?, replacing choice: LoRAChoice?) {
        let key = LocalAppCatalog.shared.drawThingsLoRAKey(of: model.id)
        var choices = app.settings.drawThingsLoRAs(key: key)
        let index = choice.flatMap { choice in choices.firstIndex { $0.file == choice.file } }
        if let lora {
            let scale = choice?.scale
                ?? lora.weight.map { min(max($0, LoRAChoice.scaleRange.lowerBound), LoRAChoice.scaleRange.upperBound) } ?? 1
            let chosen = LoRAChoice(file: lora.file, scale: scale)
            if let index { choices[index] = chosen } else { choices.append(chosen) }
        } else if let index {
            choices.remove(at: index)
        }
        app.settings.setDrawThingsLoRAs(choices, key: key)
    }

    private func setScale(_ updated: LoRAChoice) {
        let key = LocalAppCatalog.shared.drawThingsLoRAKey(of: model.id)
        var choices = app.settings.drawThingsLoRAs(key: key)
        guard let index = choices.firstIndex(where: { $0.file == updated.file }) else { return }
        choices[index] = updated
        app.settings.setDrawThingsLoRAs(choices, key: key)
    }
}

/// A row's picker of Draw Things' LoRAs: None (the row's LoRA taken off), those made for the
/// model's family or that do not say (one already on another row is not chosen twice), those for
/// other families (shown with their family, not chosen). On the row that adds one, None only
/// while the model has no LoRA.
private struct DrawThingsLoRAMenu: View {
    let model: ModelDescriptor
    /// The row's LoRA; nil on the row that adds one.
    let current: LoRAChoice?
    /// The model's LoRAs, every row's.
    let chosen: [LoRAChoice]
    let use: (_ lora: DrawThingsLoRA?, _ replacing: LoRAChoice?) -> Void

    var body: some View {
        let apps = LocalAppCatalog.shared
        let own = apps.drawThingsModel(of: model.id)
        let loras = apps.drawThingsLoRAs
        let usable = loras.filter { own.map($0.fits) != false }
        let others = loras.filter { own.map($0.fits) == false }
        let elsewhere = Set(chosen.map(\.file)).subtracting([current?.file].compactMap { $0 })
        let offersNone = current != nil || chosen.isEmpty
        Menu {
            if offersNone {
                Toggle("None", isOn: Binding(get: { current == nil }, set: { if $0 { use(nil, current) } }))
            }
            if loras.isEmpty {
                Divider()
                Text(apps.drawThingsLists ? "No LoRA downloaded in Draw Things" : "Draw Things lists its LoRAs with Enable Model Browsing on")
            }
            if !usable.isEmpty {
                if offersNone { Divider() }
                ForEach(usable, id: \.file) { lora in
                    Toggle(isOn: Binding(get: { current?.file == lora.file }, set: { if $0 { use(lora, current) } })) {
                        Text(lora.name)
                    }
                    .disabled(elsewhere.contains(lora.file))
                }
            }
            if !others.isEmpty {
                Section("For Other Models") {
                    ForEach(others, id: \.file) { lora in
                        Text("\(lora.name) · \(apps.drawThingsFamily(lora.version) ?? "")")
                    }
                }
            }
        } label: {
            Text(current.map { apps.drawThingsLoRA(file: $0.file).name } ?? (chosen.isEmpty ? "None" : "Add LoRA"))
                .foregroundStyle(current == nil ? .secondary : .primary)
                .lineLimit(1)
                .truncationMode(.middle)
        }
        .help(current == nil && !chosen.isEmpty
              ? "Another of Draw Things’ LoRAs, on top of the others: each adds what it was trained on, at its own strength. Up to \(LoRAChoice.maxCount) at once."
              : "A LoRA adds what it was trained on (a person, an object, a style) to the model’s images. These are the LoRAs downloaded in Draw Things: import more there.")
        .accessibilityLabel(current == nil && !chosen.isEmpty ? "Add LoRA" : "LoRA")
    }
}

/// "Trigger word: ohwx": each word a link that puts it at the start of the prompt.
private struct TriggerWords: View {
    @Environment(AppModel.self) private var app
    let words: [String]

    var body: some View {
        HStack(spacing: 6) {
            Text(words.count == 1 ? "Trigger word:" : "Trigger words:")
                .foregroundStyle(.secondary)
            ForEach(words, id: \.self) { word in
                let inPrompt = app.settings.trimmedPrompt.localizedCaseInsensitiveContains(word)
                Button(word) { app.addToPrompt(word) }
                    .buttonStyle(.link)
                    .disabled(inPrompt)
                    .help(inPrompt ? "Already in the prompt." : "Put “\(word)” at the start of the prompt.")
            }
        }
    }
}

// MARK: - Prompt

/// The prompt as blocks: each one a piece of the final text, renamable, removable, and put in
/// order by dragging its handle (or with its arrows).
private struct PromptSection: View {
    @Binding var settings: GenerationSettings
    var focus: FocusState<PromptBlock.ID?>.Binding
    var title = "Prompt"

    /// The block being dragged; back to nil when it's let go, or when the drag is cancelled.
    @GestureState(resetTransaction: Transaction(animation: .snappy)) private var drag: BlockDrag? = nil
    /// Each block's height, to know where a dragged block would land.
    @State private var heights: [PromptBlock.ID: CGFloat] = [:]
    /// The block let go last: it stays above the others while it springs into place.
    @State private var settling: PromptBlock.ID?

    private static let space = NamedCoordinateSpace.named("promptBlocks")

    @Environment(AppModel.self) private var app

    var body: some View {
        let reordering = drag.flatMap { Reordering(of: settings.blocks, heights: heights, drag: $0) }
        let writing = app.promptWriter.isWriting
        Section {
            // All the blocks in one row, so the dragged one can be drawn over the others.
            VStack(spacing: 0) {
                ForEach(settings.blocks) { block in
                    let id = block.id
                    let index = position(of: id)
                    let isDragged = reordering?.source == index
                    let offset = reordering?.offset(at: index) ?? 0
                    let place = reordering?.place(of: index) ?? index
                    PromptBlockEditor(
                        block: binding(to: block),
                        position: index,
                        count: settings.blocks.count,
                        isDragged: isDragged,
                        showsSeparator: !isDragged && place > 0,
                        focus: focus,
                        reorder: reorderGesture(for: id),
                        onMove: { move(id, by: $0) },
                        onRemove: { remove(id) }
                    )
                    .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { heights[id] = $0 }
                    .offset(y: offset)
                    // The dragged block sticks to the pointer; the others slide out of its way.
                    .animation(isDragged ? nil : .snappy, value: offset)
                    .zIndex(isDragged ? 2 : id == settling ? 1 : 0)
                }
            }
            .coordinateSpace(Self.space)
            // LM Studio writes into the prompt: nothing else does meanwhile.
            .disabled(writing)
        } header: {
            HStack {
                Text(title)
                Spacer()
                PromptWriterButton()
            }
        } footer: {
            VStack(alignment: .leading, spacing: 8) {
                DescriptionStatus()
                Button("Add Prompt Block", systemImage: "plus") { addBlock() }
                    .labelStyle(.titleAndIcon)
                    .help("Add a block at the end: the blocks are joined, in order, into one prompt")
                    .disabled(writing)
                if settings.blocks.count > 1 {
                    Text("The blocks are joined, in order, into one prompt.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
    }

    /// A block found by its id, not by its place in the list: a field that was being edited
    /// saves its text as it goes away, after the block was removed (GitHub issue 2), and a binding
    /// by place then wrote past the end of the list, or over the block that took its place.
    /// Writes to a block no longer in the list are dropped.
    private func binding(to block: PromptBlock) -> Binding<PromptBlock> {
        Binding {
            settings.blocks.first { $0.id == block.id } ?? block
        } set: { updated in
            guard let index = settings.blocks.firstIndex(where: { $0.id == block.id }) else { return }
            settings.blocks[index] = updated
        }
    }

    private func position(of id: PromptBlock.ID) -> Int {
        settings.blocks.firstIndex { $0.id == id } ?? 0
    }

    private func addBlock() {
        let block = PromptBlock(name: PromptBlock.defaultName(among: settings.blocks))
        withAnimation(.snappy) { settings.blocks.append(block) }
        focus.wrappedValue = block.id
    }

    /// `offset` -1 moves the block up, +1 down.
    private func move(_ id: PromptBlock.ID, by offset: Int) {
        guard let index = settings.blocks.firstIndex(where: { $0.id == id }) else { return }
        let target = index + offset
        guard settings.blocks.indices.contains(target) else { return }
        withAnimation(.snappy) { settings.blocks.swapAt(index, target) }
    }

    private func remove(_ id: PromptBlock.ID) {
        guard settings.blocks.count > 1, let index = settings.blocks.firstIndex(where: { $0.id == id }) else { return }
        withAnimation(.snappy) { _ = settings.blocks.remove(at: index) }
        if focus.wrappedValue == id {
            focus.wrappedValue = settings.blocks[min(index, settings.blocks.count - 1)].id
        }
    }

    /// The blocks make room while one is dragged; the list itself changes when it's let go.
    private func reorderGesture(for id: PromptBlock.ID) -> some Gesture {
        DragGesture(minimumDistance: 2, coordinateSpace: Self.space)
            .updating($drag) { value, state, _ in
                state = BlockDrag(id: id, translation: value.translation.height)
            }
            .onEnded { value in
                settling = id
                let drop = BlockDrag(id: id, translation: value.translation.height)
                guard let reordering = Reordering(of: settings.blocks, heights: heights, drag: drop),
                      reordering.destination != reordering.source
                else { return }
                var blocks = settings.blocks
                blocks.insert(blocks.remove(at: reordering.source), at: reordering.destination)
                withAnimation(.snappy) { settings.blocks = blocks }
            }
    }
}

private struct PromptBlockEditor<Reorder: Gesture>: View {
    @Environment(AppModel.self) private var app
    @Binding var block: PromptBlock
    /// Index in the list, and how many blocks there are: the arrows stop at the ends.
    let position: Int
    let count: Int
    /// Lifted above the others while its handle is dragged.
    let isDragged: Bool
    let showsSeparator: Bool
    var focus: FocusState<PromptBlock.ID?>.Binding
    /// The drag that starts on the handle.
    let reorder: Reorder
    let onMove: (Int) -> Void
    let onRemove: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 2) {
                if count > 1 {
                    Image(systemName: "line.3.horizontal")
                        .foregroundStyle(.tertiary)
                        .frame(width: 20, height: 20)
                        .contentShape(Rectangle())
                        .pointerStyle(isDragged ? .grabActive : .grabIdle)
                        .gesture(reorder)
                        .padding(.trailing, 4)
                        .help("Drag to move the block")
                        .accessibilityHidden(true)
                }
                // The name is the block's title, renamed in place; Return goes on to the text.
                TextField("Name", text: $block.name)
                    .labelsHidden()
                    .textFieldStyle(.plain)
                    .multilineTextAlignment(.leading)
                    .font(.headline)
                    .onSubmit { focus.wrappedValue = block.id }
                    .help("Click to rename the block")
                Button {
                    onMove(-1)
                } label: {
                    Image(systemName: "chevron.up")
                }
                .disabled(position == 0)
                .help("Move up")
                Button {
                    onMove(1)
                } label: {
                    Image(systemName: "chevron.down")
                }
                .disabled(position >= count - 1)
                .help("Move down")
                Button {
                    onRemove()
                } label: {
                    Image(systemName: "xmark.circle")
                }
                .disabled(count <= 1)
                .help("Remove this block")
            }
            .buttonStyle(.borderless)
            .foregroundStyle(.secondary)

            BlockTextEditor(
                text: $block.text,
                height: $block.height,
                placeholder: placeholder,
                focus: focus,
                id: block.id
            )
            // Being written by Describe Image: typed words would be written over.
            .disabled(app.describing?.block == block.id)
        }
        .contextMenu {
            Button("Move Up") { onMove(-1) }
                .disabled(position == 0)
            Button("Move Down") { onMove(1) }
                .disabled(position >= count - 1)
            Divider()
            Button("Remove Block", role: .destructive) { onRemove() }
                .disabled(count <= 1)
        }
        // No bottom padding: the resize handle under the text is the block's lower margin.
        .padding(.top, 6)
        .background {
            if isDragged {
                RoundedRectangle(cornerRadius: 8)
                    .fill(.regularMaterial)
                    .shadow(color: .black.opacity(0.2), radius: 6, y: 2)
                    .padding(.horizontal, -6)
            }
        }
        .overlay(alignment: .top) {
            if showsSeparator { Divider() }
        }
    }

    private var placeholder: String {
        let video = app.selectedModel?.family.media == .video
        if let family = app.selectedModel?.family, family.media == .audio, !family.isSong {
            switch block.name {
            case PromptBlock.subjectName: return "The sound: what makes it, where, how it moves. Rain on a tin roof, a door creaking open slowly."
            case PromptBlock.styleName: return "How it sounds: close or far, the room, the texture, how it starts and ends."
            default:
                if position > 0 { return "A piece of the description: a second sound, a detail. It follows the block above." }
                return "Describe the sound: what makes it, where, how it moves and sounds. Rain on a tin roof, a door creaking open slowly."
            }
        }
        if app.selectedModel?.family.media == .audio {
            switch block.name {
            case PromptBlock.subjectName: return "The music: genre, mood, tempo and key, the voice that sings and how."
            case PromptBlock.styleName: return "The arrangement and the sound: the instruments, how the song builds, the production."
            default:
                if position > 0 { return "A piece of the description: an instrument, a section, the mix. It follows the block above." }
                return "Describe the music: genre, mood, tempo and key, the voice, the instruments, the production."
            }
        }
        switch block.name {
        case PromptBlock.subjectName:
            return video
                ? "What happens: who or what, where, what they do, and what we hear."
                : "What the image shows: who or what, where, doing what. Put any text to render in quotes."
        case PromptBlock.styleName:
            return video
                ? "How it looks and moves: the style, the light, the camera."
                : "How it looks: the medium or style, the light, the colors, the lens."
        default:
            if position > 0 { return "A piece of the prompt: the style, the lighting, a detail. It follows the block above." }
            return video
                ? "Describe the clip: the action, the camera, the light, the sound."
                : "Describe the image: subject, style, light, colors. Put any text to render in quotes."
        }
    }
}

/// Describe Image under way, under the prompt: the describer downloading, or the picture being described, which can
/// be stopped.
private struct DescriptionStatus: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        let download = app.describeAfterDownload == nil ? nil : app.downloads.progress(of: ModelCatalog.describer)
        if download != nil || app.describing != nil {
            HStack(spacing: 8) {
                if let download {
                    ProgressView(value: download.fraction ?? 0)
                        .frame(width: 60)
                    Text("Downloading \(ModelCatalog.describer.name) to describe the picture: \(Format.bytes(download.bytes)) of \(Format.bytes(download.total))")
                } else {
                    ProgressView()
                        .controlSize(.mini)
                    Text(state)
                }
                Spacer(minLength: 0)
                Button("Stop") {
                    if download != nil { app.cancelDescriberDownload() } else { app.cancelDescription() }
                }
                .controlSize(.small)
                .help(download != nil ? "Stop the download: what arrived is kept, to resume later" : "Stop describing the picture: what was written stays")
            }
            .font(.caption)
            .foregroundStyle(.secondary)
        }
    }

    private var state: String {
        if let current = app.describing, current.byLMStudio {
            return current.phase == "writing" ? "LM Studio is describing the picture…" : "LM Studio is looking at the picture…"
        }
        return switch app.describing?.phase {
        case nil: app.waitsForTool ? "The picture will be described once turbo, in the Terminal, is done." : app.isBusy ? "The picture will be described once the current generation is done." : "Describing the picture…"
        case "loading": "Loading the describer…"
        case "encoding": "Looking at the picture…"
        default: "Describing the picture…"
        }
    }
}

/// A block's text, as tall as the user makes it with the handle along its bottom edge.
private struct BlockTextEditor: View {
    @Binding var text: String
    /// Nil until the block is resized.
    @Binding var height: Double?
    let placeholder: String
    var focus: FocusState<PromptBlock.ID?>.Binding
    let id: PromptBlock.ID

    /// How far the handle has been dragged; the new height is kept when it's let go.
    @GestureState private var stretch: CGFloat = 0

    private static let defaultHeight: CGFloat = 110
    /// From two lines to about thirty.
    private static let heights: ClosedRange<CGFloat> = 44...600

    var body: some View {
        VStack(spacing: 0) {
            TextEditor(text: $text)
                .scrollContentBackground(.hidden)
                .frame(height: textHeight(stretchedBy: stretch))
                .focused(focus, equals: id)
                .overlay(alignment: .topLeading) {
                    if text.isEmpty {
                        Text(placeholder)
                            .foregroundStyle(.tertiary)
                            .padding(.leading, 5)
                            .allowsHitTesting(false)
                    }
                }
                // Larger than the controls around it: the prompt is what gets read and written here.
                .font(.system(size: 15))

            Capsule()
                .fill(.tertiary)
                .frame(width: 32, height: 4)
                .frame(maxWidth: .infinity, minHeight: 14)
                .contentShape(Rectangle())
                .pointerStyle(.frameResize(position: .bottom))
                .gesture(
                    // In global coordinates: the handle itself moves down as the text grows.
                    DragGesture(minimumDistance: 1, coordinateSpace: .global)
                        .updating($stretch) { value, state, _ in
                            state = value.translation.height
                        }
                        .onEnded { value in
                            height = Double(textHeight(stretchedBy: value.translation.height))
                        }
                )
                .help("Drag to make the block taller or shorter")
                .accessibilityHidden(true)
        }
    }

    private func textHeight(stretchedBy amount: CGFloat) -> CGFloat {
        let start = height.map { CGFloat($0) } ?? Self.defaultHeight
        return min(max(start + amount, Self.heights.lowerBound), Self.heights.upperBound)
    }
}

// MARK: - Negative prompt

/// What the image should not have, for the models whose guidance steers away from a text: one
/// plain field under the blocks, a few lines tall.
private struct NegativePromptSection: View {
    @Binding var settings: GenerationSettings
    /// LTX's Quality mode: an empty field means the model's own list, and the sound's guidance
    /// always uses it.
    var hasOwnDefault = false
    /// A sound effect's: what to keep out of the sound.
    var sound = false
    /// Whether the guidance set here steers it (Draw Things uses its own).
    var guided = true

    var body: some View {
        Section {
            TextEditor(text: $settings.negativePrompt)
                .scrollContentBackground(.hidden)
                .frame(height: 56)
                .overlay(alignment: .topLeading) {
                    if settings.negativePrompt.isEmpty {
                        Text(hasOwnDefault
                             ? "Empty: LTX’s own list of flaws to avoid, from blur and flicker to robotic voices."
                             : sound ? "What to keep out of the sound: music, speech, hiss."
                             : "What to keep out of the image: blur, watermarks, extra fingers.")
                            .foregroundStyle(.tertiary)
                            .padding(.leading, 5)
                            .allowsHitTesting(false)
                    }
                }
                // As large as the blocks' text.
                .font(.system(size: 15))
                .accessibilityLabel("Negative prompt")
        } header: {
            Text("Negative Prompt")
        } footer: {
            // Without guidance there is no pass for it to steer (LTX's sound always has some).
            if guided, settings.guidance <= 1, !hasOwnDefault {
                Text("Used with guidance above 1.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }
}

/// A block dragged by its handle, and how far the pointer has moved since.
private struct BlockDrag {
    let id: PromptBlock.ID
    let translation: CGFloat
}

/// Where the blocks are drawn while one of them is dragged: that one follows the pointer, kept
/// within the list, and the others slide out of the way of the place it would land in.
private struct Reordering {
    /// The dragged block's index, and the index it would land at.
    let source: Int
    let destination: Int
    private let translation: CGFloat
    private let draggedHeight: CGFloat

    init?(of blocks: [PromptBlock], heights: [PromptBlock.ID: CGFloat], drag: BlockDrag) {
        guard let source = blocks.firstIndex(where: { $0.id == drag.id }) else { return nil }
        let height: (PromptBlock) -> CGFloat = { heights[$0.id] ?? 0 }
        let others = blocks.filter { $0.id != drag.id }
        let top: CGFloat = blocks[..<source].reduce(0) { $0 + height($1) }
        let othersHeight: CGFloat = others.reduce(0) { $0 + height($1) }
        let translation = min(max(drag.translation, -top), othersHeight - top)
        // It lands in the place whose top is nearest its own: past the middle of a neighbor, it
        // takes the neighbor's place.
        var destination = 0
        var placeTop: CGFloat = 0
        for other in others {
            guard top + translation > placeTop + height(other) / 2 else { break }
            destination += 1
            placeTop += height(other)
        }
        self.source = source
        self.destination = destination
        self.translation = translation
        draggedHeight = height(blocks[source])
    }

    /// How far the block at `index` is drawn from its place in the list.
    func offset(at index: Int) -> CGFloat {
        if index == source { return translation }
        if index < source, index >= destination { return draggedHeight }
        if index > source, index <= destination { return -draggedHeight }
        return 0
    }

    /// Where the block at `index` is drawn, counting from the top.
    func place(of index: Int) -> Int {
        if index == source { return destination }
        if index < source, index >= destination { return index + 1 }
        if index > source, index <= destination { return index - 1 }
        return index
    }
}

// MARK: - Reference image

/// The image a clip starts from, or an image is made from: dropped from Finder or from the history
/// strip, chosen with the open panel, pasted, or picked among the generated images. A clip takes it
/// as its first frame and the prompt says what happens next, and LTX a second one as its last frame;
/// FLUX.2 Klein, Ideogram and Qwen-Image Edit change it as the prompt says; Z-Image, Qwen-Image and, when
/// asked, FLUX.2 Klein start the new image from it (image to image), as far from it as Change says.
/// The models that read several
/// pictures (`ModelFamily.maxReferenceImages`) show an empty slot under the last one, up to their
/// limit; the prompt tells the pictures apart by their order.
private struct ReferenceImageSection: View {
    @Environment(AppModel.self) private var app
    @Binding var settings: GenerationSettings
    @State private var failure: String?

    private var isVideo: Bool { app.selectedModel?.family.media == .video }
    private var isUpscaler: Bool { app.selectedModel?.family.isUpscaler == true }
    private var takesLastFrame: Bool { app.selectedModel?.family.takesLastFrame == true }
    /// The new image starts from the picture rather than editing it.
    private var startsFromImage: Bool { app.selectedModel.map { settings.startsFromImage(for: $0.family) } ?? false }
    /// How many pictures the model reads: one for most, and to start an image from.
    private var limit: Int { startsFromImage ? 1 : app.selectedModel?.family.maxReferenceImages ?? 1 }

    private var caption: String {
        if isVideo, takesLastFrame {
            return "Optional, each. They are fitted to the clip’s size, cropped from the middle; with both, the prompt says how the clip gets from one to the other."
        }
        if isVideo { return "Optional. It is fitted to the clip’s size, cropped from the middle." }
        if isUpscaler { return "Needed. It keeps its proportions; a picture larger than 2048 pixels is reduced to that first." }
        if limit > 1, app.selectedModel?.family.requiresReferenceImage == true {
            return "Needed: the picture to edit, and up to \(limit - 1) more if you like. Each keeps its own proportions, at about the new image’s size, and the prompt can name them by their order: “the first picture”, “the second”. The new image takes the format below."
        }
        if app.selectedModel?.family.restoresPicture == true {
            return "Optional, up to \(limit) pictures. The first is the one the prompt changes: at its own size or scaled down, whatever the edit leaves alone stays exactly as it was. The prompt can name the others by their order: “the second picture”."
        }
        if limit > 1 {
            return "Optional, up to \(limit) pictures. Each keeps its own proportions, at most about a megapixel, and the prompt can name them by their order: “the first picture”, “the second”. The new image takes the format below."
        }
        if app.selectedModel?.family.requiresReferenceImage == true {
            return "Needed: the picture to edit. It keeps its own proportions, at about the new image’s size; the new image takes the format below."
        }
        if app.selectedModel?.family == .drawThings {
            return "Optional. The new image is made from it, fitted to the image’s size and cropped from the middle; Strength says how much of it changes."
        }
        if app.selectedModel?.family == .senseNova {
            return "Optional. It keeps its own proportions, at about the new image’s size (at least 512 × 512 pixels); the new image takes the format below."
        }
        if startsFromImage {
            return "Optional. It is stretched to the format below, and the prompt says what it becomes: Change sets how far the new image may move away from it."
        }
        return "Optional. It keeps its own proportions, at most about a megapixel; the new image takes the format below."
    }

    var body: some View {
        Section {
            ReferenceSlot(name: first, prompt: prompt, panelMessage: panelMessage, failure: $failure)
            if limit > 1, settings.referenceImage != nil {
                // The pictures after the first that the model reads, then an empty slot for one more.
                let more = Array(settings.moreReferenceImages.prefix(limit - 1))
                ForEach(Array(more.enumerated()), id: \.element) { index, _ in
                    ReferenceSlot(name: extra(index), prompt: "The prompt can call this one the \(Self.ordinal(index + 2)) picture.",
                                  panelMessage: "Choose the \(Self.ordinal(index + 2)) picture", failure: $failure, compact: true)
                }
                if more.count < limit - 1 {
                    ReferenceSlot(name: another, prompt: "Drop a \(Self.ordinal(more.count + 2)) picture here, or pick one.",
                                  panelMessage: "Choose the \(Self.ordinal(more.count + 2)) picture", failure: $failure, compact: true)
                }
            }
            if takesLastFrame {
                ReferenceSlot(
                    name: $settings.lastFrameImage,
                    prompt: settings.lastFrameImage == nil ? "Drop an image here, or pick one: the clip ends on it." : "The clip ends on this image.",
                    panelMessage: "Choose the image the clip ends on", failure: $failure
                )
            }
            if app.selectedModel?.family == .drawThings, settings.referenceImage != nil {
                StrengthRow(strength: $settings.strength)
            }
            if let family = app.selectedModel?.family, family.startsFromImage, settings.referenceImage != nil {
                // FLUX.2 Klein can do either; editing stays its default.
                if family.editsReference {
                    Picker("Use It To", selection: $settings.startsFromReference) {
                        Text("Edit It").tag(false)
                        Text("Start from It").tag(true)
                    }
                    .pickerStyle(.segmented)
                    .help("Edit It: the prompt says what to change, and the rest stays as it was. Start from It: the new image grows out of the picture’s layout and colors, as far from it as Change says.")
                }
                if startsFromImage {
                    ImageChangeRow(settings: $settings)
                    ProportionsHint(settings: $settings, family: family)
                }
            }
            if let family = app.selectedModel?.family, family.restoresPicture {
                MatchPictureHint(settings: $settings, family: family)
            }
        } header: {
            Text(isUpscaler ? "Picture to Upscale" : takesLastFrame ? "First and Last Frames" : startsFromImage ? "Starting Image"
                 : limit > 1 ? "Reference Images" : "Reference Image")
        } footer: {
            if let failure {
                Text(failure).font(.caption).foregroundStyle(.red)
            } else {
                Text(caption)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    /// The first picture. Removed, the next one takes its place; on a model that reads one picture
    /// the others, which it does not show, go with it.
    private var first: Binding<String?> {
        Binding {
            settings.referenceImage
        } set: { name in
            // One write: through the binding, each separate one would start from the same old
            // settings and only the last would stay.
            var updated = settings
            if name == nil, limit > 1, !updated.moreReferenceImages.isEmpty {
                updated.referenceImage = updated.moreReferenceImages.removeFirst()
            } else {
                updated.referenceImage = name
                if name == nil { updated.moreReferenceImages = [] }
            }
            settings = updated
        }
    }

    /// The `index`-th picture after the first. Removed, the ones after it move up.
    private func extra(_ index: Int) -> Binding<String?> {
        Binding {
            settings.moreReferenceImages.indices.contains(index) ? settings.moreReferenceImages[index] : nil
        } set: { name in
            guard settings.moreReferenceImages.indices.contains(index) else { return }
            if let name { settings.moreReferenceImages[index] = name } else { settings.moreReferenceImages.remove(at: index) }
        }
    }

    /// The empty slot after the last picture: what is given there comes after the others.
    private var another: Binding<String?> {
        Binding {
            nil
        } set: { name in
            if let name { settings.moreReferenceImages.append(name) }
        }
    }

    /// How the prompt can name the `number`-th picture: "first", "second"… (FLUX 3 reads ten).
    private static func ordinal(_ number: Int) -> String {
        let names = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"]
        return names.indices.contains(number - 1) ? names[number - 1] : "\(number)th"
    }

    private var prompt: String {
        if limit > 1, settings.referenceImage != nil, !settings.moreReferenceImages.isEmpty {
            return "The prompt can call this one the first picture."
        }
        return switch (settings.referenceImage == nil, isVideo, isUpscaler) {
        case (true, true, _): "Drop an image here, or pick one: the clip starts from it."
        case (true, _, true): "Drop an image here, or pick one: it comes out larger, with sharper detail."
        case (true, _, _) where startsFromImage: "Drop an image here, or pick one: the new image starts from it."
        case (true, _, _): "Drop an image here, or pick one: the prompt says what to change in it."
        case (false, true, _): "The clip starts from this image."
        case (false, _, true): "This picture is upscaled."
        case (false, _, _) where startsFromImage: "The new image starts from this one, as the prompt says."
        case (false, _, _): "The new image is made from this one, as the prompt says."
        }
    }

    private var panelMessage: String {
        isUpscaler ? "Choose the picture to upscale" : isVideo ? "Choose the image the clip starts from"
            : startsFromImage ? "Choose the image to start from" : "Choose the reference image"
    }
}

/// Image to image: how far the new image may move away from its starting picture, as A1111 and
/// InvokeAI's denoising strength. Few-step models change in steps of a step: Z-Image's 9 steps make
/// 80% and 85% the same image.
private struct ImageChangeRow: View {
    @Binding var settings: GenerationSettings

    var body: some View {
        LabeledContent {
            HStack(spacing: 6) {
                SliderIcon("photo", help: "Lower: stays close to the picture, changing its details", label: "Closer")
                Slider(value: $settings.imageChange, in: GenerationSettings.imageChangeRange, step: 0.05)
                SliderIcon("wand.and.stars", help: "Higher: follows the prompt, keeping only the picture’s layout and colors", label: "Freer")
                Text(verbatim: "\(Int((settings.imageChange * 100).rounded()))%")
                    .monospacedDigit()
                    .frame(width: 36, alignment: .trailing)
            }
        } label: {
            Text("Change")
                .help("How much the new image may change from the picture: at 75% it keeps the layout and colors, at 30% it only touches the details. The steps it keeps are skipped, so a lower Change is also faster.")
        }
    }
}

/// The picture is stretched to the image's format, as A1111's "Just resize" and mflux do: when
/// their proportions differ, a line says so, with a button that gives the image the picture's.
private struct ProportionsHint: View {
    @Binding var settings: GenerationSettings
    let family: ModelFamily

    var body: some View {
        if let name = settings.referenceImage, let picture = ReferencePicture.size(name) {
            let size = settings.size(for: family)
            let pictureRatio = Double(picture.width) / Double(picture.height)
            let imageRatio = Double(size.width) / Double(size.height)
            // A few percent is what snapping the sides to multiples of 16 leaves.
            if abs(pictureRatio / imageRatio - 1) > 0.03 {
                HStack(spacing: 8) {
                    Text(verbatim: "The picture is \(picture.width) × \(picture.height): it will be stretched to \(size.width) × \(size.height).")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 0)
                    Button("Use Its Proportions") { useProportions(of: picture, from: size) }
                        .controlSize(.small)
                        .help("Change the format to the picture’s proportions, with about as many pixels as now")
                }
            }
        }
    }

    /// The picture's proportions at about the area of the current format: a preset if one gives
    /// that size, else a custom size.
    private func useProportions(of picture: PixelSize, from size: PixelSize) {
        let ratio = Double(picture.width) / Double(picture.height)
        let area = Double(size.width * size.height)
        // A long strip takes the longest side there is, rather than losing its proportions.
        let height = min((area / ratio).squareRoot(), 4096, 4096 / ratio)
        let multiple = family.sizeMultiple
        settings.apply(
            size: PixelSize(width: PixelSize.snapped(height * ratio, multiple: multiple), height: PixelSize.snapped(height, multiple: multiple)),
            multiple: multiple
        )
    }
}

/// Ideogram puts back the pixels an edit did not change only when the image lines up with the picture: at
/// another format a line says so, with a button that gives the image the picture's size, or its
/// proportions when the picture is much larger than the resolution chosen.
private struct MatchPictureHint: View {
    @Binding var settings: GenerationSettings
    let family: ModelFamily

    var body: some View {
        if let name = settings.referenceImage, let picture = ReferencePicture.size(name) {
            let size = settings.size(for: family)
            let matching = EditSize.matching(picture, base: settings.resolution, multiple: family.sizeMultiple)
            // A picture too small or too long for the sizes the app makes has none that lines up with it.
            if !EditSize.linesUp(size, with: picture), EditSize.linesUp(matching, with: picture) {
                HStack(spacing: 8) {
                    Text(verbatim: "The picture is \(picture.width) × \(picture.height). At \(size.width) × \(size.height) all of it is drawn anew, even what the edit leaves alone.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 0)
                    Button("Match Picture") { settings.apply(size: matching, multiple: family.sizeMultiple) }
                        .controlSize(.small)
                        .help("Change the format to \(matching.width) × \(matching.height), so the parts the edit leaves alone stay exactly as they are")
                }
            }
        }
    }
}

/// Draw Things' Strength: how much of the reference image the new one changes.
private struct StrengthRow: View {
    @Binding var strength: Double

    var body: some View {
        LabeledContent {
            HStack(spacing: 6) {
                SliderIcon("photo", help: "Lower: closer to the reference image", label: "Closer")
                Slider(value: $strength, in: DrawThings.strengthRange, step: 0.05)
                SliderIcon("sparkles", help: "Higher: more of it made anew", label: "Freer")
                Text(strength.formatted(.number.precision(.fractionLength(2))))
                    .monospacedDigit()
                    .frame(width: 34, alignment: .trailing)
            }
        } label: {
            Text("Strength")
                .help("How much of the reference image the new one changes: 1 makes it all anew, lower keeps more of it. \(DrawThings.defaultStrength.formatted()) to start.")
        }
    }
}

/// One reference image of the section: its thumbnail or an empty well to drop on, and the buttons
/// to choose, pick from the history, paste, describe (Describe Image) or remove it. `name` is a file in the references folder.
/// ⌘V pastes here while the slot has the focus (a click on it gives it) or the pointer is over it,
/// unless a text is being edited: the prompt keeps its own paste. The slots after the first are
/// `compact`, with a smaller thumbnail.
private struct ReferenceSlot: View {
    @Environment(AppModel.self) private var app
    @Environment(\.undoManager) private var undoManager
    @Binding var name: String?
    let prompt: String
    let panelMessage: String
    @Binding var failure: String?
    var compact = false
    @State private var isTargeted = false
    @State private var showsHistory = false
    /// Whether the pasteboard holds a picture, looked at again when the app comes to the front and
    /// when the pointer comes over the slot: the pasteboard tells no one when it changes.
    @State private var canPaste = false
    @State private var pasteMonitor: Any?
    @FocusState private var isFocused: Bool

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            // A click on the picture or the well gives the slot the focus, for ⌘V.
            preview
                .contentShape(RoundedRectangle(cornerRadius: 6))
                .onTapGesture { isFocused = true }
            VStack(alignment: .leading, spacing: compact ? 6 : 8) {
                Text(prompt)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 8) {
                    Button("Choose…") { choose() }
                        .help("Choose an image file")
                    Button("From History…") { showsHistory = true }
                        .help("Pick one of the images generated here, or a clip’s first frame")
                        .disabled(app.history.items.isEmpty)
                        .popover(isPresented: $showsHistory, arrowEdge: .trailing) {
                            HistoryImagePicker { item in
                                showsHistory = false
                                use(app.url(for: item))
                            }
                        }
                    // Describe Image: a prompt that describes the picture takes the prompt's place. An
                    // icon, so the row's four buttons fit the column without cutting "From History…".
                    if let name, app.selectedModel?.family.takesPrompt == true {
                        Button {
                            app.describe(HistoryStore.referenceURL(name), undoManager: undoManager)
                        } label: {
                            Label("Describe", systemImage: "text.below.photo")
                                .labelStyle(.iconOnly)
                        }
                        .disabled(app.promptWriter.isWriting)
                        .help("Describe: write a prompt that describes this picture, in place of the prompt (⌘Z brings it back)")
                    }
                    // Paste in an empty slot, Remove in a full one, which ⌘V still replaces: the
                    // row stays as narrow as the column.
                    if name != nil {
                        Button("Remove", role: .destructive) {
                            failure = nil
                            withAnimation(.snappy) { name = nil }
                        }
                    } else {
                        Button("Paste") { paste() }
                            .help("Paste an image you copied, or an image file copied in Finder (⌘V)")
                            .disabled(!canPaste)
                    }
                }
                .controlSize(.small)
            }
            Spacer(minLength: 0)
        }
        .padding(.vertical, 2)
        .contentShape(Rectangle())
        .onDrop(of: [.fileURL, .image, .movie], isTargeted: $isTargeted) { providers in accept(providers) }
        .focusable()
        .focused($isFocused)
        .focusEffectDisabled()
        .onPasteCommand(of: [.fileURL, .image]) { _ in paste() }
        .onHover { inside in
            if inside {
                canPaste = NSPasteboard.general.hasPicture
                startPasteMonitor()
            } else {
                stopPasteMonitor()
            }
        }
        .onAppear { canPaste = NSPasteboard.general.hasPicture }
        .onDisappear { stopPasteMonitor() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            canPaste = NSPasteboard.general.hasPicture
        }
        .overlay {
            if isTargeted || isFocused {
                RoundedRectangle(cornerRadius: 8)
                    .strokeBorder(Color.active, lineWidth: 2)
                    .padding(-6)
            }
        }
    }

    @ViewBuilder
    private var preview: some View {
        let shape = RoundedRectangle(cornerRadius: 6)
        let size = compact ? CGSize(width: 64, height: 48) : CGSize(width: 96, height: 72)
        if let name {
            FileImage(url: HistoryStore.referenceURL(name), maxPixelSize: 320)
                .aspectRatio(contentMode: .fill)
                .frame(width: size.width, height: size.height)
                .clipShape(shape)
                .overlay { shape.strokeBorder(Color.primary.opacity(0.12)) }
                .help("Drop or paste another image to replace it")
        } else {
            shape
                .strokeBorder(.tertiary, style: StrokeStyle(lineWidth: 1, dash: [5, 4]))
                .frame(width: size.width, height: size.height)
                .overlay {
                    Image(systemName: "photo.badge.plus")
                        .font(compact ? .title3 : .title2)
                        .foregroundStyle(.tertiary)
                }
        }
    }

    /// The picture on the pasteboard, as a drop brings it: a file copied in Finder (an image, or a
    /// clip for its first frame), else an image copied in an app.
    private func paste() {
        let pasteboard = NSPasteboard.general
        if let url = pasteboard.pictureFile {
            use(url)
        } else if let type = pasteboard.pictureType, let data = pasteboard.data(forType: type) {
            Task { await importing { try HistoryStore.importReference(data: data) } }
        } else {
            failure = "There is no image to paste: copy one first, or an image file in Finder."
        }
    }

    /// ⌘V while the pointer is over the slot and the pasteboard holds a picture, which a focused
    /// text field or editor keeps for itself.
    private func startPasteMonitor() {
        guard pasteMonitor == nil else { return }
        pasteMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            guard event.modifierFlags.intersection(.deviceIndependentFlagsMask) == .command,
                  event.charactersIgnoringModifiers == "v", !event.isARepeat,
                  !(event.window?.firstResponder is NSText), NSPasteboard.general.hasPicture
            else { return event }
            paste()
            return nil
        }
    }

    private func stopPasteMonitor() {
        if let pasteMonitor { NSEvent.removeMonitor(pasteMonitor) }
        pasteMonitor = nil
    }

    private func choose() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image]
        panel.allowsMultipleSelection = false
        panel.message = panelMessage
        guard panel.runModal() == .OK, let url = panel.url else { return }
        use(url)
    }

    private func use(_ url: URL, then cleanUp: (() -> Void)? = nil) {
        Task {
            defer { cleanUp?() }
            await importing { try await HistoryStore.importReference(from: url) }
        }
    }

    private func importing(_ load: () async throws -> String) async {
        do {
            let imported = try await load()
            failure = nil
            withAnimation(.snappy) { name = imported }
        } catch {
            failure = error.localizedDescription
        }
    }

    /// A file from Finder; an image from the history, a browser or Photos; a clip from the history,
    /// which arrives as a copy that lasts as long as the callback and is moved aside first.
    private func accept(_ providers: [NSItemProvider]) -> Bool {
        guard let provider = providers.first else { return false }
        if provider.canLoadObject(ofClass: URL.self) {
            _ = provider.loadObject(ofClass: URL.self) { url, _ in
                guard let url else { return }
                Task { @MainActor in use(url) }
            }
            return true
        }
        if provider.hasItemConformingToTypeIdentifier(UTType.image.identifier) {
            provider.loadDataRepresentation(forTypeIdentifier: UTType.image.identifier) { data, _ in
                guard let data else { return }
                Task { @MainActor in await importing { try HistoryStore.importReference(data: data) } }
            }
            return true
        }
        if provider.hasItemConformingToTypeIdentifier(UTType.movie.identifier) {
            _ = provider.loadFileRepresentation(forTypeIdentifier: UTType.movie.identifier) { url, _ in
                guard let url else { return }
                let copy = FileManager.default.temporaryDirectory
                    .appending(path: UUID().uuidString).appendingPathExtension(url.pathExtension)
                guard (try? FileManager.default.copyItem(at: url, to: copy)) != nil else { return }
                Task { @MainActor in use(copy) { try? FileManager.default.removeItem(at: copy) } }
            }
            return true
        }
        return false
    }
}

private extension NSPasteboard {
    /// A file copied in Finder that can be a reference: an image, or a clip for its first frame,
    /// judged by its name's extension without opening it. One deleted since does not count.
    var pictureFile: URL? {
        fileURLs.first { url in
            UTType(filenameExtension: url.pathExtension).map { $0.conforms(to: .image) || $0.conforms(to: .movie) } == true
                && FileManager.default.fileExists(atPath: url.path)
        }
    }

    private var fileURLs: [URL] {
        readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL] ?? []
    }

    /// The type of an image copied in an app (a screenshot, a picture in a browser). Finder puts a
    /// copied file's icon here too, as an image: with a file, only the file counts, unless it is an
    /// image of the history deleted since it was copied, whose PNG is still here.
    var pictureType: PasteboardType? {
        let files = fileURLs
        guard files.isEmpty else {
            let isGone = files.allSatisfy { !FileManager.default.fileExists(atPath: $0.path) }
            return isGone ? types?.first { $0 == .png } : nil
        }
        return types?.first { UTType($0.rawValue)?.conforms(to: .image) == true }
    }

    var hasPicture: Bool { pictureFile != nil || pictureType != nil }
}

/// The generated images and clips (by their first frame), newest first, to pick a reference from.
private struct HistoryImagePicker: View {
    @Environment(AppModel.self) private var app
    let pick: (HistoryItem) -> Void

    var body: some View {
        // A song's waveform is no picture to start from.
        let items = app.history.items.filter { $0.kind != .audio }
        let rows = (items.count + 3) / 4
        ScrollView {
            LazyVGrid(columns: Array(repeating: GridItem(.fixed(88), spacing: 8), count: 4), spacing: 8) {
                ForEach(items) { item in
                    Button { pick(item) } label: {
                        FileImage(url: app.posterURL(for: item), maxPixelSize: 320)
                            .aspectRatio(contentMode: .fill)
                            .frame(width: 88, height: 88)
                            .clipShape(RoundedRectangle(cornerRadius: 6))
                            .overlay { RoundedRectangle(cornerRadius: 6).strokeBorder(Color.primary.opacity(0.1)) }
                            .overlay(alignment: .bottomLeading) {
                                if item.kind == .video {
                                    Image(systemName: "play.fill")
                                        .font(.caption2)
                                        .padding(4)
                                        .background(.black.opacity(0.5), in: Circle())
                                        .foregroundStyle(.white)
                                        .padding(5)
                                }
                            }
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .help(item.caption)
                }
            }
            .padding(12)
        }
        .frame(width: 4 * 88 + 3 * 8 + 24, height: min(360, CGFloat(rows) * 96 - 8 + 24))
    }
}

// MARK: - Clip

/// How long the clip runs and at what frame rate (the frames are 8k + 1, nearest the duration).
/// A model that can pick the length from the prompt (LTX-2.5) offers to, the slider then setting
/// the longest it may choose.
private struct ClipSection: View {
    @Environment(AppModel.self) private var app
    @Binding var settings: GenerationSettings
    let model: ModelDescriptor

    private var picksDuration: Bool { model.family.picksDuration }

    /// Fast or Quality, each mode with its own steps and guidance.
    private var mode: Binding<Bool> {
        Binding {
            settings.videoQuality
        } set: { quality in
            // One write: through the binding, each separate one would start from the same old
            // settings and only the last would stay.
            var updated = settings
            updated.videoQuality = quality
            updated.steps = model.defaultSteps(quality: quality)
            updated.guidance = model.defaultGuidance(quality: quality)
            settings = updated
        }
    }

    var body: some View {
        let automatic = picksDuration && settings.videoAutoDuration
        Section("Clip") {
            VStack(alignment: .leading, spacing: 6) {
                Picker("Mode", selection: mode) {
                    Text("Fast").tag(false)
                    Text("Quality").tag(true)
                }
                .pickerStyle(.segmented)
                Text(settings.videoQuality
                     ? "The full model, with guidance and a negative prompt: 30 steps of four passes each. Often truer to the prompt, with fewer flaws, but about ten times slower."
                     : settings.isExperimentalVideo ? "The distilled model: 8 steps."
                     : "The distilled model: 8 steps, a few minutes for 5 seconds.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                if settings.videoQuality, !app.hasQualityFiles(model) {
                    QualityFilesRow(model: model)
                }
            }
            if picksDuration {
                Toggle(isOn: $settings.videoAutoDuration) {
                    Text("Duration from the prompt")
                    Text("The model makes the clip as long as the prompt describes, from 1 second up to the longest set below.")
                }
            }
            LabeledContent {
                HStack(spacing: 6) {
                    Slider(value: $settings.videoSeconds, in: GenerationSettings.videoDurations, step: 1)
                    Text(verbatim: "\(Int(settings.videoSeconds)) s")
                        .monospacedDigit()
                        .frame(width: 34, alignment: .trailing)
                }
            } label: {
                Text(automatic ? "Longest" : "Duration")
                    .help(automatic
                        ? "At most \(settings.videoFrames) frames. Longer clips take longer and need more memory."
                        : "\(settings.videoFrames) frames. Longer clips take longer and need more memory.")
            }
            Picker("Frame rate", selection: $settings.videoFrameRate) {
                ForEach(GenerationSettings.videoFrameRates, id: \.self) { rate in
                    Text(verbatim: "\(rate) fps").tag(rate)
                }
            }
            .pickerStyle(.segmented)
            // Beyond about five seconds at 24 fps and the default resolution (768 × 512 or 832 × 512).
            // The large sizes have their own warning, under Resolution.
            if settings.videoSize.megapixels * Double(settings.videoFrames) > 55, !settings.isExperimentalVideo {
                Label("Longer and larger clips take much more time and memory.", systemImage: "tortoise")
                    .font(.caption)
                    .foregroundStyle(.orange)
            }
        }
    }
}

/// The Quality mode's files, until they are on the Mac: their size, or the download under way.
private struct QualityFilesRow: View {
    @Environment(AppModel.self) private var app
    let model: ModelDescriptor

    var body: some View {
        if let progress = app.downloads.qualityProgress(model) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    ProgressView(value: progress.fraction ?? 0)
                    Button {
                        app.cancelQualityDownload(model)
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                    }
                    .buttonStyle(.borderless)
                    .foregroundStyle(.secondary)
                    .help("Cancel the download (you can resume it later)")
                }
                Text("Downloading the full model: \(Format.bytes(progress.bytes)) of \(Format.bytes(progress.total))")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        } else {
            Label(
                "It needs the full model’s transformer, \(model.qualitySizeBytes.map(Format.bytes) ?? "a large file"), downloaded once.",
                systemImage: "arrow.down.circle"
            )
            .font(.caption)
            .foregroundStyle(.secondary)
        }
    }
}

// MARK: - Format

/// The aspect ratio, then the resolution it is drawn at: an image's, with a custom size under
/// Advanced in place of both; a clip's, with the large ones, experimental, and the custom size in
/// the same menu.
private struct FormatSection: View {
    @Binding var settings: GenerationSettings
    let family: ModelFamily

    private var video: Bool { family.media == .video }

    private var videoResolution: Binding<Int?> {
        Binding {
            settings.usesCustomSize ? nil : settings.videoResolution
        } set: { resolution in
            var updated = settings
            if let resolution { updated.videoResolution = resolution }
            updated.usesCustomSize = resolution == nil
            settings = updated
        }
    }

    var body: some View {
        Section("Format") {
            HStack(spacing: 2) {
                ForEach(AspectRatio.allCases) { aspect in
                    let isSelected = !settings.usesCustomSize && settings.aspect == aspect
                    Button {
                        settings.aspect = aspect
                        settings.usesCustomSize = false
                    } label: {
                        VStack(spacing: 4) {
                            AspectGlyph(ratio: aspect.ratio, isSelected: isSelected)
                            Text(aspect.rawValue)
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(isSelected ? .primary : .secondary)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 5)
                        .background(
                            RoundedRectangle(cornerRadius: 6)
                                .fill(isSelected ? Color.active.opacity(0.12) : .clear)
                        )
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .help("\(aspect.rawValue) · \(aspect.usage)")
                }
            }
            if video {
                Picker("Resolution", selection: videoResolution) {
                    ForEach(GenerationSettings.videoResolutions, id: \.self) { resolution in
                        Text(verbatim: "\(resolution)").tag(Optional(resolution))
                    }
                    Section("Experimental") {
                        ForEach(GenerationSettings.hdVideoResolutions, id: \.self) { resolution in
                            Text(verbatim: resolution == 2160 ? "4K" : "\(resolution)p").tag(Optional(resolution))
                        }
                    }
                    Divider()
                    Text("Custom size").tag(nil as Int?)
                }
                .pickerStyle(.menu)
                SizeRows(settings: $settings, family: family)
                if settings.isExperimentalVideo {
                    Label("Experimental: far larger than the sizes LTX was made for. Each clip takes very long, and a long one may not finish. Start from 1 second.",
                          systemImage: "flask")
                        .font(.caption)
                        .foregroundStyle(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                }
            } else {
                Picker("Resolution", selection: $settings.resolution) {
                    ForEach(GenerationSettings.resolutions, id: \.self) { resolution in
                        Text(verbatim: "\(resolution)").tag(resolution)
                    }
                }
                .pickerStyle(.segmented)
                .disabled(settings.usesCustomSize)
                .help(settings.usesCustomSize
                    ? "Custom size is on, under Advanced."
                    : "The side of a square image of the same area, in pixels.")
            }
        }
    }
}

// MARK: - Parameters

/// Guidance, for the models that run it; the steps are under Advanced.
private struct ParametersSection: View {
    @Binding var settings: GenerationSettings
    let model: ModelDescriptor

    var body: some View {
        Section("Parameters") {
            LabeledContent {
                HStack(spacing: 6) {
                    // Low guidance lets the model interpret; high guidance sticks to the words.
                    SliderIcon("wand.and.stars", help: "Lower: a freer interpretation of the prompt", label: "Freer")
                    Slider(value: $settings.guidance, in: GenerationSettings.guidanceRange, step: 0.5)
                    SliderIcon("text.quote", help: "Higher: follows the prompt more literally", label: "Stricter")
                    Text(Format.guidance(settings.guidance))
                        .monospacedDigit()
                        .frame(width: 30, alignment: .trailing)
                }
            } label: {
                Text("Guidance")
                    .help(model.family.isLTX
                          ? "How strictly the picture follows the prompt. 3 is the recommended value; the sound keeps its own (7)."
                          : model.family == .qwenImage || model.family == .qwenImageEdit || model.family == .mossSoundEffect
                          ? "How strictly to follow the prompt. 4 is the recommended value."
                          : "How strictly to follow the prompt. 1 = off; higher values double the time of each step.")
            }
        }
    }
}

// MARK: - 3D object

/// Idol's settings: how many Gaussians the object is made of, and what kind of picture it comes from (renders and
/// generated pictures are cropped tight, photos looser).
private struct ObjectSection: View {
    @Binding var settings: GenerationSettings

    var body: some View {
        Section("3D Object") {
            Picker("Detail", selection: $settings.gaussians) {
                ForEach(ObjectDetail.choices, id: \.gaussians) { choice in
                    Text(verbatim: choice.label).tag(choice.gaussians)
                }
            }
            .pickerStyle(.segmented)
            .help("How many Gaussians the object is made of: more, finer detail and a larger file. 256K is the model’s own; the time hardly changes.")

            Picker("Picture", selection: $settings.objectMode) {
                ForEach(ObjectMode.allCases) { mode in
                    Text(mode.title).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .help("Render: a 3D render or a generated picture, cropped tight around the object. Photo: a photograph, cropped looser.")

            Label("One object on a plain background works best; Idol cuts it out and invents its sides and back.", systemImage: "cube")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }
}

// MARK: - Song

/// A song's lyrics and its longest length, with what the licence asks of the songs made: no imitation of real artists,
/// no lyrics the user has no right to (MiniMax-Music3 Community License, section 4 and its acceptable-use policy).
private struct SongSection: View {
    @Binding var settings: GenerationSettings

    var body: some View {
        Section {
            Toggle(isOn: $settings.instrumental) {
                Text("Instrumental")
                Text("A song without words: the model gets the [instrumental] tag instead of lyrics, and may still add wordless vocals.")
            }
            // The lyrics stay aside while the song is instrumental, and come back with them.
            if !settings.instrumental {
                TextEditor(text: $settings.lyrics)
                    .scrollContentBackground(.hidden)
                    .frame(minHeight: 160, maxHeight: 320)
                    .overlay(alignment: .topLeading) {
                        if settings.lyrics.isEmpty {
                            Text(verbatim: "[verse]\nThe words of the first verse\n[chorus]\nThe words of the chorus")
                                .foregroundStyle(.tertiary)
                                .padding(.leading, 5)
                                .allowsHitTesting(false)
                        }
                    }
                    .font(.system(size: 15))
                    .accessibilityLabel("Lyrics")
            }
            LabeledContent {
                HStack(spacing: 6) {
                    Slider(value: $settings.songSeconds, in: GenerationSettings.songDurations, step: 5)
                    Text(verbatim: Format.songDuration(settings.songSeconds))
                        .monospacedDigit()
                        .frame(width: 40, alignment: .trailing)
                }
            } label: {
                Text("Longest")
                    .help("The song ends when the model ends it, at most this long. A minute of song takes about 14 minutes on an M1 Max.")
            }
        } header: {
            Text("Lyrics")
        } footer: {
            VStack(alignment: .leading, spacing: 6) {
                if !settings.instrumental {
                    Text("Put section tags such as [verse], [chorus] or [bridge] on lines of their own: words after a tag on its line are dropped.")
                }
                Label("Describe the music in your own words, without naming an artist to imitate, and sing only lyrics you may use. MiniMax-Music3’s licence forbids songs that infringe others’ rights; each song is marked as made by AI.",
                      systemImage: "exclamationmark.shield")
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
        }
    }
}

// MARK: - Sound effect

/// A sound effect's length: every sound is made as 30 seconds and cut, so a short one takes as long as a long one.
private struct SoundSection: View {
    @Binding var settings: GenerationSettings

    var body: some View {
        Section {
            LabeledContent {
                HStack(spacing: 6) {
                    Slider(value: $settings.soundSeconds, in: GenerationSettings.soundDurations, step: 0.5)
                    Text(verbatim: Format.soundDuration(settings.soundSeconds))
                        .monospacedDigit()
                        .frame(width: 44, alignment: .trailing)
                }
            } label: {
                Text("Duration")
                    .help("How long the sound lasts, up to 30 seconds. The model always makes 30 seconds and keeps this much, so every length takes about as long: about 2¾ minutes in 100 steps on an M1 Max.")
            }
        } header: {
            Text("Length")
        } footer: {
            Text("Sound effects and ambiences, not music or speech. Describe the sound in English or Chinese.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

// MARK: - Upscale

/// An upscaler's settings: how many times larger, how much the picture is softened first, and the
/// size that makes.
private struct UpscaleSection: View {
    @Binding var settings: GenerationSettings

    var body: some View {
        Section("Upscale") {
            Picker("Scale", selection: $settings.upscale) {
                ForEach(GenerationSettings.upscaleFactors, id: \.self) { factor in
                    Text(verbatim: "\(Int(factor))×").tag(factor)
                }
            }
            .pickerStyle(.segmented)
            .help("How many times larger each side of the picture becomes")

            LabeledContent {
                HStack(spacing: 6) {
                    SliderIcon("circle.grid.3x3", help: "None: the picture’s detail as it is", label: "Sharper")
                    Slider(value: $settings.softness, in: 0...1, step: 0.1)
                    SliderIcon("drop", help: "More: the picture is reduced first, which smooths noise and harsh edges", label: "Softer")
                    Text(verbatim: "\(Int((settings.softness * 100).rounded()))%")
                        .monospacedDigit()
                        .frame(width: 38, alignment: .trailing)
                }
            } label: {
                Text("Softness")
                    .help("0% keeps the picture’s own detail. Higher values shrink it first (up to 8 times), for smoother results from a noisy, compressed or over-sharpened picture; 50% is a good start.")
            }

            if let size = settings.upscaledSize {
                LabeledContent("Image") {
                    Text(verbatim: "\(size.width) × \(size.height) px · \(size.megapixels.formatted(.number.precision(.fractionLength(1)))) MP")
                        .monospacedDigit()
                }
                if size.megapixels > Upscale.maxMegapixels {
                    Label("Too large: at most 4096 × 4096 pixels. Choose a smaller scale.", systemImage: "exclamationmark.triangle")
                        .font(.caption)
                        .foregroundStyle(.red)
                } else if size.megapixels > 9 {
                    Label("Large results take minutes and more memory: about 19 GB at 4096 × 4096.", systemImage: "tortoise")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
            }
        }
    }
}

/// A symbol at one end of a slider, the same width for every slider so they line up.
private struct SliderIcon: View {
    let systemImage: String
    let help: String
    let label: String

    init(_ systemImage: String, help: String, label: String) {
        self.systemImage = systemImage
        self.help = help
        self.label = label
    }

    var body: some View {
        Image(systemName: systemImage)
            .foregroundStyle(.secondary)
            .frame(width: 24)
            .help(help)
            .accessibilityLabel(label)
    }
}

// MARK: - Advanced

/// The settings most images don't need, in one box under a row that shows or hides them. Folded,
/// the row still gives the image size and a fixed seed, which change the image out of sight.
private struct AdvancedSection: View {
    @Binding var isExpanded: Bool
    @Binding var settings: GenerationSettings
    let model: ModelDescriptor

    private var family: ModelFamily { model.family }

    var body: some View {
        Section {
            Button {
                withAnimation(.snappy) { isExpanded.toggle() }
            } label: {
                HStack(spacing: 8) {
                    Text("Advanced")
                    Spacer()
                    if !isExpanded {
                        Text(summary)
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                    Image(systemName: "chevron.right")
                        .imageScale(.small)
                        .foregroundStyle(.secondary)
                        .rotationEffect(.degrees(isExpanded ? 90 : 0))
                        .accessibilityHidden(true)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityValue(isExpanded ? "Expanded" : "Collapsed")

            if isExpanded {
                // An upscale has one step, and its size is its picture's, times the scale.
                if !family.isUpscaler {
                    StepsRow(settings: $settings, model: model)
                    if family.media == .image { SizeRows(settings: $settings, family: family) }
                }
                OutputRows(settings: $settings, family: family)
                MemoryRows(settings: $settings, family: family)
            }
        }
    }

    /// What the closed section holds: the steps, the size, a fixed seed.
    private var summary: String {
        let size = settings.size(for: family)
        var parts = family.media == .model3D || family.media == .audio ? [] : ["\(size.width) × \(size.height) px"]
        if family == .drawThings {
            parts.insert(settings.steps > 0 ? "\(settings.steps) steps" : "default steps", at: 0)
        } else if !family.isUpscaler {
            let range = model.stepRange(quality: settings.fullPipeline(for: model))
            parts.insert("\(min(max(settings.steps, range.lowerBound), range.upperBound)) steps", at: 0)
        }
        if !settings.randomSeed { parts.append("seed \(settings.seed)") }
        if family.supportsHalfPrecision, settings.halfPrecision { parts.append("16-bit") }
        return parts.joined(separator: " · ")
    }
}

/// How many steps: fewer is faster, more sometimes more refined (LTX-2: those of the first stage).
private struct StepsRow: View {
    @Binding var settings: GenerationSettings
    let model: ModelDescriptor

    var body: some View {
        if model.family == .drawThings {
            drawThingsSteps
        } else {
            engineSteps
        }
    }

    /// Draw Things: its own steps unless a number is chosen.
    private var drawThingsSteps: some View {
        let apps = LocalAppCatalog.shared
        let loras = settings.drawThingsLoRAs(key: apps.drawThingsLoRAKey(of: model.id))
        let own = apps.drawThingsOwnSampling(of: model.id, loras: loras)?.steps
        let plain = apps.drawThingsOwnSampling(of: model.id)?.steps
        return Picker(selection: $settings.steps) {
            Text(DrawThings.stepsAsSet(own: own, forLoRA: own != plain)).tag(0)
            Divider()
            ForEach(DrawThings.stepChoices, id: \.self) { Text(verbatim: "\($0)").tag($0) }
            if settings.steps > 0, !DrawThings.stepChoices.contains(settings.steps) {
                Text(verbatim: "\(settings.steps)").tag(settings.steps)
            }
        } label: {
            Text("Steps")
                .help("Default: as set in Draw Things over HTTP, the model’s usual number over gRPC.")
        }
    }

    private var engineSteps: some View {
        let quality = settings.fullPipeline(for: model)
        let range = model.stepRange(quality: quality)
        return LabeledContent {
            HStack(spacing: 6) {
                // Steps trade speed for refinement: hare for fewer, tortoise for more.
                SliderIcon("hare", help: "Fewer steps: faster", label: "Faster")
                Slider(
                    value: Binding(
                        get: { Double(min(max(settings.steps, range.lowerBound), range.upperBound)) },
                        set: { settings.steps = Int($0.rounded()) }
                    ),
                    in: Double(range.lowerBound)...Double(range.upperBound),
                    step: 1
                )
                SliderIcon("tortoise", help: "More steps: slower, sometimes more refined", label: "Slower")
                Text(verbatim: "\(settings.steps)")
                    .monospacedDigit()
                    .frame(width: 30, alignment: .trailing)
            }
        } label: {
            Text("Steps")
                .help("Recommended for this model: \(model.defaultSteps(quality: quality)). More steps take longer and don’t always improve the result.")
        }
    }
}

/// The size the settings make, with a width and height of its own in place of the format's aspect
/// ratio and resolution: an image's sides are rounded to the family's multiple, a clip's to 2.
private struct SizeRows: View {
    @Binding var settings: GenerationSettings
    let family: ModelFamily

    private var video: Bool { family.media == .video }

    var body: some View {
        if !video { Toggle("Custom size", isOn: $settings.usesCustomSize) }

        if settings.usesCustomSize {
            HStack {
                TextField("Width", value: $settings.customWidth, format: .number.grouping(.never))
                Text(verbatim: "×").foregroundStyle(.secondary)
                TextField("Height", value: $settings.customHeight, format: .number.grouping(.never))
            }
            .multilineTextAlignment(.center)
        }

        let size = settings.size(for: family)
        LabeledContent(video ? "Clip" : "Image") {
            Text(verbatim: video
                ? "\(size.width) × \(size.height) px · \(settings.videoFrames) frames"
                : "\(size.width) × \(size.height) px · \(size.megapixels.formatted(.number.precision(.fractionLength(1)))) MP")
                .monospacedDigit()
        }
        // A clip's warning is under its duration, where its frames count too.
        if !video, size.megapixels > 2.5 {
            Label("High resolutions take much more time and memory.", systemImage: "tortoise")
                .font(.caption)
                .foregroundStyle(.orange)
        }
    }
}

/// Which images one click makes: their seeds, how many, and the background.
private struct OutputRows: View {
    @Binding var settings: GenerationSettings
    let family: ModelFamily

    var body: some View {
        LabeledContent("Seed") {
            HStack(spacing: 8) {
                TextField("Seed", value: $settings.seed, format: .number.grouping(.never))
                    .labelsHidden()
                    .multilineTextAlignment(.trailing)
                    .disabled(settings.randomSeed)
                    .frame(maxWidth: 120)
                Toggle("Random", isOn: $settings.randomSeed)
                    .toggleStyle(.checkbox)
            }
        }

        LabeledContent {
            HStack(spacing: 8) {
                Text(verbatim: "\(settings.batchCount)")
                    .monospacedDigit()
                Stepper("Outputs", value: $settings.batchCount, in: 1...GenerationSettings.maxBatch)
                    .labelsHidden()
            }
        } label: {
            Text("Outputs")
                .help("How many images one click generates, each with its own seed: consecutive from a fixed seed, or random.")
        }

        if family.producesAlpha {
            Picker("Background", selection: $settings.transparentBackground) {
                Text("Transparent").tag(true)
                Text("White").tag(false)
            }
            .pickerStyle(.segmented)
        }
    }
}

// MARK: - Memory and speed

/// Save memory, the 16-bit precision option and the live preview: what trades memory or exactness
/// for speed, and the model in memory.
private struct MemoryRows: View {
    @Environment(AppModel.self) private var app
    @Binding var settings: GenerationSettings
    let family: ModelFamily

    private var saveMemoryDescription: String {
        let base = switch family {
        case .ming:
            "Frees the text encoder (about 12 GB) once the prompt is read and decodes the image in tiles: about 15 GB instead of 35 GB at 1024 px. A prompt that was not in the queue yet loads it again."
        case .qwenImage:
            "Frees the text encoder (about 14 GB) once the prompt is read and decodes the image in tiles. A prompt that was not in the queue yet loads it again."
        case .qwenImageEdit:
            "Frees the text encoder (about 15 GB) once the prompt and the picture are read, and decodes the image in tiles. Each new prompt or picture loads it again."
        case .zImageTurbo, .flux2Klein:
            "Keeps less in memory and, where it doesn’t affect the image, decodes it in tiles."
        case .flux3Klein:
            "Frees the text encoder (about 5 GB) once the prompt is read. A prompt that was not in the queue yet loads it again."
        case .mossImage:
            "Frees the text encoder (about 8 GB) once the prompt is read: about 9 GB instead of 17 GB at 1024 px. A prompt that was not in the queue yet loads it again, in place of the transformer."
        case .ideogram46:
            "Frees the text encoder (about 9 GB) once the prompt is read. A prompt that was not in the queue yet loads it again, in place of the transformer."
        case .senseNova:
            "Frees the half of the model that reads the prompt (about 6 GB) once it is read: about 6 GB instead of 11 GB. A prompt that was not in the queue yet loads it again, in place of the other half."
        case .ltx2:
            "Frees Gemma and the text connector (about 14 GB) once the prompt is read, and the transformer before the clip is decoded. A prompt that was not in the queue yet loads them again."
        case .ltx25:
            "Frees Gemma 4 and the text connector (about 15 GB) once the prompt is read, and the transformer before the clip is decoded. A prompt that was not in the queue yet loads them again."
        case .seedVR2:
            "SeedVR2 always reads and writes the picture in tiles."
        case .idol:
            "Frees the cutout's network and DINOv3 (about 2.5 GB) once the picture is read: about 7 GB instead of 9 GB. The next object loads them again, a second or two."
        case .mossSoundEffect:
            "Frees the text encoder (about 3 GB) once the description is read: at most about 9 GB instead of 12 GB, for 30 seconds of sound. The next sound loads it again, in a second or two."
        case .drawThings:
            ""
        case .minimaxMusic3:
            "Frees the language models (about 11 GB, 8 GB in the 4-bit version) once the song is composed, before its sound is made: about 15 GB instead of 19 GB (10 instead of 13 in 4 bits). The next song loads them again."
        }
        return base + " On by default below 64 GB of memory."
    }

    var body: some View {
        // SeedVR2 already works in tiles, and Draw Things keeps its own memory: the switch would change nothing.
        if !family.isUpscaler, family.runsInEngine {
            Toggle(isOn: $settings.lowMemory) {
                Text("Save memory")
                Text(saveMemoryDescription)
            }
        }
        if family.supportsHalfPrecision {
            Toggle(isOn: $settings.halfPrecision) {
                Text("16-bit precision")
                Text("Keeps the transformer’s activations in 16 bits, as FLUX.2 Klein and Ming-Image already do, instead of the 32 the reference uses. The image differs in its details; on an M1 it is no faster, newer chips may gain. Off, the image matches mflux’s.")
            }
        }
        if family.showsPreview {
            Toggle(isOn: $settings.livePreview) {
                Text("Live preview")
                Text("Shows the image as it forms, every few steps, so a wrong one can be stopped early. Costs a few percent of the time.")
            }
        }
        if app.backend.loadedModelPath != nil {
            LabeledContent {
                Button("Free Memory") { app.freeMemory() }
                    .disabled(app.activeJob != nil)
            } label: {
                Text("Model loaded")
                Text("It stays in memory so the next image starts right away.")
            }
        }
    }
}

// MARK: - Generate

/// Above the progress of a generation an agent asked for: who, what and with which model, since the
/// controls around it are the user's own and say nothing of it. A click shows it with its settings
/// in the controls, as one on its tile in the strip does.
private struct AgentJobRow: View {
    @Environment(AppModel.self) private var app
    @Environment(\.undoManager) private var undoManager
    let job: GenerationJob
    let agent: String

    /// The agent's jobs waiting behind this one.
    private var queued: Int { app.pendingJobs.count { $0 !== job && $0.agent != nil } }

    private var what: String {
        let family = job.model.family
        if family.isUpscaler { return "is upscaling a picture" }
        switch family.media {
        case .image: return "is generating an image"
        case .video: return "is generating a video"
        case .model3D: return "is generating a 3D object"
        case .audio: return family.isSong ? "is generating a song" : "is generating a sound"
        }
    }

    var body: some View {
        Button { app.select(job, undoManager: undoManager) } label: {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Image(systemName: "point.3.connected.trianglepath.dotted")
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(agent) \(what)")
                        .fontWeight(.medium)
                        .fixedSize(horizontal: false, vertical: true)
                    Text([job.model.shortName, queued > 0 ? "\(queued) more waiting" : "", job.request.prompt]
                        .filter { !$0.isEmpty }.joined(separator: " · "))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                Spacer(minLength: 0)
                Image(systemName: "chevron.right")
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
            }
            .font(.caption)
            .padding(.horizontal, 10)
            .padding(.vertical, 7)
            .background(Color.active.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help("Asked by \(agent) through MCP. Click to see its prompt, model and settings here.")
    }
}

/// The model and the main action, under the settings, on a darker tray. The action adapts to what
/// is missing: engine, model, then generation, with how long that should take.
private struct GenerateBar: View {
    @Environment(AppModel.self) private var app
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        VStack(spacing: 10) {
            ModelSelection()
                .padding(.bottom, 4)

            if let job = app.activeJob {
                if let agent = job.agent { AgentJobRow(job: job, agent: agent) }
                HStack(spacing: 10) {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text(job.statusLabel)
                            Spacer()
                            TimeLeft(job: job)
                                .foregroundStyle(.secondary)
                        }
                        .font(.caption.monospacedDigit())
                        // Twice a second: an upscale's bar follows the time.
                        TimelineView(.periodic(from: .now, by: 0.5)) { context in
                            if let fraction = job.fraction(at: context.date) {
                                ProgressView(value: fraction)
                            } else {
                                ProgressView().progressViewStyle(.linear)
                            }
                        }
                    }
                    Button {
                        app.cancel(job)
                    } label: {
                        Image(systemName: job.isCancelling ? "xmark.octagon.fill" : "stop.fill")
                    }
                    .help(job.isCancelling ? "Force stop (the model will be reloaded)" : "Stop (⌘.)")
                }
            }

            primaryButton
                .buttonStyle(.primaryAction)

            if let caption {
                Text(caption)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
            }
        }
        .padding(14)
        // Darker than the settings it follows: the model and the button are a tray of their own.
        .background {
            Rectangle()
                .fill(.bar)
                .overlay(Color.black.opacity(colorScheme == .dark ? 0.32 : 0.07))
        }
        .overlay(alignment: .top) { Divider() }
    }

    @ViewBuilder
    private var primaryButton: some View {
        let model = app.selectedModel
        switch app.blocker {
        case .modelNotDownloaded:
            let size = model?.sizeBytes.map { " · \(Format.bytes($0))" } ?? ""
            // Nothing to generate yet: a prompt, or for an upscaler its picture.
            let isEmpty = model?.family.isUpscaler == true ? !app.hasReferenceImage : app.settings.trimmedPrompt.isEmpty
            if isEmpty {
                wideButton("Download Model\(size)", systemImage: "arrow.down.circle") {
                    if let model { app.download(model) }
                }
                .disabled(model?.repo == nil)
            } else {
                wideButton(app.isBusy ? "Download and Queue\(size)" : "Download and Generate\(size)",
                           systemImage: "arrow.down.circle") { app.downloadAndGenerate() }
                    .disabled(model?.repo == nil)
            }
        case .modelDownloading:
            let percent = model.flatMap { app.downloads.active[$0.id]?.fraction }.map { " · \(Int($0 * 100))%" } ?? ""
            wideButton("Downloading\(percent)", systemImage: "arrow.down.circle") {}
                .disabled(true)
        case .qualityNotDownloaded:
            let size = model?.qualitySizeBytes.map { " · \(Format.bytes($0))" } ?? ""
            wideButton(app.settings.trimmedPrompt.isEmpty ? "Download for Quality\(size)" : "Download and Generate\(size)",
                       systemImage: "arrow.down.circle") { app.downloadQuality() }
        case .qualityDownloading:
            let percent = model.flatMap { app.downloads.qualityProgress($0)?.fraction }.map { " · \(Int($0 * 100))%" } ?? ""
            wideButton("Downloading\(percent)", systemImage: "arrow.down.circle") {}
                .disabled(true)
        case .durationFileMissing:
            // The model's own download: what is there already stays, only the missing file is fetched.
            wideButton("\(app.settings.trimmedPrompt.isEmpty ? "Download" : "Download and Generate") · \(Format.bytes(ModelFamily.durationFileBytes))",
                       systemImage: "arrow.down.circle") { app.downloadAndGenerate() }
                .disabled(model?.repo == nil)
        case .noModel, .missingReference, .emptyPrompt, .emptyLyrics, .upscaleTooLarge, .notEnoughMemory, .loraMissing, .loraMismatch,
             .drawThingsLoRA, .appNotRunning, .writingPrompt, .describingPicture:
            wideButton(generateTitle, systemImage: generateSymbol, note: note) {}
                .disabled(true)
        case nil:
            wideButton(generateTitle, systemImage: generateSymbol, note: note) { app.generate() }
                .help((app.isBusy
                       ? "Queue these settings: they start when the ones ahead are done (⌘↩)."
                       : "Generate (⌘↩).") + (estimateSource.map { " " + $0 } ?? ""))
        }
    }

    /// "~4 min · ⌘↩": how long the button's work should take, then its shortcut.
    private var note: String {
        [estimate.map { Format.estimate($0.seconds) }, "⌘↩"].compactMap(\.self).joined(separator: " · ")
    }

    private var estimateSource: String? {
        guard let estimate else { return nil }
        return estimate.isFromHistory
            ? "The time is judged from this Mac’s earlier generations with this model."
            : "The time is a first guess, from this model’s speed on an M1 Max; it follows this Mac once it has used the model."
    }

    /// With the settings as they are now, for all the images or clips the button would queue.
    private var estimate: TimeEstimate.Result? {
        // Draw Things' times are its own.
        guard let model = app.selectedModel, model.family.runsInEngine else { return nil }
        let settings = app.settings
        // An image that starts from the picture skips its first steps, and reads it only once.
        let strength = model.family.takesReferenceImage ? settings.imageStrength(for: model.family) : nil
        return TimeEstimate.estimate(
            model: model,
            size: settings.size(for: model.family),
            steps: GenerationRequest.denoisingSteps(
                min(max(settings.steps, model.stepRange(quality: settings.fullPipeline(for: model)).lowerBound),
                    model.stepRange(quality: settings.fullPipeline(for: model)).upperBound),
                imageStrength: strength),
            guidance: settings.guidance,
            frames: model.family.media == .video ? settings.videoFrames : nil,
            references: strength == nil ? settings.referenceImages(for: model.family) : [],
            lastFrame: model.family.takesLastFrame && settings.lastFrameImage != nil,
            lowMemory: settings.lowMemory,
            halfPrecision: model.family.supportsHalfPrecision && settings.halfPrecision,
            quality: settings.fullPipeline(for: model),
            gaussians: model.family.media == .model3D ? settings.gaussians : nil,
            songSeconds: model.family.isSong ? settings.songSeconds : model.family.media == .audio ? settings.soundSeconds : nil,
            count: settings.batchCount,
            // A model the queue is using will be in memory by then.
            isLoaded: app.isLoaded(model) || (app.queue.last ?? app.activeJob)?.model.id == model.id,
            history: app.history.items,
            models: app.models
        )
    }

    /// Prompt, model and settings are captured now, so the user can keep editing while it waits.
    private var generateTitle: String {
        let count = app.settings.batchCount
        if app.isBusy { return count > 1 ? "Add \(count) to Queue" : "Add to Queue" }
        if app.selectedModel?.family.isUpscaler == true { return count > 1 ? "Upscale \(count) Times" : "Upscale" }
        let things = switch app.selectedModel?.family.media {
        case .video: "Clips"
        case .audio: app.selectedModel?.family.isSong == true ? "Songs" : "Sounds"
        default: "Images"
        }
        return count > 1 ? "Generate \(count) \(things)" : "Generate"
    }

    private var generateSymbol: String {
        app.isBusy ? "text.badge.plus" : "sparkles"
    }

    private var caption: String? {
        switch app.blocker {
        case .modelNotDownloaded: "Models download once and stay on this Mac."
        case .qualityNotDownloaded: "Quality runs the full model, whose transformer downloads once."
        case .missingReference where app.selectedModel?.family.isUpscaler == true: "Add the picture to upscale."
        case .some(let blocker): blocker.hint
        case nil:
            switch app.pendingJobs.count {
            case 0: nil
            case 1: "Starts when the one in progress is done"
            case let ahead: "Starts after the \(ahead) ahead of it in the queue"
            }
        }
    }

    /// `note` follows the title, lighter, e.g. "Generate (~4 min · ⌘↩)".
    private func wideButton(
        _ title: String,
        systemImage: String,
        note: String? = nil,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Label {
                if let note {
                    Text("\(title) \(Text(verbatim: "(\(note))").fontWeight(.regular).foregroundStyle(.secondary))")
                        .accessibilityLabel(title)
                } else {
                    Text(title)
                }
            } icon: {
                Image(systemName: systemImage)
            }
            .font(.headline)
            .frame(maxWidth: .infinity)
        }
    }
}
