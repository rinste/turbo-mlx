import SwiftUI
import UniformTypeIdentifiers

/// Film strip of past images and clips, by date (the newest on the right) or in the order the user
/// dragged them into, then the running and queued jobs; a "+" that sets up the next one stays at its
/// right end, however far the strip is scrolled. A click shows an item or a job and puts its settings
/// on the left.
struct HistoryStrip: View {
    @Environment(AppModel.self) private var app
    @State private var confirmsClear = false
    /// At the end, where the newest are, until the user scrolls away.
    @State private var position = ScrollPosition(edge: .trailing)
    /// What moves the "+" in line with the thumbnails: a scroll bar that is always shown takes room
    /// under the row, which then centers them in less than their height and padding, a little higher.
    @State private var rowOffset: CGFloat = 0

    private let thumbnailHeight: CGFloat = 92
    private let rowPadding: CGFloat = 10
    /// A thumbnail with the number under it.
    private var tileHeight: CGFloat { thumbnailHeight + NumberBadge.space }
    /// What a scroll bar that is always shown (System Settings › Appearance, or a mouse) takes under
    /// the row: the strip grows by it, or it would cover the numbers.
    @State private var scrollBarHeight = Self.currentScrollBarHeight

    private static var currentScrollBarHeight: CGFloat {
        NSScroller.preferredScrollerStyle == .legacy ? NSScroller.scrollerWidth(for: .regular, scrollerStyle: .legacy) : 0
    }

    var body: some View {
        @Bindable var app = app
        let arranged = app.arrangedHistory
        let filter = app.historyFilter
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 6) {
                Text("History").font(.headline)
                Text(filter.isActive ? "\(arranged.count) of \(app.history.items.count)" : "\(app.history.items.count)")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                Menu {
                    Picker("Order", selection: $app.historyOrder) {
                        ForEach(HistoryOrder.allCases) { order in
                            Text(order.title).tag(order)
                        }
                    }
                    .pickerStyle(.inline)
                    .labelsHidden()
                } label: {
                    Label(app.historyOrder.title, systemImage: "arrow.up.arrow.down")
                        .font(.caption)
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
                .padding(.leading, 6)
                .help("By date, the newest on the right, or in your own order: drag the images and clips where you want them")
                Spacer()
                // Still there once a filtered history is emptied, so the filter can be turned off. On
                // the right, so they stay put while the count beside History changes with the filter.
                if !app.history.items.isEmpty || filter.isActive {
                    SearchField(text: $app.historyFilter.search, prompt: "Search",
                                help: "Find items by their prompt, negative prompt, lyrics, LoRA or model, or by their number, as #3. Escape clears it.")
                        .frame(width: 160)
                    Toggle(isOn: $app.historyFilter.favoritesOnly) {
                        Label("Favorites Only", systemImage: filter.favoritesOnly ? "star.fill" : "star")
                            .foregroundStyle(filter.favoritesOnly ? AnyShapeStyle(Color.yellow) : AnyShapeStyle(.secondary))
                    }
                    .toggleStyle(.button)
                    .buttonStyle(.borderless)
                    .labelStyle(.iconOnly)
                    .help(filter.favoritesOnly ? "Show the whole history" : "Show only your favorites")
                    .padding(.trailing, 6)
                }
                Menu {
                    Button("Show Folder in Finder") {
                        NSWorkspace.shared.open(HistoryStore.directory)
                    }
                    Button("Clear Queue") { app.cancelAll() }
                        .disabled(!app.isBusy)
                    Divider()
                    Button("Clear History…", role: .destructive) { confirmsClear = true }
                        .disabled(app.clearableHistory.isEmpty)
                } label: {
                    Image(systemName: "ellipsis.circle")
                }
                .menuStyle(.borderlessButton)
                .menuIndicator(.hidden)
                .fixedSize()
            }
            .padding(.horizontal, 14)
            .padding(.top, 8)
            .padding(.bottom, 4)

            let isEmpty = app.history.items.isEmpty && app.pendingJobs.isEmpty
            // The "+" outside the scroll view, so it is always there: back to the next generation
            // from anywhere in the history in one click, the strip staying where it was scrolled.
            HStack(alignment: .top, spacing: 8) {
                ScrollViewReader { proxy in
                    ScrollView(.horizontal) {
                        LazyHStack(spacing: 8) {
                            // The running job next to the images it will join, then the queue. One
                            // list for all: a job and the item it becomes have the same id, and in
                            // two lists the lazy stack kept the job's tile once it was done.
                            ForEach(arranged.map(StripEntry.item) + app.pendingJobs.map(StripEntry.job)) { entry in
                                StripTile(entry: entry, height: thumbnailHeight)
                                    .id(entry.id)
                            }
                            if arranged.isEmpty, filter.isActive, !app.history.items.isEmpty {
                                Text(filter.search.isEmpty ? "No favorites yet: click the star under an item, or press ⌘D."
                                     : filter.favoritesOnly ? "None of your favorites match “\(filter.search)”."
                                     : "Nothing in the history matches “\(filter.search)”.")
                                    .font(.callout)
                                    .foregroundStyle(.tertiary)
                                    .lineLimit(1)
                                    .frame(height: tileHeight)
                            }
                            if isEmpty {
                                Text("Generated images will appear here.")
                                    .font(.callout)
                                    .foregroundStyle(.tertiary)
                                    .frame(height: tileHeight)
                            }
                        }
                        .padding(.leading, 14)
                        .padding(.trailing, isEmpty ? 14 : 0)
                        .padding(.vertical, rowPadding)
                        // Only the vertical, which scrolling leaves alone.
                        .onGeometryChange(for: CGFloat.self) { proxy in
                            let row = proxy.frame(in: .named("HistoryStrip"))
                            return row.minY + (row.height - tileHeight) / 2 - rowPadding
                        } action: {
                            rowOffset = $0
                        }
                    }
                    .scrollIndicators(.automatic)
                    .scrollPosition($position)
                    .onChange(of: app.displayedItem?.id ?? app.displayedJob?.id) { _, id in
                        guard let id else { return }
                        withAnimation(.snappy) { proxy.scrollTo(id, anchor: .center) }
                    }
                    // A new job: back to the end, where it is. Not after a deletion, which leaves the
                    // strip where it was.
                    .onChange(of: app.history.items.count + app.pendingJobs.count) { old, new in
                        guard new > old else { return }
                        withAnimation(.snappy) { position.scrollTo(edge: .trailing) }
                    }
                    // A new search, or Favorites Only: to the item on show if the strip has it (so it is
                    // in view among the others once the search is cleared), to the newest otherwise.
                    .onChange(of: filter) {
                        if let id = app.displayedItem?.id, app.arrangedHistory.contains(where: { $0.id == id }) {
                            proxy.scrollTo(id, anchor: .center)
                        } else {
                            position.scrollTo(edge: .trailing)
                        }
                    }
                }
                if !isEmpty {
                    NewTile(height: thumbnailHeight)
                        .padding(.bottom, NumberBadge.space)
                        .padding(.trailing, 14)
                        .padding(.vertical, rowPadding)
                        .offset(y: rowOffset)
                }
            }
            .coordinateSpace(.named("HistoryStrip"))
        }
        .frame(height: tileHeight + 52 + scrollBarHeight)
        .onReceive(NotificationCenter.default.publisher(for: NSScroller.preferredScrollerStyleDidChangeNotification)) { _ in
            scrollBarHeight = Self.currentScrollBarHeight
        }
        .background(.background)
        .clearHistoryDialog(isPresented: $confirmsClear)
    }
}

extension View {
    /// Asks before Clear History, from the strip and from Settings › History.
    func clearHistoryDialog(isPresented: Binding<Bool>) -> some View {
        modifier(ClearHistoryDialog(isPresented: isPresented))
    }
}

private struct ClearHistoryDialog: ViewModifier {
    @Environment(AppModel.self) private var app
    @Binding var isPresented: Bool

    func body(content: Content) -> some View {
        let count = app.clearableHistory.count
        let keeps = app.history.items.count > count
        content.confirmationDialog("Clear the history?", isPresented: $isPresented) {
            Button("Move \(count) \(count == 1 ? "Item" : "Items") to the Trash", role: .destructive) { app.clearHistory() }
        } message: {
            Text((keeps ? "Your favorites stay in the history. " : "") + "What goes to the Trash can still be recovered from Finder.")
        }
    }
}

/// AppKit's search field, small: SwiftUI has one only in a toolbar. Its magnifying glass, the button
/// that clears it, and Escape, which clears it too.
private struct SearchField: NSViewRepresentable {
    @Binding var text: String
    let prompt: String
    let help: String

    func makeCoordinator() -> Coordinator { Coordinator(text: $text) }

    func makeNSView(context: Context) -> NSSearchField {
        let field = NSSearchField()
        field.controlSize = .small
        field.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
        field.placeholderString = prompt
        field.setAccessibilityLabel(prompt)
        field.delegate = context.coordinator
        field.target = context.coordinator
        field.action = #selector(Coordinator.search)
        return field
    }

    func updateNSView(_ field: NSSearchField, context: Context) {
        context.coordinator.text = $text
        if field.stringValue != text { field.stringValue = text }
        field.toolTip = help
    }

    /// Every key filters at once, and so do Escape and the clear button: the field tells of each
    /// change as it happens, where its action comes a moment later and an update of the strip in
    /// between would put the older text back. The action is for VoiceOver: pressed by it, the clear
    /// button of a field without the keyboard tells in no other way.
    final class Coordinator: NSObject, NSSearchFieldDelegate {
        var text: Binding<String>

        init(text: Binding<String>) {
            self.text = text
        }

        func controlTextDidChange(_ notification: Notification) {
            guard let field = notification.object as? NSSearchField else { return }
            search(field)
        }

        @objc func search(_ field: NSSearchField) {
            if text.wrappedValue != field.stringValue { text.wrappedValue = field.stringValue }
        }
    }
}

/// At the strip's right end: the next generation, set up with its settings on the left and its frame
/// on the right, for Generate to start.
private struct NewTile: View {
    @Environment(AppModel.self) private var app
    @Environment(\.undoManager) private var undoManager
    let height: CGFloat
    @State private var isHovered = false

    var body: some View {
        let isSelected = app.showsDraft
        Button { app.startDraft(undoManager: undoManager) } label: {
            RoundedRectangle(cornerRadius: 6)
                .fill(isHovered || isSelected ? AnyShapeStyle(.quaternary) : AnyShapeStyle(.clear))
                .overlay {
                    if isSelected {
                        RoundedRectangle(cornerRadius: 6).strokeBorder(Color.active, lineWidth: 3)
                    } else {
                        RoundedRectangle(cornerRadius: 6)
                            .strokeBorder(.tertiary, style: StrokeStyle(lineWidth: 1, dash: [4, 4]))
                    }
                }
                .overlay {
                    Image(systemName: "plus")
                        .font(.title2.weight(.medium))
                        .foregroundStyle(.secondary)
                }
                .frame(width: height * 0.7, height: height)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { isHovered = $0 }
        .help("New: the last one’s settings on the left, ready to change and generate")
        .accessibilityLabel("New")
    }
}

/// What the strip shows: an item of the history, or a job that will be one, with the same id.
private enum StripEntry: Identifiable {
    case item(HistoryItem)
    case job(GenerationJob)

    var id: UUID {
        switch self {
        case .item(let item): item.id
        case .job(let job): job.id
        }
    }
}

private struct StripTile: View {
    @Environment(AppModel.self) private var app
    let entry: StripEntry
    let height: CGFloat

    var body: some View {
        switch entry {
        case .item(let item): HistoryThumbnail(item: item, height: height, isSelected: app.isSelected(item))
        case .job(let job): JobThumbnail(job: job, height: height, isSelected: app.isSelected(job))
        }
    }
}

/// An item's number under its thumbnail, beside its star: how the user names it to an agent
/// ("image 3"). It stays the item's whatever the order of the strip (`HistoryStore.numbers`).
private struct NumberBadge: View {
    /// What it takes under a thumbnail, the gap above it included.
    static let space: CGFloat = 20

    let number: Int
    let isSelected: Bool

    var body: some View {
        Text(verbatim: "\(number)")
            .font(.caption2.weight(isSelected ? .semibold : .regular).monospacedDigit())
            .foregroundStyle(isSelected ? AnyShapeStyle(.background) : AnyShapeStyle(.secondary))
            .padding(.horizontal, 6)
            .frame(minWidth: 18, minHeight: 15, maxHeight: 15)
            .background(isSelected ? AnyShapeStyle(Color.active) : AnyShapeStyle(.quaternary), in: Capsule())
            .accessibilityLabel("Number \(number)")
    }
}

/// An item's star, on the left of its number: a click makes it a favorite, yellow from then on, or
/// takes it off. Under the pointer it fills, faintly, to show that it can be clicked.
private struct FavoriteButton: View {
    @Environment(AppModel.self) private var app
    let item: HistoryItem
    @State private var isHovered = false

    var body: some View {
        Button { app.toggleFavorite(item) } label: {
            Image(systemName: item.isFavorite || isHovered ? "star.fill" : "star")
                .font(.caption)
                .foregroundStyle(item.isFavorite ? AnyShapeStyle(Color.yellow) : AnyShapeStyle(.secondary.opacity(isHovered ? 0.7 : 1)))
                // Room around it, easier to click.
                .padding(4)
                .contentShape(Rectangle())
        }
        .buttonStyle(.borderless)
        .onHover { isHovered = $0 }
        .frame(height: 15)
        .help(item.isFavorite ? "Remove the \(item.noun) from your favorites (⌘D)" : "Add the \(item.noun) to your favorites (⌘D)")
        .accessibilityLabel(item.isFavorite ? "Remove from Favorites" : "Add to Favorites")
    }
}

private func thumbnailWidth(for size: PixelSize, height: CGFloat) -> CGFloat {
    // A 3D object has no size: its still is square.
    guard size.width > 0, size.height > 0 else { return height }
    let ratio = CGFloat(size.width) / CGFloat(max(size.height, 1))
    return min(max(height * ratio, height * 0.56), height * 1.78)
}

private struct HistoryThumbnail: View {
    @Environment(AppModel.self) private var app
    @Environment(\.undoManager) private var undoManager
    let item: HistoryItem
    let height: CGFloat
    let isSelected: Bool

    var body: some View {
        let url = app.url(for: item)
        let number = app.history.number(of: item)
        VStack(spacing: 0) {
            FileImage(url: app.posterURL(for: item), maxPixelSize: 320)
                .aspectRatio(contentMode: .fill)
                .frame(width: thumbnailWidth(for: item.size, height: height), height: height)
                .background {
                    if item.request.transparentBackground { Checkerboard(squareSize: 6) }
                }
                .overlay(alignment: .bottomLeading) {
                    if item.kind == .video || item.kind == .audio {
                        Image(systemName: item.isSoundEffect ? "waveform" : item.kind == .audio ? "music.note" : "play.fill")
                            .font(.caption2)
                            .padding(4)
                            .background(.black.opacity(0.5), in: Circle())
                            .foregroundStyle(.white)
                            .padding(5)
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: 6))
                .overlay {
                    RoundedRectangle(cornerRadius: 6)
                        .strokeBorder(isSelected ? Color.active : Color.primary.opacity(0.1), lineWidth: isSelected ? 3 : 1)
                }
            HStack(spacing: 1) {
                FavoriteButton(item: item)
                if let number { NumberBadge(number: number, isSelected: isSelected) }
            }
            .frame(height: NumberBadge.space, alignment: .bottom)
        }
        .contentShape(Rectangle())
        .onTapGesture { app.select(item, undoManager: undoManager) }
        .onHover { inside in
            // While the button is down the item under the pointer is the one being dragged:
            // leaving it, or passing over the others, must not change which one moves.
            guard NSEvent.pressedMouseButtons & 1 == 0 else { return }
            if inside {
                app.pointedHistoryItem = item.id
            } else if app.pointedHistoryItem == item.id {
                app.pointedHistoryItem = nil
            }
        }
        // The file, for Finder, other apps and the reference image; and the item itself, which
        // only this strip reads, to move it.
        .onDrag {
            app.pointedHistoryItem = item.id
            let provider = NSItemProvider(contentsOf: url) ?? NSItemProvider()
            provider.registerDataRepresentation(for: .historyItem, visibility: .all) { completion in
                completion(Data(item.id.uuidString.utf8), nil)
                return nil
            }
            return provider
        }
        .onDrop(of: [.historyItem], delegate: HistoryMoveDelegate(target: item.id, app: app))
        .contextMenu { HistoryItemMenu(item: item) }
        .help(number.map { "\($0) · \(item.caption)" } ?? item.caption)
    }
}

/// Moves the dragged item into place as it passes over the others, so the strip shows where it
/// will land. While the drag lasts, its data cannot be read (`itemProviders` is only valid in
/// `performDrop`), and SwiftUI does not run `onDrag` again for a view dragged before: the item under
/// the pointer when the button went down names it (the tiles ignore hover while it is down: leaving
/// the dragged tile used to clear it, and the item stopped after a place or two). Should hover say
/// nothing, the drop moves the item, read from its `UTType.historyItem` data.
private struct HistoryMoveDelegate: DropDelegate {
    let target: HistoryItem.ID
    let app: AppModel

    func validateDrop(info: DropInfo) -> Bool {
        info.hasItemsConforming(to: [.historyItem])
    }

    func dropEntered(info: DropInfo) {
        guard let dragged = app.pointedHistoryItem else { return }
        move(dragged, to: target, app: app)
    }

    func dropUpdated(info: DropInfo) -> DropProposal? {
        DropProposal(operation: .move)
    }

    func performDrop(info: DropInfo) -> Bool {
        guard let provider = info.itemProviders(for: [.historyItem]).first else { return false }
        let (target, app) = (target, app)
        _ = provider.loadDataRepresentation(for: .historyItem) { data, _ in
            guard let data, let dragged = UUID(uuidString: String(decoding: data, as: UTF8.self)) else { return }
            Task { @MainActor in
                // Already in place if it moved along the way.
                guard dragged != app.pointedHistoryItem else { return }
                move(dragged, to: target, app: app)
            }
        }
        return true
    }

    @MainActor
    private func move(_ dragged: HistoryItem.ID, to target: HistoryItem.ID, app: AppModel) {
        guard dragged != target else { return }
        withAnimation(.snappy) { app.moveHistoryItem(dragged, to: target) }
    }
}

/// A button, as the "+" is: a tap gesture would miss the click that brings the window forward.
private struct JobThumbnail: View {
    @Environment(AppModel.self) private var app
    @Environment(\.undoManager) private var undoManager
    let job: GenerationJob
    let height: CGFloat
    let isSelected: Bool

    var body: some View {
        Button { app.select(job, undoManager: undoManager) } label: {
            RoundedRectangle(cornerRadius: 6)
                .fill(.quaternary.opacity(0.6))
                .overlay {
                    if isSelected {
                        RoundedRectangle(cornerRadius: 6).strokeBorder(Color.active, lineWidth: 3)
                    } else {
                        RoundedRectangle(cornerRadius: 6)
                            .strokeBorder(.tertiary, style: StrokeStyle(lineWidth: 1, dash: [4, 4]))
                    }
                }
                .overlay {
                    VStack(spacing: 6) {
                        if job.phase == .queued {
                            Image(systemName: "clock")
                                .foregroundStyle(.secondary)
                            Text("Queued").font(.caption2).foregroundStyle(.secondary)
                        } else if job.model.family.isUpscaler {
                            // One step: the ring follows the time instead, as the job's bar does.
                            TimelineView(.periodic(from: .now, by: 0.5)) { context in
                                if let fraction = job.fraction(at: context.date) {
                                    ProgressView(value: fraction)
                                        .progressViewStyle(.circular)
                                        .controlSize(.small)
                                } else {
                                    ProgressView().controlSize(.small)
                                }
                            }
                            Text("Upscale").font(.caption2).foregroundStyle(.secondary)
                        } else if let fraction = job.fraction {
                            ProgressView(value: fraction)
                                .progressViewStyle(.circular)
                                .controlSize(.small)
                            Text("\(job.step)/\(job.totalSteps)")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                        } else {
                            ProgressView().controlSize(.small)
                        }
                    }
                }
                .frame(width: thumbnailWidth(for: job.request.size, height: height), height: height)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        // Its number comes with its file.
        .padding(.bottom, NumberBadge.space)
        .contextMenu {
            Button(job.phase == .queued ? "Remove from Queue" : "Stop") { app.cancel(job) }
        }
        .help(job.request.caption)
        .accessibilityLabel(job.statusLabel)
    }
}
