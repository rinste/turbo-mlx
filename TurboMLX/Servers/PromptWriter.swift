import AppKit
import ImageIO
import Observation
import UniformTypeIdentifiers

/// Writes the prompt with one of LM Studio's language models: what the blocks say is the idea, the
/// model writes the prompt the selected model should get for it, and the reply takes the blocks'
/// place as it is written, as one block. ⌘Z brings the blocks back.
@Observable
final class PromptWriter {
    private(set) var isWriting = false
    @ObservationIgnored private var task: Task<Void, Never>?
    /// The block the reply is written into, once it has begun, and the blocks it replaced.
    @ObservationIgnored private var writing: (block: PromptBlock.ID, replaced: [PromptBlock])?
    /// The reply so far, and when the block last showed it.
    @ObservationIgnored private var latest = ""
    @ObservationIgnored private var shownAt = Date.distantPast

    /// The language model chosen to write, by LM Studio's key for it.
    var modelKey: String? = UserDefaults.standard.string(forKey: "lmStudio.writer") {
        didSet { UserDefaults.standard.set(modelKey, forKey: "lmStudio.writer") }
    }

    /// The model that writes: the one chosen while LM Studio still has it, else one already in its
    /// memory, else its first.
    var writer: ServerTextModel? {
        let models = LocalAppCatalog.shared.textModels
        return models.first { $0.key == modelKey } ?? models.first { $0.loaded == true } ?? models.first
    }

    func write(in app: AppModel, undoManager: UndoManager?) {
        guard !isWriting, let target = app.selectedModel, !app.settings.trimmedPrompt.isEmpty else { return }
        let idea = app.settings.trimmedPrompt
        let before = app.settings.blocks
        let references = app.settings.referenceImages(for: target.family)
        let starts = app.settings.startsFromImage(for: target.family)
        isWriting = true
        writing = nil
        latest = ""
        task = Task {
            var failure: String?
            do {
                latest = try await request(idea: idea, for: target, references: references, starts: starts) { [weak self] partial in
                    self?.show(partial, in: app, replacing: before)
                }
            } catch is CancellationError {
            } catch let error as URLError where error.code == .cancelled {
            } catch {
                failure = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
            }
            // The reply, while it is still the prompt, as one step of Undo from the blocks it replaced.
            if let (id, replaced) = writing, app.settings.blocks.count == 1, app.settings.blocks[0].id == id {
                var block = app.settings.blocks[0]
                block.text = latest.trimmingCharacters(in: .whitespacesAndNewlines)
                if block.text.isEmpty {
                    app.settings.blocks = replaced
                } else {
                    app.commitPrompt([block], replacing: replaced, actionName: "Write Prompt", undoManager: undoManager)
                }
            }
            writing = nil
            isWriting = false
            task = nil
            if let failure { app.alert = AppAlert(title: "LM Studio didn’t write the prompt", message: failure) }
        }
    }

    /// Stops the writing: what was written so far stays, ⌘Z bringing the blocks back.
    func stop() {
        task?.cancel()
    }

    /// The reply so far, in the one block that takes the blocks' place at its first words, ten times a
    /// second at most (each change of the settings is saved). Controls replaced meanwhile (an item of
    /// the history clicked) are not written into: the writing stops.
    private func show(_ text: String, in app: AppModel, replacing before: [PromptBlock]) {
        latest = text
        if writing == nil {
            guard app.settings.blocks == before else { return stop() }
            let block = PromptBlock(name: "")
            app.settings.blocks = [block]
            writing = (block.id, before)
        } else if Date().timeIntervalSince(shownAt) < 0.1 {
            return
        }
        guard let id = writing?.block, let index = app.settings.blocks.firstIndex(where: { $0.id == id }) else { return stop() }
        app.settings.blocks[index].text = text
        shownAt = Date()
    }

    // MARK: The request

    private func request(idea: String, for target: ModelDescriptor, references: [String], starts: Bool,
                         onDelta: @escaping @MainActor (String) -> Void) async throws -> String {
        let apps = LocalAppCatalog.shared
        let app = LocalApp.lmStudio
        let address = apps.address(of: app)
        guard let base = apps.base(of: app) else { throw DrawThingsRefusal(message: "LM Studio’s address in Settings › Apps is not one: \(address)") }
        guard await apps.reaches(app) else { throw DrawThingsRefusal(message: app.unreachable(at: address)) }
        guard let model = writer else {
            throw DrawThingsRefusal(message: "LM Studio has no language model. Download one in LM Studio, then try again.")
        }
        // The reference pictures, in their order, for a model that reads pictures.
        let pictures = model.vision == true ? references.compactMap { Self.dataURL(HistoryStore.referenceURL($0)) } : []
        return try await ChatStream.send(to: base, token: apps.secret(of: app), model: model.key,
                                         system: Self.instruction(for: target, pictures: pictures.count, starts: starts), user: idea,
                                         pictures: pictures, onDelta: onDelta)
    }

    /// What the language model is told: what the prompt is for, how such a prompt is written, and to
    /// answer with the prompt alone.
    /// `starts`: the new image grows out of the picture rather than editing it.
    static func instruction(for target: ModelDescriptor, pictures: Int, starts: Bool) -> String {
        let family = target.family
        let name = family == .drawThings ? target.name : family.displayName
        let what: String
        let how: String
        let words: Int
        switch family.media {
        case .video:
            what = "short video clips with sound"
            how = "Describe what happens over the clip, in order: the subject’s actions and movements, the camera’s movement, the setting and its light, then the sounds, and any speech in quotation marks. One paragraph, in the present tense."
            words = 180
        case .audio where family.isSong:
            what = "songs from a description of the music and their lyrics, written apart"
            how = "Describe the music only, not the lyrics: the genre, the mood, the tempo, the instruments, the voice and the production, in one short paragraph."
            words = 60
        case .audio:
            what = "sound effects and ambiences, without music or speech"
            how = "Describe the sound itself: what makes it, how it changes over time, and the space it is heard in. No music, no speech."
            words = 50
        default:
            what = "images"
            how = "Describe the subject, the setting, the composition, the light, the colours and the style in concrete visual terms, in flowing sentences, the most important first. Words that must appear in the picture go in double quotation marks, exactly as the user wrote them."
            words = 120
        }
        var text = "You write prompts for \(name), an AI model that makes \(what). The user gives an idea, perhaps a few words, perhaps a draft; write the prompt the model should get for it. \(how) Keep everything the user asked for and invent nothing that contradicts it; if the user’s text is already a detailed prompt, improve it without changing its meaning."
        if pictures > 0, starts {
            text += " The new image grows out of the attached picture, keeping its layout and colours: describe the whole new image as it should look, what stays from the picture included, not the changes."
        } else if pictures > 1 {
            text += " The \(pictures) attached pictures are those the model starts from, in their order: call them “the first picture”, “the second picture” and so on, and write what to take from each, what to change and what stays as it is."
        } else if pictures == 1 {
            text += " The attached picture is the one the model starts from: when the user asks to change it, write what to change and say what stays as it is."
        }
        text += " Write the prompt in English, whatever language the user writes in, except for words meant to appear in the picture or to be sung. At most about \(words) words. Respond with only the prompt: no preamble, heading, explanation, list, quotation marks around it, label or Markdown."
        return text
    }

    // MARK: Describe Image

    /// What a model that reads pictures is asked for with one, after the engine's own instruction for Qwen2.5-VL
    /// (`Qwen25VLDescriber.instruction`).
    private static let describeInstruction = "Write a prompt for a text-to-image model that would re-create this picture: one paragraph of at most about 150 words that starts with the kind of picture and its main subject, then describes the setting, the composition, the lighting and the colors. If the picture contains text, copy it exactly as written, in double quotes. Write only the prompt, in English: no preamble, heading, list, label or Markdown, and do not start it with “The picture” or “The image”."

    /// A prompt that describes `picture`, by `model` of LM Studio's, `onDelta` getting it as it is written.
    static func describe(_ picture: URL, with model: ServerTextModel, onDelta: @escaping @MainActor (String) -> Void) async throws -> String {
        let apps = LocalAppCatalog.shared
        guard let base = apps.base(of: .lmStudio) else {
            throw DrawThingsRefusal(message: "LM Studio’s address in Settings › Apps is not one: \(apps.address(of: .lmStudio))")
        }
        guard let data = dataURL(picture) else {
            throw DrawThingsRefusal(message: "Couldn’t read the picture \(picture.lastPathComponent).")
        }
        return try await ChatStream.send(to: base, token: apps.secret(of: .lmStudio), model: model.key, system: nil,
                                         user: describeInstruction, pictures: [data], onDelta: onDelta)
    }

    /// A picture as a data URL the chat accepts: a JPEG at most 1024 pixels long.
    private static func dataURL(_ file: URL) -> String? {
        guard let source = CGImageSourceCreateWithURL(file as CFURL, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                  kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: 1024,
                  kCGImageSourceCreateThumbnailWithTransform: true,
              ] as CFDictionary)
        else { return nil }
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(destination, image, [kCGImageDestinationLossyCompressionQuality: 0.85] as CFDictionary)
        guard CGImageDestinationFinalize(destination) else { return nil }
        return "data:image/jpeg;base64," + (data as Data).base64EncodedString()
    }
}

/// A chat completion of an OpenAI-style server (LM Studio's), read as it is written.
nonisolated enum ChatStream {
    /// The reply to `user`, `onDelta` getting the text so far at each piece of the `data:` stream.
    /// What a model thinks before it answers (`<think>…</think>`) is left out. A server that answers
    /// whole instead is read whole.
    static func send(to base: URL, token: String?, model: String, system: String?, user: String, pictures: [String],
                     onDelta: @escaping @MainActor (String) -> Void) async throws -> String {
        var content: Any = user
        if !pictures.isEmpty {
            content = [["type": "text", "text": user] as [String: Any]]
                + pictures.map { ["type": "image_url", "image_url": ["url": $0]] as [String: Any] }
        }
        let messages = (system.map { [["role": "system", "content": $0] as [String: Any]] } ?? []) + [["role": "user", "content": content]]
        let body: [String: Any] = ["model": model, "stream": true, "messages": messages]
        var request = URLRequest(url: base.appending(path: "v1/chat/completions"), timeoutInterval: 3600)
        request.httpMethod = "POST"
        if let token, !token.isEmpty { request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization") }
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (bytes, response) = try await ServerHTTP.session.bytes(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        var written = "", raw = ""
        var streamed = false
        for try await line in bytes.lines {
            try Task.checkCancellation()
            let line = line.trimmingCharacters(in: .whitespaces)
            guard line.hasPrefix("data:") else {
                // Not a stream: an answer in one piece, or what went wrong.
                if !streamed { raw += line + "\n" }
                continue
            }
            let event = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
            guard event != "[DONE]", let chunk = (try? JSONSerialization.jsonObject(with: Data(event.utf8))) as? [String: Any] else { continue }
            streamed = true
            if let said = (chunk["error"] as? [String: Any])?["message"] as? String ?? chunk["error"] as? String {
                throw DrawThingsRefusal(message: said)
            }
            let delta = ((chunk["choices"] as? [[String: Any]])?.first?["delta"] as? [String: Any])?["content"]
            guard let piece = delta as? String, !piece.isEmpty else { continue }
            written += piece
            let shown = withoutThoughts(written)
            if !shown.isEmpty { await onDelta(shown) }
        }
        if streamed, (200..<300).contains(status) {
            let text = withoutThoughts(written)
            guard !text.isEmpty else { throw DrawThingsRefusal(message: "The model didn’t reply.") }
            return text
        }
        let answer = (try? JSONSerialization.jsonObject(with: Data(raw.utf8))) as? [String: Any]
        if (200..<300).contains(status),
           let message = ((answer?["choices"] as? [[String: Any]])?.first?["message"] as? [String: Any])?["content"] as? String,
           case let text = withoutThoughts(message), !text.isEmpty {
            await onDelta(text)
            return text
        }
        let said = (answer?["error"] as? [String: Any])?["message"] as? String ?? answer?["error"] as? String ?? answer?["message"] as? String
        throw DrawThingsRefusal(message: said ?? "The model didn’t reply (HTTP \(status)).")
    }

    /// A reply without what the model thought first: each `<think>…</think>`, and one still open at
    /// the end (the thought being written).
    static func withoutThoughts(_ text: String) -> String {
        var out = text
        while let open = out.range(of: "<think>") {
            if let close = out.range(of: "</think>", range: open.upperBound..<out.endIndex) {
                out.removeSubrange(open.lowerBound..<close.upperBound)
            } else {
                out.removeSubrange(open.lowerBound..<out.endIndex)
            }
        }
        return out.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
