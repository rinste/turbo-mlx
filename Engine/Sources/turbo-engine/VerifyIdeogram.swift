import Foundation
import MLX
import TurboEngineCore

/// The Ideogram 4.6 port (Engine/Fixtures/make_ideogram_fixture.py, Ideogram's PyTorch code in float32): the
/// schedules, the thirteen hidden states side by side, the positions and the rotary table, the reference
/// pictures' tokens, one forward and the whole loop, from the prompt alone, from two pictures and from one
/// edited at its own size, then the decode and the snapback.
enum VerifyIdeogram {
    static func run(fixture: URL, json: [String: Any], references: [String: MLXArray]) throws -> Bool {
        func reference(_ name: String) throws -> MLXArray {
            guard let array = references[name] else { throw Verify.VerifyError.missingReference(name) }
            return array
        }
        func picture(_ name: String) throws -> IdeogramReferences.Picture {
            let pixels = try reference(name)
            return .init(rgb: pixels.asType(.uint8).asArray(UInt8.self), width: pixels.dim(1), height: pixels.dim(0))
        }
        func rms(_ a: MLXArray, _ b: MLXArray) -> Float { sqrt(square(a.asType(.float32) - b.asType(.float32)).mean()).item(Float.self) }
        if json["pack"] != nil { return try runRecording(json: json, reference: reference, picture: picture) }
        print("loading \(fixture.path)…")
        let model = try IdeogramModel(modelPath: fixture, loadTokenizer: false)
        let transformer = try model.transformer
        // The same with the autoencoder in float32, as the reference's.
        let exact = try IdeogramModel(modelPath: fixture, loadTokenizer: false, vaePrecision: .float32)
        var ok = true

        // 1. The schedules, for several step counts and sizes.
        for entry in (json["schedules"] as? [[NSNumber]] ?? []).map({ $0.map(\.intValue) }) {
            let (steps, width, height) = (entry[0], entry[1], entry[2])
            let times = MLXArray(IdeogramSchedule(steps: steps, width: width, height: height).times)
            let wanted = try reference("times_\(steps)_\(width)x\(height)")
            let error = abs(times - wanted).max().item(Float.self)
            let pass = times.shape == wanted.shape && error < 1e-6
            print(String(format: "  %@ times %d steps, %d × %d: max |Δ| %.1e", pass ? "✓" : "✗", steps, width, height, error))
            ok = pass && ok
        }

        let (width, height) = (int(json["width"]), int(json["height"]))
        let pictures = try (0 ..< ((json["pictures"] as? [Any])?.count ?? 0)).map { try picture("picture_\($0)") }
        let noise = try reference("noise")
        let time = (json["time"] as? NSNumber)?.floatValue ?? 0.5
        let steps = int(json["steps"])
        let features = try model.encode(ids: try reference("image_ids").asType(.int32), computeType: .float32)

        // 2. Per mode, each stage on its own inputs.
        for mode in ["image", "edit"] {
            let count = try reference("\(mode)_ids").dim(1)
            // An edit's prompt is the image's without its last turn: the states before it do not change.
            let text = features[0..., 0 ..< count, 0...]
            ok = Verify.report("\(mode) features", got: text, want: try reference("\(mode)_features")) && ok
            let plan = mode == "edit" ? try IdeogramReferences.plan(pictures, width: width, height: height) : nil
            if let plan {
                let sizes = plan.canvas == (width, height) && plan.aligned == nil
                print("  \(sizes ? "✓" : "✗") edit at another size: \(plan.canvas.width) × \(plan.canvas.height)\(plan.aligned == nil ? ", as asked" : ", lined up with its picture")")
                ok = sizes && ok
                let tokens = concatenated(plan.pictures.map(model.referenceTokens), axis: 1)
                let wanted = try reference("edit_references")
                ok = Verify.report("edit references", got: concatenated(plan.pictures.map(exact.referenceTokens), axis: 1), want: wanted) && ok
                print(String(format: "  · edit references in bf16: RMS %.4f, the reference's %.4f", rms(tokens, wanted), rms(try reference("edit_references_bf16"), wanted)))
            }
            let grids = (plan?.pictures ?? []).map { ($0.height / 32, $0.width / 32) }
            let positions = IdeogramTransformer.positions(text: count, references: grids, height: height / 16, width: width / 16)
            let wantedPositions = try reference("\(mode)_positions").asType(.int32)
            let same = positions.shape == wantedPositions.shape && (positions .== wantedPositions).all().item(Bool.self)
            print("  \(same ? "✓" : "✗") \(mode) positions: \(positions.dim(0)) tokens\(same ? ", identical" : " differ")")
            ok = same && ok
            let rotary = transformer.rotary(positions: positions, dtype: .float32)
            ok = Verify.report("\(mode) cosines", got: rotary.cos[0], want: try reference("\(mode)_cos")) && ok
            ok = Verify.report("\(mode) sines", got: rotary.sin[0], want: try reference("\(mode)_sin")) && ok

            // The forward on the reference's own features and tokens.
            let context = transformer.context(
                text: try reference("\(mode)_features"), references: plan == nil ? nil : try reference("edit_references"),
                referenceGrids: grids, height: height / 16, width: width / 16)
            let velocity = transformer(noise, time: time, context: context)
            ok = Verify.report("\(mode) velocity", got: velocity, want: try reference("\(mode)_velocity")) && ok
            if mode == "image" { ok = try loras(fixture: fixture, model: model, plain: velocity) { $0(noise, time: time, context: context) } && ok }
        }

        // 3. The whole pipeline from the reference's noise, the pictures encoded here (in bf16).
        for tag in ["image", "edit", "own"] {
            let wanted = try reference("\(tag)_image")
            let given = tag == "image" ? [] : tag == "own" ? Array(pictures.prefix(1)) : pictures
            let asked = tag == "own" ? (pictures[0].width, pictures[0].height) : (width, height)
            let plan = given.isEmpty ? nil : try IdeogramReferences.plan(given, width: asked.0, height: asked.1)
            let canvas: IdeogramReferences.Size = plan?.canvas ?? (width, height)
            let text = features[0..., 0 ..< (try reference(plan == nil ? "image_ids" : "edit_ids").dim(1)), 0...]
            let context = try model.context(features: text, pictures: plan?.pictures ?? [], width: canvas.width, height: canvas.height)
            let latents = try model.denoise(noise: try reference("\(tag)_noise"), context: context,
                                            schedule: IdeogramSchedule(steps: steps, width: canvas.width, height: canvas.height))
            ok = Verify.report("\(tag) latents", got: latents, want: try reference("\(tag)_latents")) && ok

            // The decode of the reference's latents, held to it in float32. The bf16 one the app uses is shown next to
            // PyTorch's own: a random decoder makes a few levels of its rounding (on real latents it is 52 dB away).
            let (rows, columns) = (canvas.height / 16, canvas.width / 16)
            let (latentsWanted, decoded) = (try reference("\(tag)_latents"), try reference("\(tag)_decoded"))
            let levels = rms(exact.decode(latentsWanted, rows: rows, columns: columns), decoded)
            print(String(format: "  %@ %@ decode: RMS %.3f of 255 in float32; in bf16 %.2f, the reference's %.2f", levels < 0.25 ? "✓" : "✗", tag,
                         levels, rms(model.decode(latentsWanted, rows: rows, columns: columns), decoded), rms(try reference("\(tag)_decoded_bf16"), decoded)))
            ok = levels < 0.25 && ok
            guard let aligned = plan?.aligned else { continue }
            // Brought to the picture's size and snapped back, from the reference's own decode.
            let restored = IdeogramModel.aligned(try reference("\(tag)_decoded").asType(.uint8), with: aligned)
            ok = pixelsMatch("\(tag) image, \(aligned.width) × \(aligned.height)", got: restored, want: wanted) && ok
        }

        // 4. The snapback alone.
        let original = try picture("snapback_picture")
        for tag in ["edited", "untouched"] {
            let edited = try picture("snapback_\(tag)")
            let restored = IdeogramSnapback.restore(edited: edited.rgb, picture: original.rgb, width: original.width, height: original.height)
            ok = pixelsMatch("snapback, \(tag)", got: MLXArray(restored, [original.height, original.width, 3]), want: try reference("snapback_\(tag)_result")) && ok
        }
        ok = sizes() && ok
        return ok
    }

    private static func int(_ value: Any?) -> Int { (value as? NSNumber)?.intValue ?? 0 }

    /// Bytes against OpenCV's: its Lab conversion reads a table, so a level or two apart where the edit shows.
    private static func pixelsMatch(_ stage: String, got: MLXArray, want: MLXArray) -> Bool {
        guard got.shape == want.shape else { print("  ✗ \(stage): shape \(got.shape), expected \(want.shape)"); return false }
        let difference = abs(got.asType(.int32) - want.asType(.int32))
        let (largest, changed) = (difference.max().item(Int.self), (difference .> 0).asType(.float32).mean().item(Float.self))
        let pass = largest <= 2
        print(String(format: "  %@ %@: at most %d of 255 apart, %.2f%% of the values differ", pass ? "✓" : "✗", stage, largest, 100 * changed))
        return pass
    }

    /// The rule for the size of an edit (the engine's own, `IdeogramReferences.alignedSize`).
    private static func sizes() -> Bool {
        let cases: [(picture: (Int, Int), asked: (Int, Int), aligned: (Int, Int)?)] = [
            ((1000, 750), (1000, 750), (1000, 750)),  // the picture's own
            ((1000, 750), (1008, 752), (1000, 750)),  // rounded to 16 by the app
            ((4032, 3024), (1024, 768), (1024, 768)),  // scaled down
            ((4000, 2667), (1024, 688), (1024, 688)),  // scaled down, rounded
            ((1000, 750), (1024, 1024), nil),  // other proportions
            ((1000, 750), (2000, 1504), nil),  // larger than the picture
        ]
        var ok = true
        for (picture, asked, wanted) in cases {
            let got = IdeogramReferences.alignedSize(picture: picture, width: asked.0, height: asked.1)
            let pass = got?.width == wanted?.0 && got?.height == wanted?.1
            if !pass { print("  ✗ edit of \(picture) asked at \(asked): \(got.map { "\($0)" } ?? "not lined up"), expected \(wanted.map { "\($0)" } ?? "not lined up")") }
            ok = pass && ok
        }
        print("  \(ok ? "✓" : "✗") edit sizes: \(cases.count) cases")
        return ok
    }

    /// The LoRA files Engine/Fixtures/make_lora_fixture.py added (`lora/`), as MOSS-Image's: each against the pass
    /// of the transformer with the file merged into its weights in NumPy, again once Save memory has released
    /// the transformer and read it back, then taken off.
    private static func loras(
        fixture: URL, model: IdeogramModel, plain: MLXArray, pass: (IdeogramTransformer) throws -> MLXArray
    ) throws -> Bool {
        let folder = fixture.appending(path: "lora", directoryHint: .isDirectory)
        guard let data = try? Data(contentsOf: folder.appending(path: "lora.json")),
              let entries = try JSONSerialization.jsonObject(with: data) as? [[String: Any]]
        else { return true }
        func same(_ a: MLXArray, _ b: MLXArray) -> Bool { (a .== b).all().item(Bool.self) }
        var ok = true
        for entry in entries {
            guard let format = entry["format"] as? String, let file = entry["file"] as? String,
                  let mergedFile = entry["merged"] as? String, let scale = (entry["scale"] as? NSNumber)?.doubleValue
            else { continue }
            let merged = IdeogramTransformer(config: model.config.transformer)
            try WeightLoading.apply(IdeogramTransformer.keys(try loadArrays(url: folder.appending(path: mergedFile))), to: merged)
            let wanted = try pass(merged)
            for line in try model.loras.set([LoRASpec(path: folder.appending(path: file).path, scale: scale)], on: model.adaptedModule) {
                print("  " + line.replacingOccurrences(of: "[turbo] ", with: ""))
            }
            let got = try pass(model.transformer)
            eval(wanted, got)
            ok = Verify.report("LoRA \(format)", got: got, want: wanted) && ok
            let moves = !same(got, plain)
            model.lowRam = true
            model.promptsEncoded()
            _ = try model.textEncoder()
            let released = model.adaptedModule == nil
            let kept = same(try pass(model.transformer), got)
            model.lowRam = false
            print("  \(moves && released && kept ? "✓" : "✗") LoRA \(format), Save memory: "
                  + (!moves ? "the file changes nothing" : !released ? "the transformer was not released" : kept ? "the same pass on the transformer read again, bit for bit" : "differs on the transformer read again"))
            ok = moves && released && kept && ok
        }
        try model.loras.set([], on: model.adaptedModule)
        let restored = same(try pass(model.transformer), plain)
        print("  \(restored ? "✓" : "✗") LoRAs taken off    \(restored ? "the plain pass again, bit for bit" : "differs from the plain pass")")
        return restored && ok
    }

    /// A recording of another implementation on a real checkpoint (Engine/Reference/ideogram_reference.py): the
    /// tokens must be the same; the rest is compared for information, in the pack's 8 bits.
    static func runRecording(
        json: [String: Any], reference: (String) throws -> MLXArray, picture: (String) throws -> IdeogramReferences.Picture
    ) throws -> Bool {
        let pack = URL(fileURLWithPath: json["pack"] as? String ?? "")
        print("loading \(pack.path)…")
        let model = try IdeogramModel(modelPath: pack)
        let (width, height, steps) = (int(json["width"]), int(json["height"]), int(json["steps"]))
        let pictures = try (0 ..< int(json["pictures"])).map { try picture("picture_\($0)") }
        let editing = !pictures.isEmpty
        let prompt = json["prompt"] as? String ?? ""
        var ok = true

        let ids = try model.tokenIds(prompt, editing: editing)
        let wantedIds = try reference("ids").reshaped([-1]).asArray(Int32.self).map(Int.init)
        print("  \(ids == wantedIds ? "✓" : "✗") tokens: \(ids.count)\(ids == wantedIds ? ", identical" : " against \(wantedIds.count)")")
        ok = ids == wantedIds && ok
        let features = try model.encodePrompt(prompt)[0..., 0 ..< ids.count, 0...]
        let wantedFeatures = try reference("features")
        _ = Verify.report("features", got: features, want: wantedFeatures, counts: false)

        let plan = editing ? try IdeogramReferences.plan(pictures, width: width, height: height) : nil
        let canvas: IdeogramReferences.Size = plan?.canvas ?? (width, height)
        let context = try model.context(features: features, pictures: plan?.pictures ?? [], width: canvas.width, height: canvas.height)
        let theirs = try model.context(features: wantedFeatures, pictures: plan?.pictures ?? [], width: canvas.width, height: canvas.height)
        let schedule = IdeogramSchedule(steps: steps, width: canvas.width, height: canvas.height)
        let noise = try reference("noise")
        let velocity = try model.transformer(noise, time: schedule.times[0], context: theirs)
        _ = Verify.report("step 0 velocity", got: velocity, want: try reference("velocity"), counts: false)
        // Both against the same weights with float32 activations, what the fixture holds to PyTorch.
        let references = try (plan?.pictures ?? []).map(model.referenceTokens)
        let truth = try model.transformer.context(
            text: wantedFeatures, references: references.isEmpty ? nil : concatenated(references, axis: 1),
            referenceGrids: (plan?.pictures ?? []).map { ($0.height / 32, $0.width / 32) }, height: canvas.height / 16, width: canvas.width / 16,
            computeType: .float32)
        let exact = try model.transformer(noise, time: schedule.times[0], context: truth)
        _ = Verify.report("  ours vs float32", got: velocity, want: exact, counts: false)
        _ = Verify.report("  theirs vs float32", got: try reference("velocity"), want: exact, counts: false)
        let wantedLatents = try reference("latents")
        let fromStates = try model.denoise(noise: noise, context: theirs, schedule: schedule)
        _ = Verify.report("latents, its states", got: fromStates, want: wantedLatents, counts: false)
        let own = try model.denoise(noise: noise, context: context, schedule: schedule)
        _ = Verify.report("latents", got: own, want: wantedLatents, counts: false)

        let wantedImage = try reference("decoded")
        func psnr(_ pixels: MLXArray, _ wanted: MLXArray? = nil) -> Float {
            10 * log10(255 * 255 / Swift.max(square(pixels.asType(.float32) - (wanted ?? wantedImage).asType(.float32)).mean().item(Float.self), 1e-10))
        }
        let (rows, columns) = (canvas.height / 16, canvas.width / 16)
        let image = model.decode(own, rows: rows, columns: columns)
        print(String(format: "  · PSNR vs the reference's image: %.1f dB (its latents, our decode), %.1f dB (its prompt states), %.1f dB (all ours)",
                     psnr(model.decode(wantedLatents, rows: rows, columns: columns)), psnr(model.decode(fromStates, rows: rows, columns: columns)), psnr(image)))
        let exactImage = model.decode(try model.denoise(noise: noise, context: truth, schedule: schedule), rows: rows, columns: columns)
        print(String(format: "  · PSNR vs the float32 loop's image: %.1f dB ours, %.1f dB theirs (both from its prompt states)",
                     psnr(model.decode(fromStates, rows: rows, columns: columns), exactImage), psnr(wantedImage, exactImage)))
        // What the autoencoder's precision is worth on these latents (a second model reads only its autoencoder).
        for precision in [DType.bfloat16, .float32] {
            let other = try IdeogramModel(modelPath: pack, loadTokenizer: false, vaePrecision: precision)
            Memory.clearCache()
            Memory.peakMemory = 0
            let (before, start) = (Memory.activeMemory, Date())
            let pixels = other.decode(wantedLatents, rows: rows, columns: columns)
            eval(pixels)
            print(String(format: "  · decode in %@: %.1f dB, %.2f s, %.2f GB on top", precision == .float32 ? "float32" : "bf16", psnr(pixels),
                         Date().timeIntervalSince(start), Double(Memory.peakMemory - before) / Double(1 << 30)))
        }
        if let out = json["output"] as? String {
            let final = plan?.aligned.map { IdeogramModel.aligned(image, with: $0) } ?? image
            try ImageOutput.writePNG(final, to: URL(fileURLWithPath: out), source: .trainedAlgorithmicMedia, metadata: [:])
        }
        return ok
    }
}
