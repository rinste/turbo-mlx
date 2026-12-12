import Foundation

/// The memory a generation needs at its peak, so that one this Mac cannot hold is refused before it
/// starts: when the GPU runs out, a Metal allocation failure ends the engine, and the job with it.
/// The figures are MLX's peaks in the engine (mlx-swift 0.32.2), measured on an M1 Max for each
/// catalog model at 512 to 2048 pixels (clips: up to 10 s), with and without Save memory; MLX
/// allocates the same on every Mac. They were measured before the engine wired its memory during a
/// job, which lowers MLX's peak a little (Klein at 1024 px: 10.1 GB against 12.7), so they err on
/// the side of letting a generation start. A model added by hand is not judged.
nonisolated enum MemoryEstimate {
    /// GB at the peak for `megapixels` of output: the larger of what encoding a new prompt takes,
    /// which does not grow with the image, and a line in the image's megapixels.
    private struct Peak {
        var floor: Double
        var base: Double
        var perMegapixel: Double
        var perReferenceMegapixel = MemoryEstimate.perReferenceMegapixel
        /// The most reference megapixels that add to it.
        var maxReferenceMegapixels = Double.infinity

        /// The reference images' tokens go through every pass beside the image's: they weigh on the
        /// transformer's phase, the floor, not on the decoding the line follows.
        func gigabytes(_ megapixels: Double, references: Double) -> Double {
            max(floor + perReferenceMegapixel * min(references, maxReferenceMegapixels), base + perMegapixel * megapixels)
        }
    }

    /// GB a megapixel of reference images adds to a pass: measured at the models' widths (12 December 2026),
    /// 0.65 for FLUX 3 Klein up to ten pictures of a megapixel, 0.58 for FLUX.2 Klein 4B up to four.
    private static let perReferenceMegapixel = 0.65

    /// This Mac's memory, in GB.
    static let installedGigabytes = Double(ProcessInfo.processInfo.physicalMemory) / Double(1 << 30)

    /// Gigabytes the engine should peak at for this request on a Mac with `memory` GB, nil when the
    /// model is not measured. `references`: the megapixels of the reference images, as the model reads them.
    static func peak(model: ModelDescriptor, size: PixelSize, frames: Int?, references: Double = 0, lowMemory: Bool,
                     memory: Double = installedGigabytes) -> Double? {
        if model.family.isLTX, model.isBuiltIn {
            return clipPeak(model: model, size: size, frames: frames ?? 121, lowMemory: lowMemory, memory: memory)
        }
        if model.family == .minimaxMusic3, model.isBuiltIn {
            return songPeak(fourBit: model.id.hasSuffix("4bit"), frames: frames ?? 1500, lowMemory: lowMemory)
        }
        if model.family == .mossSoundEffect {
            return soundPeak(frames: frames ?? 1500, lowMemory: lowMemory)
        }
        return peaks(model.id, lowMemory: lowMemory)?.gigabytes(size.megapixels, references: references)
    }

    /// Describe Image's peak (Qwen2.5-VL 7B in 4 bits): 6.5 to 7.1 GB measured.
    static let describerPeak = 7.1

    /// What a generation may take on a Mac with `memory` GB: all of it but what macOS and the app keep.
    static func available(memory: Double = installedGigabytes) -> Double { memory - 2.5 }

    /// The Mac's memory in whole gigabytes, as the refusal names it.
    static var installed: Int { Int(installedGigabytes.rounded()) }

    // Measured (29 September 2026): Klein 6.3 / 12.7 / 39.3 GB at 512 / 1024 / 2048 px with or
    // without Save memory (its decoder cannot be tiled); Z-Image 4-bit 7.4 / 12.1 / 31.9 GB, with
    // Save memory 7.4 / 7.7 / 8.7; Qwen-Image 29.1 / 33.3 / 40.0 GB at 512 / 1024 / 1536, with Save
    // memory 16.0 / 16.6 / 17.0 up to 2048; Qwen-Image Edit 30.2 / 32.4, with Save memory 16.3 /
    // 17.2 / 19.9 up to 1536; Ming-Image 21.0 / 25.5, with Save memory 11.7 / 10.4 / 10.5 (the
    // prompt's encoding is the peak); SeedVR2 10.7 GB up to about 5 MP out, 13.2 at 9.4, 18.1 at
    // 16.8. SenseNova-U1.5 4-bit (30 September) 10.2 / 10.8 / 11.2, with Save memory 6.4 / 6.1
    // at 1024 / 2048 once a prompt has been read that way (its two stacks are then never both in
    // memory; the first image after one without Save memory still peaks as without); an edit, whose
    // picture is read with the prompt at the image's size, 10.9 / 11.0 / 11.9, with Save memory
    // 7.4–7.7 / 8.2, which the lines follow. Where a size was not measured without Save memory, the decoder's growth is Qwen-Image's,
    // the same decoder. FLUX 3 Image Klein, BFL's bf16 checkpoint quantized to 8 bits on loading (18 October 2026,
    // decoding from bf16): 10.6 / 14.8 / 22.7 / 30.9 GB at 512 / 1024 / 1536 / 2048, with Save memory 6.8 / 11.2 /
    // 22.8 / 30.1 (a second prompt the same); the decode sets the peak from 1536 px. The lines run through 1024 and
    // 1536, above 2048 by 3 and 9 GB. MOSS-Image, 8 bits on loading (18 October 2026): with Save memory 8.3 / 9.1 /
    // 15.7 / 24.0 GB at 512 / 1024 / 1536 / 2048 (a new prompt the same: the transformer goes before the encoder
    // returns), the decode setting it from 1536 px; without, the encoder's 8.3 GB more, 14.7 / 17.1 measured. The lines
    // run through 1536 and 2048, 0.6–1 GB above 1024. Ideogram 4.6, 8 bits (12 December 2026): with Save memory
    // 10.6 / 11.4 / 11.4 / 15.2 GB at 512 / 1024 / 1536 / 2048, a new prompt the same, ten pictures 11.8 (the encoder,
    // the transformer and the decoder are never two in memory); without, 20.5 / 22.4 / 27.1 and 33.8 worked out from
    // the two. Reading a single picture of 4 MP, 1.05 megapixels of tokens, takes 9.2 GB, beside everything else only
    // without Save memory: 27.7. Several are read one at a time, at 1 MP each: ten of them, 21.6.
    private static func peaks(_ id: String, lowMemory: Bool) -> Peak? {
        switch (id, lowMemory) {
        case ("mflux-community/flux2-klein-4b-mflux-q4", _): Peak(floor: 6.3, base: 3.8, perMegapixel: 8.46)
        case ("mflux-community/z-image-turbo-mflux-q4", false): Peak(floor: 7.4, base: 5.5, perMegapixel: 6.3)
        case ("mflux-community/z-image-turbo-mflux-q4", true): Peak(floor: 7.4, base: 7.37, perMegapixel: 0.32)
        case ("mflux-community/z-image-turbo-mflux-q8", false): Peak(floor: 11.8, base: 10.2, perMegapixel: 6.3)
        case ("mflux-community/z-image-turbo-mflux-q8", true): Peak(floor: 12.3, base: 11.9, perMegapixel: 0.38)
        case ("mflux-community/qwen-image-2512-mflux-q4", false): Peak(floor: 29.1, base: 27.9, perMegapixel: 5.11)
        case ("mflux-community/qwen-image-2512-mflux-q4", true): Peak(floor: 16.0, base: 16.47, perMegapixel: 0.13)
        case ("mflux-community/qwen-image-edit-2511-mflux-q4", false): Peak(floor: 30.2, base: 25.1, perMegapixel: 7.0)
        case ("mflux-community/qwen-image-edit-2511-mflux-q4", true): Peak(floor: 16.3, base: 15.0, perMegapixel: 2.06)
        case ("joeynyc/Ming-Image-0.1-Design-mflux-q8-te5", false): Peak(floor: 21.0, base: 20.15, perMegapixel: 5.11)
        case ("joeynyc/Ming-Image-0.1-Design-mflux-q8-te5", true): Peak(floor: 11.7, base: 10.4, perMegapixel: 0.03)
        case ("black-forest-labs/flux-3-image-klein", false): Peak(floor: 10.7, base: 8.6, perMegapixel: 6.0)
        case ("black-forest-labs/flux-3-image-klein", true): Peak(floor: 6.8, base: 2.0, perMegapixel: 8.81)
        case ("mlx-community/MOSS-Image-SFT-bf16", false): Peak(floor: 14.7, base: 13.3, perMegapixel: 4.55)
        case ("mlx-community/MOSS-Image-SFT-bf16", true): Peak(floor: 8.3, base: 5.0, perMegapixel: 4.55)
        case ("mlx-community/Ideogram-4.6-dev-8bit", false):
            Peak(floor: 20.5, base: 18.45, perMegapixel: 3.67, perReferenceMegapixel: 6.9, maxReferenceMegapixels: 1.05)
        case ("mlx-community/Ideogram-4.6-dev-8bit", true):
            Peak(floor: 11.4, base: -0.15, perMegapixel: 3.67, perReferenceMegapixel: 0.2)
        case ("numz/SeedVR2_comfyUI", _): Peak(floor: 10.7, base: 7.0, perMegapixel: 0.66)
        case ("mlx-community/SenseNova-U1.5-8B-MoT-8step-4bit", false): Peak(floor: 10.9, base: 10.7, perMegapixel: 0.3)
        case ("mlx-community/SenseNova-U1.5-8B-MoT-8step-4bit", true): Peak(floor: 7.7, base: 7.5, perMegapixel: 0.2)
        // Idol (1 November 2026): 8.3–8.9 GB whatever the picture and the detail, the cutout's network setting it;
        // 6.8 GB with Save memory, BiRefNet and DINOv3 let go once used.
        case ("ddalcu/Idol-MLX-Serve-8bit", false): Peak(floor: 9, base: 9, perMegapixel: 0)
        case ("ddalcu/Idol-MLX-Serve-8bit", true): Peak(floor: 7, base: 7, perMegapixel: 0)
        default: nil
        }
    }

    // MiniMax-Music3, mlx-audio's 8-bit pack (1 November 2026): 18.8 GB for 6 s and 17.8 for 60 s, the flow's window and
    // the vocoder on top of every weight; 14.4 GB with Save memory, which lets the language models go before the flow, so the composing
    // sets it. Each frame (25 a second) adds its key-value cache (147 KB) and its hidden states (64 KB). The 4-bit pack
    // (2 November 2026), 5 GB lighter: 12.7 GB for 20 s, 9.6 with Save memory.
    // MOSS-SoundEffect, the bf16 pack (2 November 2026): its weights 7.0 GB (Qwen3 3.2 without its tied head, the DiT
    // 2.6, the VAE 1.4); decoding adds 0.4 / 3.2 / 4.9 GB for 1 / 10 / 30 s, peaking at 7.4 / 10.2 / 11.9 GB. With Save
    // memory the encoder has gone by then: 7.0 GB to 10 s (reading the prompt sets it), 8.7 GB for 30 s. `frames` are
    // the clip's latent frames, 50 a second. The 4-bit pack has 2 GB less of weights; this is its ceiling.
    private static func soundPeak(frames: Int, lowMemory: Bool) -> Double {
        let seconds = Double(frames) / 50
        let decode = seconds <= 10 ? 0.4 + 0.31 * max(seconds - 1, 0) : 3.2 + 0.083 * (seconds - 10)
        return lowMemory ? max(7.0, 3.8 + decode) : 7.0 + decode
    }

    private static func songPeak(fourBit: Bool, frames: Int, lowMemory: Bool) -> Double {
        let base = fourBit ? (lowMemory ? 9.6 : 12.7) : (lowMemory ? 14.4 : 18.9)
        return base + 0.00021 * Double(frames)
    }

    // LTX-2.3 (29 September 2026): the 4-bit pack with Save memory peaks at 17.9 / 18.2 / 19.2 GB
    // for 3 / 5 / 10 s at 768 × 512 and at 21.5 GB for 5 s at 1024 × 576; without it at 26.7 / 30.3
    // GB for 1 / 5 s at 768 × 512; the 8-bit pack at 26.8 GB with and 37.4 GB without for 5 s at
    // 768 × 512. A line in the frame's megapixels and in megapixels × latent frames fits them. The
    // decoders get a budget from the engine (`LTXDecodeTiling.budget`: half the memory, within three
    // quarters of it less what is resident), smaller on a smaller Mac, where the clip therefore
    // peaks at most at the transformer's phase or at the decoders plus that budget.
    // LTX-2.5 4-bit (30 September 2026), its Gemma 4 larger than Gemma 3 in 4 bits: 19.1 GB with
    // Save memory for 5 s at 768 × 512, 33.8 GB without it for 5 s at 640 × 640, the formula's
    // 18.2 and 30.7 plus about 1 and 3 GB.
    // The large sizes (`PixelSize.hdVideoResolutions`) are not measured but for a second at
    // 1080p, 16.2 GB: past the largest clip of those above (5 s at 1024 × 576) the transformer's phase is
    // taken to grow by each token as the fitted line with Save memory does.
    private static func clipPeak(model: ModelDescriptor, size: PixelSize, frames: Int, lowMemory: Bool, memory: Double) -> Double {
        let heavier = (model.id.contains("q8") ? (lowMemory ? 8.6 : 7.1) : 0)
            + (model.family == .ltx25 ? (lowMemory ? 1 : 3.1) : 0)
        let megapixels = size.ltxRenderSize.megapixels
        let latentFrames = Double((max(frames, 1) - 1) / 8 + 1)
        let fitted = lowMemory
            ? 11.63 + heavier + 14.2 * megapixels + 0.1575 * megapixels * latentFrames
            : 19.9 + heavier + 14.2 * megapixels + 0.763 * megapixels * latentFrames
        // With Save memory the transformer is gone when the decoders run; without it, Gemma and
        // the transformer stay.
        let transformerPhase = (lowMemory ? 17.5 : 22) + heavier + 0.1575 * max(megapixels * latentFrames - 9.5, 0)
        let residentAtDecode = lowMemory ? 2 : 21 + heavier
        let budget = max(min(memory / 2, memory * 3 / 4 - residentAtDecode), 3)
        return min(fitted, max(transformerPhase, residentAtDecode + budget))
    }

    /// The smallest request the model takes, to tell whether any fits the Mac.
    static func smallestPeak(model: ModelDescriptor, memory: Double = installedGigabytes) -> Double? {
        switch model.family.media {
        case .video: peak(model: model, size: PixelSize(width: 512, height: 512), frames: 25, lowMemory: true, memory: memory)
        case .image: peak(model: model, size: PixelSize(width: 512, height: 512), frames: nil, lowMemory: true, memory: memory)
        case .model3D: peak(model: model, size: PixelSize(width: 0, height: 0), frames: nil, lowMemory: true, memory: memory)
        case .audio: peak(model: model, size: PixelSize(width: 0, height: 0), frames: 250, lowMemory: true, memory: memory)
        }
    }
}
