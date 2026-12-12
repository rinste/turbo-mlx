import Foundation
import MLX

/// One image, as the app asks for it.
public struct FamilyRequest {
    public var prompt: String
    /// What classifier-free guidance steers away from, encoded like a prompt (Qwen-Image and its
    /// editor, FLUX.2 Klein base); nil, the family's own (a space, or nothing).
    public var negativePrompt: String?
    public var seed: Int
    public var width: Int
    public var height: Int
    public var steps: Int
    public var guidance: Double
    /// Composite an RGBA result onto white (families that produce alpha).
    public var flattenAlpha: Bool
    /// Video families: how many frames and at what rate; `imagePath` the picture a clip starts
    /// from, or an image is edited from (SenseNova, the upscaler's picture).
    public var frames: Int?
    public var fps: Double?
    /// LTX-2.5: the model picks the length the prompt describes, `frames` being the longest.
    public var autoDuration = false
    /// The pictures an image is edited from, in order: FLUX.2 Klein, Qwen-Image Edit, FLUX 3 and Ideogram
    /// read them all, the other families the first (`imagePath`).
    public var imagePaths: [String]
    public var imagePath: String? { imagePaths.first }
    /// LTX: the picture a clip ends on (its last frame), with or without `imagePath` to start from.
    public var lastImagePath: String?
    /// LTX: the pictures a clip passes through between its first and its last frame, each at a
    /// pixel frame (`LTXKeyframes.resolved` settles them on the clip's length).
    public var keyframes: [KeyframeSpec] = []
    /// LTX: an IC-LoRA's reference clip and the passes made with it ("none": one, at full size;
    /// "plain" or "lora": a second one, without or with the LoRAs); a part of a clip made again; a
    /// clip continued; the motion's speed (1: real time).
    public var referenceVideo: ReferenceVideoSpec?
    public var secondPass = "none"
    public var retake: RetakeSpec?
    public var extend: ExtendSpec?
    public var speed: Double?
    /// Image to image (Z-Image, Qwen-Image, FLUX.2 Klein): how much of `imagePath` the image keeps,
    /// mflux's `image_strength`; the loop starts from the picture rather than from noise alone
    /// (`ImageToImage`). Nil, an image from the prompt alone, or Klein's edit of the pictures.
    public var imageStrength: Double?
    /// Upscalers: the factor the picture's shorter side is scaled by, the softening before (0–1).
    public var upscale: Double?
    public var softness: Double?
    /// Keep the transformer's residual stream in the weights' 16-bit precision where the reference
    /// runs it in float32 (Z-Image, Qwen-Image and its editor; the other families are in 16 bits
    /// already): faster, at the price of small differences in the pixels.
    public var halfPrecision = false
    /// LTX-2: the full pipeline (the dev transformer with guidance in stage 1, `LTXFullPipeline`)
    /// instead of the distilled one; `steps` are then stage 1's, `guidance` the video's CFG.
    public var quality = false
    /// Idol: the Gaussians to make, and the picture's kind ("synthetic" or "real").
    public var gaussians: Int?
    public var mode: String?
    /// Songs (MiniMax Music 3): the lyrics `prompt` describes the music of, and the longest the song may last, in seconds.
    /// Sound effects (MOSS-SoundEffect): `duration` is the clip's length.
    public var lyrics: String?
    public var duration: Double?

    public init(
        prompt: String, negativePrompt: String? = nil, seed: Int, width: Int, height: Int, steps: Int, guidance: Double,
        flattenAlpha: Bool, frames: Int? = nil, fps: Double? = nil, imagePaths: [String] = [], upscale: Double? = nil,
        softness: Double? = nil, halfPrecision: Bool = false
    ) {
        self.prompt = prompt
        self.negativePrompt = negativePrompt
        self.seed = seed
        self.width = width
        self.height = height
        self.steps = steps
        self.guidance = guidance
        self.flattenAlpha = flattenAlpha
        self.frames = frames
        self.fps = fps
        self.imagePaths = imagePaths
        self.upscale = upscale
        self.softness = softness
        self.halfPrecision = halfPrecision
    }
}

/// A model family the native engine runs: the Swift twin of the `FAMILIES` adapters in
/// `turbo_worker.py`. The engine encodes every prompt of a job first (while the text encoder is
/// resident), tells the model the prompts are done, then generates.
public protocol FamilyModel: AnyObject {
    /// The bits the checkpoint was saved with (nil: unquantized).
    var bits: Int? { get }
    /// "Save memory": decode in tiles where the decoder allows it, and for the families whose
    /// text encoder is large (Ming-Image, Qwen-Image), keep it and the transformer out of memory
    /// at the same time. Set before `encode` and `generate`.
    var lowRam: Bool { get set }
    /// The prompt's encodings are in the cache.
    func isCached(_ prompt: String) -> Bool
    /// Encodes a prompt into the cache, loading the text encoder if it had been released.
    func encode(_ prompt: String) throws
    /// Every prompt of the job is encoded: a family that releases its text encoder in low-RAM
    /// mode does so now.
    func promptsEncoded()
    /// The pipeline after the prompt is encoded. `progress` gets each finished step and
    /// `isCancelled` is consulted between steps (and tiles).
    func generate(
        _ request: FamilyRequest,
        phase: (GenerationPhase) -> Void,
        progress: (Int, Int) -> Void,
        isCancelled: () -> Bool
    ) throws -> GeneratedImage
}

/// A family that can show the image as it forms: at some steps (`LatentPreview.shows`) `preview`
/// gets the clean image the model predicts, decoded small. Adopting it gives the plain
/// `FamilyModel.generate` for free.
public protocol PreviewingFamilyModel: FamilyModel {
    func generate(
        _ request: FamilyRequest,
        phase: (GenerationPhase) -> Void,
        progress: (Int, Int) -> Void,
        preview: (Preview) -> Void,
        isCancelled: () -> Bool
    ) throws -> GeneratedImage
}

extension PreviewingFamilyModel {
    public func generate(
        _ request: FamilyRequest,
        phase: (GenerationPhase) -> Void,
        progress: (Int, Int) -> Void,
        isCancelled: () -> Bool
    ) throws -> GeneratedImage {
        try generate(request, phase: phase, progress: progress, preview: { _ in }, isCancelled: isCancelled)
    }
}

/// Loads the model a spec names, by family.
public enum FamilyLoader {
    /// Families this engine implements, as the app names them.
    public static let families = ["flux2-klein", "flux3-klein", "moss-image", "ideogram-4.6", "z-image-turbo", "qwen-image", "qwen-image-edit", "ming", "sensenova", "ltx-2", "ltx-2.5", "seedvr2", "idol", "minimax-music3", "moss-soundeffect"]

    public static func load(_ spec: ModelSpec, loadTokenizer: Bool = true) throws -> FamilyModel {
        let root = URL(fileURLWithPath: spec.path)
        switch spec.family {
        case "flux2-klein":
            let config = KleinConfig.forModel(name: spec.name, variant: spec.variant)
            return try KleinModel(modelPath: root, config: config, loadTokenizer: loadTokenizer)
        case "flux3-klein":
            return try Flux3Model(modelPath: root, config: .forModel(name: spec.name, variant: spec.variant), quantize: spec.quantize,
                                  loadTokenizer: loadTokenizer)
        case "moss-image":
            return try MossImageModel(modelPath: root, quantize: spec.quantize, loadTokenizer: loadTokenizer)
        case "ideogram-4.6":
            return try IdeogramModel(modelPath: root, quantize: spec.quantize, loadTokenizer: loadTokenizer)
        case "z-image-turbo":
            return try ZImageModel(modelPath: root, config: .turbo, loadTokenizer: loadTokenizer)
        case "qwen-image":
            return try QwenImageModel(modelPath: root, config: .qwenImage2512, loadTokenizer: loadTokenizer)
        case "qwen-image-edit":
            return try QwenImageEditModel(modelPath: root, config: .qwenImageEdit2511, loadTokenizer: loadTokenizer)
        case "ming":
            return try MingModel(modelPath: root, config: .design, loadTokenizer: loadTokenizer)
        case "sensenova":
            return try SenseNovaModel(modelPath: root, loadTokenizer: loadTokenizer)
        case "seedvr2":
            return try SeedVR2Model(modelPath: root, config: .seedVR2_3B)
        case "idol":
            return try IdolModel(folder: root)
        case "minimax-music3":
            return try Music3Model(folder: root, loadTokenizer: loadTokenizer)
        case "moss-soundeffect":
            return try MossSoundEffectModel(folder: root, loadTokenizer: loadTokenizer)
        case "ltx-2", "ltx-2.5":
            // LTX-2.5 packs carry their text encoder; LTX-2.3 needs the Gemma 3 folder.
            if spec.textEncoderPath == nil, !LTXVideoModel.hasOwnTextEncoder(root) { throw EngineError.missingTextEncoder(spec.family) }
            return try LTXVideoModel(pack: root, textEncoder: spec.textEncoderPath.map { URL(fileURLWithPath: $0) }, loadTokenizer: loadTokenizer)
        default:
            throw EngineError.unsupportedFamily(spec.family)
        }
    }

    /// A name for the log: "flux2-klein-4b, 4-bit".
    public static func describe(_ model: FamilyModel, spec: ModelSpec) -> String {
        let bits = model.bits.map { "\($0)-bit" } ?? (model is SeedVR2Model ? "fp16" : "bf16")
        return "\(spec.family), \(bits)"
    }
}
