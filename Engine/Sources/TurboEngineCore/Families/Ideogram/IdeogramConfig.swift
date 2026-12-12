import Foundation

/// The geometry of an Ideogram 4.6 checkpoint, read from its diffusers folders (`transformer/config.json`,
/// `text_encoder/config.json`), so a fixture (see Fixtures/) shrinks it the same way.
public struct IdeogramConfig: Equatable, Sendable {
    /// `Ideogram4_6Config`.
    public struct Transformer: Equatable, Sendable {
        public var numLayers = 34
        public var numHeads = 18
        public var headDim = 256
        public var intermediateSize = 12288
        public var adalnDim = 512
        /// An image token: 2 × 2 latent pixels of 32 channels, 16 × 16 pixels of the image.
        public var inChannels = 128
        /// A reference picture's token: 4 × 4 latent pixels, 32 × 32 pixels of the picture.
        public var refInChannels = 512
        public var llmFeaturesDim = 53248
        public var ropeTheta: Double = 5_000_000
        public var mropeSection = [24, 20, 20]
        public var normEps: Float = 1e-5

        public var dim: Int { numHeads * headDim }
    }

    public var transformer = Transformer()
    /// Qwen3-VL-8B's language tower.
    public var textEncoder: KleinConfig.TextEncoder
    /// The encoder's layers whose outputs make the prompt (`QWEN3_VL_ACTIVATION_LAYERS`, zero-based).
    public var activationLayers = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35]
    /// The longest prompt, template included.
    public var maxSequenceLength = 2048
    public var defaultSteps = 12

    public init() {
        textEncoder = KleinConfig.TextEncoder(hiddenSize: 4096, intermediateSize: 12288)
        textEncoder.ropeTheta = 5_000_000
    }

    /// The configuration a checkpoint's folders describe; the defaults where a file or key is missing.
    public init(modelPath: URL) {
        self.init()
        func json(_ component: String) -> [String: Any] {
            let url = modelPath.appending(path: component).appending(path: "config.json")
            guard let data = try? Data(contentsOf: url) else { return [:] }
            return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
        }
        func int(_ dict: [String: Any], _ key: String, _ fallback: Int) -> Int { (dict[key] as? NSNumber)?.intValue ?? fallback }
        func double(_ dict: [String: Any], _ key: String, _ fallback: Double) -> Double { (dict[key] as? NSNumber)?.doubleValue ?? fallback }

        let t = json("transformer")
        transformer.numLayers = int(t, "num_layers", transformer.numLayers)
        transformer.numHeads = int(t, "num_attention_heads", transformer.numHeads)
        transformer.headDim = int(t, "attention_head_dim", transformer.headDim)
        transformer.intermediateSize = int(t, "intermediate_size", transformer.intermediateSize)
        transformer.adalnDim = int(t, "adaln_dim", transformer.adalnDim)
        transformer.inChannels = int(t, "in_channels", transformer.inChannels)
        transformer.refInChannels = int(t, "ref_in_channels", transformer.refInChannels)
        transformer.llmFeaturesDim = int(t, "llm_features_dim", transformer.llmFeaturesDim)
        transformer.ropeTheta = double(t, "rope_theta", transformer.ropeTheta)
        transformer.normEps = Float(double(t, "norm_eps", Double(transformer.normEps)))
        if let section = t["mrope_section"] as? [NSNumber] { transformer.mropeSection = section.map(\.intValue) }

        let root = json("text_encoder")
        let e = root["text_config"] as? [String: Any] ?? root
        textEncoder.vocabSize = int(e, "vocab_size", textEncoder.vocabSize)
        textEncoder.hiddenSize = int(e, "hidden_size", textEncoder.hiddenSize)
        textEncoder.intermediateSize = int(e, "intermediate_size", textEncoder.intermediateSize)
        textEncoder.numHiddenLayers = int(e, "num_hidden_layers", textEncoder.numHiddenLayers)
        textEncoder.numAttentionHeads = int(e, "num_attention_heads", textEncoder.numAttentionHeads)
        textEncoder.numKeyValueHeads = int(e, "num_key_value_heads", textEncoder.numKeyValueHeads)
        textEncoder.headDim = int(e, "head_dim", textEncoder.headDim)
        textEncoder.rmsNormEps = Float(double(e, "rms_norm_eps", Double(textEncoder.rmsNormEps)))
        textEncoder.qkNormEps = textEncoder.rmsNormEps
        let rope = e["rope_parameters"] as? [String: Any] ?? e
        textEncoder.ropeTheta = double(rope, "rope_theta", textEncoder.ropeTheta)
    }
}
