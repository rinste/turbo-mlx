import Foundation

/// Which layer each key of a LoRA file adapts, as mflux's mappings say: their rows are exported to
/// `LoRAMappingTables.swift` by Engine/Fixtures/export_lora_mappings.py, one per spelling of a
/// layer's path once the prefixes and the matrix names are stripped (`parse`). A key is looked up
/// with each number in it standing for the block, as mflux's loader tries them. LTX-2 has no rows:
/// its keys name the model's layers once ltx-2-mlx's renames are made (`renamed`).
public struct LoRAMapping {
    /// The part of a fused projection's up matrix a layer takes: BFL's `qkv` feeds the query, key
    /// and value layers a third each (mflux's `split_q_up` and friends); the down matrix is shared.
    /// `swapHalves` reorders the rows instead: FLUX 3's final modulation is (shift, scale) in BFL's
    /// files and (scale, shift) in the module.
    enum Split {
        case none, q, k, v, swapHalves
    }

    struct Row {
        let source: String
        let target: String
        let split: Split

        init(_ source: String, _ target: String, _ split: Split) {
            self.source = source
            self.target = target
            self.split = split
        }
    }

    /// The families' tables, by mflux's mapping (MOSS-Image's and Ideogram's are the engine's own).
    public enum Table: String, Sendable {
        case zImage = "Z-Image"
        case flux2 = "FLUX.2"
        case qwen = "Qwen-Image"
        case ltx = "LTX-2"
        case flux3 = "FLUX 3"
        case moss = "MOSS-Image"
        case ideogram = "Ideogram 4.6"

        var rows: [Row] {
            switch self {
            case .zImage: LoRAMapping.zImageRows
            case .flux2: LoRAMapping.flux2Rows
            case .flux3: LoRAMapping.flux3Rows
            case .qwen: LoRAMapping.qwenRows + LoRAMapping.qwenExtraRows
            case .ltx: []
            case .moss: LoRAMapping.mossRows
            case .ideogram: LoRAMapping.ideogramRows
            }
        }

        /// What a path's segments are renamed to before it is looked up.
        var renames: [(String, String)] {
            switch self {
            case .ltx: LoRAMapping.ltxRenames
            case .zImage, .flux2, .flux3, .qwen, .moss, .ideogram: []
            }
        }
    }

    /// ltx-2-mlx's `LTXV_LORA_COMFY_RENAMING_MAP` (Lightricks' and ComfyUI's keys → its module
    /// names, which the port keeps), without the `diffusion_model.` it strips first, as `parse` does.
    static let ltxRenames: [(String, String)] = [
        (".to_out.0.", ".to_out."),
        (".ff.net.0.proj.", ".ff.proj_in."),
        (".ff.net.2.", ".ff.proj_out."),
        (".linear_1.", ".linear1."),
        (".linear_2.", ".linear2."),
        (".audio_ff.net.0.proj.", ".audio_ff.proj_in."),
        (".audio_ff.net.2.", ".audio_ff.proj_out."),
    ]

    /// Qwen-Image's modulation layers, which diffusers names `img_mod.1` and mflux `img_mod_linear`:
    /// mflux's mapping leaves them out (a file that adapts them reaches only the rest there), the
    /// engine applies them as the file's trainer did. Its other layers named as in the checkpoint
    /// (`img_in`, `proj_out`, …) need no row: `LoRAAdapters` takes a path that names a linear layer
    /// of the model as it is.
    static let qwenExtraRows: [Row] = [
        Row("transformer_blocks.{block}.img_mod.1", "transformer_blocks.{block}.img_mod_linear", .none),
        Row("transformer_blocks.{block}.txt_mod.1", "transformer_blocks.{block}.txt_mod_linear", .none),
    ]

    /// MOSS-Image, which mflux does not have. Its published LoRAs name the layers as the checkpoint
    /// does, some with the query, key and value in one `qkv` (the layout ComfyUI runs), and with the
    /// timestep MLP's numbers, which the module names. The layers outside the blocks (`text_embedder.…`,
    /// `video_embedder`, `shared_block_modulation`, …) are the model's own and need no row.
    static let mossRows: [Row] = [
        Row("layers.{block}.proj.q", "layers.{block}.proj.q", .none),
        Row("layers.{block}.proj.k", "layers.{block}.proj.k", .none),
        Row("layers.{block}.proj.v", "layers.{block}.proj.v", .none),
        Row("layers.{block}.proj.qkv", "layers.{block}.proj.q", .q),
        Row("layers.{block}.proj.qkv", "layers.{block}.proj.k", .k),
        Row("layers.{block}.proj.qkv", "layers.{block}.proj.v", .v),
        Row("layers.{block}.proj.o", "layers.{block}.proj.o", .none),
        Row("layers.{block}.proj.ffn_up_gate", "layers.{block}.proj.ffn_up_gate", .none),
        Row("layers.{block}.proj.ffn_down", "layers.{block}.proj.ffn_down", .none),
        Row("time_embedding.0", "time_embedding.linear_1", .none),
        Row("time_embedding.2", "time_embedding.linear_2", .none),
    ]

    /// Ideogram 4.6: diffusers' names (separate query, key and value layers, as in the checkpoint) and those
    /// of Ideogram's own code, which its LoRA trainer and ComfyUI use (one `qkv`, the output `o`). The layers
    /// outside the blocks need rows only for the files that write their names with underscores.
    static let ideogramRows: [Row] = [
        Row("layers.{block}.attention.to_q", "layers.{block}.attention.to_q", .none),
        Row("layers.{block}.attention.to_k", "layers.{block}.attention.to_k", .none),
        Row("layers.{block}.attention.to_v", "layers.{block}.attention.to_v", .none),
        Row("layers.{block}.attention.to_out.0", "layers.{block}.attention.to_out", .none),
        Row("layers.{block}.attention.to_out", "layers.{block}.attention.to_out", .none),
        Row("layers.{block}.attention.qkv", "layers.{block}.attention.to_q", .q),
        Row("layers.{block}.attention.qkv", "layers.{block}.attention.to_k", .k),
        Row("layers.{block}.attention.qkv", "layers.{block}.attention.to_v", .v),
        Row("layers.{block}.attention.o", "layers.{block}.attention.to_out", .none),
        Row("layers.{block}.feed_forward.w1", "layers.{block}.feed_forward.w1", .none),
        Row("layers.{block}.feed_forward.w2", "layers.{block}.feed_forward.w2", .none),
        Row("layers.{block}.feed_forward.w3", "layers.{block}.feed_forward.w3", .none),
        Row("layers.{block}.adaln_modulation", "layers.{block}.adaln_modulation", .none),
    ] + ["input_proj", "ref_latent_proj", "llm_cond_proj", "adaln_proj", "t_embedding.mlp_in", "t_embedding.mlp_out",
         "final_layer.linear", "final_layer.adaln_modulation"].map { Row($0, $0, .none) }

    enum Matrix {
        /// `lora_A` (`lora_down`): [rank, in].
        case down
        /// `lora_B` (`lora_up`): [out, rank].
        case up
        case alpha
    }

    let table: Table
    private let rows: [String: [Row]]
    /// A dotted source with underscores for its dots → the source: Kohya's (`lora_unet_…`) and
    /// LyCORIS's (`lycoris_…`) keys are looked up through it.
    private let underscored: [String: String]

    public init(_ table: Table) {
        self.table = table
        rows = Dictionary(grouping: table.rows, by: \.source)
        underscored = Dictionary(rows.keys.map { (Self.underscoredForm($0), $0) }, uniquingKeysWith: { first, _ in first })
    }

    // MARK: Keys

    static let prefixes = ["base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer."]
    static let underscoredPrefixes = ["lora_unet_", "lycoris_"]
    /// The matrix names mflux's mappings accept, each with or without `.default` and `.weight`.
    private static let matrixSuffixes: [(suffix: String, matrix: Matrix)] = {
        var suffixes: [(String, Matrix)] = []
        for (name, matrix) in [("lora_A", Matrix.down), ("lora_B", .up), ("lora_down", .down), ("lora_up", .up),
                               ("lora.down", .down), ("lora.up", .up)] {
            for tail in [".default.weight", ".weight", ".default", ""] { suffixes.append((".\(name)\(tail)", matrix)) }
        }
        suffixes.append((".alpha", .alpha))
        return suffixes
    }()

    /// The path a key names, without the prefixes and the matrix name, and which matrix it holds;
    /// nil for a key that is not a LoRA matrix (`dora_scale`, LoKr's factors, metadata).
    static func parse(_ key: String) -> (path: String, matrix: Matrix)? {
        guard let (suffix, matrix) = matrixSuffixes.first(where: { key.hasSuffix($0.suffix) }) else { return nil }
        var path = String(key.dropLast(suffix.count))
        var stripped = true
        while stripped {
            stripped = false
            for prefix in prefixes where path.hasPrefix(prefix) {
                path.removeFirst(prefix.count)
                stripped = true
            }
        }
        return (path, matrix)
    }

    static func underscoredForm(_ path: String) -> String {
        path.replacingOccurrences(of: ".", with: "_")
    }

    // MARK: Lookup

    /// The path with the table's renames made, on whole segments; an underscored path (Kohya's)
    /// gets them with underscores for the dots.
    func renamed(_ path: String) -> String {
        let renames = table.renames
        guard !renames.isEmpty else { return path }
        for prefix in Self.underscoredPrefixes where path.hasPrefix(prefix) {
            var rest = "_" + path.dropFirst(prefix.count) + "_"
            for (from, to) in renames {
                rest = rest.replacingOccurrences(of: Self.underscoredForm(from), with: Self.underscoredForm(to))
            }
            return prefix + rest.dropFirst().dropLast()
        }
        var dotted = "." + path + "."
        for (from, to) in renames { dotted = dotted.replacingOccurrences(of: from, with: to) }
        return String(dotted.dropFirst().dropLast())
    }

    /// The layers a path adapts (`{block}` filled in) and the part of the up matrix each takes;
    /// empty when no row names it.
    func targets(of path: String) -> [(path: String, split: Split)] {
        var underscoredPath: String?
        for prefix in Self.underscoredPrefixes where path.hasPrefix(prefix) {
            underscoredPath = String(path.dropFirst(prefix.count))
        }
        for (template, block) in Self.templates(of: underscoredPath ?? path) {
            let source = underscoredPath == nil ? template : underscored[template]
            guard let source, let matches = rows[source] else { continue }
            return matches.map { row in
                (block.map { row.target.replacingOccurrences(of: "{block}", with: String($0)) } ?? row.target, row.split)
            }
        }
        return []
    }

    /// The path as it is, then with each of its numbers in turn as `{block}`.
    static func templates(of path: String) -> [(template: String, block: Int?)] {
        var templates: [(String, Int?)] = [(path, nil)]
        var index = path.startIndex
        while index < path.endIndex {
            guard path[index].isASCII, path[index].isNumber else {
                index = path.index(after: index)
                continue
            }
            var end = index
            while end < path.endIndex, path[end].isASCII, path[end].isNumber { end = path.index(after: end) }
            if let number = Int(path[index ..< end]) {
                templates.append((path.replacingCharacters(in: index ..< end, with: "{block}"), number))
            }
            index = end
        }
        return templates
    }
}
