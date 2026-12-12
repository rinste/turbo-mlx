import Foundation

/// A LoRA file and its strength, as `--lora` and `--lora-scale` give them.
struct LoRAOption: Equatable, Sendable {
    var path: String
    var scale: Double
}

/// What `turbo generate` (and `turbo upscale`) was asked for, before the model's defaults fill the rest.
struct GenerateOptions: Equatable, Sendable {
    var model: String
    var prompt: String?
    var negativePrompt: String?
    var size: PixelSize?
    var aspect: AspectRatio?
    var resolution: Int?
    var steps: Int?
    var guidance: Double?
    var seed: Int?
    var count = 1
    /// The input pictures: the one an edit starts from (several for FLUX.2 Klein), a clip's first
    /// frame, the picture to upscale or to make a 3D object of.
    var images: [String] = []
    var lastImage: String?
    /// Applied together, in order.
    var loras: [LoRAOption] = []
    /// Image to image: how far the image may go from the picture it starts from (`--strength`).
    var strength: Double?
    /// Seconds: a clip's, a song's (its longest) or a sound effect's.
    var duration: Double?
    var fps: Int?
    var autoDuration = false
    var quality = false
    var saveMemory: Bool?
    var halfPrecision = false
    var transparent = false
    var lyrics: String?
    var lyricsFile: String?
    var instrumental = false
    var gaussians: Int?
    var objectMode: String?
    var upscale: Double?
    var softness: Double?
    var output: String?
    var outDirectory: String?
    var json = false
    var yes = false
    var wait = false

    init(model: String) {
        self.model = model
    }
}

enum Command: Equatable, Sendable {
    case help(String?)
    case version
    case models(installedOnly: Bool, json: Bool)
    case download(model: String, quality: Bool, json: Bool)
    case remove(model: String, yes: Bool)
    case generate(GenerateOptions)
    case doctor(json: Bool)
    case link(directory: String?)
}

struct ParsedCommand: Equatable, Sendable {
    var command: Command
    /// `--models-dir`: the Hugging Face hub cache to use instead of the app's.
    var modelsDirectory: String?
}

/// The command line, read by hand as the engine's own subcommands are (no dependency): a
/// subcommand, its positional arguments, then options in any order.
enum Arguments {
    static let commands = ["models", "download", "remove", "generate", "upscale", "doctor", "link"]

    static func parse(_ arguments: [String]) throws -> ParsedCommand {
        var words: [String] = []
        var modelsDirectory: String?
        var iterator = arguments.makeIterator()
        while let word = iterator.next() {
            if word == "--models-dir" {
                guard let value = iterator.next() else { throw CLIError.usage("--models-dir needs a folder") }
                modelsDirectory = value
            } else {
                words.append(word)
            }
        }
        return ParsedCommand(command: try command(words), modelsDirectory: modelsDirectory)
    }

    private static func command(_ words: [String]) throws -> Command {
        guard let name = words.first else { return .help(nil) }
        let rest = Array(words.dropFirst())
        if rest.contains("--help") || rest.contains("-h") { return .help(commands.contains(name) ? name : nil) }
        switch name {
        case "help", "--help", "-h":
            return .help(rest.first)
        case "version", "--version", "-v":
            return .version
        case "models":
            var reader = Reader(rest, command: name)
            var installed = false, json = false
            while let option = try reader.nextOption() {
                switch option {
                case "--installed": installed = true
                case "--json": json = true
                default: throw reader.unknown(option)
                }
            }
            try reader.expectPositionals(0)
            return .models(installedOnly: installed, json: json)
        case "download":
            var reader = Reader(rest, command: name)
            var quality = false, json = false
            while let option = try reader.nextOption() {
                switch option {
                case "--quality": quality = true
                case "--json": json = true
                default: throw reader.unknown(option)
                }
            }
            let model = try reader.positional("a model (see turbo models)")
            try reader.expectPositionals(1)
            return .download(model: model, quality: quality, json: json)
        case "remove":
            var reader = Reader(rest, command: name)
            var yes = false
            while let option = try reader.nextOption() {
                switch option {
                case "--yes", "-y": yes = true
                default: throw reader.unknown(option)
                }
            }
            let model = try reader.positional("a model (see turbo models --installed)")
            try reader.expectPositionals(1)
            return .remove(model: model, yes: yes)
        case "doctor":
            var reader = Reader(rest, command: name)
            var json = false
            while let option = try reader.nextOption() {
                guard option == "--json" else { throw reader.unknown(option) }
                json = true
            }
            try reader.expectPositionals(0)
            return .doctor(json: json)
        case "link":
            var reader = Reader(rest, command: name)
            while let option = try reader.nextOption() { throw reader.unknown(option) }
            guard reader.positionals.count <= 1 else { throw CLIError.usage("turbo link takes one folder at most\n\n" + help(name)) }
            return .link(directory: reader.positionals.first)
        case "generate":
            return .generate(try generate(rest))
        case "upscale":
            return .generate(try upscale(rest))
        default:
            throw CLIError.usage("unknown command \(name)\n\n" + overview)
        }
    }

    private static func generate(_ words: [String]) throws -> GenerateOptions {
        var reader = Reader(words, command: "generate")
        var options = GenerateOptions(model: "")
        // A --lora-scale before the first --lora is that one's.
        var firstScale: Double?
        while let option = try reader.nextOption() {
            if try readShared(option, into: &options, reader: &reader) { continue }
            switch option {
            case "--prompt", "-p": options.prompt = try reader.value(option)
            case "--negative", "--negative-prompt": options.negativePrompt = try reader.value(option)
            case "--size": options.size = try size(reader.value(option))
            case "--aspect":
                let value = try reader.value(option)
                guard let aspect = AspectRatio(rawValue: value) else {
                    throw CLIError.usage("--aspect is one of \(AspectRatio.allCases.map(\.rawValue).joined(separator: ", ")), not \(value)")
                }
                options.aspect = aspect
            case "--resolution": options.resolution = try reader.integer(option, in: 256...4096)
            case "--steps": options.steps = try reader.integer(option, in: 1...1000)
            case "--guidance": options.guidance = try reader.number(option, in: 0...30)
            case "--count", "-n": options.count = try reader.integer(option, in: 1...100)
            case "--image", "-i": options.images.append(try reader.value(option))
            case "--last-image": options.lastImage = try reader.value(option)
            case "--strength": options.strength = try reader.number(option, in: GenerationPlan.strengthRange)
            case "--lora":
                options.loras.append(LoRAOption(path: try reader.value(option), scale: options.loras.isEmpty ? firstScale ?? 1 : 1))
            case "--lora-scale":
                let scale = try reader.number(option, in: -4...4)
                if options.loras.isEmpty { firstScale = scale } else { options.loras[options.loras.count - 1].scale = scale }
            case "--duration": options.duration = try reader.number(option, in: 0.1...3600)
            case "--fps": options.fps = try reader.integer(option, in: 1...120)
            case "--auto-duration": options.autoDuration = true
            case "--quality": options.quality = true
            case "--save-memory": options.saveMemory = true
            case "--no-save-memory": options.saveMemory = false
            case "--half-precision": options.halfPrecision = true
            case "--transparent": options.transparent = true
            case "--lyrics": options.lyrics = try reader.value(option)
            case "--lyrics-file": options.lyricsFile = try reader.value(option)
            case "--instrumental": options.instrumental = true
            case "--gaussians": options.gaussians = try reader.integer(option, in: 32_768...1_048_576)
            case "--object-mode":
                let value = try reader.value(option)
                guard ["synthetic", "real"].contains(value) else { throw CLIError.usage("--object-mode is synthetic or real, not \(value)") }
                options.objectMode = value
            case "--scale": options.upscale = Double(try reader.integer(option, in: 2...4))
            case "--softness": options.softness = try reader.number(option, in: 0...1)
            default: throw reader.unknown(option)
            }
        }
        options.model = try reader.positional("a model (see turbo models)")
        if reader.positionals.count > 1 {
            guard options.prompt == nil else { throw CLIError.usage("the prompt is given twice: as an argument and with --prompt") }
            options.prompt = reader.positionals[1]
        }
        try reader.expectPositionals(2)
        guard firstScale == nil || !options.loras.isEmpty else { throw CLIError.usage("--lora-scale goes with --lora") }
        try check(options)
        return options
    }

    /// `turbo upscale <image>`: SeedVR2 on one picture.
    private static func upscale(_ words: [String]) throws -> GenerateOptions {
        var reader = Reader(words, command: "upscale")
        var options = GenerateOptions(model: ModelCatalog.upscalerID)
        options.upscale = 2
        while let option = try reader.nextOption() {
            if try readShared(option, into: &options, reader: &reader) { continue }
            switch option {
            case "--scale": options.upscale = Double(try reader.integer(option, in: 2...4))
            case "--softness": options.softness = try reader.number(option, in: 0...1)
            case "--model": options.model = try reader.value(option)
            default: throw reader.unknown(option)
            }
        }
        options.images = [try reader.positional("the picture to upscale")]
        try reader.expectPositionals(1)
        try check(options)
        return options
    }

    /// The options `generate` and `upscale` share: the seed, where the files go, the output, the run's own.
    private static func readShared(_ option: String, into options: inout GenerateOptions, reader: inout Reader) throws -> Bool {
        switch option {
        case "--seed", "-s": options.seed = try reader.integer(option, in: 0...Int(Int32.max))
        case "--out", "-o": options.output = try reader.value(option)
        case "--out-dir": options.outDirectory = try reader.value(option)
        case "--json": options.json = true
        case "--yes", "-y": options.yes = true
        case "--wait": options.wait = true
        default: return false
        }
        return true
    }

    private static func check(_ options: GenerateOptions) throws {
        if options.size != nil, options.aspect != nil || options.resolution != nil {
            throw CLIError.usage("--size sets both sides: it does not go with --aspect or --resolution")
        }
        if options.lyrics != nil, options.lyricsFile != nil {
            throw CLIError.usage("--lyrics gives the words, --lyrics-file a file of them: give one of them")
        }
        if options.output != nil, options.outDirectory != nil {
            throw CLIError.usage("--out names the file, --out-dir the folder: give one of them")
        }
    }

    static func size(_ text: String) throws -> PixelSize {
        let parts = text.lowercased().split(whereSeparator: { $0 == "x" || $0 == "×" }).compactMap { Int($0) }
        guard parts.count == 2, parts.allSatisfy({ (64...4096).contains($0) }) else {
            throw CLIError.usage("--size is WIDTHxHEIGHT in pixels, 64 to 4096 each (e.g. 1024x768), not \(text)")
        }
        return PixelSize(width: parts[0], height: parts[1])
    }

    /// Walks a subcommand's words: options with their values, the rest kept as positionals.
    private struct Reader {
        var words: [String]
        var index = 0
        var positionals: [String] = []
        var taken = 0
        let command: String

        init(_ words: [String], command: String) {
            self.words = words
            self.command = command
        }

        mutating func nextOption() throws -> String? {
            while index < words.count {
                let word = words[index]
                index += 1
                if word == "--" {
                    positionals += words[index...]
                    index = words.count
                    return nil
                }
                if word.hasPrefix("-"), word.count > 1, Double(word) == nil { return word }
                positionals.append(word)
            }
            return nil
        }

        mutating func value(_ option: String) throws -> String {
            guard index < words.count else { throw CLIError.usage("\(option) needs a value\n\n" + Arguments.help(command)) }
            index += 1
            return words[index - 1]
        }

        mutating func integer(_ option: String, in range: ClosedRange<Int>) throws -> Int {
            let text = try value(option)
            guard let number = Int(text), range.contains(number) else {
                throw CLIError.usage("\(option) is a whole number from \(range.lowerBound) to \(range.upperBound), not \(text)")
            }
            return number
        }

        mutating func number(_ option: String, in range: ClosedRange<Double>) throws -> Double {
            let text = try value(option)
            guard let number = Double(text), range.contains(number) else {
                throw CLIError.usage("\(option) is a number from \(format(range.lowerBound)) to \(format(range.upperBound)), not \(text)")
            }
            return number
        }

        mutating func positional(_ what: String) throws -> String {
            while try nextOption() != nil {}
            guard taken < positionals.count else {
                throw CLIError.usage("turbo \(command) needs \(what)\n\n" + Arguments.help(command))
            }
            taken += 1
            return positionals[taken - 1]
        }

        func expectPositionals(_ count: Int) throws {
            guard positionals.count <= count else {
                let extra = positionals[count...].joined(separator: " ")
                throw CLIError.usage("unexpected \(extra) (quote a prompt with spaces)\n\n" + Arguments.help(command))
            }
        }

        func unknown(_ option: String) -> CLIError {
            CLIError.usage("turbo \(command) has no option \(option)\n\n" + Arguments.help(command))
        }
    }
}

func format(_ number: Double) -> String {
    number.rounded() == number ? String(Int(number)) : String(number)
}

// MARK: Help

extension Arguments {
    static let overview = """
    turbo: Turbo MLX from the command line. Images, clips with sound, songs, sound effects, 3D
    objects and upscales on this Mac's GPU, with the app's models (nothing leaves the Mac).

    Usage:
      turbo models [--installed] [--json]        the catalog: ids, memory, sizes, what is downloaded
      turbo download <model> [--json]            downloads a model (resumable; progress on stderr)
      turbo generate <model> "prompt" [options]  makes one or more files; their paths on stdout
      turbo upscale <image> [--scale 2|3|4]      SeedVR2 on a picture
      turbo remove <model> --yes                 deletes a downloaded model
      turbo doctor [--json]                      this Mac, the models folder, what fits
      turbo link [folder]                        puts `turbo` on the PATH (~/.local/bin by default)
      turbo help <command>                       a command's options, with examples

    Every command takes --models-dir <hub> (or TURBO_MLX_MODELS_DIR) to use another Hugging Face
    cache than the app's. Exit codes: 0 done, 1 failed, 2 bad arguments, 3 model unknown or not
    downloaded, 4 not enough memory, 5 gated model or token needed, 6 busy, 130 interrupted.

    Examples:
      turbo models --installed
      turbo generate z-image-turbo-mflux-q4 "a lighthouse at dusk, film photo" --seed 7
      turbo upscale photo.png --scale 2
    """

    static func help(_ command: String?) -> String {
        switch command {
        case "models":
            return """
            turbo models [--installed] [--json]

            The catalog's models: id (what the other commands take; the part after the slash is
            enough), what they make, the memory they want, their download size, whether they are
            downloaded and fit this Mac. --json gives each one's inputs and defaults too.

            Examples:
              turbo models
              turbo models --installed --json
            """
        case "download":
            return """
            turbo download <model> [--quality] [--json]

            Downloads a model into the app's models folder, with its companion (LTX-2.3's text
            encoder). Resumes where an interrupted download stopped. Prints the model's folder.
            --quality also fetches what LTX's Quality mode needs. Gated models need a Hugging Face
            token (HF_TOKEN, or hf auth login) and their terms accepted on huggingface.co.

            Example:
              turbo download z-image-turbo-mflux-q4
            """
        case "remove":
            return """
            turbo remove <model> --yes

            Deletes a downloaded model from the models folder (all of its versions).

            Example:
              turbo remove z-image-turbo-mflux-q8 --yes
            """
        case "generate":
            return """
            turbo generate <model> ["prompt"] [options]

            Makes one file per seed and prints each path on stdout (with --json, one JSON object
            per line: path, model, seed, size, steps, seconds…). Progress and logs go to stderr.
            Steps, guidance and size default to the model's (turbo models --json shows them).

            Prompt and sampling:
              --prompt, -p TEXT        the prompt (or the second argument)
              --negative TEXT          what to avoid (models with guidance, above 1)
              --steps N  --guidance X  --seed N  --count N (consecutive seeds)
            Size (images, clips):
              --size WxH | --aspect 16:9 [--resolution 1024]  (default: the shape of --image, else
                                       a square). Clips: --resolution 1080, 1440 or 2160 is their
                                       short side, experimental and very slow: start from 1 second
            Inputs:
              --image FILE             picture to edit, to start from, a clip's first frame, to
                                       upscale or make a 3D object of (repeat for several references)
              --strength X             an image that starts from --image: how far it may go from it,
                                       0.05 to 0.95 (0.75 unless given). Z-Image and Qwen-Image;
                                       FLUX.2 Klein, which edits the picture without it
              --last-image FILE        a clip's last frame (LTX)
              --lora FILE [--lora-scale X]  (up to 3, each --lora followed by its own scale)
            Clips, songs, sound effects, 3D:
              --duration SECONDS  --fps 24|25|30  --auto-duration (LTX-2.5)  --quality (LTX)
              --lyrics TEXT | --lyrics-file FILE | --instrumental (MiniMax-Music3)
              --gaussians N  --object-mode synthetic|real (Idol)
            Memory and output:
              --save-memory | --no-save-memory (default: on below 64 GB)  --half-precision
              --transparent (Ming-Image)  --out FILE | --out-dir DIR (default: this folder)
              --json  --yes (download the model first if needed)  --wait (queue behind a
              generation already running in the app or another turbo)

            Examples:
              turbo generate z-image-turbo-mflux-q4 "a red fox in the snow" --aspect 3:2 --seed 7
              turbo generate qwen-image-edit "make it winter" --image photo.png --out winter.png
              turbo generate ltx-2.3-mlx-q4 "waves on a beach at sunset" --duration 5 --json
              turbo generate MiniMax-Music3-4bit "lo-fi piano, rainy night" --instrumental --duration 60
            """
        case "upscale":
            return """
            turbo upscale <image> [--scale 2|3|4] [--softness 0…1] [--out FILE] [--json]

            SeedVR2 3B on one picture: 2, 3 or 4 times the size, with sharper detail.

            Example:
              turbo upscale photo.png --scale 3 --out photo-3x.png
            """
        case "doctor":
            return """
            turbo doctor [--json]

            This Mac (chip, memory, macOS), the models folder and its free space, the models
            downloaded and those that fit, whether a generation is running.

            Example:
              turbo doctor --json
            """
        case "link":
            return """
            turbo link [folder]

            Links this turbo into a folder on the PATH (~/.local/bin unless given), so `turbo`
            works from any shell. The link follows the app's updates.

            Example:
              turbo link /usr/local/bin
            """
        default:
            return overview
        }
    }
}
