// Writes TurboMLX/Resources/Acknowledgements.txt, the licenses of the code in the app, which
// Settings → About shows: the projects the engine's ports follow (Engine/Licenses), the engine's
// Swift packages (Engine/Package.resolved, read from the checkouts of the engine's last build),
// the libraries MLX carries inside mlx-swift, and the app's own packages (Sparkle; the project's
// Package.resolved, read from build/SourcePackages). The Apache License is written out once, with
// each package's NOTICE. Run it after changing dependencies:
//
//   scripts/build-engine.sh
//   xcodebuild -resolvePackageDependencies -project TurboMLX.xcodeproj -scheme TurboMLX \
//     -clonedSourcePackagesDirPath build/SourcePackages
//   swift scripts/make-acknowledgements.swift

import Foundation

let checkouts = "build/engine/SourcePackages/checkouts"
let appCheckouts = "build/SourcePackages/checkouts"
let output = "TurboMLX/Resources/Acknowledgements.txt"

struct Component {
    let name: String
    let url: String
    let version: String?
    /// The folder holding its LICENSE (and NOTICE), or the license file itself.
    let licensePath: String
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("make-acknowledgements: \(message)\n".utf8))
    exit(1)
}

func read(_ path: String) -> String {
    guard let text = try? String(contentsOfFile: path, encoding: .utf8) else { fail("cannot read \(path)") }
    return text.trimmingCharacters(in: .whitespacesAndNewlines)
}

/// The first file in `folder` whose name starts with one of `prefixes` (LICENSE, LICENSE.txt…).
func file(in folder: String, named prefixes: [String]) -> String? {
    let names = ((try? FileManager.default.contentsOfDirectory(atPath: folder)) ?? []).sorted()
    for prefix in prefixes {
        if let name = names.first(where: { $0.uppercased().hasPrefix(prefix) }) { return "\(folder)/\(name)" }
    }
    return nil
}

func isApache(_ text: String) -> Bool {
    text.contains("Apache License") && text.contains("Version 2.0")
}

// The projects the ports follow: Engine/Licenses/<name>.txt.
let ported: [(name: String, url: String, use: String)] = [
    ("mflux", "https://github.com/mflux-community/mflux", "the image families, module for module"),
    ("ltx-2-mlx", "https://github.com/dgrauet/ltx-2-mlx", "LTX-2.3, video and sound"),
    ("SenseNova-U1", "https://github.com/OpenSenseNova/SenseNova-U1", "SenseNova-U1.5, from SenseTime's own code"),
    ("MOSS-Image", "https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT", "MOSS-Image, from OpenMOSS's own pipeline"),
    ("Ideogram", "https://github.com/ideogram-oss/ideogram4.6", "Ideogram 4.6, from Ideogram's own code; its weights come under their own license"),
    ("Idol", "https://github.com/speridlabs/idol-sdk", "Idol, from Sperid Labs' own code (idol-sdk)"),
    ("BiRefNet", "https://github.com/ZhengPeng7/BiRefNet", "the cutout of the picture Idol makes an object of"),
    ("DINOv3", "https://github.com/facebookresearch/dinov3", "DINOv3 ViT-H+/16, which reads Idol's picture; its weights come under this license"),
    ("mlx-serve", "https://github.com/ddalcu/mlx-serve", "Idol's deformable convolution kernel and its GLB of discs"),
    ("MiniMax-Music3", "https://huggingface.co/MiniMaxAI/MiniMax-Music3", "MiniMax-Music3; its weights come under this license"),
    ("mlx-audio", "https://github.com/Blaizzy/mlx-audio", "MiniMax-Music3, from its MLX port"),
    ("minimax-music3-mlx", "https://github.com/mikolaj92/minimax-music3-mlx", "MiniMax-Music3: the MLX port mlx-audio's follows"),
    ("diffusers", "https://github.com/huggingface/diffusers", "MiniMax-Music3's prompt, from the official integration"),
    ("MOSS-TTS", "https://github.com/OpenMOSS/MOSS-TTS", "MOSS-SoundEffect, from OpenMOSS's own pipeline (moss_soundeffect_v2)"),
    ("ftfy", "https://github.com/rspeer/python-ftfy", "MOSS-SoundEffect's prompt cleaning, which follows its fixes"),
    ("mlx-vlm", "https://github.com/Blaizzy/mlx-vlm", "Describe Image's Qwen2.5-VL, from its MLX port"),
    ("mlx-lm", "https://github.com/ml-explore/mlx-lm", "the mixture-of-experts layers and the gated delta rule's kernel"),
    ("mlx-swift-lm", "https://github.com/ml-explore/mlx-swift-lm", "the mixture-of-experts layers"),
    ("Pillow", "https://github.com/python-pillow/Pillow", "its bicubic and Lanczos resizes, for the pictures edits start from"),
    ("tokenizers", "https://github.com/huggingface/tokenizers", "the tokenizer, which follows its BPE"),
]

// The app's own code written after other projects' code: Engine/Licenses/<name>.txt too.
let appPorted: [(name: String, url: String, use: String)] = [
    ("fpzip", "https://github.com/LLNL/fpzip", "reading Draw Things' pictures when it packs them"),
]

/// The packages a Package.resolved pins, with their licenses in `checkouts`.
func resolvedPackages(resolvedAt path: String, checkouts: String, hint: String) -> [Component] {
    guard let data = FileManager.default.contents(atPath: path),
          let resolved = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let pins = resolved["pins"] as? [[String: Any]]
    else { fail("cannot read \(path)") }
    guard FileManager.default.fileExists(atPath: checkouts) else { fail("no \(checkouts): \(hint)") }
    return pins.map { pin in
        let identity = pin["identity"] as? String ?? "?"
        let location = (pin["location"] as? String ?? "").replacingOccurrences(of: ".git", with: "")
        let version = (pin["state"] as? [String: Any])?["version"] as? String
        return Component(name: location.split(separator: "/").last.map(String.init) ?? identity, url: location,
                         version: version, licensePath: "\(checkouts)/\(identity)")
    }
}

// The engine's packages and the app's, as resolved.
var packages = resolvedPackages(resolvedAt: "Engine/Package.resolved", checkouts: checkouts, hint: "run scripts/build-engine.sh first")
    + resolvedPackages(resolvedAt: "TurboMLX.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved",
               checkouts: appCheckouts, hint: "resolve the app's packages into build/SourcePackages (see above)")
packages.sort { $0.name.lowercased() < $1.name.lowercased() }

// Inside mlx-swift: the MLX core and the libraries it compiles in.
let cmlx = "\(checkouts)/mlx-swift/Source/Cmlx"
let bundled: [Component] = [
    Component(name: "MLX", url: "https://github.com/ml-explore/mlx", version: nil, licensePath: "\(cmlx)/mlx"),
    Component(name: "MLX C", url: "https://github.com/ml-explore/mlx-c", version: nil, licensePath: "\(cmlx)/mlx-c"),
    Component(name: "{fmt}", url: "https://github.com/fmtlib/fmt", version: nil, licensePath: "\(cmlx)/fmt"),
    Component(name: "JSON for Modern C++", url: "https://github.com/nlohmann/json", version: nil, licensePath: "\(cmlx)/json"),
    Component(name: "metal-cpp", url: "https://developer.apple.com/metal/cpp/", version: nil, licensePath: "\(cmlx)/metal-cpp"),
]

// Lines of at most 80 characters, like the license texts that follow.
var text = """
    Turbo MLX: acknowledgements

    Turbo MLX is © 2026 Stefano Rinaldo. Its source code is available under the
    MIT License with the Commons Clause, which does not allow selling it:
    https://github.com/rinste/turbo-mlx

    It is built on open-source software; thank you to its authors. The models
    are not part of the app: each one is downloaded from Hugging Face under its
    own license (Settings → About).

    The engine's Swift ports follow these projects:


    """
for project in ported {
    text += "  \(project.name): \(project.use)\n    \(project.url)\n"
}
text += "\nThe app's own Swift code follows:\n\n"
for project in appPorted {
    text += "  \(project.name): \(project.use)\n    \(project.url)\n"
}
// Data rather than code: the engine's resource bundle carries SeedVR2's text embedding, which is
// under the Apache License (listed with the packages that use it below).
text += """

    The engine contains SeedVR2's fixed text embedding (pos_emb), from
    ByteDance's SeedVR2 under the Apache License 2.0, as mflux ships it:

      SeedVR2
        https://github.com/ByteDance-Seed/SeedVR

    """
text += "\nThe app contains these libraries:\n\n"
for component in packages + bundled {
    text += "  \(component.name)\(component.version.map { " \($0)" } ?? "")\n    \(component.url)\n"
}

var apacheText: String?
var apacheUsers: [String] = []
var notices: [(String, String)] = []
var sections: [(String, String)] = []

for project in ported + appPorted {
    let license = read("Engine/Licenses/\(project.name).txt")
    if isApache(license) {
        // Written out once below with the packages under it.
        apacheText = apacheText ?? license.components(separatedBy: "END OF TERMS AND CONDITIONS").first.map {
            $0.trimmingCharacters(in: .whitespacesAndNewlines) + "\n\nEND OF TERMS AND CONDITIONS"
        }
        apacheUsers.append(project.name)
    } else {
        sections.append((project.name, license))
    }
}
for component in packages + bundled {
    guard let path = file(in: component.licensePath, named: ["LICENSE", "COPYING"]) else {
        fail("no license for \(component.name) in \(component.licensePath)")
    }
    let license = read(path)
    if isApache(license) {
        // The standard text once; what a project adds after it is an extra permission.
        apacheText = apacheText ?? license.components(separatedBy: "END OF TERMS AND CONDITIONS").first.map {
            $0.trimmingCharacters(in: .whitespacesAndNewlines) + "\n\nEND OF TERMS AND CONDITIONS"
        }
        apacheUsers.append(component.name)
    } else {
        sections.append((component.name, license))
    }
    if let notice = file(in: component.licensePath, named: ["NOTICE"]) {
        notices.append((component.name, read(notice)))
    }
}

/// `words` joined by spaces into lines of at most 80 characters.
func wrap(_ words: [String]) -> String {
    var lines = [""]
    for word in words {
        if !lines[lines.count - 1].isEmpty, lines[lines.count - 1].count + 1 + word.count > 80 { lines.append("") }
        lines[lines.count - 1] += (lines[lines.count - 1].isEmpty ? "" : " ") + word
    }
    return lines.joined(separator: "\n")
}

let rule = String(repeating: "=", count: 80)
for (name, license) in sections {
    text += "\n\(rule)\n\(name)\n\(rule)\n\n\(license)\n"
}
apacheUsers.append("SeedVR2's text embedding")
if let apacheText {
    let list = apacheUsers.dropLast().joined(separator: ", ") + ", and " + apacheUsers[apacheUsers.count - 1]
    let users = wrap(("The license of " + list + ":").split(separator: " ").map(String.init))
    text += "\n\(rule)\nApache License 2.0\n\(rule)\n\n\(users)\n\n\(apacheText)\n"
}
for (name, notice) in notices {
    text += "\n\(rule)\nNOTICE of \(name)\n\(rule)\n\n\(notice)\n"
}

do {
    try text.write(toFile: output, atomically: true, encoding: .utf8)
} catch {
    fail("cannot write \(output): \(error.localizedDescription)")
}
print("Wrote \(output): \(sections.count) licenses, the Apache License for \(apacheUsers.count) components, \(notices.count) notices.")
