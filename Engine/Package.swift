// swift-tools-version: 6.0
import PackageDescription

// The native engine of Turbo MLX: the catalog's families (FLUX.2 Klein, MOSS-Image, Ideogram 4.6, Z-Image Turbo,
// Qwen-Image, Qwen-Image Edit, Ming-Image, SenseNova-U1.5, LTX-2, the SeedVR2 upscaler) on MLX Swift, speaking the app's JSON protocol. Build it with Xcode or `xcodebuild`
// (the Metal shaders of mlx-swift need them), see README.md.
let package = Package(
    name: "TurboEngine",
    platforms: [.macOS(.v15)],
    products: [
        .executable(name: "turbo-engine", targets: ["turbo-engine"]),
        .executable(name: "turbo", targets: ["turbo"]),
        .library(name: "TurboEngineCore", targets: ["TurboEngineCore"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.32.3"),
    ],
    targets: [
        .target(
            name: "TurboEngineCore",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ],
            // SeedVR2's fixed text embedding, as mflux ships it.
            resources: [.copy("Resources/seedvr2_pos_emb.safetensors")],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .executableTarget(
            name: "turbo-engine",
            dependencies: ["TurboEngineCore"],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        // The command-line tool's logic: arguments, the catalog's models, the requests, the output
        // contract. Foundation only (no MLX), so its tests build and run on any Mac, GPU or not.
        // `Shared/` links the app's own catalog, model folder and downloader files
        // (TurboMLX/Models, TurboMLX/Services): one catalog for the app and the tool.
        .target(
            name: "TurboCLIKit",
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        // `turbo`: TurboCLIKit with the engine in-process. Unlike `turbo-engine` it is signed
        // without the sandbox, so it runs from a terminal (scripts/embed-engine.sh).
        .executableTarget(
            name: "turbo",
            dependencies: ["TurboCLIKit", "TurboEngineCore"],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(
            name: "TurboCLIKitTests",
            dependencies: ["TurboCLIKit"],
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        // The catalog against the engine it drives: needs MLX built, so it is a target of its own.
        .testTarget(
            name: "EngineCatalogTests",
            dependencies: ["TurboCLIKit", "TurboEngineCore"],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
