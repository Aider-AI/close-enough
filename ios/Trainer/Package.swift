// swift-tools-version:5.9
// The per-user trainer: a LoRA on the judge (SmolLM2-135M), trained with MLX Swift on the typist's own sends. It
// builds for macOS, for parity checks against PyTorch (scripts/mlx_reference.py), and for iOS.
// SwiftPM on the command line cannot build MLX's Metal shaders: build with xcodebuild (see Sources/Tool/main.swift).
import PackageDescription

let package = Package(
    name: "KBTrain",
    platforms: [.macOS("14.0"), .iOS(.v17)],
    products: [.library(name: "KBTrain", targets: ["KBTrain"]), .executable(name: "kbtrain", targets: ["kbtrain"])],
    dependencies: [.package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.0")],
    targets: [
        .target(name: "KBTrain", dependencies: [.product(name: "MLX", package: "mlx-swift"),
                                                .product(name: "MLXRandom", package: "mlx-swift")]),
        .executableTarget(name: "kbtrain", dependencies: ["KBTrain"], path: "Sources/Tool"),  // not Sources/kbtrain: the disk ignores case
    ]
)
