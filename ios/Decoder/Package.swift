// swift-tools-version:5.9
// The decoder for the phone: a Swift port of kb/. It builds for macOS, for parity tests against the Python decoder,
// and for iOS, for the keyboard.
import Foundation
import PackageDescription

// The repo's root, for llama.cpp's headers and library: the build's working folder is not this one.
let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().path

let package = Package(
    name: "KBDecoder",
    platforms: [.macOS(.v13), .iOS(.v16)],
    products: [.library(name: "KBDecoder", targets: ["KBDecoder"])],
    targets: [
        .target(name: "KBDecoder"),
        // llama.cpp for the Mac checks only (vendor/build/macosx, scripts/build_llama.sh). The keyboard links its own
        // library, and compiles ios/Judge/llama_judge.c itself.
        .target(name: "CJudge", cSettings: [.unsafeFlags(["-I\(repo)/vendor/llama.cpp/include", "-I\(repo)/vendor/llama.cpp/ggml/include"])]),
        .target(name: "KBJudge", dependencies: ["KBDecoder", "CJudge"]),
        .executableTarget(name: "kbcheck", dependencies: ["KBDecoder", "CJudge", "KBJudge"],
                          linkerSettings: [.unsafeFlags(["-L\(repo)/vendor/build/macosx", "-lllama", "-lc++"]),
                                           .linkedFramework("Accelerate")]),
    ]
)
