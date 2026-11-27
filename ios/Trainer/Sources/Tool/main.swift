// The Mac's check of the MLX trainer against PyTorch (scripts/mlx_reference.py writes the examples and the start).
//
//   cd ios/Trainer && xcodebuild build -scheme kbtrain -destination 'platform=macOS' -configuration Release \
//       -derivedDataPath .build-xcode -quiet
//   B=ios/Trainer/.build-xcode/Build/Products/Release/kbtrain
//   $B loss data/models/smollm2-135m data/phone/train-examples-sends.json
//   $B train data/models/smollm2-135m data/phone/train-examples-sends.json --out ADAPTER.gguf
//       [--init data/phone/train-init-a.safetensors] [--dropout 0.05] [--epochs 8] [--own-order] [--seed 0]
//       [--report results/mlx_parity/<UTC>-NAME.json] [--peft DIR] [--fused] [--micro N] [--eval-batch N]
//       [--patience N]
//
// "loss": the base judge's held-out loss. "train": trains the LoRA and writes the adapter (llama.cpp's GGUF). With
// --init, the LoRA starts from PyTorch's A matrices (else MLX draws them). --peft also writes it in PEFT's format,
// for llama.cpp's converter. The training order is the file's (Python's) unless --own-order.
import Foundation
import KBTrain
import MLX

struct ExampleFile: Decodable {
    struct E: Decodable { let ids: [Int32]; let prompt: Int }
    let layers: [Int]
    let rank: Int
    let alpha: Float
    let val: [E]
    let train: [E]
    let orders: [[Int]]?
}

func fail(_ s: String) -> Never {
    FileHandle.standardError.write(Data((s + "\n").utf8))
    exit(1)
}

let args = CommandLine.arguments
guard args.count >= 4 else { fail("usage: kbtrain loss|train MODEL_DIR EXAMPLES.json [options]") }
func opt(_ k: String) -> String? { args.firstIndex(of: k).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }
let t0 = Date()
let stamp = ISO8601DateFormatter().string(from: t0)
let file = try JSONDecoder().decode(ExampleFile.self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
let val = file.val.map { Example(ids: $0.ids, prompt: $0.prompt) }
let train = file.train.map { Example(ids: $0.ids, prompt: $0.prompt) }
let judge = try Judge(dir: URL(fileURLWithPath: args[2]))
let lora = LoRASet(layers: Array(file.layers[0]...file.layers[1]), rank: file.rank, alpha: file.alpha)
var o = TrainOptions()
if let s = opt("--dropout") { o.dropout = Float(s)! }
if let s = opt("--epochs") { o.epochs = Int(s)! }
if let s = opt("--seed") { o.seed = UInt64(s)! }
if let s = opt("--micro") { o.micro = Int(s)! }
if let s = opt("--eval-batch") { o.evalBatch = Int(s)! }
if let s = opt("--patience") { o.patience = Int(s)! }
judge.fused = args.contains("--fused")
let trainer = Trainer(judge: judge, lora: lora, opt: o)
print(String(format: "after the load: %.0f MB active, peak %.0f MB", Double(Memory.activeMemory) / 1e6,
             Double(Memory.peakMemory) / 1e6))
Memory.peakMemory = 0  // resets it: the peaks below are the loss's or the training's
print("\(train.count) training and \(val.count) held-out examples; \(val.map(\.tokens).reduce(0, +)) held-out tokens; "
      + "load \(String(format: "%.1f", Date().timeIntervalSince(t0))) s")

switch args[1] {
case "loss":
    let p = try lora.start(judge, initA: nil)
    print(String(format: "base held-out loss %.5f nats/token (%.1f s; peak memory %.0f MB)", trainer.loss(val, p),
                 Date().timeIntervalSince(t0), Double(Memory.peakMemory) / 1e6))
case "train":
    guard let out = opt("--out") else { fail("train needs --out") }
    let initA = try opt("--init").map { try loadArrays(url: URL(fileURLWithPath: $0)) }
    let start = try lora.start(judge, initA: initA)
    let r = trainer.train(train, heldOut: val, start: start, orders: args.contains("--own-order") ? nil : file.orders)
    try writeLoRAGGUF(r.params, lora: lora, cfg: judge.cfg, name: "KeyboardLab user adapter", to: URL(fileURLWithPath: out))
    print("kept epoch \(r.keptEpoch); wrote \(out)")
    if let dir = opt("--peft") {
        try writePEFT(r.params, lora: lora, base: args[2], to: URL(fileURLWithPath: dir))
        print("wrote \(dir)")
    }
    if let rep = opt("--report") {
        let git = Process()
        git.executableURL = URL(fileURLWithPath: "/usr/bin/git")
        git.arguments = ["rev-parse", "HEAD"]
        let pipe = Pipe()
        git.standardOutput = pipe
        try git.run()
        git.waitUntilExit()
        let commit = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)!
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let d: [String: Any] = [
            "commit": commit, "command": args.joined(separator: " "), "start": stamp, "mlx_swift": "0.33.0",
            "train": train.count, "held_out": val.count, "base_held_out_loss": r.baseHeldOut,
            "first_batches": r.firstBatches, "kept_epoch": r.keptEpoch,
            "epochs": r.epochs.map { ["epoch": $0.epoch, "train": $0.train, "held_out": $0.heldOut, "seconds": $0.seconds] },
            "peak_memory_bytes": Memory.peakMemory, "seconds": Date().timeIntervalSince(t0),
        ]
        try JSONSerialization.data(withJSONObject: d, options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(fileURLWithPath: rep))
        print("wrote \(rep)")
    }
default:
    fail("unknown command \(args[1])")
}
