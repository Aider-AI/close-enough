#if KB_DEV
import CryptoKit
import Foundation
import KBDecoder
import KBTrain
import MLX
import MLXRandom
import SwiftUI
import UIKit

/// Per-user learning in the Debug app: the "Train now" button. On the phone, with the app open (iOS gives no GPU
/// to an app in the background):
/// 1. The sends: the keyboard's (LearnStore.sends) and the seed from the Mac (Documents/seed-sends.jsonl), one per
///    time stamp, picked as scripts/finetune_judge.py picks them.
/// 2. The examples: the judge's prompt and the send, in llama.cpp's tokens (a check on 615 sends gave the same ids
///    as transformers').
/// 3. The training: ios/Trainer's recipe (the top-10 LoRA, checked against PyTorch), with the latest tenth of the
///    sends held out, and a stop after 2 epochs with no new lowest held-out loss.
/// 4. The gate: the held-out sends replayed through the keyboard's decoder, with the base judge and with the new
///    adapter, and scored against the sent text as kb/yardstick.py scores (words only). The adapter is kept only if
///    it makes no more word errors than the base judge.
/// 5. A kept adapter goes to LearnStore.adapter; the keyboard loads it at its next start. Each run's numbers (no
///    text) go to Documents/learn-runs.jsonl, and its lines to Documents/learn.log.
final class Learner: ObservableObject, @unchecked Sendable {
    @MainActor @Published var lines: [String] = []
    @MainActor @Published var running = false
    @MainActor @Published var summary = ""

    static let minSends = 300  // below a few hundred sends, the LoRA gave no gain
    private let lock = NSLock()
    private var cancelled = false
    private let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]

    private var isCancelled: Bool { lock.lock(); defer { lock.unlock() }; return cancelled }

    /// The keyboard's bundle inside the app: the decoder's files and the base judge are there.
    private var keys: Bundle? {
        Bundle.main.builtInPlugInsURL.flatMap { Bundle(url: $0.appendingPathComponent("KeyboardLabKeys.appex")) }
    }

    // MARK: - the screen

    @MainActor func refresh() {
        let n = usable(load()).count
        var s = "\(n) sends saved on this iPhone."
        if n < Self.minSends { s += " Training needs \(Self.minSends)." }
        if LearnStore.learned() != nil, let u = LearnStore.adapterInfo, let d = try? Data(contentsOf: u),
           let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
            s += " The keyboard uses what it learned on \(o["created"] as? String ?? "?")"
            if let b = o["base_errors"] as? Int, let a = o["adapter_errors"] as? Int, let w = o["words"] as? Int {
                s += ": \(a) word errors against \(b) without it, on your latest \(w) words."
            }
        } else {
            s += " The keyboard uses the adapter it was built with."
        }
        summary = s
    }

    @MainActor func start() {
        guard !running else { return }
        running = true
        lines = []
        lock.lock(); cancelled = false; lock.unlock()
        UIApplication.shared.isIdleTimerDisabled = true
        let t = Thread { [self] in
            run()
            DispatchQueue.main.async {
                self.running = false
                UIApplication.shared.isIdleTimerDisabled = false
                self.refresh()
            }
        }
        t.qualityOfService = .userInitiated
        t.stackSize = 16 << 20
        t.start()
    }

    /// The app went to the background: stop at the next batch or send. The adapter in use does not change.
    func cancel() {
        lock.lock(); cancelled = true; lock.unlock()
    }

    @MainActor func forget() {
        for u in [LearnStore.adapter, LearnStore.adapterInfo].compactMap({ $0 }) { try? FileManager.default.removeItem(at: u) }
        refresh()
    }

    private func say(_ s: String) {
        let line = "\(Self.clock()) \(s)"
        let u = docs.appendingPathComponent("learn.log")
        if !FileManager.default.fileExists(atPath: u.path) { FileManager.default.createFile(atPath: u.path, contents: nil) }
        if let h = try? FileHandle(forWritingTo: u) {
            _ = try? h.seekToEnd()
            h.write(Data((line + "\n").utf8))
            try? h.close()
        }
        DispatchQueue.main.async { self.lines.append(s) }
    }

    private static func clock() -> String { ISO8601DateFormatter().string(from: Date()) }

    // MARK: - the sends

    struct Send {
        let ts: Double
        let record: [String: Any]
        var text: String { ((record["final"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines) }
    }

    /// Every send record, the keyboard's and the seed's, one per time stamp, oldest first. A send that the user
    /// flagged in the keyboard (a "flag" record names its "msg"; the last one for an id wins) is left out: it was hard
    /// to type or came out wrong (kb/yardstick.flags does the same on the Mac).
    func load() -> [Send] {
        var byTS: [String: Send] = [:]
        var flags: [(ts: Double, msgs: [String], on: Bool)] = []
        for u in [docs.appendingPathComponent("seed-sends.jsonl"), LearnStore.sends].compactMap({ $0 }) {
            guard let d = try? Data(contentsOf: u) else { continue }
            for line in d.split(separator: 0x0A) {
                guard let o = try? JSONSerialization.jsonObject(with: Data(line)) as? [String: Any],
                      let ts = o["ts"] as? Double else { continue }
                switch o["kind"] as? String {
                case "send": byTS[String(format: "%.3f", ts)] = Send(ts: ts, record: o)
                case "flag": flags.append((ts, o["msgs"] as? [String] ?? [], o["on"] as? Bool ?? false))
                default: break
                }
            }
        }
        var flagged: [String: Bool] = [:]
        for f in flags.sorted(by: { $0.ts < $1.ts }) { for m in f.msgs { flagged[m] = f.on } }
        return byTS.values.filter { flagged[$0.record["msg"] as? String ?? ""] != true }.sorted { $0.ts < $1.ts }
    }

    /// finetune_judge.user_examples' filter: no empty send or "test", no Simulator session, and no run of 6 digits
    /// or more (kb/prefix.has_digits: a code, or a card or phone number).
    func usable(_ s: [Send]) -> [Send] {
        s.filter { x in
            let t = x.text
            let digits = t.replacingOccurrences(of: " ", with: "").replacingOccurrences(of: "-", with: "")
            return !t.isEmpty && t.lowercased() != "test"
                && !((x.record["session"] as? String) ?? "").hasPrefix("ios-sim")
                && digits.range(of: "[0-9]{6,}", options: .regularExpression) == nil
        }
    }

    static func context(_ r: [String: Any]) -> [TouchDecoder.Message] {
        ((r["context"] as? [[String: Any]]) ?? []).map {
            TouchDecoder.Message(who: $0["who"] as? String ?? "them", text: $0["text"] as? String ?? "")
        }
    }

    // MARK: - scoring, as kb/yardstick.py

    static func norm(_ s: String) -> String {
        let t = s.lowercased().replacingOccurrences(of: "-", with: " ")
        let kept = t.unicodeScalars.filter { ("a"..."z").contains($0) || ("0"..."9").contains($0) || $0 == " " }
        return String(String.UnicodeScalarView(kept)).split(separator: " ").joined(separator: " ")
    }

    static func wordErrors(_ hyp: String, _ ref: String) -> Int {
        let h = hyp.split(separator: " "), r = ref.split(separator: " ")
        var d = Array(0...h.count)
        for (i, rw) in r.enumerated() {
            var prev = d[0]
            d[0] = i + 1
            for (j, hw) in h.enumerated() {
                let cur = d[j + 1]
                d[j + 1] = min(d[j + 1] + 1, d[j] + 1, prev + (rw == hw ? 0 : 1))
                prev = cur
            }
        }
        return d[h.count]
    }

    // MARK: - the run

    private func run() {
        let t0 = Date()
        let stamp = Self.clock()
        var rec: [String: Any] = ["start": stamp]
        defer {
            rec["seconds"] = Date().timeIntervalSince(t0)
            if let d = try? JSONSerialization.data(withJSONObject: rec, options: [.sortedKeys]) {
                let u = docs.appendingPathComponent("learn-runs.jsonl")
                if !FileManager.default.fileExists(atPath: u.path) { FileManager.default.createFile(atPath: u.path, contents: nil) }
                if let h = try? FileHandle(forWritingTo: u) { _ = try? h.seekToEnd(); h.write(d + Data([0x0A])); try? h.close() }
            }
        }
        do {
            guard let keys, let gguf = keys.path(forResource: "judge", ofType: "gguf"), let dir = LearnStore.dir else {
                throw TrainError.bad("the app lacks the keyboard's files or the shared folder")
            }
            let sends = usable(load())
            rec["sends"] = sends.count
            guard sends.count >= Self.minSends else {
                say("Only \(sends.count) sends: training needs \(Self.minSends).")
                rec["result"] = "too few sends"
                return
            }
            let nHeld = max(1, sends.count / 10)
            let held = Array(sends.suffix(nHeld)), train = Array(sends.prefix(sends.count - nHeld))
            rec["train"] = train.count
            rec["held_out"] = held.count
            say("Training on \(train.count) sends; testing on the latest \(held.count).")

            // The examples, in llama.cpp's tokens (finetune_judge.encode: the prompt's last 256, the send's first 128).
            let (trainEx, heldEx): ([Example], [Example]) = try {
                let tok = try LlamaJudge(gguf: gguf, nCtx: 512, rows: 2, nBatch: 32, threads: 2)
                func example(_ s: Send) -> Example {
                    let p = Array(tok.tokens(TouchDecoder.prompt(Self.context(s.record), before: "")).suffix(256))
                    let m = Array(tok.tokens(" " + s.text).prefix(128))
                    return Example(ids: p + m, prompt: p.count)
                }
                return (train.map(example), held.map(example))
            }()

            // The training (ios/Trainer).
            let candidate = dir.appendingPathComponent("judge-lora-candidate.gguf")
            try autoreleasepool {
                Memory.cacheLimit = 256 << 20
                let judge = try KBTrain.Judge(dir: Bundle.main.resourceURL!)
                judge.fused = true
                var o = TrainOptions()
                o.micro = 2
                o.evalBatch = 4
                o.patience = 2
                let lora = LoRASet(layers: Array(20...29), rank: 16, alpha: 32)
                let trainer = Trainer(judge: judge, lora: lora, opt: o)
                MLXRandom.seed(o.seed)  // the LoRA's start; train() seeds its own dropout
                let r = trainer.train(trainEx, heldOut: heldEx, start: try lora.start(judge, initA: nil),
                                      stop: { self.isCancelled }, log: { self.say($0) })
                rec["kept_epoch"] = r.keptEpoch
                rec["held_out_loss_base"] = r.baseHeldOut
                rec["held_out_loss"] = r.epochs.first { $0.epoch == r.keptEpoch }?.heldOut ?? r.baseHeldOut
                rec["epochs"] = r.epochs.map { ["epoch": $0.epoch, "train": $0.train, "held_out": $0.heldOut, "seconds": $0.seconds] }
                rec["peak_memory_bytes"] = Memory.peakMemory
                if r.stopped { throw TrainError.bad("stopped: the app left the screen") }
                guard r.keptEpoch > 0 else { throw TrainError.bad("no epoch lowered the held-out loss") }
                try writeLoRAGGUF(r.params, lora: lora, cfg: judge.cfg, name: "KeyboardLab learned adapter", to: candidate)
            }
            Memory.clearCache()
            rec["train_seconds"] = Date().timeIntervalSince(t0)

            // The gate: replay the held-out sends through the keyboard's decoder, without and with the adapter.
            guard let lexURL = keys.url(forResource: "lexicon", withExtension: "bin"),
                  let readerURL = keys.url(forResource: "reader", withExtension: "bin"),
                  let formsURL = keys.url(forResource: "case_forms", withExtension: "tsv"),
                  let layoutURL = keys.url(forResource: "layout", withExtension: "json") else {
                throw TrainError.bad("the app lacks the decoder's files")
            }
            let lex = try Lexicon(url: lexURL)
            let builder = LatticeBuilder(lex: lex, layers: try Layer.load(layoutURL), cases: try CaseTable(url: formsURL))
            let reader = try Reader(url: readerURL, lexicon: lex)
            var cases: [(live: [Touch], context: [TouchDecoder.Message], before: String, ref: String)] = []
            for s in held {
                guard let ev = s.record["events"], let d = try? JSONSerialization.data(withJSONObject: ev),
                      let touches = try? JSONDecoder().decode([Touch].self, from: d) else { continue }
                let live = touches.filter { $0.deleted != true }
                if live.isEmpty { continue }
                cases.append((live, Self.context(s.record), s.record["before"] as? String ?? "", Self.norm(s.text)))
            }
            rec["gate_sends"] = cases.count
            rec["words"] = cases.reduce(0) { $0 + $1.ref.split(separator: " ").count }
            var errors: [Int] = []
            for (name, lora) in [("without the adapter", nil as String?), ("with the new adapter", candidate.path)] {
                let j = try LlamaJudge(gguf: gguf, nCtx: 2048, rows: 1024, nBatch: 32, threads: 6, pool: 50, lora: lora,
                                       loraScale: 0.5)
                let dec = TouchDecoder(builder: builder, judge: j)
                var e = 0
                for c in cases {
                    if isCancelled { throw TrainError.bad("stopped: the app left the screen") }
                    let res = try dec.decode(c.live, context: c.context, session: nil, final: true, before: c.before) {
                        reader.candidates(c.live[$0].pts, top: dec.builder.cfg.topSwipe)
                    }
                    e += Self.wordErrors(Self.norm(res.text), c.ref)
                }
                errors.append(e)
                say("Replayed \(cases.count) sends \(name): \(e) word errors.")
            }
            rec["base_errors"] = errors[0]
            rec["adapter_errors"] = errors[1]

            // Keep it, or not.
            if errors[1] <= errors[0] {
                let d = try Data(contentsOf: candidate)
                let sha = SHA256.hash(data: d).map { String(format: "%02x", $0) }.joined().prefix(12)
                let id = "learned \(sha)"
                rec["id"] = id
                var info = rec
                info["created"] = stamp
                try JSONSerialization.data(withJSONObject: info, options: [.prettyPrinted, .sortedKeys])
                    .write(to: LearnStore.adapterInfo!, options: .atomic)
                if rename(candidate.path, LearnStore.adapter!.path) != 0 { throw TrainError.bad("could not keep the adapter") }
                rec["result"] = "kept"
                say("Kept: the keyboard uses it from its next start (\(id)).")
            } else {
                try? FileManager.default.removeItem(at: candidate)
                rec["result"] = "not kept"
                say("Not kept: it made more errors. The keyboard keeps what it had.")
            }
        } catch {
            rec["result"] = "failed: \(error)"
            say("Failed: \(error)")
        }
    }
}

/// The Debug app's section for per-user learning.
struct LearnSection: View {
    @StateObject private var learner = Learner()
    @Environment(\.scenePhase) private var phase

    var body: some View {
        Section("Learn from my typing (Debug build)") {
            Text(learner.summary)
            Button(learner.running ? "Training… keep the app open" : "Train now") { learner.start() }
                .disabled(learner.running)
            ForEach(Array(learner.lines.suffix(12).enumerated()), id: \.offset) {
                Text($0.element).font(.caption.monospaced())
            }
            Button("Forget what it learned", role: .destructive) { learner.forget() }
                .disabled(learner.running)
        }
        .onAppear {
            learner.refresh()
            // A test from the Mac: `devicectl device process launch ... -- --learn-now` presses the button.
            if ProcessInfo.processInfo.arguments.contains("--learn-now") { learner.start() }
        }
        .onChange(of: phase) { _, p in if p == .background { learner.cancel() } }
    }
}
#endif
