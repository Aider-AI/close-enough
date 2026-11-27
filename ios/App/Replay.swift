#if KB_DEV
import Foundation
import KBDecoder

/// A test from the Mac: `devicectl device process launch ... -- --replay` runs the keyboard's logged decode requests
/// (Documents/replay-in.jsonl) in order, through the keyboard's decoder setup (LocalDecoder.loaded: 6 threads, one
/// pool that polls, the learned adapter), on a thread at userInteractive. Each decode's time and judge work goes to
/// Documents/replay-out.jsonl. It times decodes with nothing else going on: during a screen recording, one rough
/// decode took 26 s.
enum Replay {
    struct Body: Decodable {
        let session: String?
        let seq: Int?
        let events: [Touch]
        let before: String?
        let final: Bool?
    }

    static func start() {
        let t = Thread { run() }
        t.qualityOfService = .userInteractive
        t.stackSize = 4 << 20
        t.start()
    }

    private static func run() {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)  // the judge's pool takes this thread's QoS
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let out = docs.appendingPathComponent("replay-out.jsonl")
        var lines: [String] = []
        func put(_ obj: [String: Any]) {
            if let d = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]),
               let s = String(data: d, encoding: .utf8) { lines.append(s) }
            try? (lines.joined(separator: "\n") + "\n").write(to: out, atomically: true, encoding: .utf8)
        }
        let info = ProcessInfo.processInfo
        do {
            guard let keys = Bundle.main.builtInPlugInsURL.flatMap({ Bundle(url: $0.appendingPathComponent("KeyboardLabKeys.appex")) }),
                  let lexURL = keys.url(forResource: "lexicon", withExtension: "bin"),
                  let readerURL = keys.url(forResource: "reader", withExtension: "bin"),
                  let formsURL = keys.url(forResource: "case_forms", withExtension: "tsv"),
                  let layoutURL = keys.url(forResource: "layout", withExtension: "json"),
                  let gguf = keys.path(forResource: "judge", ofType: "gguf") else { return put(["failed": "the app lacks the decoder's files"]) }
            let lex = try Lexicon(url: lexURL)
            let builder = LatticeBuilder(lex: lex, layers: try Layer.load(layoutURL), cases: try CaseTable(url: formsURL))
            let reader = try Reader(url: readerURL, lexicon: lex)
            var lora = keys.path(forResource: "judge-lora", ofType: "gguf"), adapter = "the build's"
            if let l = LearnStore.learned() { lora = l.path; adapter = l.id }
            let judge = try LlamaJudge(gguf: gguf, nCtx: 2048, rows: 1024, nBatch: 32, threads: 6, pool: 50, lora: lora,
                                       loraScale: 0.5)
            let bench = judge.bench()
            let dec = TouchDecoder(builder: builder, judge: judge)
            put(["start": "\(Date())", "thermal": info.thermalState.rawValue, "low_power": info.isLowPowerModeEnabled,
                 "bench_ms_per_token": bench, "adapter": adapter, "barrier_spins": LlamaJudge.barrierSpins])
            let input = try String(contentsOf: docs.appendingPathComponent("replay-in.jsonl"), encoding: .utf8)
            for line in input.split(separator: "\n") {
                let req = try JSONDecoder().decode(Body.self, from: Data(line.utf8))
                let live = req.events.filter { $0.deleted != true }
                let (j0, k0) = (judge.runMs, judge.tokensFed)
                let t0 = DispatchTime.now().uptimeNanoseconds
                let res = try dec.decode(live, context: [], session: req.session, final: req.final ?? false,
                                         before: req.before ?? "") { reader.candidates(live[$0].pts, top: dec.builder.cfg.topSwipe) }
                put(["seq": req.seq ?? -1, "ms": Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6,
                     "judge_ms": judge.runMs - j0, "judge_tokens": judge.tokensFed - k0, "passes": res.passes,
                     "held": res.held as Any, "text": res.text, "thermal": info.thermalState.rawValue])
            }
            put(["done": "\(Date())"])
        } catch {
            put(["failed": "\(error)"])
        }
    }
}
#endif
