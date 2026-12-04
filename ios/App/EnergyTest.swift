#if KB_DEV
import Foundation
import KBDecoder
import UIKit

/// A test from the Mac: `devicectl device process launch ... -- --energy` measures the energy of the keyboard's
/// decoder on the phone, for a few settings of its threads and spins. It replays the logged decode requests in
/// Documents/replay-in.jsonl (scripts/phone_replay.py dump) at the pace they were logged, as the keyboard runs them:
/// one decode at a time on one thread, and a sleep between decodes. A case can add the spin that the keyboard once
/// had (Worker, LocalDecoder.swift): from each touch-down until the next request, at most 0.4 s. A gap of more than 2 s between two requests is cut to 2 s. Each case opens
/// a new judge, and the process's own counters (ProcessEnergy) give its energy. The screen stays on, because iOS
/// suspends an app whose screen locks. Lines go to Documents/energy.jsonl.
enum EnergyTest {
    struct Req: Decodable {
        let session: String?
        let seq: Int?
        let events: [Touch]
        let before: String?
        let final: Bool?
        let ts: Double  // the reply, in s
        let ms: Double  // the decode's time, so the request came at ts - ms / 1000
        let text: String?
    }

    struct Case {
        let name: String
        let threads: Int32, poll: Int32
        let warmS: Double
    }

    static let cases = [
        Case(name: "6 threads, poll 50", threads: 6, poll: 50, warmS: 0),
        Case(name: "6 threads, poll 0", threads: 6, poll: 0, warmS: 0),
        Case(name: "4 threads, poll 50", threads: 4, poll: 50, warmS: 0),
        Case(name: "4 threads, poll 0", threads: 4, poll: 0, warmS: 0),
        Case(name: "6 threads, poll 50, again", threads: 6, poll: 50, warmS: 0),
    ]

    /// How often the app went to the background. iOS suspends a background app, so a case that it touches waits
    /// with the CPU idle: its waits and its energy do not count.
    final class Backgrounds: @unchecked Sendable {
        private let lock = NSLock()
        private var n = 0
        func add() { lock.lock(); n += 1; lock.unlock() }
        var count: Int { lock.lock(); defer { lock.unlock() }; return n }
    }
    static let backgrounds = Backgrounds()

    static func start() {
        DispatchQueue.main.async { UIApplication.shared.isIdleTimerDisabled = true }
        NotificationCenter.default.addObserver(forName: UIApplication.didEnterBackgroundNotification, object: nil,
                                               queue: .main) { _ in backgrounds.add() }
        let t = Thread { run() }
        t.qualityOfService = .userInteractive
        t.stackSize = 4 << 20
        t.start()
    }

    private static func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

    private static func sleep(until t: Double) {
        let d = t - now()
        if d > 0 { Thread.sleep(forTimeInterval: d) }
    }

    /// A busy loop on the clock, as the keyboard's spin was.
    private static func spin(until t: Double) {
        var x: UInt64 = 0
        while now() < t { x &+= 1 }
        _ = x
    }

    /// Each request's time and the touch-downs before it, in s from the first request, with the long gaps cut.
    static func timeline(_ reqs: [Req], cap: Double = 2) -> (at: [Double], downs: [[Double]]) {
        var at: [Double] = [], downs: [[Double]] = []
        var seen = Set<Double>()
        let base = reqs[0].ts - reqs[0].ms / 1000
        var shift = 0.0, prev = base
        for (i, r) in reqs.enumerated() {
            let abs = r.ts - r.ms / 1000
            if i > 0, abs - prev > cap { shift += abs - prev - cap }
            prev = abs
            let rel = abs - base - shift
            let lo = at.last ?? 0
            var d: [Double] = []
            for e in r.events {
                guard let t = e.t, !seen.contains(t) else { continue }
                seen.insert(t)
                d.append(min(rel, max(lo, t / 1000 - base - shift)))
            }
            at.append(rel)
            downs.append(d.sorted())
        }
        return (at, downs)
    }

    private static func run() {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)  // the judge's pool takes this thread's QoS
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let out = docs.appendingPathComponent("energy.jsonl")
        var lines: [String] = []
        func put(_ obj: [String: Any]) {
            if let d = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]),
               let s = String(data: d, encoding: .utf8) { lines.append(s) }
            try? (lines.joined(separator: "\n") + "\n").write(to: out, atomically: true, encoding: .utf8)
        }
        let info = ProcessInfo.processInfo
        func span(_ a: ProcessEnergy.Reading, _ b: ProcessEnergy.Reading, _ s: Double) -> [String: Any] {
            let j = Double(b.nj - a.nj) / 1e9
            return ["s": r3(s), "joules": r3(j), "watts": r3(j / s), "cpu_s": r3(Double(b.cpuUs - a.cpuUs) / 1e6),
                    "p_s": r3(Double(b.pNs - a.pNs) / 1e9)]
        }
        do {
            guard let keys = Bundle.main.builtInPlugInsURL.flatMap({ Bundle(url: $0.appendingPathComponent("KeyboardLabKeys.appex")) }),
                  let lexURL = keys.url(forResource: "lexicon", withExtension: "bin"),
                  let readerURL = keys.url(forResource: "reader", withExtension: "bin"),
                  let formsURL = keys.url(forResource: "case_forms", withExtension: "tsv"),
                  let layoutURL = keys.url(forResource: "layout", withExtension: "json"),
                  let gguf = keys.path(forResource: "judge", ofType: "gguf") else { return put(["failed": "the app lacks the decoder's files"]) }
            let lex = try Lexicon(url: lexURL)
            let spell = try keys.url(forResource: "skeleton", withExtension: "bin").map { try Lexicon(url: $0, sharing: lex) }
            let builder = LatticeBuilder(lex: lex, layers: try Layer.load(layoutURL), cases: try CaseTable(url: formsURL),
                                         spellLex: spell)
            let reader = try Reader(url: readerURL, lexicon: lex)
            var lora = keys.path(forResource: "judge-lora", ofType: "gguf")
            if let l = LearnStore.learned() { lora = l.path }
            let input = try String(contentsOf: docs.appendingPathComponent("replay-in.jsonl"), encoding: .utf8)
            let reqs = try input.split(separator: "\n").map { try JSONDecoder().decode(Req.self, from: Data($0.utf8)) }
            guard !reqs.isEmpty else { return put(["failed": "no requests"]) }
            let (at, downs) = timeline(reqs)
            put(["start": "\(Date())", "thermal": info.thermalState.rawValue, "low_power": info.isLowPowerModeEnabled,
                 "requests": reqs.count, "paced_s": r3(at.last ?? 0), "touch_downs": downs.reduce(0) { $0 + $1.count },
                 "counter_works": ProcessEnergy.read().nj > 0])

            // The process at rest, and one thread spinning as Worker does: the cost of a second of each.
            var a = ProcessEnergy.read(), t = now()
            Thread.sleep(forTimeInterval: 3)
            put(["case": "rest"].merging(span(a, ProcessEnergy.read(), now() - t)) { x, _ in x })
            a = ProcessEnergy.read(); t = now()
            spin(until: t + 3)
            put(["case": "one thread spinning"].merging(span(a, ProcessEnergy.read(), now() - t)) { x, _ in x })

            for c in cases {
                var got: [String: Any] = ["case": c.name, "threads": c.threads, "poll": c.poll, "spin_max_s": c.warmS]
                try autoreleasepool {
                    let judge = try LlamaJudge(gguf: gguf, nCtx: 2048, rows: 1024, nBatch: 32, threads: c.threads,
                                               pool: c.poll, lora: lora, loraScale: 0.5)
                    let dec = TouchDecoder(builder: builder, judge: judge)
                    var reads: [String: SwipeRead] = [:]
                    func read(_ e: Touch) -> SwipeRead {  // as LocalDecoder.cachedRead
                        let key = "\(e.pts.count)|\(e.pts[0])|\(e.pts[e.pts.count - 1])"
                        if let hit = reads[key] { return hit }
                        let r = reader.candidates(e.pts, top: dec.builder.cfg.topSwipe)
                        reads[key] = r
                        return r
                    }
                    Thread.sleep(forTimeInterval: 1)
                    let e0 = ProcessEnergy.read(), k0 = judge.tokensFed, b0 = backgrounds.count
                    let t0 = now()
                    var waits: [Double] = [], finalWaits: [Double] = [], decodeS = 0.0, spinS = 0.0, same = 0
                    var free = 0.0  // when the last decode ended, in s from t0
                    for (i, r) in reqs.enumerated() {
                        let submit = max(at[i], free)
                        var cur = free
                        for d in downs[i] where c.warmS > 0 && d + c.warmS > cur && d < submit {
                            sleep(until: t0 + max(d, cur))
                            let s0 = now()
                            spin(until: t0 + min(d + c.warmS, submit))
                            spinS += now() - s0
                            cur = max(cur, min(d + c.warmS, submit))
                        }
                        sleep(until: t0 + submit)
                        let s0 = now()
                        let live = r.events.filter { $0.deleted != true }
                        let res = try dec.decode(live, context: [], session: r.session, final: r.final ?? false,
                                                 before: r.before ?? "") { read(live[$0]) }
                        let s1 = now()
                        decodeS += s1 - s0
                        free = s1 - t0
                        // From the request to the reply, as the user waits for it.
                        if r.final == true { finalWaits.append((free - at[i]) * 1000) } else { waits.append((free - at[i]) * 1000) }
                        if res.text == r.text { same += 1 }
                    }
                    let e1 = ProcessEnergy.read()
                    got.merge(span(e0, e1, now() - t0)) { x, _ in x }
                    got["decode_s"] = r3(decodeS)
                    got["spin_s"] = r3(spinS)
                    got["judge_tokens"] = judge.tokensFed - k0
                    got["mj_per_decode"] = r3(Double(e1.nj - e0.nj) / 1e6 / Double(reqs.count))
                    got["wait_ms"] = pct(waits)
                    got["final_wait_ms"] = pct(finalWaits)
                    got["same_text"] = same
                    got["thermal"] = info.thermalState.rawValue
                    got["backgrounds"] = backgrounds.count - b0
                    got["waits_over_5s"] = (waits + finalWaits).filter { $0 > 5000 }.count
                }
                put(got)
                Thread.sleep(forTimeInterval: 2)
            }
            put(["done": "\(Date())"])
        } catch {
            put(["failed": "\(error)"])
        }
        DispatchQueue.main.async { UIApplication.shared.isIdleTimerDisabled = false }
    }

    private static func r3(_ x: Double) -> Double { (x * 1000).rounded() / 1000 }

    private static func pct(_ v: [Double]) -> [String: Double] {
        guard !v.isEmpty else { return [:] }
        let s = v.sorted()
        func at(_ q: Double) -> Double { (s[min(s.count - 1, Int(q * Double(s.count)))] * 10).rounded() / 10 }
        return ["n": Double(s.count), "p50": at(0.5), "p90": at(0.9), "max": at(1)]
    }
}
#endif
