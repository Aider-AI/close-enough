import Foundation
import KBDecoder
import UIKit

/// The decoder probe of a test build (probe v4): how long do the Swift lattice and reader (ios/Decoder) and the
/// judge take per request inside the keyboard, together? The files in ios/Probe are in no build. They are benchmarks
/// of the judge on the phone, kept for reference.
/// It replays whole logged messages with their real gaps: for each request, the lattice of its touches, then the
/// judge's calls from a trace (the records of kb/judge_llama.py's `trace`, made on the Mac by a replay of the same
/// messages). The judge runs in probe v3's setup S1: 6 threads, one thread pool, QoS userInteractive, and a 60 ms
/// spin before the request. Probe v3 (judge_replay_run in judge_replay.c) timed the judge alone. This probe runs
/// once per probe name, a few seconds after the keyboard first appears. Each run goes to the server's log as a
/// "probe" record (kb/server.py, /api/log).
/// iOS stops an extension that passes its memory limit, with no warning. So each line goes to a file in the
/// extension's container first, and the next launch posts what a stopped run left, marked "stopped".
final class Probe: @unchecked Sendable {
    static let name = "decoder-v4"
    static let cases = "decoder-v4-sends"
    static let judge = "judge-probe"
    static let runs = 1

    struct Cases: Decodable {
        struct Req: Decodable { let gap: Int; let final: Bool; let ev: [Int]; let ops: [Int32]; let mac: [Double] }
        struct Msg: Decodable { let index: Int; let touches: [Touch]; let requests: [Req] }
        let seqs: Int32, n_ctx: Int32, planned_s: Double
        let messages: [Msg]
    }

    private static var started = false  // main thread only
    private let client: Client
    private let progress: @MainActor @Sendable (String?) -> Void
    private let dir: URL
    private var lines: [String] = []
    private var handle: FileHandle?
    private var began = Date()

    /// Starts the probe on its own thread, once per process. `progress` gets a short note for the keyboard's strip
    /// (nil to clear it). It is called on the main thread.
    @MainActor static func start(client: Client, progress: @escaping @MainActor @Sendable (String?) -> Void) {
        guard !started else { return }
        started = true
        let probe = Probe(client: client, progress: progress)
        let t = Thread { probe.main() }
        // The judge would run at this level while the user types. The compute threads of llama.cpp inherit it.
        t.qualityOfService = .userInitiated
        t.name = "judge-probe"
        DispatchQueue.main.asyncAfter(deadline: .now() + 3) { t.start() }
    }

    private init(client: Client, progress: @escaping @MainActor @Sendable (String?) -> Void) {
        self.client = client
        self.progress = progress
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        dir = base.appendingPathComponent("probe-\(Self.name)", isDirectory: true)
    }

    // The state file: the run to do next, and whether that run began. A run that began and is still marked so at
    // the next launch did not end: iOS stopped the process.
    private struct State: Codable {
        var run = 0
        var began = false
    }

    private var stateURL: URL { dir.appendingPathComponent("state.json") }
    private var linesURL: URL { dir.appendingPathComponent("lines.jsonl") }

    private func load() -> State {
        guard let d = try? Data(contentsOf: stateURL), let s = try? JSONDecoder().decode(State.self, from: d) else {
            return State()
        }
        return s
    }

    private func save(_ s: State) {
        try? JSONEncoder().encode(s).write(to: stateURL, options: .atomic)
    }

    private func note(_ s: String?, after seconds: Double = 0) {
        let p = progress
        Task { @MainActor in
            if seconds > 0 { try? await Task.sleep(nanoseconds: UInt64(seconds * 1e9)) }
            p(s)
        }
    }

    private func main() {
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var s = load()
        if s.began {
            // The earlier process stopped inside this run. Post what it left, then go on with the next run.
            let left = (try? String(contentsOf: linesURL, encoding: .utf8)) ?? ""
            let got = left.split(separator: "\n").map(String.init)
            guard post(run: s.run, lines: got, rc: nil, stopped: true) else { return }
            s = State(run: s.run + 1, began: false)
            save(s)
        }
        while s.run < Self.runs {
            note("Decoder probe: starting. Keep this open. Do not type.")
            began = Date()
            s.began = true
            save(s)
            FileManager.default.createFile(atPath: linesURL.path, contents: nil)
            handle = try? FileHandle(forWritingTo: linesURL)
            lines = []
            let rc = replay()
            try? handle?.close()
            handle = nil
            // A failed post leaves the run marked as begun, so the next launch posts its lines as "stopped".
            guard post(run: s.run, lines: lines, rc: rc, stopped: false) else { return note(nil) }
            s = State(run: s.run + 1, began: false)
            save(s)
        }
        note("Decoder probe: done. Thank you.")
        note(nil, after: 8)
    }

    private func emit(_ fields: [String: Any]) {
        var f = fields
        var m = [Double](repeating: 0, count: 3)
        judge_memory(&m)
        f["footprint_mb"] = (m[0] * 10).rounded() / 10
        f["peak_mb"] = (m[1] * 10).rounded() / 10
        f["left_mb"] = (m[2] * 10).rounded() / 10
        guard let d = try? JSONSerialization.data(withJSONObject: f, options: [.sortedKeys]) else { return }
        let line = String(decoding: d, as: UTF8.self)
        lines.append(line)
        handle?.write(Data((line + "\n").utf8))
        try? handle?.synchronize()  // on flash before the next stage, in case iOS stops the process
    }

    /// The replay. Returns 0, or a small number on failure.
    private func replay() -> Int {
        func ms(_ t: Date) -> Double { (Date().timeIntervalSince(t) * 10_000).rounded() / 10 }
        let b = Bundle.main
        guard let casesURL = b.url(forResource: Self.cases, withExtension: "json"),
              let lexURL = b.url(forResource: "lexicon", withExtension: "bin"),
              let readerURL = b.url(forResource: "reader", withExtension: "bin"),
              let formsURL = b.url(forResource: "case_forms", withExtension: "tsv"),
              let layoutURL = b.url(forResource: "layout", withExtension: "json"),
              let judgePath = b.path(forResource: Self.judge, ofType: "gguf")
        else {
            emit(["stage": "error", "error": "the build lacks a file"])
            return 1
        }
        emit(["stage": "start", "version": 4, "t": Date().timeIntervalSince1970])
        var t = Date()
        guard let data = try? Data(contentsOf: casesURL), let cases = try? JSONDecoder().decode(Cases.self, from: data) else {
            emit(["stage": "error", "error": "the cases do not parse"])
            return 1
        }
        let total = cases.messages.reduce(0) { $0 + $1.requests.count }
        emit(["stage": "cases", "ms": ms(t), "messages": cases.messages.count, "requests": total, "planned_s": cases.planned_s])
        t = Date()
        guard let lex = try? Lexicon(url: lexURL), let layers = try? Layer.load(layoutURL),
              let forms = try? CaseTable(url: formsURL)
        else {
            emit(["stage": "error", "error": "the lexicon, the layout or the case table does not load"])
            return 1
        }
        let builder = LatticeBuilder(lex: lex, layers: layers, cases: forms)
        emit(["stage": "lattice-load", "ms": ms(t)])
        t = Date()
        guard let reader = try? Reader(url: readerURL, lexicon: lex) else {
            emit(["stage": "error", "error": "the reader does not load"])
            return 1
        }
        emit(["stage": "reader-load", "ms": ms(t)])
        // Probe v3's setup S1: the setup that the keyboard uses.
        let warm: Int32 = 60
        var loadMs = 0.0, ctxMs = 0.0
        let path = strdup(judgePath)
        defer { free(path) }
        var su = judge_replay_setup(model: UnsafePointer(path), threads: 6, n_batch: 32, kv_q8: 1, pool: 1, poll: 50,
                                    qos: 2, warm_ms: warm, gaps: 1)
        guard let judge = judge_session_open(&su, cases.seqs, cases.n_ctx, &loadMs, &ctxMs) else {
            emit(["stage": "error", "error": "the judge does not open"])
            return 2
        }
        defer { judge_session_close(judge) }
        emit(["stage": "judge-load", "load_ms": loadMs, "ctx_ms": ctxMs, "seqs": Int(cases.seqs), "n_ctx": Int(cases.n_ctx),
              "setup": "x6 b32 q8_0 pool 1 poll 50 qos 2 warm 60"])
        var session = LatticeBuilder.Session()
        var read: [String: SwipeRead] = [:]
        var failed = 0, done = 0
        var left = cases.planned_s
        var lastEnd = judge_now_ms()
        for m in cases.messages {
            var rows: [[Double]] = []
            var prevStart = lastEnd
            let at = Date().timeIntervalSince1970
            for (k, r) in m.requests.enumerated() {
                let target = (k == 0 ? lastEnd : prevStart) + Double(r.gap)
                let events = r.ev.map { m.touches[$0] }
                judge_wait_until(target, warm)
                let t0 = judge_now_ms()
                var swipeMs = 0.0
                let arcs = builder.prune(builder.lattice(events, session: &session, final: r.final) { i in
                    let e = events[i]
                    let key = "\(e.pts.count)|\(e.pts[0])|\(e.pts[e.pts.count - 1])"
                    if let hit = read[key] { return hit }
                    let s = judge_now_ms()
                    let got = reader.candidates(e.pts, top: builder.cfg.topSwipe)
                    swipeMs += judge_now_ms() - s
                    read[key] = got
                    return got
                })
                let t1 = judge_now_ms()
                var jm = 0.0
                var tokens: Int32 = 0
                let rc = r.ops.withUnsafeBufferPointer { judge_session_ops(judge, $0.baseAddress, Int32($0.count), &jm, &tokens) }
                let t2 = judge_now_ms()
                if rc != 0 { failed += 1 }
                func r2(_ x: Double) -> Double { (x * 100).rounded() / 100 }
                rows.append([Double(r.gap), r.final ? 1 : 0, r2(t1 - t0), r2(t2 - t1), Double(tokens), r2(max(0, t0 - target)),
                             r.mac[0], r.mac[1], r.mac[2], Double(rc), Double(arcs.reduce(0) { $0 + $1.count }), r2(swipeMs)])
                prevStart = t0
                lastEnd = t2
                left -= (Double(r.gap) + 2.7 * r.mac[2] + r.mac[1]) / 1000
            }
            if read.count > 64 { read.removeAll() }
            done += m.requests.count
            emit(["stage": "msg", "index": m.index, "t": at, "reqs": rows])
            // The time left comes from the plan, not from the clock: a pause of the keyboard does not stretch it.
            note("Decoder probe: \(done) of \(total), about \(Int(max(0, left) / 60) + 1) min left. Do not type.")
        }
        emit(["stage": "end", "failed": failed])
        return failed == 0 ? 0 : 4
    }

    /// Posts one run's record and waits for the answer. Returns true when the server took it.
    private func post(run: Int, lines: [String], rc: Int?, stopped: Bool) -> Bool {
        let parsed: [Any] = lines.map { l in
            (try? JSONSerialization.jsonObject(with: Data(l.utf8))) ?? l
        }
        var u = utsname()
        uname(&u)
        let machine = withUnsafeBytes(of: &u.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        let info = ProcessInfo.processInfo
        #if targetEnvironment(simulator)
        let simulator = true
        #else
        let simulator = false
        #endif
        var body: [String: Any] = [
            "kind": "probe", "probe": Self.name, "run": run, "file": Self.cases,
            "stopped": stopped,
            "device": machine, "os": UIDevice.current.systemVersion, "simulator": simulator,
            "memory_gb": Double(info.physicalMemory) / 1e9, "cores": info.activeProcessorCount,
            "thermal": info.thermalState.rawValue, "low_power": info.isLowPowerModeEnabled, "lines": parsed,
        ]
        if let rc { body["rc"] = rc }
        guard let data = try? JSONSerialization.data(withJSONObject: body) else { return false }
        let done = DispatchSemaphore(value: 0)
        let ok = Flag()
        client.logChecked(data) { good in
            ok.value = good
            done.signal()
        }
        done.wait()
        return ok.value
    }
}

private final class Flag: @unchecked Sendable {
    var value = false
}
