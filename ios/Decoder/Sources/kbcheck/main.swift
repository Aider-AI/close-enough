import Foundation
import CJudge
import CryptoKit
import KBDecoder
import KBJudge

func md5(_ s: String) -> String { Insecure.MD5.hash(data: Data(s.utf8)).map { String(format: "%02x", $0) }.joined() }

// Parity and speed of the Swift decoder's parts against the Python ones.
//   swift run -c release kbcheck taps data/phone/lexicon.bin data/phone/tap-cases-sends.json
struct Case: Decodable { let L: [[Float]]; let out: [String: [Pair]] }
struct Pair: Decodable {
    let word: String, ev: Double
    init(from d: Decoder) throws { var c = try d.unkeyedContainer(); word = try c.decode(String.self); ev = try c.decode(Double.self) }
}

let args = CommandLine.arguments
// The trie of skeletons (Settings.spell) next to lexicon.bin, if there is one.
func spellLex(_ dir: URL, _ lex: Lexicon) throws -> Lexicon? {
    let url = dir.appendingPathComponent("skeleton.bin")
    return FileManager.default.fileExists(atPath: url.path) ? try Lexicon(url: url, sharing: lex) : nil
}
func q(_ xs: [Double], _ p: Double) -> Double { let s = xs.sorted(); return s[min(s.count - 1, Int(Double(s.count) * p))] }

// The judge's speed while other threads keep cores busy: the phone's setup (one pool that polls, 32 tokens to a
// call), `threads` judge threads, `busy` spinning threads at userInteractive. ggml's barrier spins with no yield, so
// a judge thread that loses its core holds back the others. A screen recording on the phone once stalled the judge
// this way.
// An optional last argument sets the barrier's spin limit (LlamaJudge.setBarrierSpins); 2147483647 gives
// llama.cpp's own barrier.
//   swift run -c release kbcheck contend data/phone/judge.gguf 6 2 [spins]
if args.count == 5 || args.count == 6, args[1] == "contend" {
    let threads = Int32(args[3])!, busy = Int(args[4])!
    if args.count == 6 { LlamaJudge.setBarrierSpins(Int32(args[5])!) }
    let judge = try LlamaJudge(gguf: args[2], nCtx: 2048, rows: 1024, nBatch: 32, threads: threads, pool: 50)
    final class Flag: @unchecked Sendable { var stop = false }
    let flag = Flag()
    var spinners: [Thread] = []
    for _ in 0..<busy {
        let t = Thread {
            while !flag.stop { _ = DispatchTime.now() }  // a call the optimizer keeps: the thread really spins
        }
        t.qualityOfService = .userInteractive
        t.start()
        spinners.append(t)
    }
    Thread.sleep(forTimeInterval: 0.2)
    var ms: [Double] = []
    let t0 = DispatchTime.now().uptimeNanoseconds
    while ms.count < 40 && DispatchTime.now().uptimeNanoseconds - t0 < 20_000_000_000 {
        ms.append(judge.bench(n: 32, tries: 1))
    }
    flag.stop = true
    print(String(format: "spins %@, threads %d, busy %d, cores %d: %d calls of 32 tokens, ms per token p50 %.2f, p90 %.2f, max %.2f",
                 args.count == 6 ? args[5] : "default", threads, busy, ProcessInfo.processInfo.activeProcessorCount, ms.count, q(ms, 0.5), q(ms, 0.9), ms.max()!))
    exit(0)
}

//   swift run -c release kbcheck tapmodel kb/layout.json data/phone/tapmodel-cases-sends.json
struct ModelFile: Decodable {
    struct Model: Decodable { let sx, sy, wild, wide, dx: Double; let dy: [Double] }
    struct Rd: Decodable { let L: [Double]; let space, comma, period, key_lp: Double; let key: String }
    struct C: Decodable { let x, y: Double; let layer, nearest: String; let keys: [Pair]; let read: Rd? }
    let model: Model; let cases: [C]
}
if args.count == 4, args[1] == "tapmodel" {
    let layers = try Layer.load(URL(fileURLWithPath: args[2]))
    let f = try JSONDecoder().decode(ModelFile.self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
    var tm = TapModel(abc: layers["abc"]!)
    (tm.sx, tm.sy, tm.wild, tm.wide, tm.dx, tm.dy) = (f.model.sx, f.model.sy, f.model.wild, f.model.wide, f.model.dx, f.model.dy)
    var bad = 0, ties = 0, worst = 0.0, reads = 0
    for c in f.cases {
        let la = layers[c.layer]!
        var ok = la.nearest(c.x, c.y) == c.nearest
        let ks = tm.keys(la, c.x, c.y)
        // Keys of equal log-probability may come in another order: numpy's sort leaves ties as they fall.
        let tol = 1e-9
        let inOrder = ks.count == c.keys.count && zip(ks, c.keys).allSatisfy { $0.key == $1.word && abs($0.lp - $1.ev) < tol }
        let evsSame = ks.count == c.keys.count && zip(ks, c.keys).allSatisfy { abs($0.lp - $1.ev) < tol }
        if !inOrder && evsSame { ties += 1 }
        ok = ok && evsSame
        if let r = c.read {
            reads += 1
            let g = tm.read(c.x, c.y)
            let d = zip(g.L, r.L).dropFirst().map { abs(Double($0) - $1) }.max()!
            worst = max(worst, d, abs(g.space - r.space), abs(g.comma - r.comma), abs(g.period - r.period), abs(g.keyLp - r.key_lp))
            ok = ok && g.key == r.key && d < 1e-5
        }
        if !ok { bad += 1 }
    }
    print("\(f.cases.count) taps (\(reads) on the letters): \(bad) differ, \(ties) have keys of equal log-probability in another order; largest difference in a log-probability \(String(format: "%.2g", worst))")
    exit(bad == 0 ? 0 : 1)
}
//   swift run -c release kbcheck lattice data/phone kb/layout.json data/phone/lattice-cases-sends.json
struct JArc: Decodable {
    let end: Int, kind: String, texts: [String], ev: Double, src: String, logf: Double, costs: [Double], prior: Double
    init(from d: Decoder) throws {
        var c = try d.unkeyedContainer()
        end = try c.decode(Int.self); kind = try c.decode(String.self); texts = try c.decode([String].self)
        ev = try c.decode(Double.self); src = try c.decode(String.self); logf = try c.decode(Double.self)
        costs = try c.decode([Double].self); prior = try c.decode(Double.self)
    }
    var key: String { "\(end)|\(kind)|\(texts.joined(separator: "/"))|\(src)" }
}
struct LCase: Decodable {
    struct Sw: Decodable { let cands: [Pair]; let spelled: String }
    struct Fit: Decodable { let sx, sy, dx: Double; let dy: [Double]; let drift: [[Double]] }
    let events: [Touch]; let swipes: [String: Sw]; let lattice: [[JArc]]; let fit: Fit
    let fit_lattice: [[JArc]]; let pruned: [[JArc]]
}
if args.count == 5, args[1] == "lattice" {
    let dir = URL(fileURLWithPath: args[2])
    let lex = try Lexicon(url: dir.appendingPathComponent("lexicon.bin"))
    let b = LatticeBuilder(lex: lex, layers: try Layer.load(URL(fileURLWithPath: args[3])),
                           cases: try CaseTable(url: dir.appendingPathComponent("case_forms.tsv")),
                           spellLex: try spellLex(dir, lex))
    let cases = try JSONDecoder().decode([LCase].self, from: Data(contentsOf: URL(fileURLWithPath: args[4])))
    // Per stage: positions, positions with the same arcs, arcs in Python, arcs matched, the largest evidence gap.
    var stat = [String: (pos: Int, same: Int, arcs: Int, hit: Int, extra: Int, gap: Double)]()
    var shown = 0
    var missBySrc = [String: Int]()  // arcs in one side only, by source ("tap", "spell", ...)
    func compare(_ name: String, _ want: [[JArc]], _ got: [[Arc]]) {
        var s = stat[name] ?? (0, 0, 0, 0, 0, 0)
        for (i, row) in want.enumerated() {
            let g = i < got.count ? got[i] : []
            var mine = [String: Arc]()
            for a in g { mine["\(a.end)|\(a.kind)|\(a.texts.joined(separator: "/"))|\(a.src)"] = a }
            var hit = 0
            for w in row {
                guard let a = mine[w.key] else { continue }
                let d = max(abs(a.ev - w.ev), abs(a.logf - w.logf), abs(a.prior - w.prior),
                            a.costs.count == w.costs.count ? (zip(a.costs, w.costs).map { abs($0 - $1) }.max() ?? 0) : 9)
                s.gap = max(s.gap, d)
                if d < 1e-3 { hit += 1 }
            }
            s.pos += 1; s.arcs += row.count; s.hit += hit; s.extra += g.count - hit
            let wk0 = Set(row.map(\.key)), gk0 = Set(mine.keys)
            for k in wk0.symmetricDifference(gk0) { missBySrc[k.split(separator: "|").last.map(String.init) ?? "?", default: 0] += 1 }
            if hit == row.count && g.count == row.count { s.same += 1 } else if shown < 4 {
                shown += 1
                let wk = Set(row.map(\.key)), gk = Set(mine.keys)
                print("\(name), position \(i): only in Python \(wk.subtracting(gk).sorted().prefix(4)); only in Swift \(gk.subtracting(wk).sorted().prefix(4))")
            }
        }
        stat[name] = s
    }
    var fitGap = 0.0, driftGap = 0.0, times: [Double] = []
    for c in cases {
        let read: (Int) -> SwipeRead = { i in
            let s = c.swipes[String(i)]!
            return (s.cands.map { ($0.word, $0.ev) }, s.spelled)
        }
        compare("lattice, default model", c.lattice, b.lattice(c.events, swipe: read))
        let t = DispatchTime.now().uptimeNanoseconds
        let (tm, arcs) = b.fitTaps(c.events, swipe: read)
        let pruned = b.prune(arcs)
        times.append(Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6)
        fitGap = max(fitGap, abs(tm.sx - c.fit.sx), abs(tm.sy - c.fit.sy), abs(tm.dx - c.fit.dx), zip(tm.dy, c.fit.dy).map { abs($0 - $1) }.max()!)
        for d in c.fit.drift { let m = tm.drift[Int(d[0])] ?? (9, 9); driftGap = max(driftGap, abs(m.0 - d[1]), abs(m.1 - d[2])) }
        compare("lattice, fitted model", c.fit_lattice, arcs)
        compare("pruned", c.pruned, pruned)
    }
    print("\(cases.count) messages; arcs in one side only, by source: \(missBySrc.sorted { $0.key < $1.key })")
    for name in ["lattice, default model", "lattice, fitted model", "pruned"] {
        let s = stat[name]!
        print("  \(name): \(s.same) of \(s.pos) positions the same; \(s.hit) of \(s.arcs) arcs matched, \(s.extra) other arcs in Swift; largest gap \(String(format: "%.2g", s.gap))")
    }
    print(String(format: "  the fit: largest gap in sx, sy, dx, dy %.2g; in the drift %.2g", fitGap, driftGap))
    print(String(format: "  a whole message from nothing (the fit, up to 3 lattices, the pruning): p50 %.1f ms, p90 %.1f ms, max %.1f ms", q(times, 0.5), q(times, 0.9), times.max()!))
    exit(0)
}
//   swift run -c release kbcheck session data/phone kb/layout.json data/phone/session-cases-sends.json
struct SCase: Decodable {
    struct Req: Decodable { let events: [Touch]; let final: Bool; let hash: String; let n: Int; let ms: Double }
    let requests: [Req]; let swipes: [LCase.Sw]
}
if args.count == 5, args[1] == "session" {
    let dir = URL(fileURLWithPath: args[2])
    let lex = try Lexicon(url: dir.appendingPathComponent("lexicon.bin"))
    let b = LatticeBuilder(lex: lex, layers: try Layer.load(URL(fileURLWithPath: args[3])),
                           cases: try CaseTable(url: dir.appendingPathComponent("case_forms.tsv")),
                           spellLex: try spellLex(dir, lex))
    let cases = try JSONDecoder().decode([SCase].self, from: Data(contentsOf: URL(fileURLWithPath: args[4])))
    var same = 0, sameCount = 0, all = 0
    var mine: [Bool: [Double]] = [false: [], true: []], theirs: [Bool: [Double]] = [false: [], true: []]
    for c in cases {
        var session = LatticeBuilder.Session()
        for r in c.requests {
            let read: (Int) -> SwipeRead = { i in
                let s = c.swipes[r.events[i].sw!]
                return (s.cands.map { ($0.word, $0.ev) }, s.spelled)
            }
            let t = DispatchTime.now().uptimeNanoseconds
            let arcs = b.prune(b.lattice(r.events, session: &session, final: r.final, swipe: read))
            mine[r.final]!.append(Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6)
            theirs[r.final]!.append(r.ms)
            var rows: [String] = []
            for (i, row) in arcs.enumerated() {
                for a in row { rows.append("\(i)|\(a.end)|\(a.kind)|\(a.texts.joined(separator: "/"))|\(a.src)|\(String(format: "%.2f", a.ev))") }
            }
            // Python sorts by code point; Swift's default String order is not that.
            rows.sort { Array($0.unicodeScalars.map(\.value)).lexicographicallyPrecedes(Array($1.unicodeScalars.map(\.value))) }
            all += 1
            if md5(rows.joined(separator: "\n")) == r.hash { same += 1 }
            if rows.count == r.n { sameCount += 1 }
        }
    }
    print("\(cases.count) messages, \(all) requests: \(same) pruned lattices the same as Python's, \(sameCount) with the same number of arcs")
    for (f, name) in [(false, "typing"), (true, "exact")] {
        let (m, p) = (mine[f]!, theirs[f]!)
        print(String(format: "  %@ requests (n %d): Swift p50 %.2f ms, p90 %.2f ms, max %.1f ms; Python p50 %.1f ms, p90 %.1f ms, max %.1f ms",
                     name, m.count, q(m, 0.5), q(m, 0.9), m.max()!, q(p, 0.5), q(p, 0.9), p.max()!))
    }
    exit(0)
}
//   swift run -c release kbcheck reader data/phone data/phone/reader-cases-sends.json
struct RCase: Decodable { let pts: [[Double]]; let feats: [[Float]]; let logp: [[Float]]; let cands: [Pair]; let spelled: String }
if args.count == 4, args[1] == "reader" {
    let dir = URL(fileURLWithPath: args[2])
    let lex = try Lexicon(url: dir.appendingPathComponent("lexicon.bin"))
    let rd = try Reader(url: dir.appendingPathComponent("reader.bin"), lexicon: lex)
    let cases = try JSONDecoder().decode([RCase].self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
    if let v = ProcessInfo.processInfo.environment["KB_BEAM"], let f = Float(v) { Reader.beam = f; print("beam \(f)") }
    var featGap: Float = 0, logpGap: Float = 0, evGap = 0.0, sameWords = 0, sameOrder = 0, spelled = 0, shape = 0
    var net: [Double] = [], all: [Double] = []
    for c in cases {
        let f = Reader.featurize(c.pts)
        guard f.count == c.feats.count else { shape += 1; continue }
        for (a, b) in zip(f, c.feats) { for (x, y) in zip(a, b) { featGap = max(featGap, abs(x - y)) } }
        var t = DispatchTime.now().uptimeNanoseconds
        let lp = rd.frames(c.pts)
        net.append(Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6)
        for (a, b) in zip(lp, c.logp) { for (x, y) in zip(a, b) where y > -20 { logpGap = max(logpGap, abs(x - y)) } }
        t = DispatchTime.now().uptimeNanoseconds
        let got = rd.candidates(c.pts)
        all.append(Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6)
        if got.spelled == c.spelled { spelled += 1 }
        let mine = Dictionary(got.cands.map { ($0.word, $0.ev) }, uniquingKeysWith: { a, _ in a })
        let good = c.cands.filter { $0.ev > -30 }  // Python also lists words that do not fit at all
        if good.allSatisfy({ mine[$0.word] != nil }) { sameWords += 1 }
        if zip(good, got.cands).allSatisfy({ $0.word == $1.word }) { sameOrder += 1 }
        for w in good { if let e = mine[w.word] { evGap = max(evGap, abs(e - w.ev)) } }
    }
    print("\(cases.count) swipes: \(shape) with another number of points; largest gap in a feature \(featGap), in a frame log-probability above -20 \(logpGap)")
    print("  the spelling is the same in \(spelled); the candidates above -30: all found in \(sameWords), in the same order in \(sameOrder); largest evidence gap \(String(format: "%.2g", evGap))")
    print(String(format: "  the network: p50 %.1f ms, p90 %.1f ms; the network and the scoring: p50 %.1f ms, p90 %.1f ms", q(net, 0.5), q(net, 0.9), q(all, 0.5), q(all, 0.9)))
    exit(0)
}
//   swift run -c release kbcheck v4 data/phone kb/layout.json data/probe/decoder-v4-sends.json
// Probe v4's cases, as ios/Probe/Probe.swift reads them: whole logged messages, request by request, with each
// request's touches and the judge's calls. This check runs the lattice and the reader only, with no judge.
struct V4: Decodable {
    struct Req: Decodable { let gap: Int; let final: Bool; let ev: [Int]; let ops: [Int32]; let mac: [Double] }
    struct Msg: Decodable { let index: Int; let touches: [Touch]; let requests: [Req] }
    let seqs: Int32, n_ctx: Int32, planned_s: Double
    let messages: [Msg]
}
if args.count == 5, args[1] == "v4" {
    let dir = URL(fileURLWithPath: args[2])
    let lex = try Lexicon(url: dir.appendingPathComponent("lexicon.bin"))
    let b = LatticeBuilder(lex: lex, layers: try Layer.load(URL(fileURLWithPath: args[3])),
                           cases: try CaseTable(url: dir.appendingPathComponent("case_forms.tsv")),
                           spellLex: try spellLex(dir, lex))
    let rd = try Reader(url: dir.appendingPathComponent("reader.bin"), lexicon: lex)
    let cases = try JSONDecoder().decode(V4.self, from: Data(contentsOf: URL(fileURLWithPath: args[4])))
    var session = LatticeBuilder.Session()
    var mine: [Bool: [Double]] = [false: [], true: []], theirs: [Bool: [Double]] = [false: [], true: []]
    var read: [String: SwipeRead] = [:], swipes = 0
    for m in cases.messages {
        for r in m.requests {
            let events = r.ev.map { m.touches[$0] }
            let t = DispatchTime.now().uptimeNanoseconds
            _ = b.prune(b.lattice(events, session: &session, final: r.final) { i in
                let e = events[i]
                let key = "\(e.pts.count)|\(e.pts[0])|\(e.pts[e.pts.count - 1])"
                if let hit = read[key] { return hit }
                swipes += 1
                let got = rd.candidates(e.pts, top: b.cfg.topSwipe)
                read[key] = got
                return got
            })
            mine[r.final]!.append(Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6)
            theirs[r.final]!.append(r.mac[1])
        }
    }
    print("\(cases.messages.count) messages, \(cases.messages.reduce(0) { $0 + $1.requests.count }) requests, \(swipes) swipes read; \(cases.seqs) sequences, n_ctx \(cases.n_ctx)")
    for (f, name) in [(false, "typing"), (true, "exact")] {
        let (m, p) = (mine[f]!, theirs[f]!)
        print(String(format: "  %@ requests (n %d): the Swift lattice and reader p50 %.2f ms, p90 %.2f ms, max %.1f ms; Python's lattice p50 %.1f ms, p90 %.1f ms, max %.1f ms",
                     name, m.count, q(m, 0.5), q(m, 0.9), m.max()!, q(p, 0.5), q(p, 0.9), p.max()!))
    }
    exit(0)
}
//   swift run -c release kbcheck tokens data/probe/judge-probe.gguf data/phone/decode-cases-sends.json
// Does llama.cpp's tokenizer give the Hugging Face tokenizer's ids, for the text that the decoder tokenizes?
struct TokFile: Decodable { let tokens: [String: [Int32]]; let prompts: [String: [Int32]] }
if args.count == 4, args[1] == "tokens" {
    guard let j = lj_open(args[2], 512, 4, 64, 1, 4) else { print("the judge does not open"); exit(1) }
    let f = try JSONDecoder().decode(TokFile.self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
    func ids(_ text: String) -> [Int32] {
        var out = [Int32](repeating: 0, count: text.utf8.count + 8)
        let n = lj_tokenize(j, text, Int32(text.utf8.count), &out, Int32(out.count))
        return Array(out.prefix(Int(max(n, 0))))
    }
    for (name, set) in [("pieces of message text", f.tokens), ("prompts", f.prompts)] {
        var bad = 0
        for (text, want) in set where ids(text) != want {
            bad += 1
            if bad <= 5 { print("  differs: \(text.debugDescription.prefix(80)): llama.cpp \(ids(text).prefix(12)), Python \(want.prefix(12))") }
        }
        print("\(set.count) \(name): \(bad) differ")
    }
    exit(0)
}
//   swift run -c release kbcheck decode data/phone kb/layout.json data/probe/judge-probe.gguf data/phone/decode-cases-sends.json
// The whole Swift decoder against kb/decoder.py, request by request (scripts/dump_decode_cases.py).
// A 7th argument ADAPTER.gguf[:SCALE] applies a LoRA adapter to the judge (scale 0.5 by default).
struct DFile: Decodable {
    struct Ctx: Decodable { let who: String; let text: String }
    struct Req: Decodable { let ev: [Int]; let final: Bool; let before: String; let context: [Ctx]; let text: String; let held: String?; let passes: Int; let ms: Double }
    struct Msg: Decodable { let touches: [Touch]; let swipes: [LCase.Sw]; let requests: [Req] }
    let messages: [Msg]
}
if args.count == 6 || args.count == 7, args[1] == "decode" {
    let dir = URL(fileURLWithPath: args[2])
    let lex = try Lexicon(url: dir.appendingPathComponent("lexicon.bin"))
    let b = LatticeBuilder(lex: lex, layers: try Layer.load(URL(fileURLWithPath: args[3])),
                           cases: try CaseTable(url: dir.appendingPathComponent("case_forms.tsv")),
                           spellLex: try spellLex(dir, lex))
    let lora = args.count == 7 ? args[6].split(separator: ":").map(String.init) : []
    let judge = try LlamaJudge(gguf: args[4], lora: lora.first, loraScale: lora.count > 1 ? Float(lora[1])! : 0.5)
    let dec = TouchDecoder(builder: b, judge: judge)
    let f = try JSONDecoder().decode(DFile.self, from: Data(contentsOf: URL(fileURLWithPath: args[5])))
    var all = 0, same = 0, sameHeld = 0, samePasses = 0, finals = 0, sameFinal = 0, lastSame = 0, shown = 0
    var mine: [Double] = [], theirs: [Double] = []
    for (k, m) in f.messages.enumerated() {
        var ok = false
        for r in m.requests {
            let live = r.ev.map { m.touches[$0] }
            let res = try dec.decode(live, context: r.context.map { .init(who: $0.who, text: $0.text) }, session: "case-\(k)",
                                     final: r.final, before: r.before) { i in
                let s = m.swipes[live[i].sw!]
                return (s.cands.map { ($0.word, $0.ev) }, s.spelled)
            }
            all += 1
            ok = res.text == r.text
            if ok { same += 1 } else if shown < 6 {
                shown += 1
                print("message \(k), final \(r.final): Python \(r.text.debugDescription.suffix(60)) | Swift \(res.text.debugDescription.suffix(60))")
            }
            if res.held == r.held { sameHeld += 1 }
            if res.passes == r.passes { samePasses += 1 }
            if r.final { finals += 1; if ok { sameFinal += 1 } }
            mine.append(res.ms); theirs.append(r.ms)
        }
        if ok { lastSame += 1 }
    }
    print("\(f.messages.count) messages, \(all) requests: the same text in \(same) (\(String(format: "%.1f", 100 * Double(same) / Double(all)))%); exact requests \(sameFinal) of \(finals); each message's last request \(lastSame) of \(f.messages.count)")
    print("  the same hold in \(sameHeld), the same number of judge passes in \(samePasses)")
    print(String(format: "  a request on the Mac: Swift p50 %.1f ms, p90 %.1f ms; Python p50 %.1f ms, p90 %.1f ms", q(mine, 0.5), q(mine, 0.9), q(theirs, 0.5), q(theirs, 0.9)))
    exit(0)
}
//   swift run -c release kbcheck stop data/phone kb/layout.json data/phone/judge.gguf data/phone/decode-cases-sends.json [none]
// A stopped exact decode changes nothing (TouchDecoder.stop): each exact request is first stopped at its k-th check
// (k cycles through the lattice's fits, the check after the lattice, and the search's positions), then decoded in
// full. Every request must still give kb/decoder.py's text, and no judge row may stay held at the end.
// With "none", nothing is stopped: the check of the check.
if args.count >= 6, args[1] == "stop" {
    let dir = URL(fileURLWithPath: args[2])
    let lex = try Lexicon(url: dir.appendingPathComponent("lexicon.bin"))
    let b = LatticeBuilder(lex: lex, layers: try Layer.load(URL(fileURLWithPath: args[3])),
                           cases: try CaseTable(url: dir.appendingPathComponent("case_forms.tsv")),
                           spellLex: try spellLex(dir, lex))
    let judge = try LlamaJudge(gguf: args[4])
    let dec = TouchDecoder(builder: b, judge: judge)
    let f = try JSONDecoder().decode(DFile.self, from: Data(contentsOf: URL(fileURLWithPath: args[5])))
    let none = args.count == 7 && args[6] == "none"
    let ks = [0, 1, 2, 3, 5, 9, 17, 40]
    var all = 0, same = 0, finals = 0, stopped = 0, ranOut = 0, shown = 0, leaks = 0
    // After each decode, the rows in use are the session's kept rows, and no more.
    func held() { if judge.liveRows != dec.keptRows { leaks += 1 } }
    for (k, m) in f.messages.enumerated() {
        for r in m.requests {
            let live = r.ev.map { m.touches[$0] }
            let read: (Int) -> SwipeRead = { i in
                let s = m.swipes[live[i].sw!]
                return (s.cands.map { ($0.word, $0.ev) }, s.spelled)
            }
            let ctx = r.context.map { TouchDecoder.Message(who: $0.who, text: $0.text) }
            if r.final && !none {
                let at = ks[finals % ks.count]
                var calls = 0
                dec.stop = { calls += 1; return calls > at }
                do {
                    _ = try dec.decode(live, context: ctx, session: "case-\(k)", final: true, before: r.before, swipe: read)
                    ranOut += 1  // it ended before its k-th check
                } catch is Stopped {
                    stopped += 1
                }
                dec.stop = nil
                held()
            }
            if r.final { finals += 1 }
            let res = try dec.decode(live, context: ctx, session: "case-\(k)", final: r.final, before: r.before, swipe: read)
            held()
            all += 1
            if res.text == r.text { same += 1 } else if shown < 6 {
                shown += 1
                print("message \(k), final \(r.final): Python \(r.text.debugDescription.suffix(60)) | Swift \(res.text.debugDescription.suffix(60))")
            }
        }
    }
    dec.forget()
    print("\(f.messages.count) messages, \(all) requests: the same text in \(same); \(finals) exact requests, \(stopped) stopped first, \(ranOut) ended before the stop")
    // A leaked row fills the pool in the end, and a full pool starts over, so the rows held at the end can read 0.
    print("judge rows still held after the last session: \(judge.liveRows); the pool was full \(judge.fulls) times; decodes after which other rows were held: \(leaks)")
    exit(same == all && judge.liveRows == 0 && judge.fulls == 0 && leaks == 0 ? 0 : 1)
}
//   swift run -c release kbcheck fix data/phone kb/layout.json data/probe/judge-probe.gguf data/phone/fix-cases-sends.json
// The Swift retype fix against kb/fix.py, case by case (scripts/dump_fix_cases.py).
struct FFile: Decodable {
    struct Span: Decodable { let k, k2, a, b, L: Int; let rs, re: Int?; let pre: Double; let score: Double?; let raw: String?; let typed: [String]? }
    struct Case: Decodable { let live, retype: [Touch]; let swipes: [LCase.Sw]; let before: String; let words: [String]
        let nr: Int; let text: String; let spans: [Span] }
    let top: Int, more: Int
    let cases: [Case]
}
if args.count == 6, args[1] == "fix" {
    let dir = URL(fileURLWithPath: args[2])
    let lex = try Lexicon(url: dir.appendingPathComponent("lexicon.bin"))
    let b = LatticeBuilder(lex: lex, layers: try Layer.load(URL(fileURLWithPath: args[3])),
                           cases: try CaseTable(url: dir.appendingPathComponent("case_forms.tsv")),
                           spellLex: try spellLex(dir, lex))
    let dec = TouchDecoder(builder: b, judge: try LlamaJudge(gguf: args[4]))
    let f = try JSONDecoder().decode(FFile.self, from: Data(contentsOf: URL(fileURLWithPath: args[5])))
    var cfg = FixSettings()
    cfg.top = f.top
    var sameWords = 0, sameOrder = 0, sameBest = 0, sameText = 0, sameTyped = 0, worstPre = 0.0, worstScore = 0.0, shown = 0
    var ms: [Double] = [], more: [Double] = []
    var sameAll = 0
    for (k, c) in f.cases.enumerated() {
        let t0 = Date()
        let read: (Touch) -> SwipeRead = { e in
            let s = c.swipes[e.sw!]
            return (s.cands.map { ($0.word, $0.ev) }, s.spelled)
        }
        var got = try dec.fixCandidates(c.live, retype: c.retype, before: c.before, session: "fix-\(k)", cfg: cfg, read: read)
        ms.append(1000 * Date().timeIntervalSince(t0))
        for i in f.top..<min(f.top + f.more, got.spans.count) {  // as when the user flicks left again
            let t1 = Date()
            try dec.fixDecode(&got, i, read: read)
            more.append(1000 * Date().timeIntervalSince(t1))
        }
        if got.words == c.words && got.nr == c.nr && got.text == c.text { sameWords += 1 }
        // A span is its words and the retype's middle touches (anchors: kb/fix.py). Older cases have no rs, re.
        let mine = got.spans.map { "\($0.k)-\($0.k2)/\($0.rs)-\($0.re)" }
        let theirs = c.spans.map { "\($0.k)-\($0.k2)/\($0.rs ?? 0)-\($0.re ?? c.retype.count)" }
        if mine == theirs { sameOrder += 1 }
        if mine == theirs && zip(got.spans, c.spans).allSatisfy({ $0.raw == $1.raw }) {
            sameAll += 1
        }
        for (j, (x, y)) in zip(got.spans, c.spans).enumerated() where j < mine.count && j < theirs.count && mine[j] == theirs[j] {
            worstPre = max(worstPre, abs(x.pre - y.pre))
            if let u = x.score, let v = y.score { worstScore = max(worstScore, abs(u - v)) }
        }
        if let x = got.spans.first, let y = c.spans.first, mine.first == theirs.first {
            sameBest += 1
            if x.raw == y.raw { sameText += 1 }
            let typed = (x.events ?? []).filter { $0.fixed == true }.compactMap(\.typed)
            if typed == (y.typed ?? []) { sameTyped += 1 }
        } else if shown < 6 {
            shown += 1
            print("case \(k): Python \(theirs.prefix(4)) \(c.spans.first?.raw ?? "") | Swift \(mine.prefix(4)) \(got.spans.first?.raw ?? "")")
        }
    }
    let n = f.cases.count
    print(String(format: "  time in the lattice %.0f ms, in the search %.0f ms, over all cases", FixClock.lattice, FixClock.search))
    print("\(n) cases (top \(f.top)): the same words, text and retype count in \(sameWords); the same span order in \(sameOrder); the same best span in \(sameBest), with the same text in \(sameText) and the same kept words in \(sameTyped)")
    print("  every decoded span's text the same in \(sameAll) cases")
    print(String(format: "  the largest gap: cheap score %.2g, judge score %.2g; a fix on the Mac p50 %.0f ms, p90 %.0f ms, max %.0f ms", worstPre, worstScore, q(ms, 0.5), q(ms, 0.9), ms.max() ?? 0))
    if !more.isEmpty { print(String(format: "  a next span on request: p50 %.0f ms, p90 %.0f ms, max %.0f ms", q(more, 0.5), q(more, 0.9), more.max()!)) }
    exit(0)
}
//   swift run -c release kbcheck alts data/phone kb/layout.json data/phone/judge.gguf data/phone/decode-cases-sends.json [N]
// The other words that the keyboard shows for a selected word (Alternatives.swift). First, made-up typos with a known
// answer, from the spelling. Then each word of the last exact decode of the first N messages (all by default), from
// the touches and from the spelling, with the time each takes on the Mac. Each word is asked right after the
// message's exact decode, as when the user selects one word of a message just typed. No Python version exists to compare with.
if args.count == 6 || args.count == 7, args[1] == "alts" {
    let dir = URL(fileURLWithPath: args[2])
    let lex = try Lexicon(url: dir.appendingPathComponent("lexicon.bin"))
    let b = LatticeBuilder(lex: lex, layers: try Layer.load(URL(fileURLWithPath: args[3])),
                           cases: try CaseTable(url: dir.appendingPathComponent("case_forms.tsv")),
                           spellLex: try spellLex(dir, lex))
    let judge = try LlamaJudge(gguf: args[4])
    let dec = TouchDecoder(builder: b, judge: judge)
    let f = try JSONDecoder().decode(DFile.self, from: Data(contentsOf: URL(fileURLWithPath: args[5])))
    let known: [(before: String, typo: String, want: String)] = [
        ("I will see you at ", "teh", "the"), ("Did you ", "recieve", "receive"), ("Can you come ", "wiht", "with"),
        ("That was really ", "fun", "fun"), ("Can you call me ", "latr", "later"), ("I think ", "its", "it's"),
        ("See you ", "tomorow", "tomorrow"), ("I am running ", "lste", "late"),
    ]
    var hits = 0
    for c in known {
        let got = try dec.alternatives(spelling: c.typo, before: c.before, session: "alts")?.map(\.word) ?? []
        // A right word is never its own alternative: "fun" checks that the list then holds other words.
        let ok = c.typo == c.want ? !got.isEmpty && !got.contains(c.want) : got.contains(c.want)
        if ok { hits += 1 }
        print("  \(ok ? "ok " : "BAD") \(c.before)[\(c.typo)] -> \(got)")
    }
    print("made-up typos: \(hits) of \(known.count) as expected")
    var touchMs: [Double] = [], spellMs: [Double] = [], words = 0, noTouch = 0, empty = 0
    var toks: [Double] = [], llamaMs: [Double] = []  // the judge's tokens and time for each word from the touches
    var leaks = 0  // calls after which the judge held rows that the session does not keep
    for m in f.messages.prefix(args.count == 7 ? Int(args[6])! : f.messages.count) {
        guard let r = m.requests.last(where: { $0.final }) else { continue }
        let live = r.ev.map { m.touches[$0] }
        let read: (Touch) -> SwipeRead = { e in
            let s = m.swipes[e.sw!]
            return (s.cands.map { ($0.word, $0.ev) }, s.spelled)
        }
        func typed() throws -> String {  // the session as it is when the message is done: its exact decode
            try dec.decode(live, context: [], session: "alts", final: true, before: r.before) { read(live[$0]) }.text
        }
        let ws = try typed().split(separator: " ").map(String.init)
        for (i, w) in ws.enumerated() {
            words += 1
            if i > 0 { _ = try typed() }
            let t0 = Date(), (k0, j0) = (judge.tokensFed, judge.runMs)
            let got = try dec.alternatives(live, word: i, words: ws.count, current: w, before: r.before, session: "alts", read: read)
            touchMs.append(1000 * Date().timeIntervalSince(t0))
            toks.append(Double(judge.tokensFed - k0))
            llamaMs.append(judge.runMs - j0)
            if got == nil { noTouch += 1 } else if got!.isEmpty { empty += 1 }
            if judge.liveRows != dec.keptRows { leaks += 1 }
            let bare = String(w.filter { $0.isLetter || $0.isNumber || $0 == "'" || $0 == "’" })
            guard !bare.isEmpty else { continue }
            let t1 = Date()
            _ = try dec.alternatives(spelling: bare, before: r.before + ws[..<i].map { $0 + " " }.joined(), session: "alts")
            spellMs.append(1000 * Date().timeIntervalSince(t1))
            if judge.liveRows != dec.keptRows { leaks += 1 }
        }
    }
    print("\(words) words: from the touches, \(words - noTouch - empty) with other words, \(empty) with none, \(noTouch) not one word arc")
    if !touchMs.isEmpty {
        print(String(format: "  on the Mac: from the touches p50 %.0f ms, p90 %.0f ms, max %.0f ms; from the spelling p50 %.0f ms, p90 %.0f ms, max %.0f ms",
                     q(touchMs, 0.5), q(touchMs, 0.9), touchMs.max()!, q(spellMs, 0.5), q(spellMs, 0.9), spellMs.max() ?? 0))
        print(String(format: "  from the touches, judge tokens p50 %.0f, p90 %.0f, max %.0f; time in llama.cpp p50 %.0f ms, p90 %.0f ms",
                     q(toks, 0.5), q(toks, 0.9), toks.max()!, q(llamaMs, 0.5), q(llamaMs, 0.9)))
    }
    print("  calls after which the judge held rows that the session does not keep: \(leaks); the pool was full \(judge.fulls) times")
    exit(hits == known.count && leaks == 0 ? 0 : 1)
}
guard args.count == 4, args[1] == "taps" else { print("usage: kbcheck taps LEXICON CASES | tapmodel LAYOUT CASES"); exit(2) }
let t0 = Date()
let lex = try Lexicon(url: URL(fileURLWithPath: args[2]))
let matcher = TapMatcher(lex)
print(String(format: "lexicon: %d nodes, %d words, loaded in %.0f ms", lex.firstChild.count, lex.words.count, 1000 * Date().timeIntervalSince(t0)))
let cases = try JSONDecoder().decode([Case].self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
var lists = 0, same = 0, ties = 0, sameSet = 0, worst = 0.0, steps: [Double] = [], whole: [Double] = []
var shown = 0
for c in cases {
    var run = matcher.start()
    let begin = DispatchTime.now().uptimeNanoseconds
    for L in c.L {
        let s = DispatchTime.now().uptimeNanoseconds
        matcher.extend(&run, L)
        steps.append(Double(DispatchTime.now().uptimeNanoseconds - s) / 1e6)
    }
    whole.append(Double(DispatchTime.now().uptimeNanoseconds - begin) / 1e6)
    for k in 1...c.L.count {
        let want = c.out[String(k)] ?? []
        let got = k <= run.found.count ? run.found[k - 1] : []
        if want.isEmpty && got.isEmpty { continue }
        lists += 1
        let ok = want.count == got.count && zip(want, got).allSatisfy { $0.word == $1.text && abs($0.ev - Double($1.ev)) < 1e-3 }
        if ok { same += 1 }
        // A tie: the same evidence values in the same order, with other words of equal rank (Python's cut is arbitrary).
        if !ok && want.count == got.count && zip(want, got).allSatisfy({ abs($0.ev - Double($1.ev)) < 1e-3 }) { ties += 1 }
        if Set(want.map(\.word)) == Set(got.map(\.text)) { sameSet += 1 }
        let evs = Dictionary(got.map { ($0.text, Double($0.ev)) }, uniquingKeysWith: { a, _ in a })
        for w in want { if let e = evs[w.word] { worst = max(worst, abs(e - w.ev)) } }
        if !ok && shown < 0 {
            shown += 1
            print("differs at \(k) taps:\n  python \(want.prefix(6).map { "\($0.word) \(String(format: "%.3f", $0.ev))" })\n  swift  \(got.prefix(6).map { "\($0.text) \(String(format: "%.3f", $0.ev))" })")
        }
    }
}
print("\(cases.count) runs, \(lists) word lists: \(same) the same in order and evidence, \(ties) more with the same evidence in order (ties), \(sameSet) with the same words; largest evidence difference \(String(format: "%.2g", worst))")
print(String(format: "one more tap: p50 %.3f ms, p90 %.3f ms, max %.3f ms; a whole run: p50 %.2f ms, p90 %.2f ms", q(steps, 0.5), q(steps, 0.9), steps.max()!, q(whole, 0.5), q(whole, 0.9)))
