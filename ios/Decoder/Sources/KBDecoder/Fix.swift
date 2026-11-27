import Foundation

/// The retype fix (kb/fix.py): the user retypes the wrong words of the message, and the decoder finds the span
/// that the retype replaces and decodes the message with the fix. The comments of kb/fix.py explain the method.
public struct FixSettings {
    public var floor = 3.0  // kb/fix.py, FLOOR
    public var pen = 6.0  // PEN
    public var top: Int? = 1  // TOP: spans decoded at once (nil: every span); fixDecode decodes another
    public var joinMs = 1500.0  // JOIN_MS
    public var hold = true  // HOLD
    public var anchor: Double? = 1.0  // ANCHOR (nil: no anchors)
    public init() {}
}

/// A span of the message's words that the retype may replace.
public struct FixSpan {
    public let k: Int, k2: Int  // words k..<k2 of the decode
    public let a: Int, b: Int  // touches a..<b of the message
    public let L: Int
    public let m: Int, p: Int, q: Int  // the retype's middle words, and its anchors before and after them
    public let rs: Int, re: Int  // the retype's middle touches rs..<re: they replace the span
    public let pre: Double, sim: Double, overlap: Bool  // the cheap score and its parts
    public var score: Double?  // the judge's score of the decode; nil: not decoded
    public var raw: String?  // the decoded text, as the search gives it
    public var text: String?  // the decoded text as the field shows it (Rules.finish)
    public var events: [Touch]?  // the message after the fix, with the fixed words as kept swipes
    public var done = false  // decoded (or tried)
}

public struct FixResult {
    public let words: [String]  // the words of the message's decode
    public let text: String  // the message's decode, as the search gives it
    public let nr: Int  // the retype's word count
    public var spans: [FixSpan]  // in the order of the cheap score
    // What fixDecode needs (kb/fix.py, "ctx").
    let live: [Touch], retype: [Touch], before: String, session: String?
    let olds: [[String: Double]], floors: [Double], was: [String?], pen: Double, joinMs: Double
    let hold: Bool, path: [(a: Int, b: Int, kind: String, w: String)]  // the decode's pieces, for HOLD
}

/// Time spent in the fix, by part, over all fixes (kbcheck fix prints it).
public final class FixClock { public static var lattice = 0.0, search = 0.0 }

extension Touch {
    func moved(by d: Double) -> Touch {
        Touch(type: type, pts: pts.map { [$0[0], $0[1], $0[2] - d] }, layer: layer, shift: shift, typed: typed, t: t,
              deleted: deleted, sw: sw, fixed: fixed)
    }
}

extension TouchDecoder {
    /// The message with touches a..<b replaced by the retype, with rising times and `joinMs` at each end of the
    /// retype (kb/fix.py, splice).
    public static func splice(_ ev: [Touch], _ a: Int, _ b: Int, _ retype: [Touch], joinMs: Double) -> [Touch] {
        var out: [Touch] = [], clock: Double?
        for seg in [Array(ev[..<a]), retype, Array(ev[b...])] {
            var base: Double?
            for e in seg {
                if base == nil { base = e.pts[0][2] - (clock.map { $0 + joinMs } ?? e.pts[0][2]) }
                let m = e.moved(by: base!)
                clock = m.pts[m.pts.count - 1][2]
                out.append(m)
            }
        }
        return out
    }

    static func lev(_ a: [Character], _ b: [Character]) -> Int {
        var row = Array(0...b.count)
        for (i, x) in a.enumerated() {
            var prev = row[0]
            row[0] = i + 1
            for (j, y) in b.enumerated() {
                let cur = row[j + 1]
                row[j + 1] = Swift.min(row[j + 1] + 1, row[j] + 1, prev + (x == y ? 0 : 1))
                prev = cur
            }
        }
        return row[b.count]
    }

    /// A word for an anchor match: lower case, letters, digits and apostrophes only (kb/fix.py, nw).
    static func nw(_ s: String) -> String {
        String(s.lowercased().unicodeScalars.filter { ("a"..."z").contains($0) || ("0"..."9").contains($0) || $0 == "'" }.map(Character.init))
    }

    /// The letters of the touches' plain reading (kb/fix.py, keys).
    func keys(_ events: [Touch], _ read: (Touch) -> SwipeRead) -> [Character] {
        Array(literal(events, swipes: swipeWords(events, read: read)).lowercased().filter { $0 >= "a" && $0 <= "z" })
    }

    /// The exact decode, with the memory of typing session `session` (nil: no memory); `edit` may change the
    /// lattice first (kb/fix.py, run).
    func fixRun(_ events: [Touch], before: String, session: String?, read: (Touch) -> SwipeRead,
                edit: ((inout [[Arc]]) -> Void)? = nil) throws -> (Hyp?, [[Arc]]) {
        freshLine = useBefore && Rules.rstrip(before, " \t").hasSuffix("\n")
        try judge.setPrompt(Self.prompt([], before: useBefore ? before : ""))
        let t0 = Date()
        var lat = builder.fitTaps(events) { read(events[$0]) }.1
        edit?(&lat)
        let t1 = Date()
        FixClock.lattice += 1000 * t1.timeIntervalSince(t0)
        defer { FixClock.search += 1000 * Date().timeIntervalSince(t1) }
        do {
            return (try search(builder.prune(lat), memory(session), final: true), lat)
        } catch is JudgeFull {  // the judge pool is full: start the session's memory over, as decode does
            try emptyPool([], before)
            return (try search(builder.prune(lat), memory(session), final: true), lat)
        }
    }

    typealias Piece = (a: Int, b: Int, arc: Arc, form: String, c0: Int, c1: Int)

    /// The path of a hypothesis, first piece first. c0 and c1 count Unicode scalars, as Python counts a str.
    static func pieces(_ best: Hyp) -> [Piece] {
        var out: [Piece] = [], h = best
        while let b = h.back {
            out.append((b.start, b.arc.end, b.arc, b.form, b.prev.text.unicodeScalars.count, h.text.unicodeScalars.count))
            h = b.prev
        }
        return out.reversed()
    }

    typealias Word = (text: String, a: Int?, b: Int?, w: String?, ev: Double)

    /// The words of a decode, split at white space, each with the touches of its word arcs (kb/fix.py, words).
    static func words(_ best: Hyp) -> [Word] {
        let ps = pieces(best).filter { $0.arc.kind == "word" && $0.c1 > $0.c0 }
        let sc = Array(best.text.unicodeScalars)
        var out: [Word] = [], i = 0
        while i < sc.count {
            if sc[i].properties.isWhitespace { i += 1; continue }
            var j = i
            while j < sc.count && !sc[j].properties.isWhitespace { j += 1 }
            let mine = ps.filter { i <= $0.c1 - 1 && $0.c1 - 1 < j }
            var u = String.UnicodeScalarView()
            u.append(contentsOf: sc[i..<j])
            out.append((String(u), mine.map(\.a).min(), mine.map(\.b).max(), mine.count == 1 ? mine[0].arc.texts[0] : nil,
                        mine.reduce(0) { $0 + $1.arc.ev }))
            i = j
        }
        return out
    }

    /// `events` with each word arc of `best` inside touches a..<a + n turned into one kept swipe, marked fixed; with
    /// `every`, the other word arcs too, not marked (kb/fix.py, kept).
    func kept(_ events: [Touch], _ best: Hyp, _ a: Int, _ n: Int, every: Bool) -> [Touch] {
        var out: [Touch] = [], i = 0
        for p in Self.pieces(best) {
            let inside = !(p.b <= a || p.a >= a + n)
            guard p.arc.kind == "word" && (inside || every) else { continue }
            out += events[i..<p.a]
            let part = Array(events[p.a..<p.b])
            let w = p.arc.texts[0]
            out.append(Touch(type: "swipe", pts: part.flatMap(\.pts), layer: "abc", shift: part[0].shift,
                             typed: builder.index[w.lowercased()] != nil ? w.lowercased() : w, t: part[0].t, deleted: nil, sw: nil,
                             fixed: inside ? true : nil))
            i = p.b
        }
        return out + events[i...]
    }

    /// The first word arc's (word, form), for Rules.finish.
    static func firstWord(_ best: Hyp) -> (String, String)? {
        var first: (String, String)?, h = best
        while let b = h.back {
            if b.arc.kind == "word" { first = (b.arc.texts[0], b.form) }
            h = b.prev
        }
        return first
    }

    /// The spans that the retype may replace, best first (kb/fix.py, candidates). `live` and `retype` hold the
    /// touches that are not deleted. `read` gives a swipe's reader candidates.
    public func fixCandidates(_ live: [Touch], retype: [Touch], before: String, session: String? = nil,
                              cfg: FixSettings = FixSettings(), read: (Touch) -> SwipeRead) throws -> FixResult {
        let (best0, lat) = try fixRun(live, before: before, session: session, read: read)
        guard let best = best0 else {
            return FixResult(words: [], text: "", nr: 0, spans: [], live: live, retype: retype, before: before, session: session,
                             olds: [], floors: [], was: [], pen: cfg.pen, joinMs: cfg.joinMs, hold: cfg.hold, path: [])
        }
        let ws = Self.words(best)
        let rlat = builder.fitTaps(retype) { read(retype[$0]) }.1
        let rw = builder.bestPath(builder.prune(rlat)).filter { $0.1.kind == "word" }
            .map { (i: $0.0, e: $0.1.end, t: $0.1.texts[0], src: $0.1.src) }
        let nr = Swift.max(1, rw.count)
        var olds: [[String: Double]] = [], floors: [Double] = []
        for w in ws {
            var o: [String: Double] = [:]
            if w.w != nil { for x in lat[w.a!] where x.end == w.b! && x.kind == "word" { o[x.texts[0]] = x.ev } }
            olds.append(o)
            floors.append((o.values.min() ?? w.ev) - cfg.floor)
        }
        var memo: [Int: Bool] = [:]
        /// Retype word j reads as message word w: it is the word, or it is no word of the lexicon and w is a
        /// candidate of its touches.
        func same(_ j: Int, _ w: Int) -> Bool {
            if let v = memo[j * 100_000 + w] { return v }
            let (i, e, t, src) = rw[j]
            var v = false
            if ws[w].a != nil {
                let x = Self.nw(ws[w].text)
                v = x == Self.nw(t)
                    || (src == "lit" && rlat[i].contains { $0.kind == "word" && $0.end == e && Self.nw($0.texts[0]) == x })
            }
            memo[j * 100_000 + w] = v
            return v
        }
        var ends = [(0, 0)]
        if cfg.anchor != nil && rw.count == nr {
            for p in 0..<nr { for q in 0..<(nr - p) where p + q > 0 { ends.append((p, q)) } }
        }
        var spans: [FixSpan] = []
        for (p, q) in ends {
            let m = nr - p - q
            let rs = p > 0 ? rw[p].i : 0, re = q > 0 ? rw[nr - q - 1].e : retype.count
            let mkeys = keys(Array(retype[rs..<re]), read)
            let mwords = Set((rs < rlat.count ? rlat[rs] : []).filter { $0.kind == "word" && $0.end == re }.map { $0.texts[0] })
            for k in Swift.min(p, ws.count)..<ws.count {
                if !(0..<p).allSatisfy({ same($0, k - p + $0) }) { continue }
                for L in Set([m - 1, m, m + 1]).sorted() {
                    let k2 = k + L
                    if L < 1 || k2 + q > ws.count || ws[k..<k2].contains(where: { $0.a == nil }) { continue }
                    if !(0..<q).allSatisfy({ same(nr - q + $0, k2 + $0) }) { continue }
                    let (a, b) = (ws[k].a!, ws[k2 - 1].b!)
                    let ok = keys(Array(live[a..<b]), read)
                    let sim = 1.0 - Double(Self.lev(ok, mkeys)) / Double(Swift.max(1, ok.count, mkeys.count))
                    let overlap = L == 1 && !mwords.intersection(Set(olds[k].keys).subtracting([ws[k].w].compactMap { $0 })).isEmpty
                    spans.append(FixSpan(k: k, k2: k2, a: a, b: b, L: L, m: m, p: p, q: q, rs: rs, re: re,
                                         pre: sim + (overlap ? 1 : 0) + (cfg.anchor ?? 0) * Double(p + q), sim: sim, overlap: overlap))
                }
            }
        }
        spans = spans.stableSorted { $0.pre != $1.pre ? $0.pre > $1.pre : abs($0.L - $0.m) < abs($1.L - $1.m) }
        var res = FixResult(words: ws.map(\.text), text: best.text, nr: nr, spans: spans, live: live, retype: retype,
                            before: before, session: session, olds: olds, floors: floors, was: ws.map(\.w), pen: cfg.pen,
                            joinMs: cfg.joinMs, hold: cfg.hold,
                            path: Self.pieces(best).map { ($0.a, $0.b, $0.arc.kind, $0.arc.texts.first ?? "") })
        for i in 0..<(cfg.top.map { Swift.min($0, spans.count) } ?? spans.count) { try fixDecode(&res, i, read: read) }
        return res
    }

    /// Decode span i of `res`, if it is not decoded yet (kb/fix.py, decode_span).
    public func fixDecode(_ res: inout FixResult, _ i: Int, read: (Touch) -> SwipeRead) throws {
        guard !res.spans[i].done else { return }
        res.spans[i].done = true
        let sp = res.spans[i], c = res
        let (k, k2, a, b) = (sp.k, sp.k2, sp.a, sp.b)
        let mid = Array(c.retype[sp.rs..<sp.re])  // the anchors keep their old touches
        let one = k2 == k + 1 && c.was[k] != nil
        let old = one ? c.olds[k] : [:], fl = c.floors[k..<k2].reduce(0, +), end = a + mid.count, was = c.was[k]
        let ev = Self.splice(c.live, a, b, mid, joinMs: c.joinMs)
        let shift = mid.count - (b - a)
        var held: [(i: Int, end: Int, kind: String, w: String)] = []  // the old decode's arcs outside the span
        for p in c.hold ? c.path : [] {
            if p.b <= a { held.append((p.a, p.b, p.kind, p.w)) } else if p.a >= b { held.append((p.a + shift, p.b + shift, p.kind, p.w)) }
        }
        let (h0, _) = try fixRun(ev, before: c.before, session: c.session, read: read) { L in
            for i in 0..<end { L[i].removeAll { $0.end > (i < a ? a : end) } }  // no word reads old and retyped touches
            for h in held {
                let keep = L[h.i].filter { $0.end == h.end && $0.kind == h.kind && ($0.texts.first ?? "") == h.w }
                if !keep.isEmpty { L[h.i] = keep }  // the refit tap model may have lost the old word
            }
            for j in L[a].indices {
                let x = L[a][j]
                if one && x.end == end && x.kind == "word" {
                    L[a][j].ev += (old[x.texts[0]] ?? fl) - (x.texts[0] == was ? c.pen : 0)
                } else {
                    L[a][j].ev += fl
                }
            }
        }
        guard let h = h0, h.score >= -1e17 else { return }
        res.spans[i].score = h.score
        res.spans[i].raw = h.text
        res.spans[i].text = Rules.finish(h.text, Self.firstWord(h), c.before)
        res.spans[i].events = kept(ev, h, a, mid.count, every: c.hold)
    }
}
