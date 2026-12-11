import Foundation

/// One touch, as the keyboard logs it (ios/Keyboard, TouchEvent; kb/decoder.py reads the same fields).
public struct Touch: Decodable {
    public let type: String  // "tap" or "swipe"
    public let pts: [[Double]]  // x, y in key pitches, and the time in ms
    public let layer: String?
    public let shift: String?  // nil, "once" or "lock"
    public let typed: String?  // what the user kept of this touch
    public let t: Double?  // the touch's id: its time at touch-down
    public let deleted: Bool?  // the user took the touch back: the decoder does not read it
    public let sw: Int?  // in a test case: the index of this swipe's reader candidates
    public var x: Double { pts[0][0] }
    public var y: Double { pts[0][1] }
    var isSwipe: Bool { type == "swipe" }
    var la: String { layer ?? "abc" }
}

/// The decoder's settings that the lattice uses (kb/decoder.py, DEFAULTS).
public struct Settings {
    public var topSwipe = 50, topTap = 16
    public var swipeScale = 1.0, margin = 10.0, unigram = 0.5, litPenalty = 2.0
    public var nospace = log(0.002), spaceMin = -6.5, letterSpaceMin = -4.0
    public var splitMin: Double? = -6.0
    public var oovLogf = -20.0
    // Words spelled as they sound (kb/decoder.py `spell`): they need the trie of skeletons (LatticeBuilder spellLex).
    public var spell = true, spellGap = 8.0, spellCost = log(0.01), spellNew = log(0.1), spellTop = 3, spellMin = 5
    public var fitRounds = 2, fitMin = 8, fitEvery = 12
    public var driftTau = 6.0, driftShrink = 2.0
    public var slideMax = 1.3, slide = log(0.3), dotMs = 1000.0
    public var capsTyped = true
    public var digitTyped = true  // letters right before a digit are taken as typed (kb/decoder.py, Touches.glued)
    public var wordEnd = true  // the first taps may end the field's word before the message (kb/decoder.py, word_end)
    public var litPrune: Double? = -1000.0
    public var swipePrior = 0.0
    // Edits (kb/decoder.py `edits`, kb/edits.py): the window before the cursor may be written again, the judge reads
    // the text after the cursor, and a word that the user just deleted costs more to give back.
    public var edits = true, softMark = 3.0, deletedCost = 8.0, afterWords = 6
    public init() {}
}

/// A piece of text for some touches, with its evidence (kb/decoder.py, Arc).
public struct Arc {
    public var end: Int
    public var kind: String  // "word", "space", "punct", "glue", "char"
    public var texts: [String]
    public var ev: Double
    public var src = ""  // "swipe", "tap", "lit", "dot"
    public var logf = 0.0
    public var costs: [Double] = []
    public var prior = 0.0
    public var typed = false  // letters glued to a digit (Touches.glued): no capital at a sentence start
    public var cont = false  // the rest of the word that a root ends in (LatticeBuilder.frag): no space
    public var root = ""  // for `cont`: the text of that root
}

/// A word's case forms and their costs (kb/rules.py, forms and shifted; the table of kb/case_forms.tsv.gz).
public final class CaseTable {
    var table: [String: ([String], [Double])] = [:]

    public init(url: URL) throws {
        for line in try String(contentsOf: url, encoding: .utf8).split(separator: "\n") where !line.hasPrefix("#") {
            let cols = line.split(separator: "\t", maxSplits: 1)
            guard cols.count == 2 else { continue }
            var texts: [String] = [], costs: [Double] = []
            for p in cols[1].split(separator: " ") {
                guard let eq = p.lastIndex(of: "=") else { continue }
                texts.append(String(p[..<eq]))
                costs.append(Double(p[p.index(after: eq)...]) ?? 0)
            }
            table[String(cols[0])] = (texts, costs)
        }
    }

    static func cap(_ w: String) -> String { w.prefix(1).uppercased() + w.dropFirst() }

    public func forms(_ word: String) -> ([String], [Double]) {
        if let got = table[word] { return got }
        let c = Self.cap(word)
        return c == word ? ([word], [0]) : ([word, c], [0, 0])
    }

    public func shifted(_ f: ([String], [Double]), _ shift: String?) -> ([String], [Double]) {
        let (texts, costs) = f
        if shift == "lock" { return ([texts[0].uppercased()], [0]) }
        guard let shift, !shift.isEmpty else { return f }
        var order: [String] = [], best: [String: Double] = [:]
        for (i, t) in texts.enumerated() {
            let w = Self.cap(t), c = i < costs.count ? costs[i] : 0
            if let old = best[w] { best[w] = min(old, c) } else { best[w] = c; order.append(w) }
        }
        let lo = best.values.min() ?? 0
        let items = order.enumerated().sorted { best[$0.element]! != best[$1.element]! ? best[$0.element]! < best[$1.element]! : $0.offset < $1.offset }
        return (items.map(\.element), items.map { best[$0.element]! - lo })
    }
}

/// The reader's answer for one swipe: its candidate words with their evidence, and its own spelling.
public typealias SwipeRead = (cands: [(word: String, ev: Double)], spelled: String)

/// What the lattice needs to know about each touch of a message (kb/decoder.py, Touches).
struct Touches {
    let events: [Touch], n: Int, cfg: Settings
    var keptWord: [String?], slid: [Bool], isTap: [Bool], sym: [Bool]
    var reads: [TapModel.Read?], skeys: [[(key: String, lp: Double)]]
    var asTyped: [String?], glued: [Bool] = [], dot: [Bool] = [], sureDot: [Bool] = [], taken = Set<Int>()
    var dotLetters = Set<Int>()  // the taps of a dot that is not sure, off the bar: a letter or the period, no space
    static let digits = Set("0123456789".map(String.init))
    let plain: TapModel, layers: [String: Layer]

    static func length(_ pts: [[Double]]) -> Double {
        zip(pts, pts.dropFirst()).reduce(0) { $0 + hypot($1.1[0] - $1.0[0], $1.1[1] - $1.0[1]) }
    }

    init(_ events: [Touch], _ tm: TapModel, _ cfg: Settings, _ layers: [String: Layer], afterWord: Bool = false) {
        self.events = events; n = events.count; self.cfg = cfg; self.layers = layers
        keptWord = events.map { $0.isSwipe && !($0.typed ?? "").isEmpty ? $0.typed : nil }
        slid = []
        for (e, k) in zip(events, keptWord) {
            slid.append(e.isSwipe && e.la == "abc" && Self.length(e.pts) < cfg.slideMax && k == nil)
        }
        isTap = zip(events, slid).map { (!$0.isSwipe && $0.la == "abc") || $1 }
        let tail = tm.drift.keys.max().map { tm.drift[$0]! } ?? (0, 0)
        reads = []
        for (i, e) in events.enumerated() {
            let d = tm.drift[i] ?? tail
            reads.append(isTap[i] ? tm.read(e.x - d.0, e.y - d.1) : nil)
        }
        var p = TapModel(abc: tm.abc)
        (p.sx, p.sy, p.wild, p.wide) = (tm.sx, tm.sy, tm.wild, tm.wide)
        plain = p
        sym = events.map { $0.type == "tap" && $0.la != "abc" }
        skeys = []
        for (i, e) in events.enumerated() { skeys.append(sym[i] ? p.keys(layers[e.la]!, e.x, e.y) : []) }
        for i in 0..<n where slid[i] {  // less likely a tap than a swipe
            let s = Float(cfg.slide)
            reads[i]!.L = reads[i]!.L.map { $0 + s }
            reads[i]!.space += cfg.slide; reads[i]!.comma += cfg.slide; reads[i]!.period += cfg.slide
            reads[i]!.keyLp += cfg.slide
        }
        asTyped = []
        for (i, e) in events.enumerated() {
            let t = (e.typed ?? "").prefix(1).lowercased()
            asTyped.append(isTap[i] && !e.isSwipe && !t.isEmpty ? t : nil)
        }
        // A letter tapped right before a digit, or before such a letter, with no break between ("c4", "Nf3", "mp3"),
        // is the key that the keyboard showed, in the case typed. A tap that may be a space, comma or period by
        // letterSpaceMin is not glued, and letters after a digit stay free (Touches.glued in kb/decoder.py).
        glued = Array(repeating: false, count: n)
        if cfg.digitTyped, let abc = layers["abc"] {
            for d in 0..<n where sym[d] && Self.digits.contains(skeys[d].first?.key ?? "") {
                var j = d - 1
                while j >= 0 && isTap[j] && events[j].type == "tap" && !glued[j] {
                    let key = abc.nearest(events[j].x, events[j].y), r = reads[j]!
                    if key.isEmpty || !key.allSatisfy(\.isLetter)
                        || max(spaceLp(j), r.comma, r.period) >= cfg.letterSpaceMin { break }
                    glued[j] = true
                    if asTyped[j] == nil { asTyped[j] = key }
                    j -= 1
                }
            }
        }
        // A tap is in one dot at most: with three quick space taps, two dots that share a tap left no path to the
        // message's end (kb/decoder.py). The word can be in the field before the message (`afterWord`).
        for i in 0..<n {
            let after = i > 0 ? !dot[i - 1] && wordEnd(i - 1) : afterWord
            dot.append(after && clearSpace(i) && clearSpace(i + 1)
                && events[i + 1].pts[0][2] - events[i].pts[0][2] <= cfg.dotMs)
        }
        // Only a dot whose two taps landed on the space bar is the dot's alone. Where the fitted offsets alone read a
        // letter key as a space, the tap may still be that letter (kb/decoder.py, Touches.sure_dot).
        sureDot = (0..<n).map { dot[$0] && onSpace($0) && onSpace($0 + 1) }
        for i in 0..<n where sureDot[i] { taken.insert(i); taken.insert(i + 1) }
        for i in 0..<n where dot[i] && !sureDot[i] {
            for j in [i, i + 1] where !onSpace(j) { dotLetters.insert(j) }
        }
    }

    /// Touch j landed on the space bar: the key that the keyboard showed under it.
    func onSpace(_ j: Int) -> Bool {
        let e = events[j]
        return layers[e.la]!.nearest(e.x, e.y) == " "
    }

    /// A letter tap alone among symbols; a clear space tap next to it is no letter (Touches.lone in kb/decoder.py).
    func lone(_ j: Int) -> Bool {
        func letter(_ k: Int) -> Bool { k >= 0 && k < n && isTap[k] && !clearSpace(k) }
        return isTap[j] && !letter(j - 1) && !letter(j + 1)
            && ((j > 0 && sym[j - 1]) || (j < n - 1 && sym[j + 1]))
    }

    func gapMin(_ j: Int) -> Double {
        lone(j) && !" ,.".contains(reads[j]!.key) ? cfg.letterSpaceMin : cfg.spaceMin
    }

    /// A word can end before touch j without a missing space.
    func boundary(_ j: Int) -> Bool {
        if j >= n || !isTap[j] || events[j].isSwipe { return true }
        let r = reads[j]!
        return asTyped[j] == nil && max(r.space, r.comma, r.period) >= gapMin(j)
    }

    func spaceLp(_ j: Int) -> Double {
        if isTap[j] && events[j].type == "tap" {
            return max(reads[j]!.space, plain.read(events[j].x, events[j].y).space)
        }
        return skeys[j].first { $0.key == " " }?.lp ?? -.infinity
    }

    func clearSpace(_ j: Int) -> Bool { j >= 0 && j < n && spaceLp(j) > log(0.5) }

    func wordEnd(_ j: Int) -> Bool {
        let e = events[j]
        if e.isSwipe { return true }
        let key = isTap[j] ? reads[j]!.key : layers[e.la]!.nearest(e.x, e.y)
        return key.allSatisfy { $0.isLetter || $0.isNumber }
    }
}

/// The lattice of candidates for a message, its pruning, and the fit of the typist's tap model (kb/decoder.py).
public final class LatticeBuilder {
    public let lex: Lexicon, matcher: TapMatcher, layers: [String: Layer], cases: CaseTable
    public let spellMatcher: TapMatcher?  // the trie of skeletons, if the caller gave one (`spell`)
    public var cfg: Settings
    /// The field's text before the message ends in a letter or a digit: two quick spaces at its start type ". ".
    public var afterWord = false
    /// The word that a root of the search ends in, which the message's first taps may end (kb/decoder.py, Root.frag),
    /// and that root's text. At most one root ends in a word.
    public var frag = "", fragRoot = ""
    public let base: TapModel  // the tap model with no typist's offsets
    let index: [String: Int]
    var runs: [Int: (L: [[Float]], run: TapMatcher.Run)] = [:], spellRuns: [Int: (L: [[Float]], run: TapMatcher.Run)] = [:]
    var contRun: (frag: String, L: [[Float]], run: TapMatcher.Run)?  // the race of `contArcs`, from the word's node
    static let attach = Set(".,?!;:)]}"), glue = Set("'")

    public init(lex: Lexicon, layers: [String: Layer], cases: CaseTable, cfg: Settings = Settings(),
                spellLex: Lexicon? = nil) {
        self.lex = lex; self.layers = layers; self.cases = cases; self.cfg = cfg
        matcher = TapMatcher(lex)
        spellMatcher = spellLex.map { TapMatcher($0, spell: true) }
        base = TapModel(abc: layers["abc"]!)
        index = Dictionary(lex.words.enumerated().map { ($1, $0) }, uniquingKeysWith: { a, _ in a })
    }

    /// arcs[i]: the arcs that start at position i, for every position that some path can reach.
    public func lattice(_ events: [Touch], _ tm: TapModel? = nil, swipe: (Int) -> SwipeRead) -> [[Arc]] {
        let t = Touches(events, tm ?? base, cfg, layers, afterWord: afterWord)
        var arcs = [[Arc]](repeating: [], count: t.n)
        var reach = [Bool](repeating: false, count: t.n + 1)
        reach[0] = true
        for i in 0..<t.n where reach[i] {
            var out: [Arc] = []
            if events[i].isSwipe { swipeArcs(t, i, &out, swipe) }
            if t.isTap[i] {
                tapArcs(t, i, &out)
                if i == 0 && !frag.isEmpty { contArcs(t, &out) }
            } else if !events[i].isSwipe {
                symbolArcs(t, i, &out)
            }
            if !t.taken.isEmpty {  // a sure dot's two taps are the dot's alone
                out = out.filter { a in a.src == "dot" || !t.taken.contains { i <= $0 && $0 < a.end } }
            }
            for a in out { reach[a.end] = true }
            arcs[i] = out
        }
        return arcs
    }

    /// The race of the run of taps that starts at touch i. A kept race is extended when its taps read as before;
    /// Python's matcher starts each run again from its first tap.
    func runFor(_ i: Int, _ Ls: [[Float]]) -> TapMatcher.Run { Self.run(matcher, &runs, i, Ls, cfg.topTap) }

    static func run(_ m: TapMatcher, _ runs: inout [Int: (L: [[Float]], run: TapMatcher.Run)], _ i: Int, _ Ls: [[Float]],
                    _ top: Int) -> TapMatcher.Run {
        if var kept = runs[i], kept.L.count <= Ls.count, zip(kept.L, Ls).allSatisfy({ $0 == $1 }) {
            if kept.L.count == Ls.count { return kept.run }
            for L in Ls[kept.L.count...] { m.extend(&kept.run, L, top: top) }
            kept.L = Ls
            runs[i] = kept
            return kept.run
        }
        var run = m.start()
        for L in Ls { m.extend(&run, L, top: top) }
        runs[i] = (Ls, run)
        return run
    }

    /// The typist's fit that a session keeps, and the taps it saw (kb/decoder.py, _lattice_for).
    public struct Session {
        var kept: (tm: TapModel, taps: Int)? = nil
        public init() {}
    }

    /// The lattice of one request in a typing session. While the user types, the kept fit is used, and the tap
    /// model is fitted again only every `fitEvery` taps. A new message starts from the last one's offsets and spread.
    public func lattice(_ live: [Touch], session: inout Session, final: Bool, stop: (() -> Bool)? = nil,
                        swipe: (Int) -> SwipeRead) -> [[Arc]] {
        let taps = live.filter { !$0.isSwipe }.count
        if let k = session.kept, !final, taps - k.taps >= 0, taps - k.taps < cfg.fitEvery {
            return lattice(live, k.tm, swipe: swipe)
        }
        var start = session.kept?.tm
        if let k = session.kept, taps < k.taps { start!.drift = [:] }  // a new message: not the old drift
        let (tm, arcs) = fitTaps(live, start: start, stop: stop, swipe: swipe)
        session.kept = (tm, taps)
        return arcs
    }

    func logf(_ w: String) -> Double { index[w].map { lex.logf[$0] } ?? cfg.oovLogf }

    func swipeArcs(_ t: Touches, _ i: Int, _ out: inout [Arc], _ swipe: (Int) -> SwipeRead) {
        let sh = t.events[i].shift
        if let w = t.keptWord[i] {
            let (texts, costs) = cases.shifted(cases.forms(w), sh)
            out.append(Arc(end: i + 1, kind: "word", texts: texts, ev: 0, src: "swipe", logf: logf(w), costs: costs))
            return
        }
        let (cands, spelled) = swipe(i)
        let (k, b) = (cfg.swipeScale, cfg.swipePrior)
        for (w, ev) in cands {
            let (texts, costs) = cases.shifted(cases.forms(w), sh)
            let lf = lex.logf[index[w]!]
            out.append(Arc(end: i + 1, kind: "word", texts: texts, ev: k * ev, src: "swipe", logf: lf, costs: costs, prior: -b * lf))
        }
        if spelled.count >= 2, index[spelled] == nil, let first = cands.first {
            let (texts, costs) = cases.shifted(cases.forms(spelled), sh)
            out.append(Arc(end: i + 1, kind: "word", texts: texts, ev: k * first.ev - cfg.litPenalty, src: "swipe",
                           logf: cfg.oovLogf, costs: costs, prior: -b * lex.logf[index[first.word]!]))
        }
    }

    func symbolArcs(_ t: Touches, _ i: Int, _ out: inout [Arc]) {
        if t.dot[i] {
            out.append(Arc(end: i + 2, kind: "punct", texts: ["."], ev: t.spaceLp(i) + t.spaceLp(i + 1), src: "dot"))
        }
        for (rank, k) in t.skeys[i].enumerated() {
            if k.key == " " {
                if rank == 0 { out.append(Arc(end: i + 1, kind: "space", texts: [""], ev: k.lp, src: "tap")) }
                continue
            }
            let ch = k.key.first!
            let kind = Self.attach.contains(ch) ? "punct" : Self.glue.contains(ch) ? "glue" : "char"
            out.append(Arc(end: i + 1, kind: kind, texts: [k.key], ev: k.lp, src: "tap"))
        }
    }

    func tapArcs(_ t: Touches, _ i: Int, _ out: inout [Arc]) {
        let n = t.n, r = t.reads[i]!
        let shift = t.events.map(\.shift)
        if t.asTyped[i] == nil {  // a letter kept as typed has no space or mark
            if t.dot[i] {
                out.append(Arc(end: i + 2, kind: "punct", texts: ["."], ev: r.space + t.spaceLp(i + 1), src: "dot"))
            }
            if !t.sureDot[i] && !t.dotLetters.contains(i) && r.space >= t.gapMin(i) {
                out.append(Arc(end: i + 1, kind: "space", texts: [""], ev: r.space, src: "tap"))
            }
        }
        if t.asTyped[i] == nil {
            for (p, lp) in [(",", r.comma), (".", r.period)] where lp >= t.gapMin(i) {
                out.append(Arc(end: i + 1, kind: "punct", texts: [p], ev: lp, src: "tap"))
            }
        }
        var T = 1
        while i + T < n && t.isTap[i + T] && T < TapMatcher.maxTaps { T += 1 }
        // The matcher's run: a word may hold one clear space by accident, not two.
        var used = T, clear = 0
        for k in 0..<T where t.reads[i + k]!.space > log(0.5) {
            clear += 1
            if clear == 2 { used = k; break }
        }
        let Ls = (0..<used).map { t.reads[i + $0]!.L }
        let run = runFor(i, Ls)
        let spelled = cfg.spell ? spellMatcher.flatMap { needSpell(t, i, Ls, run) ? Self.run($0, &spellRuns, i, Ls, cfg.topTap) : nil } : nil
        var lit: String? = "", litEv = 0.0, joined = false, asis = false
        for k in 1...T {
            let j = i + k - 1
            let key = t.asTyped[j] ?? t.reads[j]!.key
            if let l = lit, key.allSatisfy(\.isLetter), !key.isEmpty {
                lit = l + key; litEv += t.reads[j]!.keyLp
            } else {
                lit = nil; litEv = 0
            }
            asis = asis || t.asTyped[j] != nil || (cfg.capsTyped && shift[j] == "lock")
            let endsClean = t.boundary(i + k)
            var words = asis || k > run.found.count ? [] : run.found[k - 1].map { (w: $0.text, ev: Double($0.ev)) }
            if !endsClean {  // a missing space: only words that fit well, if allowed at all
                if let ok = cfg.splitMin {
                    words = Array(words.filter { $0.ev >= ok && $0.w.count >= 2 }.prefix(3))
                } else {
                    words = []
                }
            }
            var sp: [(w: String, ev: Double)] = []
            if endsClean, !asis, let s = spelled, k <= s.found.count, !s.found[k - 1].isEmpty {
                sp = spelledWords(k > run.found.count ? [] : run.found[k - 1], s.found[k - 1])
            }
            var spEv = Dictionary(sp.map { ($0.w, $0.ev) }, uniquingKeysWith: { a, _ in a })
            for (w, ev) in words {
                let (texts, costs) = cases.shifted(cases.forms(w), shift[i])
                let e = spEv.removeValue(forKey: w)
                if let e, e > ev {  // its skeleton fits better than its letters
                    out.append(Arc(end: i + k, kind: "word", texts: texts, ev: e, src: "spell", logf: lex.logf[index[w]!], costs: costs))
                } else {
                    out.append(Arc(end: i + k, kind: "word", texts: texts, ev: ev, src: "tap", logf: lex.logf[index[w]!], costs: costs))
                }
            }
            if endsClean {
                for (w, ev) in sp where spEv[w] != nil {  // the words that only their skeleton reaches
                    let (texts, costs) = cases.shifted(cases.forms(w), shift[i])
                    out.append(Arc(end: i + k, kind: "word", texts: texts, ev: ev, src: "spell", logf: lex.logf[index[w]!], costs: costs))
                }
                if let l = lit, !l.isEmpty, !words.contains(where: { $0.w == l }) {
                    // Letters taken as typed keep the case of each tap (a shift inside the word too).
                    let typed = String(l.enumerated().map { (shift[i + $0] ?? "").isEmpty ? $1 : Character($1.uppercased()) })
                    let own = (i..<i + k).contains { !(shift[$0] ?? "").isEmpty || t.asTyped[$0] != nil }
                    let (texts, costs) = own ? ([typed], []) : cases.forms(l)
                    out.append(Arc(end: i + k, kind: "word", texts: texts, ev: litEv, src: "lit", logf: cfg.oovLogf, costs: costs,
                                   typed: (i..<i + k).contains { t.glued[$0] }))
                }
                joined = joined || !(lit ?? "").isEmpty || !words.isEmpty
            }
        }
        if !joined && out.isEmpty {  // nothing leads on from here: take the nearest keys up to the next break
            var k = 0, text = "", ev = 0.0
            while i + k < n && t.isTap[i + k] && (k == 0 || !t.boundary(i + k)) {
                let key = t.reads[i + k]!.key
                text += (shift[i + k] ?? "").isEmpty ? key : key.uppercased()
                ev += t.reads[i + k]!.keyLp
                k += 1
            }
            let s = text.trimmingCharacters(in: .whitespaces)
            out.append(Arc(end: i + k, kind: "word", texts: [s.isEmpty ? "." : s], ev: ev, src: "lit", logf: cfg.oovLogf))
        }
    }

    /// The message's first taps may end the word that a root ends in (`frag`; kb/decoder.py, _cont_arcs). Each lexicon
    /// word that starts with that word and fits the taps gives an arc of its rest, and so do the tapped letters as
    /// typed. Such an arc joins the word with no space (`cont`), and only after that root (`fragRoot`).
    func contArcs(_ t: Touches, _ out: inout [Arc]) {
        let n = t.n, shift = t.events.map(\.shift)
        var T = 1
        while T < n && t.isTap[T] && T < TapMatcher.maxTaps { T += 1 }
        var used = T, clear = 0
        for k in 0..<T where t.reads[k]!.space > log(0.5) {
            clear += 1
            if clear == 2 { used = k; break }
        }
        let Ls = (0..<used).map { t.reads[$0]!.L }
        var found: [[TapMatcher.Word]] = []
        if let node = matcher.node(frag) {
            var run: TapMatcher.Run
            if var kept = contRun, kept.frag == frag, kept.L.count <= Ls.count, zip(kept.L, Ls).allSatisfy({ $0 == $1 }) {
                for L in Ls[kept.L.count...] { matcher.extend(&kept.run, L, top: cfg.topTap) }
                run = kept.run
            } else {
                run = matcher.start(at: node)
                for L in Ls { matcher.extend(&run, L, top: cfg.topTap) }
            }
            contRun = (frag, Ls, run)
            found = run.found
        }
        var lit: String? = "", litEv = 0.0, asis = false
        for k in 1...T {
            let j = k - 1
            let key = t.asTyped[j] ?? t.reads[j]!.key
            if let l = lit, key.allSatisfy(\.isLetter), !key.isEmpty {
                lit = l + key; litEv += t.reads[j]!.keyLp
            } else {
                lit = nil; litEv = 0
            }
            asis = asis || t.asTyped[j] != nil || (cfg.capsTyped && shift[j] == "lock")
            let endsClean = t.boundary(k)
            var words = asis || k > found.count ? [] : found[k - 1].map { (w: $0.text, ev: Double($0.ev)) }
            if !endsClean {  // a missing space: only words that fit well, if allowed at all
                if let ok = cfg.splitMin { words = Array(words.filter { $0.ev >= ok }.prefix(3)) } else { words = [] }
            }
            for (w, ev) in words {
                let (texts, costs) = restForms(w, shift[0])
                if !texts.isEmpty {
                    out.append(Arc(end: k, kind: "word", texts: texts, ev: ev, src: "tap", logf: lex.logf[index[w]!],
                                   costs: costs, cont: true, root: fragRoot))
                }
            }
            if endsClean, let l = lit, !l.isEmpty, !words.contains(where: { $0.w == (frag + l).lowercased() }) {
                let typed = String(l.enumerated().map { (shift[$0] ?? "").isEmpty ? $1 : Character($1.uppercased()) })
                out.append(Arc(end: k, kind: "word", texts: [typed], ev: litEv, src: "lit", logf: cfg.oovLogf,
                               typed: (0..<k).contains { t.glued[$0] }, cont: true, root: fragRoot))
            }
        }
    }

    /// The forms of lexicon word `w` after `frag`, and their costs (kb/decoder.py, _rest_forms): the rests of the forms
    /// that write the fragment as the field has it, else the rest of the commonest form. The fragment's case costs
    /// nothing. A shift on the first tap works on the rest.
    func restForms(_ w: String, _ shift: String?) -> ([String], [Double]) {
        let F = frag, m = F.unicodeScalars.count
        guard w.unicodeScalars.count > m, w.hasPrefix(F.lowercased()) else { return ([], []) }
        func rest(_ x: String) -> String { String(String.UnicodeScalarView(x.unicodeScalars.dropFirst(m))) }
        let (texts, costs) = cases.forms(w)
        var order: [String] = [], best: [String: Double] = [:]
        for (i, x) in texts.enumerated() where String(String.UnicodeScalarView(x.unicodeScalars.prefix(m))) == F {
            let r = rest(x), c = i < costs.count ? costs[i] : 0
            if let old = best[r] { best[r] = min(old, c) } else { best[r] = c; order.append(r) }
        }
        if order.isEmpty { order = [rest(texts[0])]; best = [order[0]: 0] }
        let lo = best.values.min()!
        let items = order.enumerated().sorted { best[$0.element]! != best[$1.element]! ? best[$0.element]! < best[$1.element]! : $0.offset < $1.offset }
        return cases.shifted((items.map(\.element), items.map { best[$0.element]! - lo }), shift)
    }

    /// Can some clean word end of the run from touch i take a spell arc? A skeleton's fit of k taps is at most the sum
    /// over its taps of the best letter score (the vowel letter's included) or of a tap that meant nothing, whichever
    /// is more: each step adds one of those or less. Where that bound is not `spellGap` above the best word's fit, the
    /// second matcher need not run. This changes no arc (kbcheck lattice), and it halves the lattice's time on the Mac.
    func needSpell(_ t: Touches, _ i: Int, _ Ls: [[Float]], _ run: TapMatcher.Run) -> Bool {
        var bound = 0.0
        for k in 1...max(1, Ls.count) where k <= Ls.count {
            let L = Ls[k - 1]
            let m = TapMatcher.vowels.map { L[$0] }.max()!
            let vowel = Double(m) + log(TapMatcher.vowels.map { Double(exp(L[$0] - m)) }.reduce(0, +))
            bound += max(Double(L[1...26].max()!), vowel, Double(TapMatcher.logSpurious))
            if t.boundary(i + k) {
                let best = Double((k <= run.found.count ? run.found[k - 1].map(\.ev).max() : nil) ?? TapMatcher.dead)
                if bound + 0.01 >= best + cfg.spellGap { return true }  // 0.01: the matcher's Float sums
            }
        }
        return false
    }

    /// The spelling arcs' words and evidence for a run of taps, best first (kb/decoder.py, _spelled): none unless some
    /// word's skeleton fits `spellGap` better than any word's letters; else the `spellTop` best by skeleton, of
    /// `spellMin` letters or more, `spellCost` below their skeleton fit and `spellNew` lower if the letters missed them.
    func spelledWords(_ found: [TapMatcher.Word], _ spelled: [TapMatcher.Word]) -> [(w: String, ev: Double)] {
        let best = Double(found.map(\.ev).max() ?? TapMatcher.dead)
        guard Double(spelled.map(\.ev).max()!) >= best + cfg.spellGap else { return [] }
        let have = Set(found.map(\.text))
        var out: [(w: String, ev: Double)] = []
        for s in spelled where s.text.count >= cfg.spellMin && !out.contains(where: { $0.w == s.text }) {
            out.append((s.text, Double(s.ev) + cfg.spellCost + (have.contains(s.text) ? 0 : cfg.spellNew)))
            if out.count == cfg.spellTop { break }
        }
        return out
    }

    // ---------------------------------------------------------------- the best path and the pruning
    static let NEG = -1e18

    /// An arc's score by evidence and word frequency alone, from state `s` (1: a space is due), and the state after.
    func cost(_ a: Arc, _ s: Int, _ i: Int, _ lit: Double) -> (Double, Int) {
        if a.kind == "space" || a.src == "dot" { return (a.ev, 1) }
        if a.kind == "word" {
            let gap = (a.src != "swipe" && !a.cont && s == 0 && (i > 0 || !frag.isEmpty)) ? cfg.nospace : 0
            return (a.ev + gap + cfg.unigram * a.logf + (a.src == "lit" ? lit : 0), a.src == "swipe" ? 1 : 0)
        }
        return (a.ev, 0)
    }

    func forward(_ arcs: [[Arc]], _ lit: Double) -> (fwd: [[Double]], back: [[(Int, Int, Int)?]]) {
        let n = arcs.count
        var fwd = [[Double]](repeating: [Self.NEG, Self.NEG], count: n + 1)
        var back = [[(Int, Int, Int)?]](repeating: [nil, nil], count: n + 1)
        fwd[0][1] = 0
        for i in 0..<n {
            for s in 0...1 where fwd[i][s] > Self.NEG {
                for (j, a) in arcs[i].enumerated() {
                    let (v, s2) = cost(a, s, i, lit)
                    if fwd[i][s] + v > fwd[a.end][s2] {
                        fwd[a.end][s2] = fwd[i][s] + v
                        back[a.end][s2] = (i, s, j)
                    }
                }
            }
        }
        return (fwd, back)
    }

    /// The best path by evidence and word frequency alone: [(start position, arc)].
    public func bestPath(_ arcs: [[Arc]]) -> [(Int, Arc)] {
        let (fwd, back) = forward(arcs, 0)
        let n = arcs.count
        var s = fwd[n][0] >= fwd[n][1] ? 0 : 1, pos = n
        var path: [(Int, Arc)] = []
        while pos > 0, let b = back[pos][s] {
            path.append((b.0, arcs[b.0][b.2]))
            (pos, s) = (b.0, b.1)
        }
        return path.reversed()
    }

    func nearBest(_ arcs: [[Arc]], _ lit: Double) -> [Set<Int>]? {
        let n = arcs.count
        let fwd = forward(arcs, lit).fwd
        var bwd = [[Double]](repeating: [Self.NEG, Self.NEG], count: n + 1)
        bwd[n] = [0, 0]
        for i in stride(from: n - 1, through: 0, by: -1) {
            for s in 0...1 {
                for a in arcs[i] {
                    let (v, s2) = cost(a, s, i, lit)
                    if v + bwd[a.end][s2] > bwd[i][s] { bwd[i][s] = v + bwd[a.end][s2] }
                }
            }
        }
        let best = max(fwd[n][0], fwd[n][1])
        if best <= Self.NEG { return nil }
        var kept = [Set<Int>](repeating: [], count: n)
        for i in 0..<n {
            for (j, a) in arcs[i].enumerated() {
                for s in 0...1 {
                    let (v, s2) = cost(a, s, i, lit)
                    if fwd[i][s] + v + bwd[a.end][s2] >= best - cfg.margin { kept[i].insert(j); break }
                }
            }
        }
        return kept
    }

    /// Drop the arcs that are on no path within `margin` of the best one.
    public func prune(_ arcs: [[Arc]]) -> [[Arc]] { prunePath(arcs) ?? arcs }

    /// `prune`, or nil if no path reaches the end (kb/decoder.py, _prune_path).
    func prunePath(_ arcs: [[Arc]]) -> [[Arc]]? {
        guard var keep = nearBest(arcs, 0) else { return nil }
        if let lp = cfg.litPrune, let more = nearBest(arcs, lp) {
            for i in keep.indices { keep[i].formUnion(more[i]) }
        }
        return arcs.enumerated().map { i, row in row.enumerated().filter { keep[i].contains($0.offset) }.map(\.element) }
    }

    // ---------------------------------------------------------------- the typist's tap offset and spread
    static func median(_ v: [Double]) -> Double {
        let s = v.sorted(), m = s.count / 2
        return s.count % 2 == 1 ? s[m] : (s[m - 1] + s[m]) / 2
    }

    /// Where this typist's taps land, measured against the words of `path` (kb/decoder.py, _measure).
    func measure(_ events: [Touch], _ path: [(Int, Arc)]) -> TapModel? {
        let abc = layers["abc"]!
        var rows: [(side: Double?, down: Double, row: Int, at: Int)] = []
        for (i, a) in path {
            if a.kind == "word" && a.src == "tap" {
                let ls = a.texts[0].filter(\.isLetter).map { String($0).lowercased() }
                if ls.count == a.end - i {
                    for (j, ch) in ls.enumerated() {
                        guard let c = abc.center[ch] else { continue }
                        rows.append((events[i + j].x - c.x, events[i + j].y - c.y, Int(c.y), i + j))
                    }
                }
            } else if a.kind == "space" || a.src == "dot" {
                for j in i..<a.end { rows.append((nil, events[j].y - 3.5, 3, j)) }
            }
        }
        let side = rows.compactMap(\.side)
        let n = side.count
        if n < cfg.fitMin { return nil }
        let shrink = Double(n) / (Double(n) + 4)
        let dx = Self.median(side) * shrink
        let down = Self.median(rows.map(\.down))
        var dy: [Double] = []
        for row in 0..<4 {
            let v = rows.filter { $0.row == row }.map(\.down)
            dy.append((v.isEmpty ? down : (Double(v.count) * Self.median(v) + 3 * down) / Double(v.count + 3)) * shrink)
        }
        let letters = rows.filter { $0.side != nil }
        var restX = letters.map { $0.side! - dx }
        var restY = rows.map { $0.down - dy[$0.row] }
        var drift: [Int: (Double, Double)] = [:]
        if cfg.driftTau != 0 {
            for j in events.indices {
                var (sx, wx, sy, wy) = (0.0, 0.0, 0.0, 0.0)
                var li = 0
                for (k, r) in rows.enumerated() {
                    let d = (Double(r.at) - Double(j)) / cfg.driftTau
                    let w = exp(-0.5 * d * d)
                    sy += w * restY[k]; wy += w
                    if r.side != nil { sx += w * restX[li]; wx += w; li += 1 }
                }
                drift[j] = (sx / (wx + cfg.driftShrink), sy / (wy + cfg.driftShrink))
            }
            restX = zip(letters, restX).map { $1 - drift[$0.at]!.0 }
            restY = zip(rows, restY).map { $1 - drift[$0.at]!.1 }
        }
        let mad = { (v: [Double]) in 1.4826 * Self.median(v.map(abs)) }
        var tm = TapModel(abc: abc)
        tm.sx = (Double(n) * min(0.45, max(0.2, mad(restX))) + 10 * base.sx) / (Double(n) + 10)
        tm.sy = (Double(n) * min(0.42, max(0.18, mad(restY))) + 10 * base.sy) / (Double(n) + 10)
        (tm.wild, tm.wide, tm.dx, tm.dy, tm.drift) = (base.wild, base.wide, dx, dy, drift)
        return tm
    }

    /// The tap model for this typist, and the lattice built with it (kb/decoder.py, fit_taps). `stop` true ends the
    /// fits early; the decoder then throws the result away (TouchDecoder.stop).
    public func fitTaps(_ events: [Touch], start: TapModel? = nil, stop: (() -> Bool)? = nil,
                        swipe: (Int) -> SwipeRead) -> (TapModel, [[Arc]]) {
        var tm = start ?? base
        var arcs: [[Arc]] = []
        for rnd in 0...cfg.fitRounds {
            arcs = lattice(events, tm, swipe: swipe)
            if rnd == cfg.fitRounds || stop?() == true { break }
            guard let new = measure(events, bestPath(arcs)) else { break }
            var moved = 0.0
            for (k, v) in new.drift {
                let o = tm.drift[k] ?? (0, 0)
                moved = max(moved, abs(v.0 - o.0), abs(v.1 - o.1))
            }
            if abs(new.dx - tm.dx) < 0.04 && zip(new.dy, tm.dy).map({ abs($0 - $1) }).max()! < 0.04
                && abs(new.sx - tm.sx) < 0.03 && abs(new.sy - tm.sy) < 0.03 && moved < 0.06 { break }
            tm = new
        }
        return (tm, arcs)
    }
}
