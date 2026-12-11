import Foundation

/// The judge, as the search uses it (kb/judge.py): a pool of rows, one per text that a hypothesis holds.
public protocol Judge: AnyObject {
    var epoch: Int { get }  // it rises when a new prompt empties the pool
    var passes: Int { get }
    var promptText: String? { get set }
    func setPrompt(_ text: String) throws
    func tokens(_ chunk: String) -> [Int32]
    /// log P(token | the row's text), per (row, token) pair.
    func nextLogp(rows: [Int], toks: [Int32]) -> [Float]
    /// Feeds a few tokens to each parent row in one pass. Gives the new rows and, per row, log P of each of its
    /// tokens after the first.
    func feed(parents: [Int], seqs: [[Int32]]) throws -> (rows: [Int], later: [[Float]])
    func release(_ rows: [Int])
    func room(_ row: Int) -> Int
}

/// The judge's pool is full: the decoder starts its memory over.
public struct JudgeFull: Error { public init() {} }

/// The keyboard stopped the decode (TouchDecoder.stop): a new touch made it stale. It gives back its judge rows and
/// changes nothing that a later decode reads, so that decode gives the text it would give without the stopped one.
public struct Stopped: Error { public init() {} }

extension Sequence {
    /// Python's sorted(): equal elements keep their order.
    func stableSorted(by less: (Element, Element) -> Bool) -> [Element] {
        enumerated().sorted { less($0.element, $1.element) || (!less($1.element, $0.element) && $0.offset < $1.offset) }.map(\.element)
    }
}

/// The keyboard's text rules (kb/rules.py).
enum Rules {
    static func isLower(_ w: String) -> Bool { w.contains(where: \.isCased) && w == w.lowercased() }

    /// A word's forms at the start of a sentence: its own, and each lower-case one with a capital first letter.
    static func sentenceForms(_ texts: [String], _ costs: [Double]) -> ([String], [Double]) {
        var order: [String] = [], best: [String: Double] = [:]
        for (i, w) in texts.enumerated() {
            let c = i < costs.count ? costs[i] : 0
            for v in isLower(w) ? [w, CaseTable.cap(w)] : [w] {
                if let old = best[v] { best[v] = min(old, c) } else { best[v] = c; order.append(v) }
            }
        }
        return (order, order.map { best[$0]! })
    }

    static func rstrip(_ s: String, _ set: String) -> String {
        var t = Substring(s)
        while let l = t.last, set.contains(l) { t.removeLast() }
        return String(t)
    }

    /// The word that the field's text ends in, when the text ends in a letter (kb/decoder.py, fragment): its letters
    /// and apostrophes, from the last other character. "" if the text ends in no letter, if a digit comes right before
    /// the word, or if the word is longer than a word's taps can be. Letters and digits as Python's isalpha and isdigit.
    static func fragment(_ before: String) -> String {
        func letter(_ u: Unicode.Scalar) -> Bool {
            switch u.properties.generalCategory {
            case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter: return true
            default: return false
            }
        }
        let u = Array(before.unicodeScalars)
        var k = u.count
        while k > 0 && (letter(u[k - 1]) || u[k - 1] == "'") { k -= 1 }
        var w = Array(u[k...])
        while w.first == "'" { w.removeFirst() }
        guard let last = w.last, letter(last), w.count <= TapMatcher.maxTaps else { return "" }
        if k > 0, let t = u[k - 1].properties.numericType, t == .decimal || t == .digit { return "" }
        var out = String.UnicodeScalarView()
        out.append(contentsOf: w)
        return String(out)
    }

    /// Whether a message typed after `before` starts a sentence.
    static func startsSentence(_ before: String) -> Bool {
        let b = rstrip(rstrip(before, " \t"), "\"')]”’")
        return b.trimmingCharacters(in: CharacterSet(charactersIn: " \t")).isEmpty || ".?!\n".contains(b.last!)
    }

    static let iWord = try! NSRegularExpression(pattern: "(?<![\\w'’./@#:-])i(?=(?:['’](?:m|ll|ve|d))?(?![\\w'’/@-]|\\.\\w))")
    // A word glued to a digit ("e4", "mp3") keeps its letters as typed (kb/rules.py, capitalize).
    static let firstWord = try! NSRegularExpression(pattern: "(^|[.?!]\\s+)([A-Za-z][A-Za-z']*)(?![A-Za-z'0-9])")
    static let laterWord = try! NSRegularExpression(pattern: "([.?!]\\s+)([A-Za-z][A-Za-z']*)(?![A-Za-z'0-9])")
    static let spaces = try! NSRegularExpression(pattern: "\\s+")
    static let iForms: Set<String> = ["i", "i'm", "i'll", "i've", "i'd"]

    static func capitalize(_ text: String, start: Bool) -> String {
        let ns = NSMutableString(string: text)
        for m in (start ? firstWord : laterWord).matches(in: text, range: NSRange(location: 0, length: ns.length)).reversed() {
            let w = ns.substring(with: m.range(at: 2))
            if isLower(w) { ns.replaceCharacters(in: m.range(at: 2), with: CaseTable.cap(w)) }
        }
        return iWord.stringByReplacingMatches(in: ns as String, range: NSRange(location: 0, length: ns.length), withTemplate: "I")
    }

    /// The decoded text as the field shows it. `first`: the message's first word, (its own form, the chosen form).
    static func finish(_ raw: String, _ first: (String, String)?, _ before: String) -> String {
        var text = spaces.stringByReplacingMatches(in: raw, range: NSRange(location: 0, length: (raw as NSString).length), withTemplate: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let sentence = startsSentence(before)
        if !sentence, let (word, form) = first {
            if form != word && (form == CaseTable.cap(word) || form == word.uppercased()) && !iForms.contains(word.lowercased())
                && text.hasPrefix(form) {
                text = word + text.dropFirst(form.count)
            }
        }
        return capitalize(text, start: sentence)
    }
}

/// A path of arcs from the start of the message (kb/decoder.py, Hyp).
final class Hyp {
    var text: String, space: Bool, last: String
    var ev: Double, lm: Double, score: Double
    var row: Int, par: Int, rest: [Int32]
    var back: (prev: Hyp, start: Int, arc: Arc, form: String)?
    var node: Int, over: Bool
    var right = 0.0  // in an edit's exact decode: the judge's log-probability of the text after the cursor
    /// The run: the text since the last space before a word, which the judge reads as a whole (TouchDecoder.extend).
    /// `base` is the judge row of the text before the run, and `baseLm` its score.
    var run: Run

    init(_ text: String, _ space: Bool, _ last: String, _ ev: Double, _ lm: Double, _ score: Double, row: Int = -1,
         par: Int = 0, rest: [Int32] = [], back: (Hyp, Int, Arc, String)? = nil, node: Int = 0, over: Bool = false,
         run: Run = Run()) {
        self.text = text; self.space = space; self.last = last; self.ev = ev; self.lm = lm; self.score = score
        self.row = row; self.par = par; self.rest = rest; self.back = back; self.node = node; self.over = over
        self.run = run
    }
}

/// The text since the last space before a word, and the judge row and score of the text before it.
struct Run { var text = "", base = 0, baseLm = 0.0 }

/// A (hypothesis, arc, form) in the race for a position. Its tokens follow judge row `row`, whose score is `lm`.
final class Cand {
    let h: Hyp, a: Arc, form: String, toks: [Int32], sep: String, ev: Double, due: Bool, node: Int, run: Run
    var lm: Double, row: Int, fed = 0, scored = 1, own = false, rough = false
    init(_ h: Hyp, _ a: Arc, _ form: String, _ toks: [Int32], _ sep: String, _ ev: Double, _ due: Bool, _ node: Int,
         row: Int, lm: Double, run: Run) {
        self.h = h; self.a = a; self.form = form; self.toks = toks; self.sep = sep; self.ev = ev; self.due = due
        self.node = node; self.lm = lm; self.row = row; self.run = run
    }
    func bound(_ lam: Double) -> Double { ev + lam * lm }
}

struct MemoKey: Hashable { let node: Int; let text: String }

/// The memory of one typing session (kb/decoder.py, _session).
final class SearchMemory {
    let id: String, epoch: Int, roots: String  // TouchDecoder.rootKey: the texts that every text starts from
    var refs: [Int: Int] = [:], intern: [MemoKey: Int] = [:], lp: [MemoKey: Double] = [:], rows: [Int: Int] = [:]
    init(id: String, epoch: Int, roots: String = "") { self.id = id; self.epoch = epoch; self.roots = roots }
}

/// A text that the search starts from: the window, or one of its variants (kb/decoder.py, Root).
struct Root {
    var text: String  // as the field will show it, with no space at its end
    var piece: String  // as the judge reads it after the prompt: with a space before it if the field has one there
    var cost: Double  // against the evidence
    var space: Bool  // the window ends in a space: the next word needs none of its own
    var frag: String  // the word it ends in, which the first taps may end (wordEnd); "" if it ends in no letter
    static let empty = Root(text: "", piece: "", cost: 0, space: false, frag: "")
}

/// The reader + judge decoder (kb/decoder.py, Decoder): the lattice, then a beam search with the judge.
public final class TouchDecoder {
    public struct Message { public let who: String; public let text: String
        public init(who: String, text: String) { self.who = who; self.text = text } }
    public struct Result { public let text: String; public let held: String?; public let passes: Int
        public let latticeMs: Double; public let ms: Double
        /// The text before the word in progress (kb/decoder.py, _head), or nil.
        public let head: String?
        /// For an edit: the number of scalars at the end of `before` that `text` (and `head`) take the place of, and
        /// the judge's score of the text after the cursor. nil for any other message.
        public var back: Int? = nil, right: Double? = nil }

    public let builder: LatticeBuilder, judge: Judge
    public var beam = 8, rounds = 4
    public var lam = 1.0, roughToken = -3.0, caseWeight = 1.0
    public var useBefore = true, holdWords = true
    /// Asked between the lattice's fits and between the search's positions; true stops the decode (Stopped). The
    /// keyboard sets it for an exact decode at a pause, which a new touch makes stale. This saves battery.
    public var stop: (() -> Bool)?
    var freshLine = false
    /// The texts that the search starts from (kb/decoder.py, Decoder.roots), and their pieces joined (the session's key).
    var roots: [Root] = [], rootKey = ""
    /// An edit's text after the cursor as the judge reads it, the word that the user deleted there, and whether a
    /// message right after the field's text before the window starts a sentence.
    var rightText = "", gone: String?, cutStart = false
    var sess: SearchMemory?
    var fit = LatticeBuilder.Session(), fitID: String?
    var shown: (id: String, ids: [String], nodes: [(Int, String, Bool)])?
    /// The last search's hypotheses at the end of the message, best first (Alternatives.swift reads them).
    var lastBeam: [Hyp] = []
    /// The lattices and best paths of the last few exact decodes, newest last, for the other words of a word that
    /// the user selects (Alternatives.swift). The key is the touches' ids and the text before the message.
    var exact: [(key: String, best: Hyp, lat: [[Arc]])] = []
    static let exactMax = 8

    public init(builder: LatticeBuilder, judge: Judge) { self.builder = builder; self.judge = judge }

    /// What the judge reads before the message: the conversation, then the text already in the field.
    public static func prompt(_ context: [Message], before: String = "") -> String {
        var lines = context.suffix(6).map { "\($0.who == "me" ? "me" : "them"): \($0.text)" }
        var b = before
        if b.count >= 60, let sp = b.firstIndex(of: " ") { b = String(b[b.index(after: sp)...]) }
        b = b.trimmingCharacters(in: CharacterSet(charactersIn: " \t"))
        if b.hasSuffix("\n") {
            b = b.replacingOccurrences(of: "\\s+$", with: "", options: .regularExpression) + "\n"
        }
        lines.append("me:" + (b.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "" : " " + b))
        return "Text typed on a phone.\n\n" + lines.joined(separator: "\n")
    }

    func join(_ h: Hyp, _ a: Arc) -> (String, Double, Bool) {
        if a.kind == "word" {
            if a.cont { return ("", 0, false) }  // the rest of the field's word
            if a.src == "swipe" || h.text.isEmpty { return (!h.text.isEmpty || !freshLine ? " " : "", 0, a.src == "swipe") }
            if h.space || h.last == "punct" { return (" ", 0, false) }
            if h.last == "word" { return (" ", builder.cfg.nospace, false) }
            return ("", 0, false)
        }
        if a.kind == "punct" || a.kind == "glue" { return ("", 0, false) }
        return (h.space || (h.text.isEmpty && !freshLine) ? " " : "", 0, false)
    }

    /// The judge's tokens for `piece` after hypothesis `h` (kb/decoder.py, _extend): the tokens, the row they
    /// follow, that row's score, and the new text's run. The judge reads a text in its tokenizer's own tokens. A space
    /// before a word starts tokens that no later text joins, so such a piece starts a new run. Any other piece is
    /// glued to the run, and the run is tokenized as a whole. Where the tokenizer merges across the join, the whole
    /// run is fed again from the row before it.
    func extend(_ h: Hyp, _ piece: String) -> (toks: [Int32], row: Int, lm: Double, run: Run) {
        let J = judge
        if piece.first == " ", !(piece.dropFirst().first?.isWhitespace ?? false) {
            return (J.tokens(piece), h.row, h.lm, Run(text: piece, base: h.row, baseLm: h.lm))
        }
        let run = Run(text: h.run.text + piece, base: h.run.base, baseLm: h.run.baseLm)
        let whole = J.tokens(run.text), had = J.tokens(h.run.text)
        if whole.starts(with: had) { return (Array(whole[had.count...]), h.row, h.lm, run) }
        return (whole, run.base, run.baseLm, run)
    }

    /// The beam search over the lattice (kb/decoder.py, search). nil: the held text fell out of the beam.
    func search(_ arcs: [[Arc]], _ sess: SearchMemory?, final: Bool, held: (Int, String, Bool)? = nil) throws -> Hyp? {
        let J = judge, n = arcs.count, B = beam
        var pending = [[Hyp]](repeating: [], count: n + 1)  // per position, in the order they came (Python's dict)
        let mem = sess ?? SearchMemory(id: "", epoch: 0)
        var touched = Set<Int>()

        func ref(_ r: Int) { if r != 0 { mem.refs[r, default: 0] += 1 } }
        func hold(_ h: Hyp) -> Hyp {  // a hypothesis holds its row (or the row it grows from) and its run's base
            ref(h.row >= 0 ? h.row : h.par)
            ref(h.run.base)
            return h
        }
        func unref(_ r: Int) {
            guard r != 0 else { return }
            mem.refs[r]! -= 1
            if mem.refs[r] == 0 { mem.refs[r] = nil; J.release([r]) }
        }
        func drop(_ h: Hyp) {
            unref(h.row >= 0 ? h.row : h.par)
            unref(h.run.base)
        }
        func remember(_ h: Hyp) {
            if sess != nil && h.row > 0 && mem.rows[h.node] == nil {
                mem.rows[h.node] = h.row
                mem.refs[h.row, default: 0] += 1
            }
        }
        func add(_ pos: Int, _ h: Hyp) {
            if let k = pending[pos].firstIndex(where: { $0.text == h.text && $0.space == h.space }) {
                if pending[pos][k].score >= h.score { return drop(hold(h)) }
                drop(pending[pos][k])
                pending[pos][k] = hold(h)
            } else {
                pending[pos].append(hold(h))
            }
            if pending[pos].count > B {
                var worst = 0
                for k in pending[pos].indices where pending[pos][k].score < pending[pos][worst].score { worst = k }
                drop(pending[pos].remove(at: worst))
            }
        }

        /// The beam at the end of an edit, each text scored again with the text after the cursor (`rightText`) read
        /// after it, best first (kb/decoder.py, _read_right). One batched judge pass; the rows it makes are released.
        func readRight(_ beam: [Hyp]) throws -> [Hyp] {
            let todo = beam.filter { $0.row < 0 && !$0.over }
            if !todo.isEmpty {
                let made = try J.feed(parents: todo.map(\.par), seqs: todo.map(\.rest)).rows
                for (h, r) in zip(todo, made) {
                    unref(h.par)
                    h.row = r
                    ref(r)
                }
            }
            var jobs: [(h: Hyp, toks: [Int32], row: Int, lm: Double)] = [], out: [(Hyp, Double)] = []
            for h in beam {
                var piece = rightText
                if h.space && !(piece.unicodeScalars.first.map(Edits.space) ?? false) { piece = " " + piece }
                if h.over {
                    out.append((h, roughToken * Double(J.tokens(piece).count)))
                    continue
                }
                let ext = extend(h, piece)
                if ext.toks.isEmpty || ext.toks.count > J.room(ext.row) {
                    out.append((h, roughToken * Double(J.tokens(piece).count)))
                    continue
                }
                jobs.append((h, ext.toks, ext.row, ext.lm))
            }
            if !jobs.isEmpty {
                let (rows, later) = try J.feed(parents: jobs.map(\.row), seqs: jobs.map(\.toks))
                let first = J.nextLogp(rows: jobs.map(\.row), toks: jobs.map { $0.toks[0] })
                J.release(rows)
                for (k, j) in jobs.enumerated() {
                    out.append((j.h, j.lm + Double(first[k]) + later[k].reduce(0.0) { $0 + Double($1) } - j.h.lm))
                }
            }
            for (h, gain) in out {
                h.score += lam * gain
                h.right = gain
            }
            return out.map(\.0).stableSorted { $0.score > $1.score }
        }

        for r in roots.isEmpty ? [Root.empty] : roots {
            if r.text.isEmpty {
                add(0, Hyp("", false, "", -r.cost, 0, -r.cost, row: 0))
                continue
            }
            // Every text starts with the root: the end of the field before the cursor, as it is or changed.
            let key = MemoKey(node: -1, text: r.piece)
            let node: Int
            if let got = mem.intern[key] { node = got } else { node = mem.intern.count + 1; mem.intern[key] = node }
            var row = mem.rows[node] ?? -1, lm = mem.lp[key] ?? 0
            if row < 0 || mem.lp[key] == nil {
                let toks = J.tokens(r.piece)
                let (rows, later) = try J.feed(parents: [0], seqs: [toks])
                row = rows[0]
                lm = Double(J.nextLogp(rows: [0], toks: [toks[0]])[0]) + later[0].reduce(0.0) { $0 + Double($1) }
                mem.refs[row] = mem.refs[row] ?? 0  // the root holds it from `add` on
                mem.lp[key] = lm
            }
            // After a digit, a tapped word joins as typed ("70" and "k" give "70k"), as the keyboard writes it.
            let l = r.text.unicodeScalars.last!
            let last = Edits.digit(l) ? "digit" : Edits.alnum(l) ? "word" : "punct"
            add(0, Hyp(r.text, r.space, last, -r.cost, lm, -r.cost + lam * lm, row: row, node: node,
                       run: Run(text: r.piece, base: 0, baseLm: 0)))
        }
        for i in 0...n {
            if let stop, stop() {  // the rows that the hypotheses still to come hold go back to the pool
                for j in i...n { for h in pending[j] { drop(h) } }
                throw Stopped()
            }
            var beamNow = pending[i].stableSorted { $0.score > $1.score }
            pending[i] = []
            if let held, i == held.0 {
                let keep = beamNow.first { $0.text == held.1 && $0.space == held.2 }
                for h in beamNow where h !== keep { drop(h) }
                guard let keep else { return nil }
                beamNow = [keep]
            }
            if i == n {
                if final && !rightText.isEmpty && !beamNow.isEmpty { beamNow = try readRight(beamNow) }
                for h in beamNow { drop(h) }
                if sess != nil {
                    for node in mem.rows.keys.filter({ !touched.contains($0) }) { unref(mem.rows.removeValue(forKey: node)!) }
                    if mem.lp.count > 200_000 { mem.lp.removeAll() }
                }
                lastBeam = beamNow
                return beamNow.first ?? Hyp("", false, "", 0, 0, -1e18)
            }
            if beamNow.isEmpty || arcs[i].isEmpty {
                for h in beamNow { drop(h) }
                continue
            }
            if arcs[i].contains(where: { $0.kind != "space" }) {
                let todo = beamNow.filter { $0.row < 0 && !$0.over }
                if !todo.isEmpty {
                    let made = try J.feed(parents: todo.map(\.par), seqs: todo.map(\.rest)).rows
                    for (h, r) in zip(todo, made) {
                        unref(h.par)
                        h.row = r
                        ref(r)
                    }
                }
            }
            for h in beamNow {
                touched.insert(h.node)
                remember(h)
            }
            var ends: [Int] = [], byEnd: [Int: [Cand]] = [:]
            var fresh: [Cand] = []
            for h in beamNow {
                for a in arcs[i] {
                    if a.kind == "space" {
                        add(a.end, Hyp(h.text, true, h.last, h.ev + a.ev, h.lm, h.ev + a.ev + lam * h.lm, row: h.row, par: h.par,
                                       rest: h.rest, back: h.back, node: h.node, over: h.over, run: h.run))
                        continue
                    }
                    if a.cont && h.text != a.root { continue }  // the rest of another root's word
                    let (sep, pen, due) = join(h, a)
                    var (texts, costs) = (a.texts, a.costs)
                    if a.kind == "word" && !a.typed {
                        let s = h.text + sep
                        if s.allSatisfy(\.isWhitespace) || ((s.last?.isWhitespace ?? false) && Rules.startsSentence(s)) {
                            (texts, costs) = Rules.sentenceForms(texts, costs)
                        }
                    }
                    let goneWord = a.kind == "word" && !a.typed ? gone : nil
                    let start = goneWord != nil && !a.cont
                        && (h.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? cutStart : Rules.startsSentence(h.text + sep))
                    for (f, form) in texts.enumerated() {
                        var ev = h.ev + a.ev + a.prior + pen - (costs.isEmpty ? 0 : caseWeight * costs[f])
                        if let goneWord {  // the user just deleted this word here: giving it back costs `deletedCost`
                            let shown = a.cont ? Rules.fragment(h.text) + form : (start ? CaseTable.cap(form) : form)
                            if shown == goneWord { ev -= builder.cfg.deletedCost }
                        }
                        let piece = sep + form
                        if J.tokens(piece).isEmpty { continue }
                        let ext = h.over ? nil : extend(h, piece)
                        guard let ext, ext.toks.count <= J.room(ext.row) else {  // past the judge's reach: a flat guess per token
                            let lm = h.lm + roughToken * Double(J.tokens(piece).count)
                            add(a.end, Hyp(h.text + piece, due, a.kind, ev, lm, ev + lam * lm, row: h.row, par: h.par,
                                           rest: h.rest, back: (h, i, a, form), node: h.node, over: true, run: h.run))
                            continue
                        }
                        let toks = ext.toks
                        let key = MemoKey(node: h.node, text: piece)
                        let node: Int
                        if let got = mem.intern[key] { node = got } else { node = mem.intern.count + 1; mem.intern[key] = node }
                        let x = Cand(h, a, form, toks, sep, ev, due, node, row: ext.row, lm: ext.lm, run: ext.run)
                        if let known = mem.lp[key] {  // scored in an earlier decode of this session
                            x.lm = h.lm + known
                            x.scored = toks.count
                            if let row = mem.rows[node] { x.row = row; x.fed = toks.count }
                        } else {
                            fresh.append(x)
                            if !final && a.end == n && a.src != "swipe" && a.kind == "word" { x.rough = true }
                        }
                        if byEnd[a.end] == nil { ends.append(a.end) }
                        byEnd[a.end, default: []].append(x)
                    }
                }
            }
            if !fresh.isEmpty {
                let lp = J.nextLogp(rows: fresh.map(\.row), toks: fresh.map { $0.toks[0] })
                for (x, v) in zip(fresh, lp) {
                    x.lm += Double(v)
                    if x.rough {
                        x.lm += roughToken * Double(x.toks.count - 1)
                        x.scored = x.toks.count
                    }
                }
            }
            for _ in 0..<rounds {
                var feed: [Cand] = [], ride: [Cand] = []
                for end in ends {
                    var xs = byEnd[end]!.stableSorted { $0.bound(lam) > $1.bound(lam) }  // an upper bound
                    if xs.count > 6 * B {  // too far down to matter
                        for x in xs[(6 * B)...] where x.own { J.release([x.row]) }
                        xs.removeLast(xs.count - 6 * B)
                    }
                    byEnd[end] = xs
                    let lead = xs.prefix(B)
                    if lead.contains(where: { $0.scored < $0.toks.count }) {
                        feed += xs.prefix(3 * B).filter { $0.scored < $0.toks.count }
                    }
                    if end < n { ride += lead.filter { $0.fed < $0.toks.count && $0.scored == $0.toks.count } }
                }
                if feed.isEmpty { break }
                feed += ride  // rows ride along with a race, never in a pass of their own
                let (rows, later) = try J.feed(parents: feed.map(\.row), seqs: feed.map { Array($0.toks[$0.fed...]) })
                for (k, x) in feed.enumerated() {
                    if x.own { J.release([x.row]) }  // the candidate's earlier row
                    if x.scored < x.toks.count {
                        for v in later[k][(x.scored - x.fed - 1)...] { x.lm += Double(v) }
                        x.scored = x.toks.count
                    }
                    x.row = rows[k]; x.fed = x.toks.count; x.own = true
                }
            }
            for end in ends {
                let xs = byEnd[end]!.stableSorted {
                    let (a, b) = ($0.scored < $0.toks.count, $1.scored < $1.toks.count)
                    return a != b ? !a : $0.bound(lam) > $1.bound(lam)  // fully scored ones first
                }
                for (k, x) in xs.enumerated() {
                    let done = x.scored == x.toks.count
                    if done && sess != nil && !x.rough { mem.lp[MemoKey(node: x.h.node, text: x.sep + x.form)] = x.lm - x.h.lm }
                    if k < B && done {
                        let made = x.fed == x.toks.count
                        let nh = Hyp(x.h.text + x.sep + x.form, x.due, x.a.kind, x.ev, x.lm, x.ev + lam * x.lm, row: made ? x.row : -1,
                                     par: x.row, rest: Array(x.toks[x.fed...]), back: (x.h, i, x.a, x.form), node: x.node,
                                     run: x.run)
                        if x.own { mem.refs[x.row] = mem.refs[x.row] ?? 0 }  // the candidate's own row becomes the hypothesis's
                        add(end, nh)
                    } else if x.own {
                        J.release([x.row])
                    }
                }
            }
            for h in beamNow { drop(h) }
        }
        return nil
    }

    static func ids(_ live: [Touch]) -> [String] { live.map { "\($0.t.map { String($0) } ?? "nil")|\($0.typed ?? "")" } }

    /// Where a rough decode keeps the session's last decode (kb/decoder.py, _hold).
    func holdPoint(_ live: [Touch], _ session: String) -> (Int, String, Bool)? {
        guard let kept = shown, kept.id == session, !live.contains(where: { $0.t == nil }) else { return nil }
        let p = runStart(live)
        let at = kept.nodes.filter { $0.0 > 0 && $0.0 <= min(p, kept.ids.count) }
        if p == live.count || at.isEmpty { return nil }
        var best = at[0]
        for nd in at where nd.0 > best.0 { best = nd }
        let now = Self.ids(live)
        return Array(kept.ids.prefix(best.0)) == Array(now.prefix(best.0)) ? best : nil
    }

    /// The first of the message's trailing letter taps: the word in progress. live.count if there is none.
    func runStart(_ live: [Touch]) -> Int {
        let abc = builder.layers["abc"]!
        var p = live.count
        while p > 0, live[p - 1].type == "tap", (live[p - 1].layer ?? "abc") == "abc",
              abc.nearest(live[p - 1].x, live[p - 1].y).allSatisfy(\.isLetter) { p -= 1 }
        return p
    }

    /// The text before the word in progress, as the field shows it after the root, with the space due before that word
    /// (kb/decoder.py, _head). nil if the message ends in no letter tap, or if a word on the best path crosses the
    /// word's start. For the first word, "": as typed, also when it may end the root's last word.
    func head(_ live: [Touch], _ best: Hyp, _ cut: String, _ root: Root) -> String? {
        let p = runStart(live)
        guard p < live.count else { return nil }
        var h = best, pos = live.count
        while pos > p, let b = h.back { (h, pos) = (b.prev, b.start) }
        guard pos == p else { return nil }
        guard h.back != nil, !h.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return "" }
        var first: (String, String)?, g = h
        while let b = g.back {
            if b.arc.kind == "word" { first = (b.arc.texts[0], b.form) }
            g = b.prev
        }
        let gap = h.space || h.last == "punct" || h.last == "word" ? " " : ""  // as join puts a tapped word after it
        let text = finishText(h.text, first, cut, root)
        return text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? gap : text + gap
    }

    /// Rules.finish for the text after the root (kb/decoder.py, _finish); `cut` is the field before the root. A new
    /// word after the root keeps its space: the keyboard writes letter taps onto the field's text with none of its own.
    /// Letters that end the root's last word are finished with that word, so that they are not read as a word of their
    /// own: "th" and "i" stay "thi", not "thI".
    func finishText(_ text: String, _ first: (String, String)?, _ cut: String, _ root: Root) -> String {
        guard !root.text.isEmpty else { return Rules.finish(text, first, cut) }
        let rest = Edits.str(text.unicodeScalars.dropFirst(root.text.unicodeScalars.count))
        if rest.unicodeScalars.allSatisfy(Edits.space) { return "" }
        let lead = cut + root.text
        if Edits.space(rest.unicodeScalars.first!) { return " " + Rules.finish(rest, first, lead + (root.space ? " " : "")) }
        let w = Rules.fragment(root.text)
        if w.isEmpty { return Rules.finish(rest, first, lead) }  // glued to a digit or a mark: a word of its own
        let n = w.unicodeScalars.count
        let joined = Rules.finish(w + rest, nil, Edits.str(lead.unicodeScalars.dropLast(n)))
        return Edits.str(joined.unicodeScalars.dropFirst(n))
    }

    func memory(_ session: String?) -> SearchMemory? {
        guard let session else { return nil }
        if sess == nil || sess!.id != session || sess!.epoch != judge.epoch || sess!.roots != rootKey
            || sess!.intern.count > 300_000 {
            forget()
            sess = SearchMemory(id: session, epoch: judge.epoch, roots: rootKey)
        }
        return sess
    }

    /// The judge rows that the session keeps between decodes. After a decode, stopped or not, no other row is in use
    /// (kbcheck stop).
    public var keptRows: Int { sess.map { $0.epoch == judge.epoch ? $0.rows.count : 0 } ?? 0 }

    public func forget() {
        if let s = sess, s.epoch == judge.epoch { judge.release(Array(s.rows.values)) }
        sess = nil
    }

    func emptyPool(_ context: [Message], _ before: String) throws {
        sess = nil
        judge.promptText = nil
        try judge.setPrompt(Self.prompt(context, before: useBefore ? before : ""))
    }

    /// Decode the whole message (kb/decoder.py, decode). `live`: the touches that are not deleted. An edit also gives
    /// `after`, the text after the cursor, and `deleted`, what the user deleted at the cursor (Edits). Its result's
    /// `back` is the number of scalars at the end of `before` that `text` takes the place of, and its `text` is exact.
    public func decode(_ live: [Touch], context: [Message], session: String?, final: Bool = true, before: String = "",
                       after: String = "", deleted: String = "", swipe: (Int) -> SwipeRead) throws -> Result {
        let t0 = Date()
        let cfg = builder.cfg
        let edit = cfg.edits && !live.isEmpty && Edits.isEdit(after: after, deleted: deleted)
        let win = edit ? Edits.window(before: before, after: after, deleted: deleted)
            : (cfg.wordEnd && !live.isEmpty ? Rules.fragment(before) : "")
        let cut = Edits.str(before.unicodeScalars.dropLast(win.unicodeScalars.count))  // the field before the window
        let use = useBefore ? cut : ""
        freshLine = useBefore && Rules.rstrip(use, " \t").hasSuffix("\n")
        builder.afterWord = before.last.map { $0.isLetter || $0.isNumber } ?? false
        let glued = freshLine || (!use.trimmingCharacters(in: CharacterSet(charactersIn: " \t")).isEmpty
                                  && use.unicodeScalars.last?.properties.isWhitespace != true)  // "(word" has no space
        // The cut variant comes after the lattice, which tells whether the taps spell the cut word again.
        let texts = edit ? Edits.variants(window: win, after: after, deleted: deleted, again: false, softMark: cfg.softMark)
            : [(win, 0.0)]
        roots = texts.map { text, cost in
            let body = Rules.rstrip(text, " \t"), space = body != text
            return Root(text: body, piece: glued || body.isEmpty ? body : " " + body, cost: cost, space: space,
                        frag: cfg.wordEnd && !space ? Rules.fragment(body) : "")
        }
        let fr = roots.first { !$0.frag.isEmpty }
        (builder.frag, builder.fragRoot) = (fr?.frag ?? "", fr?.text ?? "")
        rootKey = roots.map(\.piece).joined(separator: "\u{0}")
        cutStart = Rules.startsSentence(cut)
        rightText = edit ? Edits.rightPiece(after: after, words: cfg.afterWords) : ""
        gone = edit ? Edits.deletedWord(deleted) : nil
        try judge.setPrompt(Self.prompt(context, before: use))
        let passes = judge.passes
        let lat: [[Arc]]
        // The fit of the tap model is kept only when the decode ends: a stopped decode changes nothing.
        if session != nil && fitID != session { fit = LatticeBuilder.Session(); fitID = session }
        var fitNow = fit
        if session != nil {
            lat = builder.lattice(live, session: &fitNow, final: final, stop: stop, swipe: swipe)
        } else {
            lat = builder.fitTaps(live, stop: stop, swipe: swipe).1
        }
        if let stop, stop() { throw Stopped() }
        if edit, let l = win.unicodeScalars.last, Edits.letter(l) {  // a cut word typed again from its start
            let word = win.lowercased()
            let again = lat[0].contains { $0.kind == "word" && !$0.cont && $0.texts[0].lowercased().hasPrefix(word) }
            if again && Edits.variants(window: win, after: after, deleted: deleted, again: true,
                                       softMark: cfg.softMark).count > roots.count {
                roots.append(.empty)
                rootKey = roots.map(\.piece).joined(separator: "\u{0}")
            }
        }
        let t1 = Date()
        let hold = session != nil && !final && holdWords ? holdPoint(live, session!) : nil

        func run(_ mem: SearchMemory?) throws -> (Hyp, String?) {
            if let hold {  // no word crosses the hold point, so the pruning keeps paths through it
                let q = hold.0
                // No path, if a word must cross q (kb/decoder.py, decode): the held search would run unpruned.
                if let cut = builder.prunePath(lat.enumerated().map { i, row in i < q ? row.filter { $0.end <= q } : row }),
                   let h = try search(cut, mem, final: final, held: hold), h.score > -1e17 { return (h, "kept") }
            }
            return (try search(builder.prune(lat), mem, final: final)!, hold == nil ? nil : "lost")
        }

        var best: Hyp, held: String?
        do {
            (best, held) = try run(memory(session))
        } catch is JudgeFull {
            // The judge pool is full. Start the session's memory over, and keep the session.
            try emptyPool(context, cut)
            do {
                (best, held) = try run(memory(session))
            } catch is JudgeFull {  // one decode alone fills the pool: decode with no memory
                try emptyPool(context, cut)
                (best, held) = try run(nil)
            }
        }
        if session != nil { fit = fitNow }
        if final {
            let key = Self.exactKey(live, before)
            exact.removeAll { $0.key == key }
            exact.append((key, best, lat))
            if exact.count > Self.exactMax { exact.removeFirst() }
        }
        if let session {
            var nodes = [(live.count, best.text, best.space)], h = best
            while let b = h.back {
                nodes.append((b.start, b.prev.text, b.prev.space))
                h = b.prev
            }
            shown = (session, Self.ids(live), nodes.reversed())
        }
        var first: (String, String)?, h = best
        while let b = h.back {
            if b.arc.kind == "word" { first = (b.arc.texts[0], b.form) }
            h = b.prev
        }
        let root = roots.first { $0.text == h.text } ?? .empty
        var text = finishText(best.text, first, cut, root), hd = head(live, best, cut, root)
        var back: Int?, right: Double?
        if edit {
            // The field as the decode leaves it, against the field now: the end of `before` that changes, and the
            // text that takes its place. The head is the field up to the word in progress, from the same place.
            var pad = ""
            if root.text.isEmpty, let t0 = text.unicodeScalars.first, t0 != " ", t0 != ".", let c0 = cut.unicodeScalars.last,
               !Edits.space(c0) {
                // No window: the space that the keyboard puts after the field's text (`sep`) for a swipe or a space
                // tap, or after a mark. An edit's text is exact, so the keyboard puts none of its own.
                let e = live[0], tap = e.type == "tap" && builder.layers[e.la]?.nearest(e.x, e.y) == " "
                if e.isSwipe || tap || ".,!?;:".unicodeScalars.contains(c0) { pad = " " }
            }
            let full = Array((cut + root.text + pad + text).unicodeScalars), b = Array(before.unicodeScalars)
            var k = 0
            while k < min(full.count, b.count) && full[k] == b[k] { k += 1 }
            (text, back, right) = (Edits.str(full[k...]), b.count - k, (best.right * 1000).rounded() / 1000)
            if var h0 = hd {
                if h0.isEmpty, let l = root.text.unicodeScalars.last {  // the first word: after the root's space, or a mark's
                    h0 = root.space || ".,!?;:".unicodeScalars.contains(l) ? " " : ""
                }
                let hfull = Array((cut + root.text + pad + h0).unicodeScalars)
                hd = hfull.count >= k && Array(hfull[..<k]) == Array(b[..<k]) ? Edits.str(hfull[k...]) : nil
            }
        }
        return Result(text: text, held: held, passes: judge.passes - passes,
                      latticeMs: 1000 * t1.timeIntervalSince(t0), ms: 1000 * Date().timeIntervalSince(t0),
                      head: hd, back: back, right: right)
    }
}

extension TouchDecoder {
    /// Each swipe's best word on its own, in order, for the swipes that are not deleted (kb/decoder.py, swipe_words).
    public func swipeWords(_ events: [Touch], read: (Touch) -> SwipeRead) -> [String] {
        events.filter { $0.type == "swipe" && $0.deleted != true }.map { e in
            let r = read(e)
            return r.cands.first?.word ?? r.spelled
        }
    }

    /// The plain reading, shown above the keys: each tap's nearest key, each swipe's best word on its own.
    public func literal(_ events: [Touch], swipes: [String]) -> String {
        var out = "", k = 0
        for e in events where e.deleted != true {
            if e.type == "swipe" {
                out += (out.isEmpty || out.hasSuffix(" ") ? "" : " ") + (k < swipes.count ? swipes[k] : "") + " "
                k += 1
            } else {
                let key = builder.layers[e.layer ?? "abc"]?.nearest(e.x, e.y) ?? ""
                if !(key == " " && out.hasSuffix(" ")) { out += (e.shift ?? "").isEmpty ? key : key.uppercased() }
            }
        }
        return out
    }
}
