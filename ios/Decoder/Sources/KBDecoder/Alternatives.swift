import Foundation

/// Other words for one word in the field. The keyboard shows them above the keys while the user selects the word,
/// and a tap on one puts it in place of the selection, as the system keyboard does.
public struct Alternative {
    public let word: String  // the form that the search chose, before the keyboard matches the selection's case
    public let score: Double  // the exact search's score with this word in place: higher is better
}

extension TouchDecoder {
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

    /// The words of a decode, split at white space, each with the touches of its word arcs.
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

    /// The key of a decode in `exact`: each touch's time, kept text and first point, then the text before. A test
    /// case's touches can have no time, so the points tell its messages apart.
    static func exactKey(_ live: [Touch], _ before: String) -> String {
        live.map { "\($0.t.map { String($0) } ?? "")|\($0.typed ?? "")|\($0.x),\($0.y),\($0.pts.count)" }.joined(separator: ";")
            + "\u{0}" + before
    }

    /// Other readings of word k of a message, from the message's touches. The candidates are the lattice's word arcs
    /// over the touches of word k of the message's exact decode. The `pool` of them with the most touch evidence go
    /// into one search over the decode's own path, with the other arcs held. The path ends `after` words after word
    /// k, so the judge reads the words before it and a few after it. Best first, at most `top`, and none that reads
    /// as `current`. nil: the decode does not have `words` words, or its word k is not one word arc (a kept word, for
    /// example). Then the field does not show this decode, or the touches give no other words.
    /// The exact decode is the one that the keyboard asked for at the end of the message, if it is one of the last
    /// few (exactMax); else this decodes the message again.
    public func alternatives(_ live: [Touch], word k: Int, words n: Int, current: String, before: String,
                             session: String?, top: Int = 3, pool: Int = 8, after: Int = 3,
                             read: (Touch) -> SwipeRead) throws -> [Alternative]? {
        let key = Self.exactKey(live, before)
        if !exact.contains(where: { $0.key == key }) {
            _ = try decode(live, context: [], session: session, final: true, before: before) { read(live[$0]) }
        }
        guard let (_, best, lat) = exact.last(where: { $0.key == key }) else { return nil }
        // A message typed onto the field's word (frag): its path starts from that word, and `rank` does not. The
        // keyboard then asks by the word's spelling.
        var root = best
        while let b = root.back { root = b.prev }
        guard root.text.isEmpty else { return nil }
        let ws = Self.words(best)
        guard ws.count == n, k < n, ws[k].w != nil, let a = ws[k].a, let b = ws[k].b else { return nil }
        // A space arc does not go into a hypothesis's path (search, add), so the path's spaces come from the lattice.
        // Each other arc is held in the form that the decode chose, and rank gives each candidate one form. With all
        // their forms, each word after word k doubled the hypotheses: the judge read a median of 202 tokens for a
        // word of a logged message, against 35 (kbcheck alts, 20 messages).
        var held = lat.map { $0.filter { $0.kind == "space" } }
        for p in Self.pieces(best) {
            var x = p.arc
            (x.texts, x.costs) = ([p.form], [0])
            held[p.a] = [x]
        }
        let cut = k + after >= n - 1 ? lat.count : ws[(k + 1)...(k + after)].compactMap { $0.b }.last ?? b
        return try rank(lat[a].filter { $0.end == b && $0.kind == "word" }, at: a, held: Array(held[..<max(cut, b)]),
                        current: current, before: before, session: session, top: top, pool: pool)
    }

    /// Other words for a word with no touches: one typed in an earlier message, or with another keyboard. The word's
    /// letters become taps at the centres of their keys, and the tap matcher reads them as one word. Its candidates
    /// have a neighbouring key, an extra or a missing letter, or a swapped pair, or they sound like the word. The
    /// judge reads `before` and then each candidate. nil: the word has a character that no key types.
    public func alternatives(spelling word: String, before: String, session: String?, top: Int = 3,
                             pool: Int = 8) throws -> [Alternative]? {
        guard let taps = Self.taps(word, builder.layers) else { return nil }
        // The tap model with no typist's fit: a fit to taps at the keys' centres would make every other key unlikely.
        let (afterWord, frag) = (builder.afterWord, builder.frag)  // the word's own taps: no text before them
        (builder.afterWord, builder.frag) = (false, "")
        let lat = builder.lattice(taps) { _ in ([], "") }
        (builder.afterWord, builder.frag) = (afterWord, frag)
        let held = [[Arc]](repeating: [], count: lat.count)
        return try rank(lat[0].filter { $0.end == taps.count && $0.kind == "word" }, at: 0, held: held, current: word,
                        before: before, session: session, top: top, pool: pool)
    }

    /// Taps at the key centres of a word's characters, 250 ms apart. nil: a character is on no layer.
    static func taps(_ word: String, _ layers: [String: Layer]) -> [Touch]? {
        var out: [Touch] = []
        for (i, ch) in word.lowercased().replacingOccurrences(of: "’", with: "'").enumerated() {
            let c = String(ch)
            guard let (name, p) = ["abc", "123", "sym"].lazy.compactMap({ n in layers[n]?.center[c].map { (n, $0) } }).first
            else { return nil }
            let t = Double(i) * 250
            out.append(Touch(type: "tap", pts: [[p.x, p.y, t]], layer: name, shift: nil, typed: nil, t: t, deleted: nil, sw: nil))
        }
        return out.isEmpty ? nil : out
    }

    /// The same word, for the comparisons: lower case, with a straight apostrophe.
    static func same(_ w: String) -> String { w.lowercased().replacingOccurrences(of: "’", with: "'") }

    /// Scores the `pool` best arcs of `arcs`, which all start at position a, in one exact search over `held` with
    /// them at a. The beam is wide enough for each arc's forms, and each arc's best hypothesis at the end gives its
    /// score. One search feeds the judge all of them in each pass, where a search for each arc made many small passes.
    func rank(_ arcs: [Arc], at a: Int, held: [[Arc]], current: String, before: String, session: String?, top: Int,
              pool: Int) throws -> [Alternative] {
        let cur = Self.same(current)
        let u = builder.cfg.unigram
        var seen: Set<String> = [cur], cands: [Arc] = []
        for var x in arcs.stableSorted(by: { $0.ev + u * $0.logf > $1.ev + u * $1.logf }) where seen.insert(Self.same(x.texts[0])).inserted {
            // Only the form that costs least: the keyboard gives the word the selection's case.
            if x.texts.count > 1, let j = x.costs.indices.min(by: { x.costs[$0] < x.costs[$1] }) {
                (x.texts, x.costs) = ([x.texts[j]], [x.costs[j]])
            }
            cands.append(x)
            if cands.count == pool { break }
        }
        guard !cands.isEmpty else { return [] }
        freshLine = useBefore && Rules.rstrip(before, " \t").hasSuffix("\n")
        (roots, rootKey, rightText, gone) = ([], "", "", nil)  // the candidates follow `before` as a whole
        try judge.setPrompt(Self.prompt([], before: useBefore ? before : ""))
        var L = held
        L[a] = cands
        let saved = beam
        beam = max(beam, 3 * cands.count)
        defer { beam = saved }
        do {
            _ = try search(L, memory(session), final: true)
        } catch is JudgeFull {  // the judge pool is full: start the session's memory over, as decode does
            try emptyPool([], before)
            _ = try search(L, memory(session), final: true)
        }
        var out: [String: Alternative] = [:]
        for h in lastBeam where h.score > -1e17 {
            var g = h
            while let bk = g.back {
                if bk.start == a {
                    let w = Self.same(bk.arc.texts[0])
                    if h.score > out[w]?.score ?? -.infinity { out[w] = Alternative(word: bk.form, score: h.score) }
                    break
                }
                g = bk.prev
            }
        }
        lastBeam = []
        return Array(out.values.sorted { $0.score != $1.score ? $0.score > $1.score : $0.word < $1.word }.prefix(top))
    }
}
