import Foundation

/// The words that fit a run of taps (kb/taps.py, TapMatcher): a best-path search over the letter trie, one step per
/// tap. It allows a wrong neighbour key (the tap's own letter scores), a tap that meant nothing, a letter left out,
/// and two letters in the wrong order.
///
/// The Python matcher starts each run again from its first tap. Here a `Run` keeps the race after each tap, so one
/// more tap costs one step.
///
/// With `spell`, it is kb/taps.py's SpellMatcher: `lex` is a trie of skeletons (scripts/export_lexicon.py
/// --skeleton). Its letter 27 is a run of vowels, which any vowel tap fits, and a second tap may stay on a letter.
public final class TapMatcher {
    public static let logSpurious = Float(log(0.007))
    public static let logOmit = Float(log(0.003))
    public static let logSwap = Float(log(0.003))
    public static let width: Float = 12
    public static let maxNodes = 2000
    public static let maxTaps = 24
    public static let dead: Float = -32
    public static let logStay = Float(log(0.1))
    public static let vowels = [1, 5, 9, 15, 21]  // a e i o u
    static let neg: Float = -1e9

    public struct Word { public let text: String; public let ev: Float }

    /// The race of one run of taps, from the place where a word may start.
    public struct Run {
        var ids: [Int32], val: [Float]
        var olderIds: [Int32]? = nil, olderVal: [Float] = []
        var lastL: [Float] = []
        var depth0 = 0  // the depth of the node the race starts from (`start(at:)`)
        public private(set) var taps = 0
        public private(set) var over = false  // no word fits any more: later taps find nothing
        /// found[k]: the best words that use the first k + 1 taps (empty if none).
        public private(set) var found: [[Word]] = []

        mutating func push(_ words: [Word]) { found.append(words); taps += 1 }
        mutating func end() { over = true }
    }

    public let lex: Lexicon, spell: Bool
    // Scratch for a merge by best score: a score per node, and the nodes that hold one. Plain buffers: this is the
    // decoder's hottest loop outside the judge.
    private let buf: UnsafeMutablePointer<Float>
    private let touched: UnsafeMutablePointer<Int32>
    private var nTouched = 0
    private let first: UnsafePointer<Int32>, count: UnsafePointer<Int32>, letter: UnsafePointer<UInt8>

    public init(_ lex: Lexicon, spell: Bool = false) {
        self.lex = lex; self.spell = spell
        let n = lex.firstChild.count
        buf = .allocate(capacity: n)
        buf.initialize(repeating: Self.neg, count: n)
        touched = .allocate(capacity: n)
        func copy<T>(_ a: [T]) -> UnsafePointer<T> {
            let p = UnsafeMutablePointer<T>.allocate(capacity: a.count)
            p.initialize(from: a, count: a.count)
            return UnsafePointer(p)
        }
        first = copy(lex.firstChild); count = copy(lex.nChild); letter = copy(lex.letter)
    }

    deinit {
        buf.deallocate(); touched.deallocate(); first.deallocate(); count.deallocate(); letter.deallocate()
    }

    @inline(__always) private func put(_ id: Int32, _ v: Float) {
        let i = Int(id)
        let old = buf[i]
        if old <= Self.neg / 2 { touched[nTouched] = id; nTouched += 1 }
        if v > old { buf[i] = v }
    }

    /// The union of the (id, score) pairs given to `put`, best score per node, pruned to the race.
    private func merged(limit: Int) -> ([Int32], [Float]) {
        var best = Self.neg
        var live: [Int32] = []
        live.reserveCapacity(nTouched)
        for t in 0..<nTouched {
            let id = touched[t]
            if Int(id) < limit {
                live.append(id)
                best = max(best, buf[Int(id)])
            }
        }
        let floor = best - Self.width
        var ids: [Int32] = [], val: [Float] = []
        ids.reserveCapacity(live.count); val.reserveCapacity(live.count)
        for id in live where buf[Int(id)] >= floor { ids.append(id) }
        ids.sort()
        for id in ids { val.append(buf[Int(id)]) }
        for t in 0..<nTouched { buf[Int(touched[t])] = Self.neg }
        nTouched = 0
        if ids.count > Self.maxNodes {
            let top = ids.indices.sorted { val[$0] > val[$1] }.prefix(Self.maxNodes).sorted()
            return (top.map { ids[$0] }, top.map { val[$0] })
        }
        return (ids, val)
    }

    /// A letter left out: each node's children, with no tap used.
    private func omit(_ ids: [Int32], _ val: [Float], limit: Int) -> ([Int32], [Float]) {
        for p in ids.indices {
            let id = ids[p], v = val[p]
            put(id, v)
            let f = first[Int(id)], e = f + count[Int(id)]
            var c = f
            while c < e { put(c, v + Self.logOmit); c += 1 }
        }
        return merged(limit: limit)
    }

    public func start() -> Run {
        let (ids, val) = omit([0], [0], limit: lex.depthEnd[1])
        return Run(ids: ids, val: val)
    }

    /// The trie node that spells the letters a-z of `prefix` (kb/taps.py, TapMatcher.node), and its depth. nil if no
    /// word starts with them.
    public func node(_ prefix: String) -> (id: Int32, depth: Int)? {
        var n: Int32 = 0, d = 0
        for u in prefix.lowercased().unicodeScalars where u.value >= 97 && u.value <= 122 {
            let c = UInt8(u.value - 96), f = first[Int(n)], e = f + count[Int(n)]
            var k = f
            while k < e && letter[Int(k)] != c { k += 1 }
            guard k < e else { return nil }
            n = k
            d += 1
        }
        return (n, d)
    }

    /// The race from a node: the taps spell the rest of a word that starts with the node's letters, which cost nothing.
    public func start(at node: (id: Int32, depth: Int)) -> Run {
        let (ids, val) = omit([node.id], [0], limit: lex.depthEnd[min(node.depth + 1, lex.depthEnd.count - 1)])
        var run = Run(ids: ids, val: val)
        run.depth0 = node.depth
        return run
    }

    /// One more tap. `L`: 27 log-probabilities, one per letter (index 0 is not used).
    public func extend(_ run: inout Run, _ L27: [Float], top: Int = 16, freqWeight: Double = 0.3) {
        guard !run.over, run.taps < Self.maxTaps else { return run.end() }
        var L = L27
        if spell {  // the skeleton's vowel letter: any vowel (numpy's logaddexp.reduce, in Float)
            let m = Self.vowels.map { L27[$0] }.max()!
            L.append(m + log(Self.vowels.map { exp(L27[$0] - m) }.reduce(0, +)))
        }
        let k = run.taps
        let limit = lex.depthEnd[min(run.depth0 + 2 * k + 3, lex.depthEnd.count - 1)]
        let (ids, val) = (run.ids, run.val)
        L.withUnsafeBufferPointer { L in
            for p in ids.indices {
                let id = ids[p], v = val[p]
                let f = first[Int(id)], e = f + count[Int(id)]
                var c = f
                while c < e { put(c, v + L[Int(letter[Int(c)])]); c += 1 }  // the child's letter
                if k > 0 { put(id, v + Self.logSpurious) }  // the tap meant nothing
                if spell && k > 0 { put(id, v + L[Int(letter[Int(id)])] + Self.logStay) }  // the node's letter again
            }
            if let oIds = run.olderIds {  // the last two taps came in the wrong order
                run.lastL.withUnsafeBufferPointer { prevL in
                    for p in oIds.indices {
                        let id = oIds[p], v = run.olderVal[p] + Self.logSwap
                        let f1 = first[Int(id)], e1 = f1 + count[Int(id)]
                        var c1 = f1
                        while c1 < e1 {
                            let v1 = v + L[Int(letter[Int(c1)])]
                            let f2 = first[Int(c1)], e2 = f2 + count[Int(c1)]
                            var c2 = f2
                            while c2 < e2 { put(c2, v1 + prevL[Int(letter[Int(c2)])]); c2 += 1 }
                            c1 += 1
                        }
                    }
                }
            }
        }
        let m = merged(limit: limit)
        run.olderIds = ids
        run.olderVal = val
        run.lastL = L
        (run.ids, run.val) = omit(m.0, m.1, limit: limit)
        guard let best = run.val.max(), best >= Self.dead else { return run.end() }
        run.push(collect(run.ids, run.val, top: top, fw: freqWeight))
    }

    /// The best words that end at the nodes in the race.
    private func collect(_ ids: [Int32], _ val: [Float], top: Int, fw: Double) -> [Word] {
        var ends: [(e: Int, v: Float, rank: Float)] = []
        for (p, id) in ids.enumerated() {
            let e = Int(lex.endIndex[Int(id)])
            if e >= 0 && val[p] >= Self.dead { ends.append((e, val[p], val[p] + Float(fw) * lex.endLogf[e])) }
        }
        if ends.count > top {
            ends.sort { $0.rank > $1.rank }
            ends.removeLast(ends.count - top)
        }
        var items: [(w: Int, v: Float, rank: Double)] = []
        for x in ends {
            for j in Int(lex.endOff[x.e])..<Int(lex.endOff[x.e + 1]) {
                let w = Int(lex.endWords[j])
                items.append((w, x.v, Double(x.v) + fw * lex.logf[w]))
            }
        }
        items.sort { $0.rank > $1.rank }
        return items.prefix(top).map { Word(text: lex.words[$0.w], ev: $0.v) }
    }
}
