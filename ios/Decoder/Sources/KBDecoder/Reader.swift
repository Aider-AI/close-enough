import Accelerate
import Foundation

/// The reader (kb/reader.py): a small transformer reads points along a swipe and gives, for each point, the
/// log-probability of a blank and of each letter (CTC). `candidates` then scores the lexicon's swipe keys against
/// that, on a trie, and returns the words that fit the path best.
///
/// The network runs by hand on Accelerate: 4.8M weights, 6 layers, at most 72 points. Python scores every key of
/// four first letters in one batch. Here the keys share their prefixes on a trie, and a branch that falls `beam`
/// below the best one is dropped.
public final class Reader {
    static let spacing = 0.35, maxF = 72, d = 256, heads = 4, layers = 6, nClass = 27
    static let freqs = [20.0, 8.0, 4.0, 2.0, 1.0].map { Float(2 * Double.pi / $0) }
    static let offsets: [Double] = [-1.5, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 1.5]
    /// Nats below the frame's best state. At 40 every candidate above -30 keeps Python's evidence to 3e-5 (kbcheck reader);
    /// at 30 the weak ones move by 0.16, and the scoring is about twice as fast.
    public static var beam: Float = 40

    public enum Failure: Error { case badFile }

    let w: [String: [Float]]
    let first: [Int32], count: [Int32], keyOf: [Int32], keyOff: [Int32], keyWords: [Int32]
    let letter: [UInt8], keyLogf: [Float], parent: [Int32]
    let lex: Lexicon
    // The trie's scratch: two states per node (the node's letter was last; a blank after it), now and one frame back.
    private var L0: [Float], B0: [Float], L1: [Float], B1: [Float]
    private var mark: [Int32], stamp: Int32 = 0

    public init(url: URL, lexicon: Lexicon) throws {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        guard data.prefix(5) == Data("KBRD1".utf8) else { throw Failure.badFile }
        var at = 8
        func array<T>(_ n: Int, _: T.Type) -> [T] {
            let size = MemoryLayout<T>.stride * n
            let out = data.subdata(in: at..<at + size).withUnsafeBytes { Array($0.bindMemory(to: T.self)) }
            at += (size + 3) / 4 * 4
            return out
        }
        var tensors: [String: [Float]] = [:]
        for _ in 0..<Int(array(1, Int32.self)[0]) {
            let nb = Int(array(1, Int32.self)[0])
            let name = String(decoding: array(nb, UInt8.self), as: UTF8.self)
            let dims = array(Int(array(1, Int32.self)[0]), Int32.self)
            tensors[name] = array(dims.reduce(1) { $0 * Int($1) }, Float.self)
        }
        w = tensors
        let head = array(3, Int32.self).map(Int.init)
        first = array(head[0], Int32.self); count = array(head[0], Int32.self)
        letter = array(head[0], UInt8.self); keyOf = array(head[0], Int32.self)
        keyLogf = array(head[1], Float.self); keyOff = array(head[1] + 1, Int32.self)
        keyWords = array(head[2], Int32.self)
        lex = lexicon
        var par = [Int32](repeating: 0, count: head[0])
        for n in 0..<head[0] { for c in Int(first[n])..<Int(first[n] + count[n]) { par[c] = Int32(n) } }
        parent = par
        let neg = [Float](repeating: -.infinity, count: head[0])
        (L0, B0, L1, B1) = (neg, neg, neg, neg)
        mark = [Int32](repeating: -1, count: head[0])
    }

    // ---------------------------------------------------------------- the features
    /// np.interp: `xp` rises. Where `xp` repeats a value, numpy takes the last of the repeats (a finger that rests
    /// before it moves gives several points at one place).
    static func interp(_ x: Double, _ xp: [Double], _ fp: [Double]) -> Double {
        if x < xp[0] { return fp[0] }
        if x >= xp[xp.count - 1] { return fp[fp.count - 1] }
        var lo = 0, hi = xp.count - 1  // xp[lo] <= x < xp[hi]
        while hi - lo > 1 {
            let m = (lo + hi) / 2
            if xp[m] <= x { lo = m } else { hi = m }
        }
        return (fp[hi] - fp[lo]) / (xp[hi] - xp[lo]) * (x - xp[lo]) + fp[lo]
    }

    /// One row per point along the path: x, y, the local shape (20 numbers) and the pace (2). kb/reader.py, featurize.
    public static func featurize(_ pts: [[Double]]) -> [[Float]] {
        let px = pts.map { $0[0] }, py = pts.map { $0[1] }
        var s = [0.0]
        for i in 1..<max(1, pts.count) { s.append(s[i - 1] + hypot(px[i] - px[i - 1], py[i] - py[i - 1])) }
        let length = s[s.count - 1]
        let step = max(spacing, length / Double(maxF - 1))
        let n = Int((length / step).rounded(.toNearestOrEven)) + 1
        let along = (0..<n).map { n == 1 ? 0 : length * Double($0) / Double(n - 1) }
        func at(_ a: Double) -> (Double, Double) {
            if length == 0 { return (px[0], py[0]) }
            let c = min(max(a, 0), length)
            return (interp(c, s, px), interp(c, s, py))
        }
        var pace = [(Double, Double)](repeating: (0, 0), count: n)
        if pts[0].count > 2 {
            let t = pts.map { $0[2] - pts[0][2] }
            if length > 0 && t[t.count - 1] > 0 && n > 2 {
                let when = along.map { interp($0, s, t) }
                var rel = (0..<n - 2).map { i in
                    ((along[i + 2] - along[i]) / max(when[i + 2] - when[i], 1e-3)) / (length / t[t.count - 1])
                }
                rel = [rel[0]] + rel + [rel[rel.count - 1]]
                pace = rel.map { (min(max(log($0 + 0.05), -3), 3), 1) }
            }
        }
        return (0..<n).map { i in
            let (x, y) = at(along[i])
            var row = [x, y]
            for o in offsets {
                let (ax, ay) = at(along[i] + o)
                row += [ax - x, ay - y]
            }
            row += [length > 0 ? along[i] / length : 0, length / 10, i == 0 ? 1 : 0, i == n - 1 ? 1 : 0, pace[i].0, pace[i].1]
            return row.map { Float($0) }
        }
    }

    // ---------------------------------------------------------------- the network
    /// y (rows x out) = x (rows x inp) * W^T + b, with W stored as out x inp (PyTorch's Linear).
    func linear(_ x: [Float], _ rows: Int, _ inp: Int, _ out: Int, _ wn: String, _ bn: String) -> [Float] {
        let W = w[wn]!, b = w[bn]!
        var y = [Float](repeating: 0, count: rows * out)
        for r in 0..<rows { y.replaceSubrange(r * out..<(r + 1) * out, with: b) }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(rows), Int32(out), Int32(inp), 1, x, Int32(inp), W,
                    Int32(inp), 1, &y, Int32(out))
        return y
    }

    static func gelu(_ x: inout [Float]) {
        for i in x.indices { x[i] = 0.5 * x[i] * (1 + erff(x[i] * 0.70710678)) }
    }

    func norm(_ x: [Float], _ rows: Int, _ name: String) -> [Float] {
        let d = Self.d, g = w[name + ".weight"]!, b = w[name + ".bias"]!
        var y = x
        for r in 0..<rows {
            var mean: Float = 0, v: Float = 0
            for k in 0..<d { mean += x[r * d + k] }
            mean /= Float(d)
            for k in 0..<d { let e = x[r * d + k] - mean; v += e * e }
            let inv = 1 / (v / Float(d) + 1e-5).squareRoot()
            for k in 0..<d { y[r * d + k] = (x[r * d + k] - mean) * inv * g[k] + b[k] }
        }
        return y
    }

    /// Frame log-probabilities, T x 27, for one swipe (kb/reader.py, Reader.forward).
    public func frames(_ pts: [[Double]]) -> [[Float]] {
        let feats = Self.featurize(pts)
        let T = feats.count, d = Self.d
        var x = [Float]()
        x.reserveCapacity(T * 44)
        for f in feats {
            x += [f[0] / 10, f[1] / 10]
            for trig in [sinf, cosf] { for c in 0..<2 { for q in Self.freqs { x.append(trig(f[c] * q)) } } }
            x += f[2...]
        }
        var h = linear(x, T, 44, d, "inp.0.weight", "inp.0.bias")
        Self.gelu(&h)
        h = linear(h, T, d, d, "inp.2.weight", "inp.2.bias")
        let pos = w["pos"]!
        for i in 0..<T * d { h[i] += pos[i] }
        let H = Self.heads, dh = d / H
        for l in 0..<Self.layers {
            let p = "enc.layers.\(l)."
            let qkv = linear(norm(h, T, p + "norm1"), T, d, 3 * d, p + "self_attn.in_proj_weight", p + "self_attn.in_proj_bias")
            var ctx = [Float](repeating: 0, count: T * d)
            var att = [Float](repeating: 0, count: T)
            for hd in 0..<H {
                for i in 0..<T {
                    var top = -Float.infinity
                    for j in 0..<T {
                        var s: Float = 0
                        for k in 0..<dh { s += qkv[i * 3 * d + hd * dh + k] * qkv[j * 3 * d + d + hd * dh + k] }
                        att[j] = s / Float(dh).squareRoot()
                        top = max(top, att[j])
                    }
                    var sum: Float = 0
                    for j in 0..<T { att[j] = expf(att[j] - top); sum += att[j] }
                    for j in 0..<T {
                        let a = att[j] / sum
                        for k in 0..<dh { ctx[i * d + hd * dh + k] += a * qkv[j * 3 * d + 2 * d + hd * dh + k] }
                    }
                }
            }
            let sa = linear(ctx, T, d, d, p + "self_attn.out_proj.weight", p + "self_attn.out_proj.bias")
            for i in 0..<T * d { h[i] += sa[i] }
            var ff = linear(norm(h, T, p + "norm2"), T, d, 4 * d, p + "linear1.weight", p + "linear1.bias")
            Self.gelu(&ff)
            ff = linear(ff, T, 4 * d, d, p + "linear2.weight", p + "linear2.bias")
            for i in 0..<T * d { h[i] += ff[i] }
        }
        let out = linear(norm(h, T, "norm"), T, d, Self.nClass, "out.weight", "out.bias")
        return (0..<T).map { t in
            let row = Array(out[t * Self.nClass..<(t + 1) * Self.nClass])
            let top = row.max()!
            let lse = top + logf(row.reduce(0) { $0 + expf($1 - top) })
            return row.map { $0 - lse }
        }
    }

    // ---------------------------------------------------------------- the lexicon's scoring
    @inline(__always) static func lse(_ a: Float, _ b: Float) -> Float {
        if a == -.infinity { return b }
        if b == -.infinity { return a }
        let m = max(a, b)
        return m + log1pf(expf(-abs(a - b)))
    }

    /// The CTC log-probability of each key whose first letter is in `firsts`: [(key, score)], for the keys that stay
    /// within `beam` of the best branch. Per node: L, the node's letter came last; B, a blank after it. Keys hold no
    /// doubled letter, so a parent's letter state may always step to its child.
    func score(_ logp: [[Float]], firsts: Set<UInt8>) -> [(key: Int, s: Float)] {
        var active: [Int32] = [0]
        B0[0] = logp[0][0]
        let f0 = first[0]
        for c in f0..<f0 + count[0] where firsts.contains(letter[Int(c)]) {
            L0[Int(c)] = logp[0][Int(letter[Int(c)])]
            active.append(c)
        }
        var cand: [Int32] = []
        for t in 1..<logp.count {
            let lp = logp[t]
            stamp += 1
            cand.removeAll(keepingCapacity: true)
            for n in active {
                if mark[Int(n)] != stamp { mark[Int(n)] = stamp; cand.append(n) }
                let f = first[Int(n)]
                for c in f..<f + count[Int(n)] where mark[Int(c)] != stamp {
                    if n == 0 && !firsts.contains(letter[Int(c)]) { continue }
                    mark[Int(c)] = stamp
                    cand.append(c)
                }
            }
            var best = -Float.infinity
            for n in cand {
                let i = Int(n)
                if i == 0 {
                    B1[0] = lp[0] + B0[0]
                } else {
                    let p = Int(parent[i])
                    B1[i] = lp[0] + Self.lse(B0[i], L0[i])
                    L1[i] = lp[Int(letter[i])] + Self.lse(Self.lse(L0[i], B0[p]), L0[p])
                }
                best = max(best, L1[i], B1[i])
            }
            let floor = best - Self.beam
            for n in active { L0[Int(n)] = -.infinity; B0[Int(n)] = -.infinity }
            active.removeAll(keepingCapacity: true)
            for n in cand {
                let i = Int(n)
                if max(L1[i], B1[i]) >= floor { active.append(n) } else { L1[i] = -.infinity; B1[i] = -.infinity }
            }
            swap(&L0, &L1); swap(&B0, &B1)
        }
        var out: [(Int, Float)] = []
        for n in active {
            let i = Int(n)
            if keyOf[i] >= 0 { out.append((Int(keyOf[i]), Self.lse(L0[i], B0[i]))) }
            L0[i] = -.infinity; B0[i] = -.infinity
        }
        return out
    }

    /// [(word, evidence)] for one swipe, best first, and the reader's own spelling (kb/reader.py, candidates).
    public func candidates(_ pts: [[Double]], top: Int = 50, freqWeight: Double = 0.3, firstLetters: Int = 4) -> SwipeRead {
        let logp = frames(pts)
        var lead = [Float](repeating: -.infinity, count: 27)
        for t in 0..<min(3, logp.count) { for c in 1..<27 { lead[c] = max(lead[c], logp[t][c]) } }
        let firsts = Set((1..<27).sorted { lead[$0] != lead[$1] ? lead[$0] > lead[$1] : $0 < $1 }.prefix(firstLetters).map { UInt8($0) })
        var keys = score(logp, firsts: firsts)
        keys.sort { $0.s + Float(freqWeight) * keyLogf[$0.key] > $1.s + Float(freqWeight) * keyLogf[$1.key] }
        var items: [(w: Int, e: Double, rank: Double)] = []
        for k in keys.prefix(2 * top) {
            for j in Int(keyOff[k.key])..<Int(keyOff[k.key + 1]) {
                let wi = Int(keyWords[j])
                items.append((wi, Double(k.s), Double(k.s) + freqWeight * lex.logf[wi]))
            }
        }
        items.sort { $0.rank > $1.rank }
        var spelled = "", last = 0
        for (i, row) in logp.enumerated() {
            let c = row.indices.max { row[$0] < row[$1] }!
            if c != 0 && (i == 0 || c != last) { spelled.append(Character(UnicodeScalar(UInt8(96 + c)))) }
            last = c
        }
        return (items.prefix(top).map { (lex.words[$0.w], $0.e) }, spelled)
    }
}
