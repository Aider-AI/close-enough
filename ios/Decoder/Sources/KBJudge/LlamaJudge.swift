#if canImport(CJudge)
import CJudge  // the Mac checks; the keyboard gets ios/Judge/llama_judge.h through its bridging header
#endif
import Foundation
import KBDecoder

/// The judge on llama.cpp (kb/judge_llama.py): a row is a llama.cpp sequence in one cache, and a child row shares
/// its parent's cells. Python keeps a whole row of log-probabilities per judge row (196 KB). Here a row keeps its
/// compact state (616 bytes; ios/Judge/llama_judge.h), from which llama.cpp's log-probabilities come back exactly.
public final class LlamaJudge: Judge {
    public struct Failure: Error { public let what: String }

    let h: OpaquePointer
    let rows: Int, maxTokens: Int
    let sb: Int  // bytes of a row's state
    var states: [UInt8]
    var length: [Int]
    var freeRows: [Int] = []
    public var promptText: String?
    var promptLen = 0
    public private(set) var epoch = 0
    public private(set) var passes = 0
    public private(set) var tokensFed = 0
    public private(set) var runMs = 0.0  // time inside llama.cpp, in all
    public private(set) var fulls = 0  // how often the cache or the rows were full
    public var promptTokens: Int { promptLen }
    public var liveRows: Int { rows - 1 - freeRows.count }
    var cache: [String: [Int32]] = [:]

    /// `pool`: keep one thread pool with this polling level (the phone's fast setup), or nil for llama.cpp's own.
    /// `lora`: a LoRA adapter (GGUF) that llama.cpp applies at `loraScale` on top of the judge's weights: the user's
    /// own judge beside the shared one.
    public init(gguf: String, nCtx: Int32 = 16384, rows: Int = 1024, nBatch: Int32 = 512, threads: Int32 = 8,
                maxTokens: Int = 128, pool: Int32? = nil, lora: String? = nil, loraScale: Float = 0.5) throws {
        guard let j = lj_open(gguf, nCtx, Int32(rows), nBatch, 1, threads) else { throw Failure(what: "llama.cpp could not open \(gguf)") }
        if let lora, lj_set_lora(j, lora, loraScale) != 0 {
            lj_close(j)
            throw Failure(what: "llama.cpp could not apply the adapter \(lora)")
        }
        sb = Int(lj_state_bytes(j))
        guard sb > 0 else {
            lj_close(j)
            throw Failure(what: "the judge's output weights are not Q8_0")
        }
        if let pool, lj_keep_pool(j, threads, pool) != 0 {
            lj_close(j)
            throw Failure(what: "no thread pool")
        }
        h = j
        self.rows = rows; self.maxTokens = maxTokens
        states = [UInt8](repeating: 0, count: rows * sb)
        length = [Int](repeating: 0, count: rows)
    }

    deinit { lj_close(h) }

    /// The turns that a judge thread spins at a barrier before it yields its core (scripts/build_llama.sh). For all
    /// judges in the process. Int32.max gives llama.cpp's own barrier, which spins only.
    public static func setBarrierSpins(_ n: Int32) { lj_set_barrier_spins(n) }
    public static var barrierSpins: Int32 { lj_barrier_spins() }

    func ids(_ text: String) -> [Int32] {
        var out = [Int32](repeating: 0, count: text.utf8.count + 8)
        let n = lj_tokenize(h, text, Int32(text.utf8.count), &out, Int32(out.count))
        return Array(out.prefix(Int(max(n, 0))))
    }

    /// Feeds tokens. `ask[i]`: the token whose log-probability after token i is wanted, or -1. `keep[i]`: the row that
    /// takes token i's state, or -1. Returns the asked log-probabilities, in token order.
    func run(_ tok: [Int32], _ seq: [Int32], _ pos: [Int32], ask: [Int32], keep: [Int]) throws -> [Float] {
        var logp = [Float](repeating: 0, count: tok.count)
        let kept = keep.filter { $0 >= 0 }
        var buf = [UInt8](repeating: 0, count: max(1, kept.count * sb))
        let t0 = DispatchTime.now().uptimeNanoseconds
        let rc = lj_feed(h, Int32(tok.count), tok, seq, pos, ask, &logp, keep.map { $0 >= 0 ? 1 : 0 }, &buf)
        runMs += Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
        tokensFed += tok.count
        if rc == 1 { fulls += 1; throw JudgeFull() }
        if rc != 0 { throw Failure(what: "llama.cpp failed: \(rc)") }
        for (k, r) in kept.enumerated() { states.replaceSubrange(r * sb..<(r + 1) * sb, with: buf[k * sb..<(k + 1) * sb]) }
        return logp
    }

    public func setPrompt(_ text: String) throws {
        if text == promptText { return }
        let ids = self.ids(text)
        guard !ids.isEmpty else { throw Failure(what: "an empty prompt") }
        lj_clear(h)
        let n = ids.count
        var keep = [Int](repeating: -1, count: n)
        keep[n - 1] = 0
        _ = try run(ids, [Int32](repeating: 0, count: n), (0..<n).map { Int32($0) }, ask: [Int32](repeating: -1, count: n), keep: keep)
        promptText = text; promptLen = n
        for i in length.indices { length[i] = 0 }
        freeRows = Array(stride(from: rows - 1, to: 0, by: -1))
        epoch += 1
    }

    /// The judge's speed with nothing else going on: ms per token for passes of `n` tokens on one row, the best of
    /// `tries`. It leaves the pool empty and with no prompt.
    public func bench(n: Int = 32, tries: Int = 3) -> Double {
        var best = Double.infinity
        guard (try? setPrompt("Text typed on a phone.\n\nme:")) != nil else { return -1 }
        let seq = (0..<n).map { Int32(1000 + 37 * $0) }
        for _ in 0..<tries {
            let t0 = DispatchTime.now().uptimeNanoseconds
            guard let got = try? feed(parents: [0], seqs: [seq]) else { return -1 }
            best = min(best, Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6 / Double(n))
            release(got.rows)
        }
        promptText = nil
        return best
    }

    public func tokens(_ chunk: String) -> [Int32] {
        if let hit = cache[chunk] { return hit }
        let v = ids(chunk)
        cache[chunk] = v
        return v
    }

    public func nextLogp(rows r: [Int], toks: [Int32]) -> [Float] {
        states.withUnsafeBufferPointer { st in zip(r, toks).map { lj_state_logp(h, st.baseAddress! + $0 * sb, $1) } }
    }

    public func release(_ rs: [Int]) {
        for r in rs where r != 0 {
            lj_seq_rm(h, Int32(r))
            freeRows.append(r)
        }
    }

    public func room(_ row: Int) -> Int { maxTokens - length[row] }

    public func feed(parents: [Int], seqs: [[Int32]]) throws -> (rows: [Int], later: [[Float]]) {
        let n = parents.count
        if n > freeRows.count { fulls += 1; throw JudgeFull() }
        for (p, x) in zip(parents, seqs) where length[p] + x.count > maxTokens { throw Failure(what: "message too long for the judge pool") }
        var children: [Int] = []
        for _ in 0..<n { children.append(freeRows.removeLast()) }
        for (p, c) in zip(parents, children) { lj_seq_cp(h, Int32(p), Int32(c)) }
        var tok: [Int32] = [], seq: [Int32] = [], pos: [Int32] = [], ask: [Int32] = [], keep: [Int] = []
        for (i, x) in seqs.enumerated() {
            for (j, t) in x.enumerated() {
                tok.append(t); seq.append(Int32(children[i])); pos.append(Int32(promptLen + length[parents[i]] + j))
                ask.append(j < x.count - 1 ? x[j + 1] : -1)
                keep.append(j == x.count - 1 ? children[i] : -1)
            }
        }
        let out: [Float]
        do {
            out = try run(tok, seq, pos, ask: ask, keep: keep)
        } catch {
            for c in children { lj_seq_rm(h, Int32(c)) }
            freeRows.append(contentsOf: children.reversed())
            throw error
        }
        var later: [[Float]] = []
        var k = 0
        for (i, x) in seqs.enumerated() {
            later.append(Array(out[k..<k + x.count - 1]))
            k += x.count
            length[children[i]] = length[parents[i]] + x.count
        }
        passes += 1
        return (children, later)
    }
}
