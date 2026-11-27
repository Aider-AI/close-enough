// The training loop of scripts/finetune_judge.py: AdamW (weight decay 0, as torch's), batches of 16 in a shuffled
// order, the held-out loss after each epoch, and the epoch with the lowest held-out loss kept. The layers below the
// LoRA run outside the gradient: they have no trainable weights.
import Foundation
import MLX
import MLXRandom

public struct TrainOptions: Sendable {
    public var lr: Float = 3e-4
    public var batch = 16
    public var epochs = 8
    public var dropout: Float = 0.05
    public var seed: UInt64 = 0
    public var evalBatch = 32
    /// Each batch runs in pieces of this many examples, and their gradients add up: the same gradient, less memory.
    public var micro = 16
    /// Stop after this many epochs in a row with no new lowest held-out loss (nil: run all the epochs, as
    /// finetune_judge.py does). The kept epoch is the same unless the loss falls again later.
    public var patience: Int? = nil
    public init() {}
}

public struct EpochResult: Codable, Sendable {
    public let epoch: Int
    public let train: Double
    public let heldOut: Double
    public let seconds: Double
}

public struct TrainResult {
    public var params: [MLXArray]
    public var baseHeldOut: Double
    public var epochs: [EpochResult] = []
    public var firstBatches: [Double] = []
    public var keptEpoch = 0
    public var stopped = false  // `stop` said to stop: the result is the best epoch so far
}

struct Batch {
    let ids: MLXArray  // [B, T], right-padded with 0: the causal mask keeps the padding out of the real positions
    let at: MLXArray  // flat positions (b * T + p) that predict a send token
    let targets: MLXArray
    let tokens: Int
}

func makeBatch(_ ex: [Example]) -> Batch {
    let T = ex.map { $0.ids.count }.max()!
    var ids = [Int32](repeating: 0, count: ex.count * T)
    var at: [Int32] = [], tg: [Int32] = []
    for (b, e) in ex.enumerated() {
        for (j, t) in e.ids.enumerated() { ids[b * T + j] = t }
        for p in (e.prompt - 1)..<(e.ids.count - 1) {
            at.append(Int32(b * T + p))
            tg.append(e.ids[p + 1])
        }
    }
    return Batch(ids: MLXArray(ids, [ex.count, T]), at: MLXArray(at), targets: MLXArray(tg), tokens: tg.count)
}

/// A seeded generator for the order of the examples (SplitMix64).
public struct SplitMix: RandomNumberGenerator {
    var s: UInt64
    public init(seed: UInt64) { s = seed }
    public mutating func next() -> UInt64 {
        s &+= 0x9E37_79B9_7F4A_7C15
        var z = s
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

public final class Trainer {
    public let judge: Judge
    public let lora: LoRASet
    public let opt: TrainOptions
    var first: Int { lora.layers.min()! }

    public init(judge: Judge, lora: LoRASet, opt: TrainOptions) {
        self.judge = judge
        self.lora = lora
        self.opt = opt
    }

    /// Nats per send token over `ex`, with no dropout.
    public func loss(_ ex: [Example], _ params: [MLXArray]) -> Double {
        var tot = 0.0, n = 0
        for k in stride(from: 0, to: ex.count, by: opt.evalBatch) {
            let b = makeBatch(Array(ex[k..<min(k + opt.evalBatch, ex.count)]))
            let h = judge.bottom(b.ids, upTo: first)
            let s = judge.topLoss(h, from: first, lora: lora, params: params, at: b.at, targets: b.targets, drop: 0)
            tot += Double(s.item(Float.self))
            n += b.tokens
        }
        return tot / Double(n)
    }

    /// Trains from `start`. `orders`: the order of `train` in each epoch (else a seeded shuffle). `log` gets one
    /// line per epoch. `stop` is asked before each batch; true ends the training with the best epoch so far.
    public func train(_ train: [Example], heldOut: [Example], start: [MLXArray], orders: [[Int]]? = nil,
                      stop: (() -> Bool)? = nil, log: (String) -> Void = { print($0) }) -> TrainResult {
        MLXRandom.seed(opt.seed)
        var rng = SplitMix(seed: opt.seed)
        var p = start
        var m = p.map { MLXArray.zeros(like: $0) }, v = p.map { MLXArray.zeros(like: $0) }
        let b1: Float = 0.9, b2: Float = 0.999, eps: Float = 1e-8
        var step = 0
        var res = TrainResult(params: p, baseHeldOut: loss(heldOut, p))
        var best = (res.baseHeldOut, 0, p)
        log(String(format: "epoch 0: held-out loss %.5f", res.baseHeldOut))
        let lora = self.lora, judge = self.judge, first = self.first, drop = opt.dropout
        epochs: for ep in 1...opt.epochs {
            if let pa = opt.patience, ep - best.1 > pa { break }
            let t0 = Date()
            var order: [Int]
            if let o = orders, ep - 1 < o.count { order = o[ep - 1] } else { order = Array(train.indices).shuffled(using: &rng) }
            var tl = 0.0, tn = 0
            for k in stride(from: 0, to: order.count, by: opt.batch) {
                if stop?() == true {
                    res.stopped = true
                    break epochs
                }
                let idx = Array(order[k..<min(k + opt.batch, order.count)])
                let pieces = stride(from: 0, to: idx.count, by: opt.micro).map {
                    makeBatch(idx[$0..<min($0 + opt.micro, idx.count)].map { train[$0] })
                }
                let n = Float(pieces.map(\.tokens).reduce(0, +))  // the batch's mean, as torch's loss
                var g: [MLXArray] = []
                var lsum = MLXArray(Float(0))
                for b in pieces {
                    let h = judge.bottom(b.ids, upTo: first)
                    eval(h)
                    let f: ([MLXArray]) -> [MLXArray] = { q in
                        [judge.topLoss(h, from: first, lora: lora, params: q, at: b.at, targets: b.targets, drop: drop) / n]
                    }
                    let (val, gb) = valueAndGrad(f, argumentNumbers: Array(0..<p.count))(p)
                    g = g.isEmpty ? gb : zip(g, gb).map { $0 + $1 }
                    lsum = lsum + val[0]
                    eval(g + [lsum])
                }
                let val = [lsum]
                step += 1
                let c1 = 1 - pow(b1, Float(step)), c2 = 1 - pow(b2, Float(step))
                for i in p.indices {  // torch.optim.AdamW with weight_decay 0
                    m[i] = b1 * m[i] + (1 - b1) * g[i]
                    v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i]
                    p[i] = p[i] - (opt.lr / c1) * m[i] / (sqrt(v[i]) / c2.squareRoot() + eps)
                }
                eval(p + m + v)
                let l = Double(val[0].item(Float.self))
                if res.firstBatches.count < 5 { res.firstBatches.append(l) }
                tl += l
                tn += 1
            }
            let ho = loss(heldOut, p)
            let r = EpochResult(epoch: ep, train: tl / Double(tn), heldOut: ho, seconds: Date().timeIntervalSince(t0))
            res.epochs.append(r)
            log(String(format: "epoch %d: train loss %.5f, held-out loss %.5f (%.1f s; peak memory %.0f MB)", ep, r.train,
                       ho, r.seconds, Double(Memory.peakMemory) / 1e6))
            if ho < best.0 { best = (ho, ep, p) }
        }
        res.params = best.2
        res.keptEpoch = best.1
        return res
    }
}
