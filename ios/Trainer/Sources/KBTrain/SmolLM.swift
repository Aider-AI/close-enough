// SmolLM2-135M (a Llama) in MLX, with a LoRA on the linear layers of some layers: the forward pass of
// transformers' LlamaForCausalLM, and the loss of scripts/finetune_judge.py (the mean cross-entropy of the send's
// tokens). The LoRA is finetune_judge.LoRA: y = W x + (alpha / r) * B A drop(x), with B = 0 at the start.
import Foundation
import MLX
import MLXRandom

public struct Config: Sendable {
    public var hidden = 576, inter = 1536, layers = 30, heads = 9, kvHeads = 3, headDim = 64
    public var ropeBase: Float = 100000, eps: Float = 1e-5
    public init() {}
}

/// The linear layers that get a LoRA, as in finetune_judge.TARGETS. The order of the parameter list.
public let loraModules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

struct Layer {
    let inNorm, postNorm: MLXArray
    let w: [String: MLXArray]  // [out, in], as in the safetensors file
}

/// One training or held-out example: the token ids of the prompt and the send, and the prompt's length.
public struct Example: Sendable {
    public let ids: [Int32]
    public let prompt: Int
    public init(ids: [Int32], prompt: Int) { self.ids = ids; self.prompt = prompt }
    public var tokens: Int { ids.count - prompt }  // the send's tokens: the loss is on these
}

public final class Judge {
    public let cfg: Config
    let embed: MLXArray  // [vocab, hidden]; the output layer too (tied)
    let norm: MLXArray
    let layers: [Layer]
    /// Use MLX's fused attention (MLXFast.scaledDotProductAttention) instead of the explicit softmax.
    public var fused = false

    /// Reads `model.safetensors` of a transformers model directory, as `dtype`.
    public init(dir: URL, dtype: DType = .float32, cfg: Config = Config()) throws {
        let w = try loadArrays(url: dir.appendingPathComponent("model.safetensors"))
        func g(_ k: String) throws -> MLXArray {
            guard let x = w[k] else { throw TrainError.missing(k) }
            return x.asType(dtype)
        }
        self.cfg = cfg
        embed = try g("model.embed_tokens.weight")
        norm = try g("model.norm.weight")
        layers = try (0..<cfg.layers).map { i in
            let p = "model.layers.\(i)."
            var d: [String: MLXArray] = [:]
            for n in ["q_proj", "k_proj", "v_proj", "o_proj"] { d[n] = try g(p + "self_attn.\(n).weight") }
            for n in ["gate_proj", "up_proj", "down_proj"] { d[n] = try g(p + "mlp.\(n).weight") }
            return Layer(inNorm: try g(p + "input_layernorm.weight"), postNorm: try g(p + "post_attention_layernorm.weight"),
                         w: d)
        }
        eval(embed, norm)
        for l in layers { eval(Array(l.w.values) + [l.inNorm, l.postNorm]) }
    }

    /// The (out, in) shape of a linear layer's weight.
    public func shape(_ name: String) -> (Int, Int) {
        let s = layers[0].w[name]!.shape
        return (s[0], s[1])
    }

    static func causalMask(_ t: Int) -> MLXArray {
        var m = [Float](repeating: 0, count: t * t)
        for i in 0..<t { for j in (i + 1)..<max(i + 1, t) { m[i * t + j] = -1e9 } }
        return MLXArray(m, [t, t])
    }

    /// Layer `i` on h [B, T, hidden]. `lora` gives the (A, B) pair of a module, or nil. `drop` is the dropout's p.
    func layer(_ i: Int, _ h: MLXArray, mask: MLXArray, lora: [String: (MLXArray, MLXArray)], k: Float,
               drop: Float) -> MLXArray {
        let L = layers[i], c = cfg
        let B = h.dim(0), T = h.dim(1)
        func lin(_ x: MLXArray, _ n: String) -> MLXArray {
            var y = x.matmul(L.w[n]!.T)
            if let (a, b) = lora[n] {
                var xd = x
                if drop > 0 {  // each module has its own dropout, as each torch LoRA module does
                    xd = x * MLXRandom.bernoulli(1 - drop, x.shape).asType(x.dtype) / (1 - drop)
                }
                y = y + xd.matmul(a.T).matmul(b.T) * k
            }
            return y
        }
        var x = MLXFast.rmsNorm(h, weight: L.inNorm, eps: c.eps)
        var q = lin(x, "q_proj").reshaped([B, T, c.heads, c.headDim]).transposed(0, 2, 1, 3)
        var kk = lin(x, "k_proj").reshaped([B, T, c.kvHeads, c.headDim]).transposed(0, 2, 1, 3)
        let v = lin(x, "v_proj").reshaped([B, T, c.kvHeads, c.headDim]).transposed(0, 2, 1, 3)
        q = MLXFast.RoPE(q, dimensions: c.headDim, traditional: false, base: c.ropeBase, scale: 1, offset: 0)
        kk = MLXFast.RoPE(kk, dimensions: c.headDim, traditional: false, base: c.ropeBase, scale: 1, offset: 0)
        // Grouped-query attention: query head j uses key head j / (heads / kvHeads), as transformers' repeat_kv.
        let scale = 1 / Float(c.headDim).squareRoot()
        let o: MLXArray
        if fused {  // MLX's kernel, which does not keep the [T, T] scores
            o = MLXFast.scaledDotProductAttention(queries: q, keys: kk, values: v, scale: scale, mask: .causal)
                .transposed(0, 2, 1, 3).reshaped([B, T, c.heads * c.headDim])
        } else {
            let rep = c.heads / c.kvHeads
            let qg = q.reshaped([B, c.kvHeads, rep, T, c.headDim])
            let s = qg.matmul(kk.expandedDimensions(axis: 2).transposed(0, 1, 2, 4, 3)) * scale
            let p = softmax(s + mask, axis: -1)
            o = p.matmul(v.expandedDimensions(axis: 2)).reshaped([B, c.heads, T, c.headDim]).transposed(0, 2, 1, 3)
                .reshaped([B, T, c.heads * c.headDim])
        }
        var h2 = h + lin(o, "o_proj")
        x = MLXFast.rmsNorm(h2, weight: L.postNorm, eps: c.eps)
        let gt = lin(x, "gate_proj")
        h2 = h2 + lin(gt * sigmoid(gt) * lin(x, "up_proj"), "down_proj")
        return h2
    }

    /// Layers 0 ..< upTo, with no LoRA, on token ids [B, T].
    public func bottom(_ ids: MLXArray, upTo: Int) -> MLXArray {
        var h = embed.take(ids, axis: 0)
        let mask = Self.causalMask(ids.dim(1))
        for i in 0..<upTo { h = layer(i, h, mask: mask, lora: [:], k: 0, drop: 0) }
        return h
    }

    /// Layers from..<layers with the LoRA, the last norm, and the log-loss of the tokens at `targets`, predicted at
    /// the flat positions `at` of h [B, T]: (the sum of the nats, as a 0-d array).
    public func topLoss(_ h0: MLXArray, from: Int, lora: LoRASet, params: [MLXArray], at: MLXArray, targets: MLXArray,
                        drop: Float) -> MLXArray {
        var h = h0
        let mask = Self.causalMask(h.dim(1))
        for i in from..<cfg.layers {
            h = layer(i, h, mask: mask, lora: lora.pairs(layer: i, params), k: lora.k, drop: drop)
        }
        h = MLXFast.rmsNorm(h, weight: norm, eps: cfg.eps)
        let sel = h.reshaped([-1, cfg.hidden]).take(at, axis: 0)
        let logits = sel.matmul(embed.T).asType(.float32)
        let pick = takeAlong(logits, targets.reshaped([-1, 1]), axis: -1).squeezed(axis: -1)
        return (logits.logSumExp(axis: -1) - pick).sum()
    }
}

/// The LoRA's layout in the flat parameter list: for each layer in `layers`, for each name in `loraModules`, A [r,
/// in] then B [out, r].
public struct LoRASet: Sendable {
    public let layers: [Int]
    public let rank: Int
    public let alpha: Float
    public var k: Float { alpha / Float(rank) }
    public init(layers: [Int], rank: Int, alpha: Float) { self.layers = layers; self.rank = rank; self.alpha = alpha }

    public func index(layer: Int, module: String) -> Int {
        2 * (layers.firstIndex(of: layer)! * loraModules.count + loraModules.firstIndex(of: module)!)
    }

    func pairs(layer: Int, _ p: [MLXArray]) -> [String: (MLXArray, MLXArray)] {
        guard layers.contains(layer) else { return [:] }
        var d: [String: (MLXArray, MLXArray)] = [:]
        for m in loraModules { let j = index(layer: layer, module: m); d[m] = (p[j], p[j + 1]) }
        return d
    }

    /// A from `initA` ("<layer>.<module>", as scripts/mlx_reference.py writes) or N(0, 1) / sqrt(in); B = 0.
    public func start(_ judge: Judge, initA: [String: MLXArray]?) throws -> [MLXArray] {
        var out: [MLXArray] = []
        for l in layers {
            for m in loraModules {
                let (o, i) = judge.shape(m)
                if let ia = initA {
                    guard let a = ia["\(l).\(m)"] else { throw TrainError.missing("\(l).\(m)") }
                    out.append(a.asType(.float32))
                } else {
                    out.append(MLXRandom.normal([rank, i]) / Float(i).squareRoot())
                }
                out.append(MLXArray.zeros([o, rank]))
            }
        }
        eval(out)
        return out
    }
}

public enum TrainError: Error, CustomStringConvertible {
    case missing(String)
    case bad(String)
    public var description: String {
        switch self {
        case .missing(let k): return "missing tensor \(k)"
        case .bad(let s): return s
        }
    }
}
