// Writes the LoRA as llama.cpp's adapter file (GGUF v3, f16), as llama.cpp's convert_lora_to_gguf.py writes it for
// a Llama: the same tensor names, shapes, order and metadata that llama.cpp reads. The converter permutes the rows
// of B for q and k (LlamaModel.permute: the rotary layout of llama.cpp), so this does too.
import Foundation
import MLX

let ggufNames = ["q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output",
                 "gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"]
let hfPart = ["q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
              "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"]

/// transformers' rows for q or k, in llama.cpp's order (convert_hf_to_gguf.LlamaModel.permute).
func permute(_ w: MLXArray, heads: Int) -> MLXArray {
    let o = w.dim(0), r = w.dim(1)
    return w.reshaped([heads, 2, o / heads / 2, r]).swappedAxes(1, 2).reshaped([o, r])
}

public func writeLoRAGGUF(_ params: [MLXArray], lora: LoRASet, cfg: Config, name: String, to url: URL) throws {
    // The converter's order: the PEFT tensor names, sorted as strings.
    var items: [(peft: String, gguf: String, array: MLXArray)] = []
    for l in lora.layers {
        for m in loraModules {
            let j = lora.index(layer: l, module: m)
            var b = params[j + 1]
            if m == "q_proj" { b = permute(b, heads: cfg.heads) }
            if m == "k_proj" { b = permute(b, heads: cfg.kvHeads) }
            let stem = "base_model.model.model.layers.\(l).\(hfPart[m]!).\(m)"
            let g = "blk.\(l).\(ggufNames[m]!).weight"
            items.append((stem + ".lora_A.weight", g + ".lora_a", params[j]))
            items.append((stem + ".lora_B.weight", g + ".lora_b", b))
        }
    }
    items.sort { $0.peft < $1.peft }

    var out = Data()
    func u32(_ x: UInt32) { withUnsafeBytes(of: x.littleEndian) { out.append(contentsOf: $0) } }
    func u64(_ x: UInt64) { withUnsafeBytes(of: x.littleEndian) { out.append(contentsOf: $0) } }
    func str(_ s: String) { let d = Data(s.utf8); u64(UInt64(d.count)); out.append(d) }
    func kvString(_ k: String, _ v: String) { str(k); u32(8); str(v) }
    let align = 32
    out.append(Data("GGUF".utf8))
    u32(3)
    u64(UInt64(items.count))
    u64(6)
    kvString("general.architecture", "llama")
    kvString("general.type", "adapter")
    kvString("adapter.type", "lora")
    kvString("general.name", name)
    str("adapter.lora.alpha"); u32(6); withUnsafeBytes(of: lora.alpha.bitPattern.littleEndian) { out.append(contentsOf: $0) }
    str("general.quantization_version"); u32(4); u32(2)
    var offset = 0
    var blobs: [Data] = []
    for it in items {
        let a = it.array.asType(.float16)
        let rows = a.dim(0), cols = a.dim(1)
        str(it.gguf)
        u32(2)
        u64(UInt64(cols))  // ggml's order: the fastest-moving dimension first
        u64(UInt64(rows))
        u32(1)  // GGML_TYPE_F16
        u64(UInt64(offset))
        let d = a.asArray(Float16.self).withUnsafeBufferPointer { Data(buffer: $0) }
        blobs.append(d)
        offset += (d.count + align - 1) / align * align
    }
    func pad() { let r = out.count % align; if r != 0 { out.append(Data(count: align - r)) } }
    pad()
    for d in blobs {
        out.append(d)
        pad()
    }
    try out.write(to: url)
}

/// The LoRA in PEFT's format (adapter_model.safetensors and adapter_config.json), as scripts/finetune_judge.py
/// writes it: the input of llama.cpp's convert_lora_to_gguf.py, for the check of writeLoRAGGUF.
public func writePEFT(_ params: [MLXArray], lora: LoRASet, base: String, to dir: URL) throws {
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    var d: [String: MLXArray] = [:]
    for l in lora.layers {
        for m in loraModules {
            let j = lora.index(layer: l, module: m)
            let stem = "base_model.model.model.layers.\(l).\(hfPart[m]!).\(m)"
            d[stem + ".lora_A.weight"] = params[j]
            d[stem + ".lora_B.weight"] = params[j + 1]
        }
    }
    try save(arrays: d, url: dir.appendingPathComponent("adapter_model.safetensors"))
    let cfg: [String: Any] = [
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": lora.rank, "lora_alpha": lora.alpha, "lora_dropout": 0.05,
        "bias": "none", "fan_in_fan_out": false, "base_model_name_or_path": base, "target_modules": loraModules,
    ]
    try JSONSerialization.data(withJSONObject: cfg, options: [.prettyPrinted, .sortedKeys])
        .write(to: dir.appendingPathComponent("adapter_config.json"))
}
