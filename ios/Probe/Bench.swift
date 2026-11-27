import Foundation

/// A timing of the judge on the phone, started from the Mac with no typing:
///   xcrun devicectl device process launch --console --device <UDID> <bundle id> -kbbench
/// The app runs the judge (ios/Judge/llama_judge.c) in a few setups and prints one line for each. It tells a slow
/// setup from a keyboard that is busy: the judge once took 5.7 ms per token in the keyboard and 1.2 ms in probe v4.
/// This file is in no build. It is a benchmark of the judge on the phone, kept for reference.
enum Bench {
    struct Setup { let name: String; let states: Int32, nCtx: Int32, nSeq: Int32, threads: Int32; let pool: Bool }

    static func run() {
        let done = DispatchSemaphore(value: 0)
        let t = Thread {
            body()
            done.signal()
        }
        t.qualityOfService = .userInteractive
        t.stackSize = 4 << 20
        t.start()
        done.wait()
    }

    static func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }

    static func body() {
        guard let gguf = Bundle.main.path(forResource: "judge-probe", ofType: "gguf") else { return print("BENCH no judge file") }
        let setups = [
            Setup(name: "as probe v4: no states, 768 cells, 414 rows, 6 threads, pool", states: 0, nCtx: 768, nSeq: 414, threads: 6, pool: true),
            Setup(name: "with states, 768 cells, 414 rows, 6 threads, pool", states: 1, nCtx: 768, nSeq: 414, threads: 6, pool: true),
            Setup(name: "no states, 2048 cells, 1024 rows, 6 threads, pool", states: 0, nCtx: 2048, nSeq: 1024, threads: 6, pool: true),
            Setup(name: "as the keyboard: states, 2048 cells, 1024 rows, 6 threads, pool", states: 1, nCtx: 2048, nSeq: 1024, threads: 6, pool: true),
            Setup(name: "as the keyboard, no pool", states: 1, nCtx: 2048, nSeq: 1024, threads: 6, pool: false),
            Setup(name: "as the keyboard, 4 threads", states: 1, nCtx: 2048, nSeq: 1024, threads: 4, pool: true),
            Setup(name: "as the keyboard, 2 threads", states: 1, nCtx: 2048, nSeq: 1024, threads: 2, pool: true),
        ]
        print("BENCH start, thermal \(ProcessInfo.processInfo.thermalState.rawValue), low power \(ProcessInfo.processInfo.isLowPowerModeEnabled)")
        for su in setups {
            guard let j = lj_open2(gguf, su.nCtx, su.nSeq, 32, 1, su.threads, su.states) else { print("BENCH \(su.name): no judge"); continue }
            if su.pool { _ = lj_keep_pool(j, su.threads, 50) }
            let nv = Int(lj_n_vocab(j))
            var out = [Float](repeating: 0, count: 32 * nv)
            func pass(_ seq: Int32, _ n: Int, from: Int) -> Double {
                let tok = (0..<n).map { Int32(1000 + 37 * $0) }
                let t0 = now()
                _ = lj_decode(j, Int32(n), tok, [Int32](repeating: seq, count: n), (0..<n).map { Int32(from + $0) },
                              [Int8](repeating: 1, count: n), &out)
                return now() - t0
            }
            _ = pass(0, 16, from: 0)  // the prompt
            func row(_ r: Int32, _ n: Int) -> Double {
                lj_seq_cp(j, 0, r)
                let ms = pass(r, n, from: 16)
                lj_seq_rm(j, r)
                return ms
            }
            _ = row(1, 32)
            let big = (0..<6).map { _ in row(1, 32) / 32 }.sorted()
            let small = (0..<10).map { _ in row(1, 2) }.sorted()
            var idle: [Double] = []
            for _ in 0..<8 {
                usleep(150_000)  // as between two touches: the chip may slow down
                idle.append(row(1, 2))
            }
            idle.sort()
            print(String(format: "BENCH %@: 32 tokens %.2f ms/token (best %.2f); 2 tokens %.1f ms; 2 tokens after 150 ms idle %.1f ms",
                         su.name, big[3], big[0], small[5], idle[4]))
            lj_close(j)
        }
        print("BENCH end, thermal \(ProcessInfo.processInfo.thermalState.rawValue)")
    }
}
