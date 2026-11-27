#if KB_DEV
import Foundation

/// A test from the Mac: `devicectl device process launch ... -- --contend` times the keyboard's judge setup (6 threads,
/// one pool that polls, 32 tokens to a call) while other threads keep cores busy. It runs each case with llama.cpp's
/// own barrier, which spins only, and with the barrier that yields (scripts/build_llama.sh). A screen recording
/// made the keyboard's judge 30 to 400 times slower. The lines go to Documents/contend.txt.
enum Contend {
    final class Flag: @unchecked Sendable { var stop = false }

    static func start() {
        let t = Thread { run() }
        t.qualityOfService = .userInteractive
        t.stackSize = 4 << 20
        t.start()
    }

    private static func run() {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)  // the judge's pool takes this thread's QoS
        let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("contend.txt")
        var text = ""
        func say(_ s: String) {
            text += s + "\n"
            try? text.write(to: url, atomically: true, encoding: .utf8)
        }
        let info = ProcessInfo.processInfo
        say("start \(Date()), cores \(info.activeProcessorCount), thermal \(info.thermalState.rawValue), low power \(info.isLowPowerModeEnabled)")
        guard let keys = Bundle.main.builtInPlugInsURL.flatMap({ Bundle(url: $0.appendingPathComponent("KeyboardLabKeys.appex")) }),
              let gguf = keys.path(forResource: "judge", ofType: "gguf") else { return say("failed: no judge.gguf") }
        let spins0 = LlamaJudge.barrierSpins  // the build's own limit, put back at the end
        say("the build's barrier spins: \(spins0)")
        do {
            let judge = try LlamaJudge(gguf: gguf, nCtx: 2048, rows: 1024, nBatch: 32, threads: 6, pool: 50)
            // Two rounds, the cases interleaved, each after 3 calls that are not timed: the chip's clock rises with
            // work, so the first case of a run would read slow.
            for round in 1...2 {
              for busy in [0, 1, 2] {
                for spins in [Int32.max, 1000, 10_000, 100_000] {
                    LlamaJudge.setBarrierSpins(spins)
                    let flag = Flag()
                    for _ in 0..<busy {
                        let t = Thread { while !flag.stop { _ = DispatchTime.now() } }
                        t.qualityOfService = .userInteractive
                        t.start()
                    }
                    Thread.sleep(forTimeInterval: 0.2)
                    var ms: [Double] = []
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    for _ in 0..<3 where DispatchTime.now().uptimeNanoseconds - t0 < 3_000_000_000 { _ = judge.bench(n: 32, tries: 1) }
                    while ms.isEmpty || (ms.count < 20 && DispatchTime.now().uptimeNanoseconds - t0 < 10_000_000_000) {
                        ms.append(judge.bench(n: 32, tries: 1))
                    }
                    flag.stop = true
                    Thread.sleep(forTimeInterval: 0.2)
                    let s = ms.sorted()
                    say(String(format: "round %d, spins %@, busy %d: %d calls of 32 tokens, ms per token p50 %.2f, p90 %.2f, max %.2f, thermal %d",
                               round, spins == Int32.max ? "llama.cpp" : "\(spins)", busy, s.count, s[s.count / 2],
                               s[min(s.count - 1, s.count * 9 / 10)], s.last!, info.thermalState.rawValue))
                }
              }
            }
        } catch {
            say("failed: \(error)")
        }
        LlamaJudge.setBarrierSpins(spins0)
        say("done \(Date())")
    }
}
#endif
