import Foundation
import KBDecoder

/// The decoder on the phone: the Swift port of kb/decoder.py (ios/Decoder) with the judge on llama.cpp
/// (ios/Judge), behind the same call as the server's (Client.decode). It runs on one thread of its own.
/// Both builds decode here only: no build asks a server to decode.
final class LocalDecoder: @unchecked Sendable {
    static let shared = LocalDecoder()

    struct Failure: Error { let what: String }
    /// A decode that the keyboard stopped (stopExact), with the numbers for the typing log (Debug build only).
    struct Stopped: Error { let extra: [String: Any] }
    struct Body: Decodable {
        let session: String?
        let events: [Touch]
        let before: String?
        let after: String?  // an edit's (KBDecoder.Edits)
        let deleted: String?
        let final: Bool?
    }

    let worker = Worker()
    private var decoder: TouchDecoder?, judge: LlamaJudge?
    var reader: Reader?
    private var loadMs = 0.0, benchMs = 0.0
    private var failure: String?
    private var reads: [String: SwipeRead] = [:]
    private let stopLock = NSLock()
    private var stopGen = 0  // stopExact raises it; a stoppable decode stops when it has risen since the decode was asked

    /// Loads the models, if they are not loaded: about 0.3 s. Call it when the keyboard appears.
    func preload() {
        worker.submit { _ = self.loaded() }
    }

    func loaded() -> TouchDecoder? {
        if decoder != nil || failure != nil { return decoder }
        let b = Bundle.main
        guard let lexURL = b.url(forResource: "lexicon", withExtension: "bin"),
              let readerURL = b.url(forResource: "reader", withExtension: "bin"),
              let formsURL = b.url(forResource: "case_forms", withExtension: "tsv"),
              let layoutURL = b.url(forResource: "layout", withExtension: "json"),
              let gguf = b.path(forResource: "judge", ofType: "gguf")
        else {
            failure = "the build lacks a decoder file"
            return nil
        }
        let t0 = DispatchTime.now().uptimeNanoseconds
        do {
            let lex = try Lexicon(url: lexURL)
            // The trie of skeletons, for words spelled as they sound (Settings.spell).
            let spell = try b.url(forResource: "skeleton", withExtension: "bin").map { try Lexicon(url: $0, sharing: lex) }
            let builder = LatticeBuilder(lex: lex, layers: try Layer.load(layoutURL), cases: try CaseTable(url: formsURL),
                                         spellLex: spell)
            reader = try Reader(url: readerURL, lexicon: lex)
            // The phone's setup: 6 threads, 32 tokens to a call, and one thread pool, made on this thread so that
            // its threads take its QoS. The pool's threads sleep as soon as a call ends (poll 0): on the phone,
            // polling at 50 cost 13% more energy and gave the same waits (App/EnergyTest.swift). 2,048 cells: a
            // decode of a long message used 1,333.
            // The user's own adapter, at the recipe's scale: the one that the app learned on this phone (Debug;
            // LearnStore), else the one the build carries (Debug; ios/project.yml), else none.
            var lora = b.path(forResource: "judge-lora", ofType: "gguf")
            #if KB_DEV
            if let l = LearnStore.learned() {
                lora = l.path
                judgeID = "\(Self.bundleJudgeID.split(separator: " ").prefix(2).joined(separator: " ")) \(l.id)"
            }
            #endif
            let judge = try LlamaJudge(gguf: gguf, nCtx: 2048, rows: 1024, nBatch: 32, threads: 6, pool: 0,
                                       lora: lora, loraScale: 0.5)
            self.judge = judge
            decoder = TouchDecoder(builder: builder, judge: judge)
            loadMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
            #if KB_DEV
            benchMs = judge.bench()  // the judge alone, with nothing else going on, for the typing log: about 0.1 s
            #endif
        } catch {
            failure = "\(error)"
        }
        return decoder
    }

    /// Stops the stoppable decode that was asked before this call, if it still runs. Its work is lost, and it changes
    /// nothing that later decodes read (KBDecoder, Stopped). Any thread.
    func stopExact() {
        stopLock.lock()
        stopGen += 1
        stopLock.unlock()
    }

    private func gen() -> Int {
        stopLock.lock()
        defer { stopLock.unlock() }
        return stopGen
    }

    /// One decode. Returns the reply as the server gives it, and the numbers for the typing log (Debug build only).
    /// `stoppable`: stopExact may stop it; it then throws Stopped.
    func decode(_ body: Data, stoppable: Bool = false) async throws -> (reply: DecodeReply, extra: [String: Any]) {
        let asked = gen()
        let stop: (() -> Bool)? = stoppable ? { [unowned self] in self.gen() != asked } : nil
        return try await withCheckedThrowingContinuation { done in
            worker.submit {
                do {
                    done.resume(returning: try self.run(body, stop: stop))
                } catch {
                    done.resume(throwing: error)
                }
            }
        }
    }

    /// A swipe's reader candidates, kept for the swipes of the last few messages.
    func cachedRead(_ e: Touch, _ reader: Reader, _ dec: TouchDecoder) -> SwipeRead {
        let key = "\(e.pts.count)|\(e.pts[0])|\(e.pts[e.pts.count - 1])"
        if let hit = reads[key] { return hit }
        if reads.count > 256 { reads.removeAll() }
        let got = reader.candidates(e.pts, top: dec.builder.cfg.topSwipe)
        reads[key] = got
        return got
    }

    var failureText: String? { failure }

    /// The typing log's "source" for a decode: a decode in the Simulator is not the phone's.
    #if targetEnvironment(simulator)
    static let source = "ios-sim"
    #else
    static let source = "ios-phone"
    #endif

    /// Which judge the bundle carries, from judge.id (ios/project.yml): "base", "user" (a merged judge) or "base ...
    /// user-lora ..." (the shared judge and the user's adapter), each with the start of its file's SHA-256.
    static let bundleJudgeID: String = {
        guard let u = Bundle.main.url(forResource: "judge", withExtension: "id"),
              let s = try? String(contentsOf: u, encoding: .utf8) else { return "unknown" }
        return s.trimmingCharacters(in: .whitespacesAndNewlines)
    }()
    /// The judge in use: the bundle's, or the base judge and the adapter that the app learned ("base <sha> learned
    /// <sha>").
    private(set) var judgeID = LocalDecoder.bundleJudgeID

    private func run(_ body: Data, stop: (() -> Bool)? = nil) throws -> (reply: DecodeReply, extra: [String: Any]) {
        guard let dec = loaded(), let reader, let judge else { throw Failure(what: failure ?? "no decoder") }
        dec.stop = stop
        defer { dec.stop = nil }
        let (j0, k0, f0) = (judge.runMs, judge.tokensFed, judge.fulls)
        var readMs = 0.0
        let t0 = DispatchTime.now().uptimeNanoseconds
        let req = try JSONDecoder().decode(Body.self, from: body)
        let read: (Touch) -> SwipeRead = { e in
            let r0 = DispatchTime.now().uptimeNanoseconds
            defer { readMs += Double(DispatchTime.now().uptimeNanoseconds - r0) / 1e6 }
            return self.cachedRead(e, reader, dec)
        }
        let live = req.events.filter { $0.deleted != true }
        let res: TouchDecoder.Result
        do {
            res = try dec.decode(live, context: [], session: req.session, final: req.final ?? false, before: req.before ?? "",
                                 after: req.after ?? "", deleted: req.deleted ?? "") {
                read(live[$0])
            }
        } catch is KBDecoder.Stopped {
            #if KB_DEV
            let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
            throw Stopped(extra: ["ms": (ms * 10).rounded() / 10, "stopped": true, "judge_ms": ((judge.runMs - j0) * 10).rounded() / 10,
                                  "judge_tokens": judge.tokensFed - k0, "source": Self.source, "model": "phone: reader+smollm2-135m-q8",
                                  "judge": self.judgeID].merging(ProcessEnergy.fields()) { a, _ in a })
            #else
            throw Stopped(extra: [:])
            #endif
        }
        let swipes = dec.swipeWords(req.events, read: read)
        let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
        let model = "phone: reader+smollm2-135m-q8"
        let reply = DecodeReply(text: res.text, literal: dec.literal(req.events, swipes: swipes), swipes: swipes, model: model,
                                ms: ms, error: nil, head: res.head, back: res.back)
        #if !KB_DEV
        _ = (j0, k0, f0, readMs)  // the typing log's numbers: Debug build only
        return (reply, [:])
        #else
        func r1(_ x: Double) -> Double { (x * 10).rounded() / 10 }
        return (reply, ["ms": (ms * 10).rounded() / 10, "lattice_ms": (res.latticeMs * 10).rounded() / 10, "passes": res.passes,
                        "back": res.back as Any, "right": res.right as Any,
                        "held": res.held as Any, "model": model, "judge": self.judgeID, "source": Self.source,
                        // Where the time went, for the typing log: inside llama.cpp, in the reader, and the judge's load.
                        "judge_ms": r1(judge.runMs - j0), "judge_tokens": judge.tokensFed - k0, "judge_fulls": judge.fulls - f0,
                        "prompt_tokens": judge.promptTokens, "rows": judge.liveRows, "reader_ms": r1(readMs), "load_ms": r1(loadMs), "bench_ms_per_token": (benchMs * 100).rounded() / 100,
                        "thermal": ProcessInfo.processInfo.thermalState.rawValue].merging(ProcessEnergy.fields()) { a, _ in a })
        #endif
    }
}

extension LocalDecoder {
    /// One job on the decoder's thread, with the time it took.
    private func timed<T>(_ job: @escaping () throws -> T) async throws -> (result: T, ms: Double) {
        try await withCheckedThrowingContinuation { done in
            worker.submit {
                let t0 = DispatchTime.now().uptimeNanoseconds
                do {
                    let got = try job()
                    done.resume(returning: (got, Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6))
                } catch {
                    done.resume(throwing: error)
                }
            }
        }
    }
}

extension LocalDecoder {
    /// Other words for a word that the user selected (KBDecoder, Alternatives.swift). From the touches of the message
    /// that typed it, if the keyboard still has them: `events`, with the word as word k of the message's n words.
    /// Else, or if the touches give none, from the word's spelling, after `spellBefore`. `from` says which gave them.
    func alternatives(word: String, events: Data?, k: Int, n: Int, before: String, spellBefore: String,
                      session: String) async throws -> (result: (words: [String], from: String), ms: Double) {
        try await timed {
            guard let dec = self.loaded(), let reader = self.reader else { throw Failure(what: self.failureText ?? "no decoder") }
            if let events, let all = try? JSONDecoder().decode([Touch].self, from: events) {
                let live = all.filter { $0.deleted != true }
                if let got = try dec.alternatives(live, word: k, words: n, current: word, before: before, session: session,
                                                  read: { self.cachedRead($0, reader, dec) }), !got.isEmpty {
                    return (got.map(\.word), "touches")
                }
            }
            let got = try dec.alternatives(spelling: word, before: spellBefore, session: session) ?? []
            return (got.map(\.word), "spelling")
        }
    }
}

extension LocalDecoder {
    /// The new case of the word after the cursor after an edit (KBDecoder, Edits.fixCase), on the decoder's thread.
    func fixCase(before: String, after: String, was: String) async throws -> (lead: Int, old: String, new: String)? {
        try await timed {
            guard let dec = self.loaded() else { throw Failure(what: self.failureText ?? "no decoder") }
            return Edits.fixCase(before: before, after: after, was: was, cases: dec.builder.cases)
        }.result
    }
}

/// The decoder's thread: one job at a time, at QoS userInteractive, set on the thread itself.
/// llama.cpp's thread pool is made on it and takes its QoS. On a system queue the judge ran 5 times slower.
/// Between jobs it sleeps. A spin from each touch-down until the decode (at most 0.4 s) kept the chip's clock up:
/// it took 19 ms off the median wait, and it cost 13% of the decoder's energy (App/EnergyTest.swift, in Low Power
/// Mode).
final class Worker: Thread, @unchecked Sendable {
    private let cond = NSCondition()
    private var jobs: [() -> Void] = []

    override init() {
        super.init()
        qualityOfService = .userInteractive
        stackSize = 4 << 20
        name = "kb.decode"
        start()
    }

    func submit(_ job: @escaping () -> Void) {
        cond.lock()
        jobs.append(job)
        cond.signal()
        cond.unlock()
    }

    override func main() {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)
        while true {
            cond.lock()
            while jobs.isEmpty { cond.wait() }
            let job = jobs.removeFirst()
            cond.unlock()
            job()
        }
    }
}
