// The outbox of the Debug keyboard's log (ios/Shared/Client.swift), on the Mac. tests/test_outbox.sh compiles this
// file with Client.swift and runs it in steps, each step a new process, as the keyboard's process ends and starts.
//   outbox_test fill URL DIR N   queue N records (one message), flush, and wait for the send to fail or end
//   outbox_test send URL DIR     send the outbox; print the batches left
//   outbox_test cap DIR          put 10 batches of 1,000 bytes under a cap of 3,500 bytes; print the names left
//   outbox_test junk DIR         put a batch that is not DEFLATE
//   outbox_test many DIR         put 4,000 batches, then print the median time in ms of one more put
import Foundation

let a = CommandLine.arguments
func url(_ s: String) -> URL { URL(string: s)! }

/// Waits for the run that `flush` may have started, then makes one run of its own and returns the batches left.
func waitSend(_ c: Client) -> Int {
    while c.busy { Thread.sleep(forTimeInterval: 0.05) }
    let sem = DispatchSemaphore(value: 0)
    nonisolated(unsafe) var left = -1
    c.sendOutbox { n in left = n; sem.signal() }
    sem.wait()
    return left
}

switch a[1] {
case "fill":
    Outbox.dirOverride = URL(fileURLWithPath: a[3])
    let c = Client(base: url(a[2]))
    let n = Int(a[4])!
    let ts = Date().timeIntervalSince1970 - 86400  // a message typed a day ago
    for i in 0..<n {
        let kind = i == n - 1 ? "send" : "decode"
        c.queue(try! JSONSerialization.data(withJSONObject: ["kind": kind, "ts": ts + Double(i), "i": i]))
    }
    c.flush()
    print(waitSend(c))
case "send":
    Outbox.dirOverride = URL(fileURLWithPath: a[3])
    print(waitSend(Client(base: url(a[2]))))
case "cap":
    Outbox.dirOverride = URL(fileURLWithPath: a[2])
    Outbox.cap = 3500
    var newest: [String] = []
    for _ in 0..<10 {
        Outbox.put(Data(repeating: 7, count: 1000))
        newest.append(Outbox.files().last!.lastPathComponent)
        Thread.sleep(forTimeInterval: 0.002)  // a new millisecond for each name
    }
    Outbox.settle()
    let left = Outbox.files().map(\.lastPathComponent)
    print(left == Array(newest.suffix(3)) ? "ok" : "bad: left \(left), newest \(newest)")
case "two":  // two clients in one process (the app has two) send one new batch at once
    Outbox.dirOverride = URL(fileURLWithPath: a[3])
    Outbox.put(try! JSONSerialization.data(withJSONObject: ["kind": "x"]))  // not DEFLATE: dropped with a 400
    let c1 = Client(base: url(a[2])), c2 = Client(base: url(a[2]))
    let sem = DispatchSemaphore(value: 0)
    nonisolated(unsafe) var lefts: [Int] = []
    let lock = NSLock()
    c1.sendOutbox { n in lock.withLock { lefts.append(n) }; sem.signal() }
    c2.sendOutbox { n in lock.withLock { lefts.append(n) }; sem.signal() }
    sem.wait()
    sem.wait()
    print(lefts.map(String.init).joined(separator: " "))
case "junk":
    Outbox.dirOverride = URL(fileURLWithPath: a[2])
    Outbox.put(Data("not deflate".utf8))
    print(Outbox.files().count)
case "many":  // the keyboard puts a batch on the main thread as it appears: its time must not grow with the outbox
    Outbox.dirOverride = URL(fileURLWithPath: a[2])
    let b = Data(repeating: 7, count: 7000)
    for _ in 0..<4000 { Outbox.put(b) }
    Outbox.settle()
    var ms: [Double] = []
    for _ in 0..<21 {
        let t0 = DispatchTime.now().uptimeNanoseconds
        Outbox.put(b)
        ms.append(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6)
    }
    print(Int(ms.sorted()[10].rounded(.up)))
default:
    fatalError("unknown step \(a[1])")
}
