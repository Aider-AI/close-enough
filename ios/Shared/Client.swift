import Foundation

/// A decode by the phone's decoder (LocalDecoder), in the form of the reply that the server's decoder once gave.
struct DecodeReply: Decodable {
    let text: String?
    let literal: String?
    let swipes: [String]?  // each swipe's own word, in order
    let model: String?
    let ms: Double?
    let error: String?
    var head: String? = nil  // the text before the word in progress (TouchDecoder.head)
    var back: Int? = nil  // an edit's: how much of the window the text takes the place of (TouchDecoder.Result.back)
}

#if KB_DEV
/// Sends the typing log to the server, in the Debug build only (KB_DEV, ios/project.yml): a Release build has no network code.
/// Bodies go in as JSON data, so no unsendable value crosses into the network task.
final class Client: @unchecked Sendable {
    let base: URL
    private let http: URLSession

    init(base: URL = Client.serverURL()) {
        self.base = base
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 5
        cfg.waitsForConnectivity = false
        http = URLSession(configuration: cfg)
    }

    /// The server's URL, from the KB_SERVER_URL build setting (ios/project.yml) through Info.plist.
    static func serverURL() -> URL {
        let s = Bundle.main.object(forInfoDictionaryKey: "KBServerURL") as? String ?? ""
        return URL(string: s) ?? URL(string: "http://127.0.0.1:8000")!
    }

    /// The keyboard's log records wait here, and go to the server in one upload per message (`flush`). One upload per
    /// decode kept the radio awake while the user typed: in one day of typing, 1,806 uploads and 15.2 MB, against
    /// 59 uploads and 1.26 MB in batches. Each record carries its own "kind" and "ts" (the phone's clock). Main thread
    /// only.
    private var pending: [Data] = []

    /// Keeps one log record (a JSON object on one line) for the next upload. A long message flushes every 200.
    func queue(_ record: Data) {
        pending.append(record)
        if pending.count >= 200 { flush() }
    }

    /// Puts the kept records in the outbox as one batch: JSON lines, compressed with raw DEFLATE (kb/server.py,
    /// /api/batch). Then it sends the outbox. The outbox keeps a batch until the server takes it: without it, an upload
    /// that failed was lost. A log line must not hold up typing, so nothing here waits on the network.
    func flush() {
        guard !pending.isEmpty else { return }
        var lines = Data()
        for r in pending {
            lines.append(r)
            lines.append(0x0A)
        }
        pending = []
        guard let packed = try? (lines as NSData).compressed(using: .zlib) as Data else { return }
        Outbox.put(packed)
        sendOutbox()
    }

    // One run of `sendOutbox` at a time in this process, over all its clients: the app has two (its home screen
    // and the Developer screen). With one run for each client, each launch sent every batch twice. Under `lock`.
    private static let lock = NSLock()
    private static var sending = false
    private static var waiting: [@Sendable (Int) -> Void] = []  // the `done` of calls made during a run
    var busy: Bool { Self.lock.withLock { Self.sending } }  // a run is going (tests/outbox)

    /// Sends the outbox's batches to the server, oldest first, one at a time. A batch leaves the outbox when the
    /// server takes it (200), or when the server says it can never take it (4xx). Any other answer, or no answer,
    /// stops the run: the batches wait, in order, for the next call. The keyboard calls this at each flush and
    /// each time it appears; the host app calls it too. Two processes can send one batch, and the server skips the
    /// repeat by its id. `done` gets the number of batches still waiting when the run ends: this call's run, or
    /// the run that was already going.
    func sendOutbox(done: (@Sendable (Int) -> Void)? = nil) {
        let start = Self.lock.withLock { () -> Bool in
            if Self.sending {
                if let done { Self.waiting.append(done) }
                return false
            }
            Self.sending = true
            return true
        }
        guard start else { return }
        // Utility priority: a long run after the server was away must not take the CPU from the decoder. One listing
        // for each pass over the folder, not one for each batch: a listing of thousands of batches costs milliseconds.
        Task(priority: .utility) { [self] in
            var tried = Set<String>()
            sending: while true {
                let todo = Outbox.files().filter { !tried.contains($0.lastPathComponent) }
                if todo.isEmpty { break }
                for f in todo {
                    tried.insert(f.lastPathComponent)
                    guard let body = try? Data(contentsOf: f) else { continue }
                    var req = post("api/batch", body)
                    req.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
                    req.setValue(f.deletingPathExtension().lastPathComponent, forHTTPHeaderField: "X-Batch-Id")
                    req.timeoutInterval = 30
                    guard let code = ((try? await http.data(for: req))?.1 as? HTTPURLResponse)?.statusCode,
                          code == 200 || (400..<500).contains(code) else { break sending }
                    try? FileManager.default.removeItem(at: f)
                }
            }
            let others = Self.lock.withLock { () -> [@Sendable (Int) -> Void] in
                Self.sending = false
                defer { Self.waiting = [] }
                return Self.waiting
            }
            let left = Outbox.files().count
            done?(left)
            others.forEach { $0(left) }
        }
    }

    /// A log line whose sender needs to know that the server took it: `done` gets true for an answer of 200.
    func logChecked(_ body: Data, done: @escaping @Sendable (Bool) -> Void) {
        var req = post("api/log", body)
        req.timeoutInterval = 30
        let http = http
        Task { done(((try? await http.data(for: req))?.1 as? HTTPURLResponse)?.statusCode == 200) }
    }

    /// One line on the server's state, for the host app.
    func health() async -> String {
        do {
            let (data, resp) = try await http.data(from: base.appendingPathComponent("api/health"))
            guard (resp as? HTTPURLResponse)?.statusCode == 200 else { return "The server answered with an error." }
            let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] ?? [:]
            return obj["ok"] as? Bool == true ? "OK: the server takes the typing log." : "The server gave an odd answer."
        } catch {
            return "Can't reach the server: \(error.localizedDescription)"
        }
    }

    private func post(_ path: String, _ body: Data) -> URLRequest {
        var r = URLRequest(url: base.appendingPathComponent(path))
        r.httpMethod = "POST"
        r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        r.httpBody = body
        return r
    }
}

/// The typing log's batches that the server has not yet taken: one file each, "<ms since 1970>-<8 hex>.z", so that
/// the names sort oldest first. The name without ".z" is the batch's id for the server. The folder is Library/Outbox
/// in the app group, where the host app can send it too and devicectl can copy it; with no group (a test on the
/// Mac), the process's own Library. Debug build only.
enum Outbox {
    /// About a month of typing: one day of typing was 1.26 MB of batches. Past it, the oldest batches go first.
    static var cap = 50_000_000  // a test sets a small one
    static var dirOverride: URL?  // a test's own folder (tests/test_outbox.sh)

    static var dir: URL? {
        let fm = FileManager.default
        let lib = fm.containerURL(forSecurityApplicationGroupIdentifier: LearnStore.group)?
            .appendingPathComponent("Library", isDirectory: true) ?? fm.urls(for: .libraryDirectory, in: .userDomainMask).first
        guard let d = dirOverride ?? lib?.appendingPathComponent("Outbox", isDirectory: true) else { return nil }
        if !fm.fileExists(atPath: d.path) { try? fm.createDirectory(at: d, withIntermediateDirectories: true) }
        return d
    }

    /// The waiting batches, oldest first.
    static func files() -> [URL] {
        guard let d = dir, let all = try? FileManager.default.contentsOfDirectory(at: d, includingPropertiesForKeys: nil)
        else { return [] }
        return all.filter { $0.pathExtension == "z" && !$0.lastPathComponent.hasPrefix(".") }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    /// The waiting batches with their sizes, oldest first. The sizes come with the listing, not from one call for
    /// each file.
    static func sized() -> [(url: URL, bytes: Int)] {
        guard let d = dir, let all = try? FileManager.default.contentsOfDirectory(
            at: d, includingPropertiesForKeys: [.fileSizeKey])
        else { return [] }
        return all.filter { $0.pathExtension == "z" && !$0.lastPathComponent.hasPrefix(".") }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
            .map { ($0, (try? $0.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) }
    }

    /// Adds one batch now, and has the cap applied on `trimQueue`. The keyboard calls this on the main thread as it
    /// appears and as it hides. With the server away for days the outbox held 3,800 batches, and a trim here took
    /// up to 1.8 s of the main thread at each call. A failure is silent: the log must not hold up typing.
    static func put(_ batch: Data) {
        guard let d = dir else { return }
        let ms = Int64(Date().timeIntervalSince1970 * 1000)
        let name = "\(ms)-\(UUID().uuidString.prefix(8).lowercased()).z"
        try? batch.write(to: d.appendingPathComponent(name), options: .atomic)
        let start = lock.withLock { () -> Bool in
            if trimQueued { return false }
            trimQueued = true
            return true
        }
        guard start else { return }  // the trim that waits will see this batch
        trimQueue.async {
            lock.withLock { trimQueued = false }
            trim()
        }
    }

    private static let trimQueue = DispatchQueue(label: "outbox.trim", qos: .utility)
    private static let lock = NSLock()
    private static var trimQueued = false  // under `lock`

    /// Removes the oldest batches while the outbox holds more than `cap` bytes.
    static func trim() {
        let fm = FileManager.default
        var left = sized()
        var total = left.reduce(0) { $0 + $1.bytes }
        while total > cap, let (f, n) = left.first {
            try? fm.removeItem(at: f)
            total -= n
            left.removeFirst()
        }
    }

    /// Waits until the trims asked for so far are done (tests/outbox).
    static func settle() { trimQueue.sync {} }

    /// The waiting batches and their size, for the host app.
    static func summary() -> (count: Int, bytes: Int) {
        let s = sized()
        return (s.count, s.reduce(0) { $0 + $1.bytes })
    }
}
#endif
