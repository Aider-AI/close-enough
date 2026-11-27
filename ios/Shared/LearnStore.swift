import Foundation

/// The files of per-user learning, in the app group that the host app and the keyboard share.
/// Debug build only: only it has the group (App/Debug.entitlements, Keyboard/Debug.entitlements), and only its
/// keyboard has Full Access, which a keyboard needs to write there.
/// - sends.jsonl: the keyboard appends each sent message's record, as the typing log has it ("kind": "send").
/// - judge-lora.gguf and judge-lora.json: the adapter that the app trained and kept, and its record. The keyboard
///   loads the adapter at its next start.
enum LearnStore {
    /// "group.<prefix>.KeyboardLab": KB_APP_GROUP (ios/project.yml) through Info.plist (KBAppGroup). Empty in Release.
    static let group = Bundle.main.object(forInfoDictionaryKey: "KBAppGroup") as? String ?? ""
    /// Library/Learn in the group's folder: devicectl can copy only Library/ of a group's folder (its "container
    /// access policy"), so the Mac can read the files there. Files that an earlier build wrote at the top move here.
    static var dir: URL? {
        let fm = FileManager.default
        guard let g = fm.containerURL(forSecurityApplicationGroupIdentifier: group) else { return nil }
        let d = g.appendingPathComponent("Library/Learn", isDirectory: true)
        if !fm.fileExists(atPath: d.path) {
            try? fm.createDirectory(at: d, withIntermediateDirectories: true)
            for n in ["sends.jsonl", "judge-lora.gguf", "judge-lora.json"] {
                try? fm.moveItem(at: g.appendingPathComponent(n), to: d.appendingPathComponent(n))
            }
            try? fm.removeItem(at: g.appendingPathComponent("judge-lora-candidate.gguf"))
        }
        return d
    }
    static var sends: URL? { dir?.appendingPathComponent("sends.jsonl") }
    static var adapter: URL? { dir?.appendingPathComponent("judge-lora.gguf") }
    static var adapterInfo: URL? { dir?.appendingPathComponent("judge-lora.json") }

    /// Appends one record (a JSON object) as a line of sends.jsonl. A failure is silent: learning must not hold
    /// up typing.
    static func append(_ record: Data) {
        guard let url = sends else { return }
        let fm = FileManager.default
        if !fm.fileExists(atPath: url.path) { fm.createFile(atPath: url.path, contents: nil) }
        guard let h = try? FileHandle(forWritingTo: url) else { return }
        defer { try? h.close() }
        _ = try? h.seekToEnd()
        h.write(record + Data([0x0A]))
    }

    /// The learned adapter's path and its id for the typing log, if the app has kept one.
    static func learned() -> (path: String, id: String)? {
        guard let a = adapter, FileManager.default.fileExists(atPath: a.path) else { return nil }
        var id = "learned"
        if let u = adapterInfo, let d = try? Data(contentsOf: u),
           let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let s = o["id"] as? String {
            id = s
        }
        return (a.path, id)
    }
}
