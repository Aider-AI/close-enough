import CoreGraphics
import Foundation
import UIKit

/// One key of kb/layout.json. Positions are in layout units: x in key widths, y in rows.
struct Key: Decodable {
    let c: String
    let x: Double
    let y: Double
    let w: Double
    let h: Double
    let kind: String  // "char" or "ctl"
    let label: String?

    var isChar: Bool { kind == "char" }
    var title: String { label ?? c }

    func contains(_ p: CGPoint) -> Bool { p.x >= x && p.x < x + w && p.y >= y && p.y < y + h }
}

/// kb/layout.json, the layout the decoder was trained on. The build copies the file into the extension.
struct Layout: Decodable {
    let width: Double
    let rows: Int
    let rowAspect: Double
    var layers: [String: [Key]]

    enum CodingKeys: String, CodingKey {
        case width, rows, layers
        case rowAspect = "row_aspect"
    }

    static func load() -> Layout {
        guard let url = Bundle.main.url(forResource: "layout", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              var layout = try? JSONDecoder().decode(Layout.self, from: data)
        else { fatalError("layout.json is missing from the keyboard bundle") }
        // The shift key, where iOS has it. It is the keyboard's own: the server reads only the character keys, so
        // kb/layout.json stays as the decoder knows it.
        layout.layers["abc"]?.append(Key(c: "shift", x: 0, y: 2, w: 1.5, h: 1, kind: "ctl", label: "⇧"))
        return layout
    }

    func keyAt(_ p: CGPoint, layer: String) -> Key? { layers[layer]?.first { $0.contains(p) } }

    /// The nearest character key: a wide key's centre is a segment, not a point.
    func nearestChar(_ p: CGPoint, layer: String) -> Key? {
        var best: Key?
        var bd = Double.infinity
        for k in layers[layer] ?? [] where k.isChar {
            let cx = k.x + k.w / 2, cy = k.y + k.h / 2, half = max(0, (k.w - 1) / 2)
            let dx = max(0, abs(p.x - cx) - half), dy = p.y - cy
            let d = dx * dx + dy * dy
            if d < bd { bd = d; best = k }
        }
        return best
    }
}

/// One touch, in the form the server reads: a tap or a swipe, with its points [x, y, t ms].
/// It is a class because the touch view adds points to it while the finger moves.
final class TouchEvent {
    let id: Int
    let layer: String
    var type = "tap"
    var pts: [[Double]]
    let t: Int64  // wall clock at touch-down, in ms since 1970
    var deleted = false
    var deletedAt: Int64?
    var shift: String?  // the shift key when the touch began: "once" or "lock" (kb/decoder.py, shifted)
    /// What the strip showed for this touch when the user kept its word: a tap's letter, or a swipe's own word. The
    /// server gets it as "typed", and the word is then exactly that (kb/decoder.py, Touches.as_typed and kept_word).
    var kept: String?
    var word: String?  // a swipe's own word, from the server's reply ("swipes"), for the readout

    init(id: Int, layer: String, pts: [[Double]]) {
        self.id = id
        self.layer = layer
        self.pts = pts
        self.t = Int64(Date().timeIntervalSince1970 * 1000)
    }

    func json() -> [String: Any] {
        func r3(_ v: Double) -> Double { (v * 1000).rounded() / 1000 }
        var d: [String: Any] = ["type": type, "layer": layer, "pts": pts.map { [r3($0[0]), r3($0[1]), $0[2]] }, "t": t]
        if deleted {
            d["deleted"] = true
            d["deleted_at"] = deletedAt ?? 0
        }
        if let shift { d["shift"] = shift }
        if let kept { d["typed"] = kept }
        return d
    }
}

/// The keyboard's colours, light and dark.
enum Palette {
    static let board = dynamic(0xd1d4d9, 0x2c2c2e)
    static let key = dynamic(0xffffff, 0x6c6c70)
    static let ctl = dynamic(0xabb1ba, 0x464649)
    static let text = dynamic(0x111111, 0xffffff)
    static let accent = rgb(0x0a84ff)  // the fill of a pressed key and of shift in caps lock, under white
    // Blue text on the board. The key blue gives only 2.5:1 against the light board and 3.8:1 against the dark one,
    // and is hard to read. So the text uses a darker blue in light mode (5.1:1) and a paler blue in dark mode (7.2:1).
    static let accentText = dynamic(0x004fb5, 0x80c0ff)
    static let shadow = UIColor(white: 0, alpha: 0.3)
    static let trail = UIColor(red: 10 / 255, green: 132 / 255, blue: 1, alpha: 0.75)

    static func rgb(_ v: UInt32) -> UIColor {
        UIColor(red: CGFloat((v >> 16) & 0xff) / 255, green: CGFloat((v >> 8) & 0xff) / 255,
                blue: CGFloat(v & 0xff) / 255, alpha: 1)
    }

    static func dynamic(_ light: UInt32, _ dark: UInt32) -> UIColor {
        let l = rgb(light), d = rgb(dark)
        return UIColor { $0.userInterfaceStyle == .dark ? d : l }
    }
}
