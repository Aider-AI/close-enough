import Foundation

/// The typable keys of one keyboard layer (kb/layout.py, Layer), from kb/layout.json. Units are key pitches.
public struct Layer {
    public let labels: [String]
    public let cx: [Double], cy: [Double], half: [Double]  // centres; half the width past one pitch (the space bar)
    public let center: [String: (x: Double, y: Double)]
    static let sigma = 0.45  // kb/layout.py, TAP_SIGMA_X and TAP_SIGMA_Y

    struct Key: Decodable { let c: String?; let x, y, w, h: Double; let kind: String }
    struct File: Decodable { let layers: [String: [Key]] }

    public static func load(_ url: URL) throws -> [String: Layer] {
        try JSONDecoder().decode(File.self, from: Data(contentsOf: url)).layers.mapValues(Layer.init)
    }

    init(_ keys: [Key]) {
        let chars = keys.filter { $0.kind == "char" }
        labels = chars.map { $0.c ?? "" }
        cx = chars.map { $0.x + $0.w / 2 }
        cy = chars.map { $0.y + $0.h / 2 }
        half = chars.map { max(0, ($0.w - 1) / 2) }
        center = Dictionary(zip(labels, zip(cx, cy).map { (x: $0, y: $1) }), uniquingKeysWith: { _, b in b })
    }

    /// The key whose centre is nearest, with no typist's offsets.
    public func nearest(_ x: Double, _ y: Double) -> String {
        var best = 0, top = -Double.infinity
        for i in labels.indices {
            let dx = max(0, abs(x - cx[i]) - half[i]) / Self.sigma, dy = (y - cy[i]) / Self.sigma
            let v = -0.5 * (dx * dx + dy * dy)
            if v > top { (best, top) = (i, v) }
        }
        return labels[best]
    }
}

/// Which key a tap meant (kb/taps.py, TapModel): a Gaussian around each key, with a small share from a much wider
/// one. `dx` and `dy` (per row) are the typist's usual offsets.
public struct TapModel {
    public var sx = 0.33, sy = 0.30, wild = 0.04, wide = 3.0, dx = 0.0
    public var dy: [Double] = [0, 0, 0, 0]
    /// Per touch: how far the hand has wandered there (the fit of kb/decoder.py, _measure).
    public var drift: [Int: (Double, Double)] = [:]
    public let abc: Layer
    let letterCol: [Int], spaceCol: Int, commaCol: Int, periodCol: Int

    /// One tap on the letters: the log-probability of each letter (index 0 is not used), of the space, the comma and
    /// the period, and the likeliest key.
    public struct Read {
        public var L: [Float]
        public var space, comma, period: Double
        public var key: String
        public var keyLp: Double
    }

    public init(abc: Layer) {
        self.abc = abc
        letterCol = (1...26).map { abc.labels.firstIndex(of: String(UnicodeScalar(UInt8(96 + $0))))! }
        spaceCol = abc.labels.firstIndex(of: " ")!
        commaCol = abc.labels.firstIndex(of: ",")!
        periodCol = abc.labels.firstIndex(of: ".")!
    }

    /// The log-probability of each key of `layer` (the letters if none) for a tap at (x, y).
    public func logp(_ x: Double, _ y: Double, layer: Layer? = nil) -> [Double] {
        let la = layer ?? abc
        let row = min(3, max(0, Int(y)))
        let (px, py) = (x - dx, y - dy[row])
        var p = [Double](repeating: 0, count: la.labels.count), sum = 0.0
        for i in p.indices {
            let ax = max(0, abs(px - la.cx[i]) - la.half[i]) / sx, ay = (py - la.cy[i]) / sy
            let d2 = ax * ax + ay * ay
            p[i] = (1 - wild) * exp(-0.5 * d2) + wild / (wide * wide) * exp(-0.5 * d2 / (wide * wide))
            sum += p[i]
        }
        return p.map { log($0 / sum + 1e-30) }
    }

    public func read(_ x: Double, _ y: Double) -> Read {
        let lp = logp(x, y)
        var L = [Float](repeating: -1e9, count: 27)
        for i in 0..<26 { L[i + 1] = Float(lp[letterCol[i]]) }
        var best = 0
        for i in lp.indices where lp[i] > lp[best] { best = i }
        return Read(L: L, space: lp[spaceCol], comma: lp[commaCol], period: lp[periodCol], key: abc.labels[best],
                    keyLp: lp[best])
    }

    /// The likeliest keys of another layer (digits, punctuation) for a tap. A digit is exactly the key that the tap
    /// lands on (Layer.nearest, as the keyboard shows it): a tap on a digit key has no other key, and a tap on another
    /// key has no digit. The judge must not change a number. As TapModel.keys in kb/taps.py.
    public func keys(_ layer: Layer, _ x: Double, _ y: Double, floor: Double = log(0.03), top: Int = 3) -> [(key: String, lp: Double)] {
        let hit = layer.nearest(x, y)
        if Self.isDigit(hit) { return [(hit, 0)] }
        let lp = logp(x, y, layer: layer)
        let order = lp.indices.sorted { lp[$0] != lp[$1] ? lp[$0] > lp[$1] : $0 < $1 }.prefix(2 * top)
        var best: [(key: String, lp: Double)] = []
        for i in order {
            if let j = best.firstIndex(where: { $0.key == layer.labels[i] }) {
                let (a, b) = (max(best[j].lp, lp[i]), min(best[j].lp, lp[i]))
                best[j].lp = a + log1p(exp(b - a))
            } else {
                best.append((layer.labels[i], lp[i]))
            }
        }
        let ranked = best.enumerated().sorted { $0.element.lp != $1.element.lp ? $0.element.lp > $1.element.lp : $0.offset < $1.offset }
            .prefix(top).map(\.element)
        let out = ranked.enumerated().filter { ($0.offset == 0 || $0.element.lp >= floor) && !Self.isDigit($0.element.key) }
            .map(\.element)
        return out.isEmpty ? [(hit, 0)] : out
    }

    /// A key of the digits 0 to 9.
    static func isDigit(_ k: String) -> Bool { k.count == 1 && k >= "0" && k <= "9" }
}
