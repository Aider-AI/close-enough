import Foundation

/// The word list as a letter trie in flat arrays (kb/lexicon.py), read from the file that
/// scripts/export_lexicon.py writes. Nodes are in breadth-first order, so a node's children sit side by side.
/// A trie of skeletons (export_lexicon.py --skeleton) holds no words: it takes them from the lexicon it `shares`.
public final class Lexicon {
    public let firstChild: [Int32], nChild: [Int32], endIndex: [Int32]
    public let letter: [UInt8], depth: [UInt8]
    public let endLogf: [Float], endOff: [Int32], endWords: [Int32]
    public let logf: [Double]
    public let words: [String]
    /// depthEnd[d]: the number of nodes of depth <= d.
    public let depthEnd: [Int]

    public enum Failure: Error { case badFile }

    public init(url: URL, sharing: Lexicon? = nil) throws {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        guard data.count > 28, data.prefix(5) == Data("KBLX1".utf8) else { throw Failure.badFile }
        var at = 8
        func array<T>(_ n: Int, _: T.Type) -> [T] {
            let size = MemoryLayout<T>.stride * n
            let out = data.subdata(in: at..<at + size).withUnsafeBytes { Array($0.bindMemory(to: T.self)) }
            at += (size + 3) / 4 * 4
            return out
        }
        let head = array(5, Int32.self).map(Int.init)
        let (nodes, nWords, ends, ids, bytes) = (head[0], head[1], head[2], head[3], head[4])
        firstChild = array(nodes, Int32.self)
        nChild = array(nodes, Int32.self)
        letter = array(nodes, UInt8.self)
        depth = array(nodes, UInt8.self)
        endIndex = array(nodes, Int32.self)
        endLogf = array(ends, Float.self)
        endOff = array(ends + 1, Int32.self)
        endWords = array(ids, Int32.self)
        let lf = array(nWords, Double.self)
        let off = array(nWords + 1, Int32.self)
        let text = data.subdata(in: at..<at + bytes)
        if let base = sharing {
            guard nWords == 0 else { throw Failure.badFile }
            logf = base.logf; words = base.words
        } else {
            logf = lf
            words = (0..<nWords).map { String(decoding: text[Int(off[$0])..<Int(off[$0 + 1])], as: UTF8.self) }
        }
        var count = [Int](repeating: 0, count: Int(depth.max() ?? 0) + 2)
        for d in depth { count[Int(d)] += 1 }
        var run = 0
        depthEnd = count.map { run += $0; return run }
    }
}
