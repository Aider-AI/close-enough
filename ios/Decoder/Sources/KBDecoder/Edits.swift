import Foundation

/// Edits: a message typed where the field already has text around the cursor (kb/edits.py).
///
/// The keyboard sends four pieces of the field with the touches (TouchDecoder.decode): `before`, the end of it that
/// the decode may write again (the window), `after` (the text after the cursor, which the judge reads after the
/// decode), and `deleted` (what the keyboard deleted at the cursor since the last message or cursor move). A message
/// is an edit when `after` holds more than white space or `deleted` is not empty. Only then does the window get
/// variants. All counts are in Unicode scalars, as Python counts characters.
public enum Edits {
    static let marks = Set(".,!?;:".unicodeScalars)

    /// Python's isalpha for one scalar.
    static func letter(_ u: Unicode.Scalar) -> Bool {
        switch u.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter: return true
        default: return false
        }
    }
    /// Python's isalnum for one scalar.
    static func alnum(_ u: Unicode.Scalar) -> Bool { letter(u) || u.properties.numericType != nil }
    /// Python's isdigit for one scalar.
    static func digit(_ u: Unicode.Scalar) -> Bool {
        guard let t = u.properties.numericType else { return false }
        return t == .decimal || t == .digit
    }
    /// A scalar of Python's regex class [\w'’]: a letter, a digit, "_" or an apostrophe.
    static func wordChar(_ u: Unicode.Scalar) -> Bool { alnum(u) || u == "_" || u == "'" || u == "’" }
    /// Python's str.isspace for one scalar.
    static func space(_ u: Unicode.Scalar) -> Bool { u.properties.isWhitespace }

    public static func str<S: Sequence>(_ s: S) -> String where S.Element == Unicode.Scalar {
        var v = String.UnicodeScalarView()
        v.append(contentsOf: s)
        return String(v)
    }

    public static func isEdit(after: String, deleted: String) -> Bool {
        after.unicodeScalars.contains { !space($0) } || !deleted.isEmpty
    }

    /// The end of `before` that a message there may write again (kb/edits.py, window). For an edit: the last word on
    /// the cursor's line, and the marks and spaces after it ("it.", "are. "); "" if no word comes right before them.
    /// For any other message: the word that the text ends in (Rules.fragment), which the taps may end.
    public static func window(before: String, after: String, deleted: String) -> String {
        guard isEdit(after: after, deleted: deleted) else { return Rules.fragment(before) }
        let u = Array(before.unicodeScalars)
        let start = (u.lastIndex(of: "\n") ?? -1) + 1
        var j = u.count
        while j > start && (u[j - 1] == " " || u[j - 1] == "\t" || marks.contains(u[j - 1])) { j -= 1 }
        var i = j
        while i > start && (alnum(u[i - 1]) || u[i - 1] == "'" || u[i - 1] == "’") { i -= 1 }
        if i == j || !alnum(u[i]) || u.count - i > TapMatcher.maxTaps { return "" }
        return str(u[i...])
    }

    /// The texts that an edit may start from in place of `window`, each with its cost (kb/edits.py, variants): the
    /// window as it is; with the "." right after its word taken out, at `softMark`; with its word dropped, at no
    /// cost, when the user cut that word and the taps spell it again (`again`).
    public static func variants(window: String, after: String, deleted: String, again: Bool,
                                softMark: Double) -> [(String, Double)] {
        var out = [(window, 0.0)]
        guard !window.isEmpty, isEdit(after: after, deleted: deleted) else { return out }
        let u = Array(window.unicodeScalars)
        var e = u.count
        while e > 0 && space(u[e - 1]) { e -= 1 }
        if e >= 2 && u[e - 1] == "." && wordChar(u[e - 2]) {
            out.append((str(u[..<(e - 1)]) + str(u[e...]), softMark))
        }
        if again, let d = deleted.unicodeScalars.first, letter(d), let w = u.last, letter(w) {
            out.append(("", 0))
        }
        return out
    }

    /// The start of `after` that the judge reads after a decode (kb/edits.py, right_piece): up to `words` words on
    /// the cursor's line, with the white space before them as one space. "" if the line ends at the cursor.
    public static func rightPiece(after: String, words: Int) -> String {
        let line = Array(after.unicodeScalars.prefix { $0 != "\n" })
        let lead = line.first.map(space) == true ? " " : ""
        var k = 0
        while k < line.count && space(line[k]) { k += 1 }
        var end = k, n = 0
        while end < line.count && n < max(words, 1) {
            var e = end
            while e < line.count && space(line[e]) { e += 1 }
            guard e < line.count else { break }
            while e < line.count && !space(line[e]) { e += 1 }
            end = e
            n += 1
        }
        return end > k ? lead + str(line[k..<end]) : ""
    }

    /// The word that the user took away, when `deleted` holds exactly one (kb/edits.py, deleted_word).
    public static func deletedWord(_ deleted: String) -> String? {
        var found: [String] = [], cur = String.UnicodeScalarView()
        for u in deleted.unicodeScalars {
            if wordChar(u) { cur.append(u) } else if !cur.isEmpty { found.append(String(cur)); cur = .init() }
        }
        if !cur.isEmpty { found.append(String(cur)) }
        return found.count == 1 ? found[0] : nil
    }

    static let afterWord = try! NSRegularExpression(pattern: "^\\s*([A-Za-z][a-z'’]*)(?![\\w])")

    /// A new case for the first word of `after` (kb/edits.py, fix_case): `lead` characters after the cursor, `old`
    /// becomes `new`. After a sentence end, a lower-case word gets a capital. In mid-sentence, a word with a capital
    /// first letter, and no other capital, gets its lower case when English text writes it so most often. "I" and its
    /// forms stay. Only if the edit changed whether the cursor is at a sentence's start: `was` is the text before the
    /// cursor before the edit.
    public static func fixCase(before: String, after: String, was: String?, cases: CaseTable)
        -> (lead: Int, old: String, new: String)? {
        let ns = after as NSString
        guard let m = afterWord.firstMatch(in: after, range: NSRange(location: 0, length: ns.length)),
              !before.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
        if let was, Rules.startsSentence(was) == Rules.startsSentence(before) { return nil }
        let w = ns.substring(with: m.range(at: 1)), lead = ns.substring(to: m.range(at: 1).location).count
        if Rules.iForms.contains(w.lowercased().replacingOccurrences(of: "’", with: "'")) { return nil }
        if Rules.startsSentence(before) {
            return w.first!.isLowercase ? (lead, w, CaseTable.cap(w)) : nil
        }
        if w.first!.isUppercase && w.count > 1, cases.forms(w.lowercased()).0.first == w.lowercased() {
            return (lead, w, w.lowercased())
        }
        return nil
    }
}
