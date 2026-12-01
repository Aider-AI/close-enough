import UIKit

@MainActor
protocol KeysViewDelegate: AnyObject {
    /// A finger came down on a character key (or between keys). The delegate makes the event and keeps it.
    func touchBegan(layer: String, point: [Double]) -> TouchEvent
    /// A finger on a character key came up: the event is complete.
    func touchEnded(_ e: TouchEvent)
    func controlDown(_ c: String)
    func controlUp(_ c: String)
    /// A finger was held still on the space bar: it now moves the cursor. Its touch `e` is not a space.
    func cursorBegan(_ e: TouchEvent)
    /// The finger in cursor mode moved by `n` characters (negative: to the left).
    func cursorMoved(_ n: Int)
    /// A flick that began in the bottom row (KeysView.flickKeys): `left` if it ended to the left of where it began.
    /// Its touch `e` is not a key press; `e` is nil when the flick began on the 123 key, which makes no event.
    func spaceFlick(left: Bool, _ e: TouchEvent?)
}

/// Draws the keys of kb/layout.json and records every touch: taps as points, swipes as paths with times, several
/// fingers at once, in touch-down order. It does not read the touches; the server does.
final class KeysView: UIView {
    weak var delegate: KeysViewDelegate?
    var onDraw: (() -> Void)?  // each draw of the keys (the Debug build logs the first: KeyboardViewController)
    let layout: Layout
    var layerName = "abc" { didSet { if layerName != oldValue { down.removeAll(); setNeedsDisplay() } } }
    static let insetY: CGFloat = 5  // the gap between a row's edge and its keys' tops and bottoms
    var returnLabel = "return" { didSet { if returnLabel != oldValue { setNeedsDisplay() } } }
    /// The space bar shows the keyboard's name, in grey, so that this keyboard can't be taken for the system's:
    /// "Close Enough Dev" in the Debug build, "Close Enough" in Release (ios/project.yml).
    private static let name = Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String ?? "space"
    /// The shift key: nil, "once" or "lock". The shift key shows it (drawShift), and while it is on the letters
    /// are capitals.
    var shift: String? { didSet { if shift != oldValue { setNeedsDisplay() } } }

    static let swipeMin = 0.8  // key widths of travel before a touch counts as a swipe
    // Hold the space bar to move the cursor, as on iOS. In the typing log, space taps last 104 ms at most, so a hold
    // of 400 ms is not a tap.
    static let holdMs = 400
    static let holdSlop = 0.5  // key widths the finger may move before the hold counts
    static let cursorStep = 0.25  // key widths of travel for one character (about one character's width)
    // A touch that begins on the space bar and travels swipeMin is a flick, never a word swipe. Only the sign of its
    // horizontal travel counts, so up-left and up-right flicks work. In the typing log, 3 of 602 word swipes began on
    // the space bar.
    static let flickDx = 0.5  // key widths of horizontal travel at least
    // A flick can begin anywhere in the bottom row from the 123 key to ".", not only on the space bar. Left flicks
    // often switched the keyboard to 123: a left-thumb flick can begin on the 123 key.
    // A touch on these keys that does not travel as a flick is a key press, as before.
    static let flickKeys: Set<String> = ["layer", ",", " ", "."]
    static let flickRow = 3.0

    private final class Stroke {
        var ctl: String?
        var ctlIndex: Int?
        var ev: TouchEvent?
        var hk: Int?  // the highlighted key
        var length = 0.0
        var hold: Task<Void, Never>?  // the timer of a touch on the space bar
        var cursorX: Double?  // in cursor mode: the x (key widths) of the last whole character step
        var onSpace = false  // the touch began on the space bar: it is a space, a hold or a flick
        var flicks = false  // the touch began on one of flickKeys: it can be a flick, and it is never a word swipe
        var first: [Double]?  // a control key's touch in flickKeys: where it began and where it is now, for a flick
        var last: [Double]?
    }

    private static func flicks(_ k: Key?) -> Bool { k.map { $0.y == flickRow && flickKeys.contains($0.c) } ?? false }

    /// A touch in flickKeys that travelled swipeMin, and at least flickDx sideways from `a`, where it began.
    private static func isFlick(_ st: Stroke, from a: [Double], to p: CGPoint) -> Bool {
        st.flicks && st.length > swipeMin && abs(Double(p.x) - a[0]) >= flickDx
    }

    /// How far above its top edge the view takes touches, in points (KeyboardViewController.landing). A touch there
    /// keeps the point where it landed, above the top row: the top row's keys are the nearest.
    var reachUp: CGFloat = 0

    override func point(inside p: CGPoint, with event: UIEvent?) -> Bool {
        p.x >= bounds.minX && p.x < bounds.maxX && p.y >= bounds.minY - reachUp && p.y < bounds.maxY
    }

    private var strokes: [ObjectIdentifier: Stroke] = [:]
    private var down: Set<Int> = []  // indexes into the current layer's keys
    private let trail = CAShapeLayer()
    private var trailClear: Task<Void, Never>?
    private var unit: CGFloat = 1
    private var rowH: CGFloat = 1
    private var x0: CGFloat = 0
    /// One finger moves the cursor. The keys go blank, as on iOS, and other fingers do nothing.
    private var cursorMode = false { didSet { if cursorMode != oldValue { setNeedsDisplay() } } }
    private lazy var haptic = UIImpactFeedbackGenerator(style: .light, view: self)

    init(layout: Layout) {
        self.layout = layout
        super.init(frame: .zero)
        isMultipleTouchEnabled = true
        isOpaque = false
        backgroundColor = .clear
        contentMode = .redraw
        trail.fillColor = nil
        trail.strokeColor = Palette.trail.cgColor
        trail.lineWidth = 6
        trail.lineCap = .round
        trail.lineJoin = .round
        layer.addSublayer(trail)
        registerForTraitChanges([UITraitUserInterfaceStyle.self]) { (v: KeysView, _) in v.setNeedsDisplay() }
    }

    required init?(coder: NSCoder) { fatalError("not used") }

    private var keys: [Key] { layout.layers[layerName] ?? [] }

    override func layoutSubviews() {
        super.layoutSubviews()
        let w = min(bounds.width, 560)  // the widest keyboard; a wider view centres it
        unit = w / CGFloat(layout.width)
        rowH = bounds.height / CGFloat(layout.rows)
        x0 = (bounds.width - w) / 2
        trail.frame = bounds
        setNeedsDisplay()
    }

    private func units(_ p: CGPoint) -> CGPoint { CGPoint(x: (p.x - x0) / unit, y: p.y / rowH) }
    private func frame(of k: Key) -> CGRect {
        CGRect(x: x0 + k.x * unit, y: k.y * rowH, width: k.w * unit, height: k.h * rowH)
    }
    private func index(of k: Key?) -> Int? {
        guard let k else { return nil }
        return keys.firstIndex { $0.c == k.c && $0.x == k.x && $0.y == k.y }
    }

    override func draw(_ rect: CGRect) {
        onDraw?()
        for (i, k) in keys.enumerated() {
            let r = frame(of: k).insetBy(dx: 3, dy: Self.insetY)
            Palette.shadow.setFill()
            UIBezierPath(roundedRect: r.offsetBy(dx: 0, dy: 1), cornerRadius: 6).fill()
            let on = down.contains(i)
            if k.c == "shift" {
                drawShift(r, pressed: on)
                continue
            }
            (on ? Palette.accent : k.isChar ? Palette.key : Palette.ctl).setFill()
            UIBezierPath(roundedRect: r, cornerRadius: 6).fill()
            if cursorMode { continue }
            let big = k.isChar && k.label == nil
            var title = k.c == "send" ? returnLabel : k.c == " " ? Self.name : k.title
            if big && shift != nil { title = title.uppercased() }
            let s = NSAttributedString(string: title, attributes: [
                .font: UIFont.systemFont(ofSize: big ? 23 : 15),
                .foregroundColor: on ? UIColor.white : k.c == " " ? Palette.text.withAlphaComponent(0.55) : Palette.text,
            ])
            let sz = s.size()
            s.draw(at: CGPoint(x: r.midX - sz.width / 2, y: r.midY - sz.height / 2))
        }
    }

    /// The shift key shows its state, as on iOS: off, an outline arrow on a grey key; once, a filled arrow on a
    /// white key; caps lock, the caps-lock arrow. Caps lock also turns the key blue, so it can't be missed. A small
    /// change of grey is hard to see, and in dark mode it does not show.
    private func drawShift(_ r: CGRect, pressed: Bool) {
        let fill: UIColor, ink: UIColor, symbol: String
        switch shift {
        case "lock": (fill, ink, symbol) = (Palette.accent, .white, "capslock.fill")
        case nil: (fill, ink, symbol) = (Palette.ctl, Palette.text, "shift")
        default: (fill, ink, symbol) = (.white, .black, "shift.fill")
        }
        (pressed ? Palette.accent : fill).setFill()
        UIBezierPath(roundedRect: r, cornerRadius: 6).fill()
        if cursorMode { return }
        let cfg = UIImage.SymbolConfiguration(pointSize: 19, weight: .medium)
        guard let img = UIImage(systemName: symbol, withConfiguration: cfg)?
            .withTintColor(pressed ? .white : ink, renderingMode: .alwaysOriginal) else { return }
        let s = img.size
        img.draw(in: CGRect(x: r.midX - s.width / 2, y: r.midY - s.height / 2, width: s.width, height: s.height))
    }

    private func highlight(_ i: Int?, _ on: Bool) {
        guard let i else { return }
        if on { down.insert(i) } else { down.remove(i) }
        setNeedsDisplay()
    }

    private static func ms(_ t: TimeInterval) -> Double { (t * 1000).rounded() }

    // MARK: touches

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        // Events are made at touch-down, so two-thumb rollover keeps the order of the touches.
        for t in touches.sorted(by: { $0.timestamp < $1.timestamp }) {
            if cursorMode { continue }
            let p = units(t.location(in: self))
            let k = layout.keyAt(p, layer: layerName)
            let st = Stroke()
            st.flicks = Self.flicks(k)
            if let k, !k.isChar {
                st.ctl = k.c
                st.ctlIndex = index(of: k)
                if st.flicks {
                    st.first = [Double(p.x), Double(p.y)]
                    st.last = st.first
                }
                highlight(st.ctlIndex, true)
                strokes[ObjectIdentifier(t)] = st
                delegate?.controlDown(k.c)
                continue
            }
            guard let delegate else { continue }
            st.ev = delegate.touchBegan(layer: layerName, point: [Double(p.x), Double(p.y), Self.ms(t.timestamp)])
            st.hk = index(of: (k?.isChar ?? false) ? k : layout.nearestChar(p, layer: layerName))
            highlight(st.hk, true)
            let id = ObjectIdentifier(t)
            strokes[id] = st
            if k?.c == " " {
                st.onSpace = true
                st.hold = Task { [weak self] in
                    try? await Task.sleep(for: .milliseconds(Self.holdMs))
                    guard let self, !Task.isCancelled else { return }
                    self.startCursor(id)
                }
            }
        }
    }

    /// The finger has stayed on the space bar for `holdMs`: if it is still a tap near where it began, it now
    /// moves the cursor.
    private func startCursor(_ id: ObjectIdentifier) {
        guard !cursorMode, let st = strokes[id], let ev = st.ev, ev.type == "tap",
              let a = ev.pts.first, let b = ev.pts.last, hypot(b[0] - a[0], b[1] - a[1]) < Self.holdSlop
        else { return }
        st.ev = nil
        st.cursorX = b[0]
        highlight(st.hk, false)
        st.hk = nil
        cursorMode = true
        haptic.impactOccurred()
        delegate?.cursorBegan(ev)
    }

    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        var swiping = false
        for t in touches {
            guard let st = strokes[ObjectIdentifier(t)] else { continue }
            if let cx = st.cursorX {
                let n = Int((Double(units(t.location(in: self)).x) - cx) / Self.cursorStep)
                if n != 0 {
                    st.cursorX = cx + Double(n) * Self.cursorStep
                    delegate?.cursorMoved(n)
                }
                continue
            }
            if st.ctl != nil {
                if let q = st.last {
                    let p = units(t.location(in: self))
                    st.length += hypot(Double(p.x) - q[0], Double(p.y) - q[1])
                    st.last = [Double(p.x), Double(p.y)]
                }
                continue
            }
            guard let ev = st.ev else { continue }
            for s in event?.coalescedTouches(for: t) ?? [t] {
                let p = units(s.location(in: self))
                if let last = ev.pts.last { st.length += hypot(Double(p.x) - last[0], Double(p.y) - last[1]) }
                ev.pts.append([Double(p.x), Double(p.y), Self.ms(s.timestamp)])
            }
            if ev.type == "tap" && ev.layer == "abc" && st.length > Self.swipeMin && !st.flicks {
                ev.type = "swipe"
                highlight(st.hk, false)
                st.hk = nil
            }
            if ev.type == "swipe" { swiping = true }
        }
        if swiping { drawTrails() }
    }

    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) { end(touches) }
    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) { end(touches) }

    private func end(_ touches: Set<UITouch>) {
        for t in touches {
            guard let st = strokes.removeValue(forKey: ObjectIdentifier(t)) else { continue }
            st.hold?.cancel()
            if st.cursorX != nil {
                cursorMode = false
                continue
            }
            let p = units(t.location(in: self))
            if let c = st.ctl {
                highlight(st.ctlIndex, false)
                if let a = st.first, Self.isFlick(st, from: a, to: p) {
                    haptic.impactOccurred()
                    delegate?.spaceFlick(left: Double(p.x) < a[0], nil)
                    continue
                }
                delegate?.controlUp(c)
                continue
            }
            guard let ev = st.ev else { continue }
            ev.pts.append([Double(p.x), Double(p.y), Self.ms(t.timestamp)])
            highlight(st.hk, false)
            if let a = ev.pts.first, Self.isFlick(st, from: a, to: p) {
                haptic.impactOccurred()
                delegate?.spaceFlick(left: Double(p.x) < a[0], ev)
                continue
            }
            if ev.type == "swipe" {
                trailClear?.cancel()
                trailClear = Task { [weak self] in
                    try? await Task.sleep(for: .milliseconds(250))
                    guard let self, !Task.isCancelled else { return }
                    self.drawTrails()
                }
            }
            delegate?.touchEnded(ev)
        }
    }

    /// The trails of the swipes still under a finger.
    private func drawTrails() {
        let path = UIBezierPath()
        for st in strokes.values {
            guard let ev = st.ev, ev.type == "swipe" else { continue }
            for (j, p) in ev.pts.enumerated() {
                let q = CGPoint(x: x0 + CGFloat(p[0]) * unit, y: CGFloat(p[1]) * rowH)
                if j == 0 { path.move(to: q) } else { path.addLine(to: q) }
            }
        }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        trail.path = path.cgPath
        CATransaction.commit()
    }
}
