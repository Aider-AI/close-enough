import KBDecoder
import UIKit

/// The keyboard. It keeps the message being typed as a list of touches, sends the touches to the decoder on the
/// phone (LocalDecoder), and keeps the text field showing the newest decode. The flow:
/// - one decode in flight at a time; when it lands and the touches have changed, the newest touches go next;
/// - the exact ("final") decode after 350 ms with no finger down, and before return;
/// - backspace marks the last touch deleted, so a tap takes one letter and a swipe takes one word.
/// A message ends at return; when the field becomes empty (the app sent it); when the text before the cursor stops
/// matching what the keyboard put there (after a cursor move or an edit); when the user holds the space bar to
/// move the cursor, or flicks right to take it to the end of the text; and when the keyboard goes away.
final class KeyboardViewController: UIInputViewController, KeysViewDelegate {
    private let layout = Layout.load()
    private lazy var keys = KeysView(layout: layout)
    private let status = UILabel()
    private let globe = UIButton(type: .system)
    private var height: NSLayoutConstraint?
    #if KB_DEV
    private let client = Client()  // the typing log: Debug build only
    /// The public commit that this build came from, for each log record (KBBuildCommit, set by scripts/ios.sh). A
    /// build that Xcode made alone leaves it empty.
    private static let build = Bundle.main.object(forInfoDictionaryKey: "KBBuildCommit") as? String ?? ""

    /// Queues one log record for the server, with the build's commit.
    private func queue(_ rec: [String: Any]) {
        var rec = rec
        rec["build"] = Self.build
        client.queue(json(rec))
    }
    #endif
    private let stripH: CGFloat = 32
    // The middle of the strip's text, below the view's top. Sometimes the host draws a 17 pt cap with rounded corners
    // above this view, and sometimes not. The cap is there after Apple's English keyboard, and not after the emoji
    // keyboard or on a fresh open (iOS bug FB21449121, developer.apple.com/forums/thread/843093; the Simulator shows
    // it too). The keyboard's own window and views are the same in both cases, so the code cannot tell which.
    // One middle must do for both: with no cap, the grey above the bar is 0..25 pt (centre 12.5); with the cap,
    // -17..25 pt (centre 4). 9.5 pt is between the two. At 7 pt (centred for the cap) the text touched the top edge
    // when the cap was missing.
    private let stripMid: CGFloat = 9.5
    // The bar's middle: halfway between the bottom of the strip's text and the tops of the keys, so that the gaps are
    // even. The text's glyphs reach about 7 pt below its middle; a key's top is KeysView.insetY below the strip.
    // So: text to 16.5 pt, bar 24.75..28.75 pt, keys from 37 pt. A bar on the strip's bottom, 5 pt above the keys,
    // looks crowded against them.
    private var barMid: CGFloat { (stripMid + 7 + stripH + KeysView.insetY) / 2 }
    // The strip's row of views (the globe, the flag, the text): as tall as the grey above the bar, on stripMid.
    private let strip = UIStackView()
    private var stripBottom: CGFloat { stripMid + (stripH - Self.barH) / 2 }
    // The keys take a touch that lands above them, up to the strip (KeysView.reachUp): a tap aimed at the top row
    // that lands a little high would otherwise hit nothing. While the keyboard slides in, iOS gives it no touches.
    // Then, for about a quarter of a second, the point that iOS gives for a touch is up to 42 pt higher than the
    // finger on the keys (measured in the Simulator), and a tap on the top row lands on the strip. So from
    // viewWillAppear until `landingMs` after viewDidAppear, the strip takes no touches and the keys take every
    // touch above them.
    private static let landingMs = 500
    private var landed: Task<Void, Never>?
    private static let idleMs = 350  // the pause with no finger down before the exact decode
    private static let dotMs = 1000.0  // two quick spaces after a word type ". " (kb/decoder.py, dot_ms)
    // Some apps run a write's deletes before the insert of a write that came a few ms earlier. Two writes 3 to 11 ms
    // apart then leave text that no write meant: "cr" in place of "xy", then "cat" in place of "cr", give "thcrcat"
    // for "the cat".
    // An insert 130 ms before a write ran in order. So a write that deletes waits until `holdMs` after the last
    // insert, and then writes the newest text. A write that only inserts goes at once.
    private static let holdMs = 100.0
    private var lastInsert = 0.0  // the last insert of a message's text, on CACurrentMediaTime
    private var holdTask: Task<Void, Never>?  // the write that waits, if any
    #if KB_DEV
    private var heldWrites = 0  // this message's writes that waited, and the longest wait, for its log record
    private var heldMaxMs = 0.0
    private var lastWrite = 0.0  // the last write of a message's text, on CACurrentMediaTime
    #endif

    // The shift key, as on iOS: a tap capitalizes the next word, a quick second tap locks capitals until the next
    // tap. A touch keeps the state it began with (TouchEvent.shift), and the decoder applies it.
    private var shift: String? { didSet { keys.shift = shift } }
    private var lastShift = Date.distantPast
    // Cursor moves from a hold on the space bar wait in `cursorDue` until the message has ended.
    private var cursorReady = true
    private var cursorDue = 0
    #if KB_DEV
    private static let noFullAccess = "Turn on Allow Full Access for this keyboard in Settings: it sends the typing log."
    // The readers of data/log (kb/yardstick.py and others) take every "send" as the user's own typing. So a message
    // sent in the Simulator, where only tests run, is logged as "test", with the source "ios-sim".
    #if targetEnvironment(simulator)
    private static let simulator = true
    #else
    private static let simulator = false
    #endif
    #endif

    // The message being typed.
    private var events: [TouchEvent] = []
    private var nextID = 0
    private var seq = 0  // counts changes to the touches, over all messages
    private var message = 0  // counts messages: a reply for an earlier message is dropped
    private var beforeEnd: Character?  // the last character before the message
    /// The space the keyboard puts between the text before and the message. A swipe or a tapped space after a
    /// word gets one, and so do taps after ".", ",", "!", "?", ";" or ":". Letter taps right after a letter or a
    /// digit get none: they may continue the word, as on iOS. With a space before every message after a word, a word
    /// typed as two messages would split in two. Where the decoder reads such taps as a new word, its text starts with
    /// the space.
    private var sep: String {
        guard !edit, let c = beforeEnd, !c.isWhitespace, let first = liveEvents.first else { return "" }
        if isSpace(first) && startsWithDot { return "" }  // two quick spaces after the word before: ". "
        if first.type == "swipe" || isSpace(first) || ".,!?;:".contains(c) { return " " }
        return ""
    }
    /// The message starts with ". " for two quick spaces after the word before it: as the newest decode of its first
    /// two touches or more has it, else by the nearest keys. The decoder reads a space tap by the typist's fitted
    /// offsets, so the two can differ.
    private var startsWithDot: Bool {
        let live = liveEvents
        if let d = newestDecode(live), d.ids.count >= 2 { return d.text.hasPrefix(".") }
        return isDot(live, 1)
    }
    // The text before the message, as much as the app gives (at most `beforeMax` characters). The judge reads it
    // first, so a word fixed in mid-sentence is read in its sentence.
    private var before = ""
    static let beforeMax = 2000
    // For the typing log (Debug build only), so that a fix can be paired with the message it fixes: this message's id,
    // the text after the cursor at its start, and the last logged message with the time it ended.
    private var msgID = ""
    private var after = ""
    // An edit (KBDecoder.Edits): a message typed with text after the cursor, or right after deletions at the cursor.
    // Its window, the end of the field before the cursor that the decoder may write again ("it.", "are. "), is the
    // message's from its start: `before` is the field before the window, and `shown` starts as the window. The decoder
    // reads `after`, and `msgDeleted`: what the user deleted at the cursor just before the message.
    private var edit = false, window = "", msgDeleted = ""
    // The deletions at the cursor outside any message since the last message or cursor move, in the field's order, and
    // the field before the cursor after the last of them. A message that starts with the field so is right after them.
    private var deletedHere = "", deletedAt = ""
    // The case of the word after the cursor (Edits.fixCase), when an edit or a run of deletions goes quiet. An edit
    // that turns "it." into "it's" leaves "Not" after it, and a deleted period too. `caseWas` is the text before the
    // cursor before the run of deletions.
    private var caseWas = "", caseTask: Task<Void, Never>?
    static let caseQuietMs = 400
    private var prevMsg: String?
    private var prevEnd = Date.distantPast
    static let afterMax = 500
    #if KB_DEV
    // Edits that no message makes: a backspace with no touches of a message, a cursor move, a selection. The log gets
    // one "edit" record per burst, `editQuietMs` after its last change. Without these records, a space between two
    // words can go away, and the log cannot say how.
    private var editDeleted = ""  // the characters that this burst deleted, in the field's order
    private var editTask: Task<Void, Never>?
    private var editLast = "\u{0}\u{0}"  // the field around the cursor in the last "edit" record; an empty field logs nothing
    private var editPending = false  // a burst has started and is not yet logged
    private static let editQuietMs = 500
    private static let editSpan = 80  // the characters of the field logged on each side of the cursor
    // The field that the keyboard types into. iOS does not name the host app. It gives an id for the text input
    // (documentIdentifier) and the field's traits. A "field" record goes to the log when the keyboard appears, and
    // when the id changes while the keyboard is up (logField).
    private var shownNow = false  // between viewDidAppear and viewWillDisappear
    private let madeAt = CACurrentMediaTime()  // when iOS made this controller, on the clock of the touches' times
    private var appearedAt = 0.0  // viewDidAppear, on the same clock
    private var willAppearAt = 0.0  // viewWillAppear, on the same clock: the keyboard starts to slide in
    // Whether the keys showed. The keyboard can stay blank until the user leaves the app. The "disappear" record
    // gives the first draw of the keys and the frames that the main thread made from viewWillAppear on (a display
    // link, for `frameWatchS` at most). Keys drawn with steady frames point at iOS; no draw, or a long gap between
    // frames, points at this keyboard.
    private var drawnAt = 0.0
    private var drawnH = 0.0  // the keys' height at that draw
    private var draws = 0  // the keys' draws since viewWillAppear, and the height at the last of them
    private var lastDrawH = 0.0
    private var frameLink: CADisplayLink?
    private var frames = 0
    private var firstFrame = 0.0
    private var lastFrame = 0.0
    private var frameGapMax = 0.0
    private static let frameWatchS = 5.0
    private var shownTouches = 0  // the touches on the keys since viewDidAppear
    private var firstTouchMs = 0.0  // the first of them, in ms on the same clock; 0 if none
    private static var appears = 0  // the appearances in this process; the first is a cold start
    private var fieldDoc = ""  // the document id in the last "field" record
    private var msgDoc = ""  // the document id and the traits at the start of the message being typed
    private var msgTraits: [String: String] = [:]
    #endif
    private var shown = ""  // what this message has put before the cursor, `sep` included
    // This message's decodes, oldest first. `head` is the text before the word in progress (TouchDecoder.head).
    private var decodes: [Decoded] = []
    /// A decode of the message's first touches `ids`. For an edit, `back` is how much of the window its text takes the
    /// place of (TouchDecoder.Result.back); `text` and `head` follow the rest of the window.
    private typealias Decoded = (ids: [Int], text: String, head: String?, final: Bool, back: Int)
    // The word in progress shows its keys as typed, so that it does not change under the finger, and so that a
    // prefix typed in a search field to get the app's suggestions stays as typed. Its decoded reading replaces it
    // when the word ends (a space, a mark, a swipe), at return or a cursor move, or `revealMs` after the last touch
    // with the exact decode in. In a search field it waits for the word's end. A message's last word is often sent
    // with the app's own button, which the keyboard does not see: of 358 phone sends, 27 ended in a word that only
    // the exact decode fixed. The time from their last tap to the send was p10 1.0 s, p50 2.0 s.
    private static let revealMs = 1000
    private var revealed = false  // the word in progress shows as decoded
    private var revealDue = false  // `revealMs` has passed: the word shows as decoded once the exact decode is in
    private var revealTask: Task<Void, Never>?
    private var decodedSeq = -1
    private var finalSeq = -1
    private var failedSeq = -1
    private var wantFinal = false
    private var inflight = false
    private var inflightStoppable = false  // the decode in flight is an exact one at a pause: a new touch stops it
    private var awaiting = 0  // a send or a cursor hold waits for the exact decode (awaitFinal): no touch stops it
    private var idle: Task<Void, Never>?
    private var repeatTask: Task<Void, Never>?
    private var literal = ""
    private var model = ""
    // The strip above the keys shows the readout of the message (the keys hit, with a cursor), or this note: an
    // error from the server, until the next decode lands.
    private var note: String?
    // The strip as drawn: the live touch each character shows, with its x span in the label; and the label's width.
    private var stripCells: [(event: TouchEvent?, x0: CGFloat, x1: CGFloat)] = []
    private var stripW: CGFloat = -1
    // The bar between the strip's text and the keys (showSettle, barMid): a slow orange pulse while the text in the
    // field can still change, red when the decode failed, else green. The green bar at rest also tells this keyboard from
    // the system's. The bar is as wide as the keyboard: a small spinner and dot at the strip's end were too small to
    // see while typing. `down` holds the touches whose finger is still on the keys.
    private let bar = UIView()
    private let barFill = CALayer()  // the whole bar, in the state's colour
    private static let barH: CGFloat = 4
    private var down: Set<Int> = []
    private var settled = Settle.none
    #if KB_DEV
    // The flag: it marks a message that was hard to type or came out wrong. The judge's training leaves a flagged
    // send out (kb/yardstick.labelled_sends, Learner.load). A cursor move splits a message into pieces, each with its
    // own id: the flag covers the pieces typed since the last send. With no message being typed, it goes on the last
    // message sent. Each tap also records where the user was (flagPoint), and a hold takes the flag off.
    private let flagButton = UIButton(type: .system)
    private var pieces: [String] = []  // the ids of the logged pieces of the message being typed
    private var pieceText = ""  // the last logged piece's text, for the note
    private var piecesFlagged = false
    private static let maxPieces = 10
    #endif

    /// One session id for this keyboard, kept between launches, so the decoder keeps its fit to this typist.
    private let session: String = {
        let d = UserDefaults.standard
        if let s = d.string(forKey: "session") { return s }
        let s = "ios-" + UUID().uuidString.prefix(8).lowercased()
        d.set(s, forKey: "session")
        return s
    }()

    private var liveEvents: [TouchEvent] { events.filter { !$0.deleted } }

    // Other words for a word in the field, as the system keyboard shows them (KBDecoder, Alternatives.swift). While
    // one word is selected, or the cursor sits right after a word with more text after the cursor, and no message
    // is being typed, the strip shows other words for it. A tap on one puts it in place of the word. `recent` keeps
    // the touches of the last few messages, so that a word that this keyboard typed gets the other readings of its
    // own touches. Any other word gets words near its spelling.
    private struct Recent {
        let msg: String
        let events: Data  // the touches, as the decoder reads them
        let before: String
        var text: String  // the message as it is in the field; a pick changes it
    }
    private var recent: [Recent] = []
    private static let recentMax = 8
    private struct Pick {
        let word: String, before: String, after: String  // the word, and the field around it
        var from: (msg: String, start: Int, end: Int)?  // the recent message with the word, and the word's characters in it
        var cursor = false  // the word ends at the cursor, and nothing is selected
        var alts: [String]?  // nil while the decoder works
        var route = "", ms = 0.0  // for the typing log: what gave the words, and how long it took
        func same(_ o: Pick) -> Bool { word == o.word && before == o.before && after == o.after && cursor == o.cursor }
    }
    private var pick: Pick?
    // A cursor drag, a held backspace and a swap's own edits each move the cursor many times in a row. The decoder
    // gets the word only after the cursor stays this long, so a run of moves asks it once.
    private static let pickWaitMs = 150
    private var pickCells: [(word: String, x0: CGFloat, x1: CGFloat)] = []  // the words as drawn in the strip

    // MARK: view

    override func viewDidLoad() {
        super.viewDidLoad()
        (view as? UIInputView)?.allowsSelfSizing = true
        view.backgroundColor = Palette.board
        keys.delegate = self
        #if KB_DEV
        keys.onDraw = { [weak self] in
            guard let self else { return }
            self.draws += 1
            self.lastDrawH = self.keys.bounds.height
            guard self.drawnAt == 0 else { return }
            self.drawnAt = CACurrentMediaTime()
            self.drawnH = self.keys.bounds.height
        }
        #endif
        keys.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(keys)

        globe.setImage(UIImage(systemName: "globe"), for: .normal)
        globe.tintColor = Palette.text
        globe.addTarget(self, action: #selector(handleInputModeList(from:with:)), for: .allTouchEvents)
        status.font = .monospacedSystemFont(ofSize: 15, weight: .regular)
        status.textColor = .label
        status.lineBreakMode = .byClipping  // render() fits the line to the width itself
        status.isUserInteractionEnabled = true
        status.addGestureRecognizer(UITapGestureRecognizer(target: self, action: #selector(stripTapped)))
        status.setContentHuggingPriority(.defaultLow, for: .horizontal)
        status.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        var items: [UIView] = [globe, status]
        #if KB_DEV
        // At the strip's left end: a high tap meant for "p", at the right end, would flag a message.
        flagButton.addTarget(self, action: #selector(flagTapped), for: .touchUpInside)
        flagButton.addGestureRecognizer(UILongPressGestureRecognizer(target: self, action: #selector(flagHeld)))
        flagButton.setPreferredSymbolConfiguration(UIImage.SymbolConfiguration(pointSize: 15), forImageIn: .normal)
        items.insert(flagButton, at: 1)
        #endif
        items.forEach(strip.addArrangedSubview)
        strip.axis = .horizontal
        strip.spacing = 8
        strip.alignment = .center
        strip.isLayoutMarginsRelativeArrangement = true
        strip.directionalLayoutMargins = NSDirectionalEdgeInsets(top: 0, leading: 10, bottom: 0, trailing: 10)
        strip.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(strip)

        bar.isUserInteractionEnabled = false
        bar.clipsToBounds = true
        bar.translatesAutoresizingMaskIntoConstraints = false
        barFill.anchorPoint = CGPoint(x: 0, y: 0.5)
        bar.layer.addSublayer(barFill)
        view.addSubview(bar)
        // The bar's colours are CGColors, which do not follow light and dark mode by themselves.
        registerForTraitChanges([UITraitUserInterfaceStyle.self]) { (self: Self, _) in self.drawBar(animated: false) }

        NSLayoutConstraint.activate([
            // The stack is as tall as the grey above the bar and centred on stripMid. Its top is 4.5 pt above
            // the view, but no glyph reaches there. A stack only 14 pt tall cut the descenders of the strip's text.
            strip.centerYAnchor.constraint(equalTo: view.topAnchor, constant: stripMid),
            strip.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            strip.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            strip.heightAnchor.constraint(equalToConstant: stripH - Self.barH),
            globe.widthAnchor.constraint(equalToConstant: 28),
            bar.centerYAnchor.constraint(equalTo: view.topAnchor, constant: barMid),
            bar.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            bar.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            bar.heightAnchor.constraint(equalToConstant: Self.barH),
            keys.topAnchor.constraint(equalTo: view.topAnchor, constant: stripH),
            keys.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            keys.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            keys.bottomAnchor.constraint(equalTo: view.bottomAnchor, constant: -2),
        ])
        #if KB_DEV
        NSLayoutConstraint.activate([
            flagButton.widthAnchor.constraint(equalToConstant: 30),
            flagButton.heightAnchor.constraint(equalToConstant: stripH - Self.barH),  // the stack's height
        ])
        #endif
        let h = view.heightAnchor.constraint(equalToConstant: 250)
        h.priority = UILayoutPriority(999)
        h.isActive = true
        height = h
        landing(false)
        #if KB_DEV
        // A blank keyboard can leave no record: the appear record waits in memory until the keyboard closes. This one
        // goes to the outbox (on disk) at once, so the next process sends it: iOS made this controller.
        var load = launchInfo()
        load["vc_ms"] = nil
        load["will_ms"] = nil
        logField("load", extra: load)
        client.flush()
        #endif
    }

    /// While the keyboard lands (see `landingMs`), every touch above the keys goes to the keys. Else only a touch
    /// in the gap between the strip and the keys does, and the strip takes its own.
    private func landing(_ on: Bool) {
        strip.isUserInteractionEnabled = !on
        keys.reachUp = on ? stripH : stripH - stripBottom
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        landed?.cancel()
        landing(true)
        #if KB_DEV
        willAppearAt = CACurrentMediaTime()
        lastFrame = willAppearAt
        (frames, firstFrame, frameGapMax, draws) = (0, 0, 0, 0)  // iOS can show one controller twice
        frameLink?.invalidate()
        frameLink = CADisplayLink(target: self, selector: #selector(frameTick))
        frameLink?.add(to: .main, forMode: .common)
        #endif
    }

    #if KB_DEV
    /// The window that iOS gave the keyboard. In a blank keyboard (12-01), the keys drew at the right height with
    /// steady frames, and the grey on the screen was not the keyboard's own colour. So iOS may not show this window:
    /// its scene state (-1 unattached, 0 active, 1 inactive, 2 background), size, alpha, and the light or dark style.
    private func windowState() -> [String: Any] {
        let w = view.window
        return [
            "win": w != nil, "win_h": Int(w?.bounds.height ?? -1), "win_hidden": w?.isHidden ?? true,
            "win_alpha": Double(w?.alpha ?? -1), "scene": w?.windowScene?.activationState.rawValue ?? -9,
            "view_alpha": Double(view.alpha), "view_hidden": view.isHidden,
            "style": traitCollection.userInterfaceStyle.rawValue,
        ]
    }

    @objc private func frameTick(_ link: CADisplayLink) {
        let now = CACurrentMediaTime()
        frameGapMax = max(frameGapMax, now - lastFrame)
        lastFrame = now
        if firstFrame == 0 { firstFrame = now }
        frames += 1
        if now - willAppearAt > Self.frameWatchS {
            link.invalidate()
            frameLink = nil
        }
    }
    #endif

    override func viewWillLayoutSubviews() {
        super.viewWillLayoutSubviews()
        globe.isHidden = !needsInputModeSwitchKey
        let w = view.bounds.width
        guard w > 0 else { return }
        // The geometry: key width = keyboard width / 10 (at most 560 pt in all), row = key width x 1.35.
        var rowH = min(w, 560) / CGFloat(layout.width) * CGFloat(layout.rowAspect)
        if traitCollection.verticalSizeClass == .compact { rowH = min(rowH, 40) }  // landscape: keep the keys short
        let h = (stripH + rowH * CGFloat(layout.rows) + 2).rounded()
        if let height, abs(height.constant - h) > 0.5 { height.constant = h }
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        if status.bounds.width != stripW { render() }
        if barFill.bounds.width != bar.bounds.width { drawBar(animated: false) }
    }


    override func selectionDidChange(_ textInput: (any UITextInput)?) {
        super.selectionDidChange(textInput)
        if shown.isEmpty { render() }
        noteEdit()
        checkSelection()
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        // The system's edge gestures hold back touches on the outer keys. Let the touches through at once.
        view.window?.gestureRecognizers?.forEach { $0.delaysTouchesBegan = false }
        keys.returnLabel = returnLabel()
        render()
        drawBar(animated: false)  // the system takes away layer animations while the keyboard is hidden
        LocalDecoder.shared.preload()
        checkSelection()
        landed = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(KeyboardViewController.landingMs))
            guard let self, !Task.isCancelled else { return }
            self.landing(false)
        }
        #if KB_DEV
        shownNow = true
        appearedAt = CACurrentMediaTime()
        shownTouches = 0
        firstTouchMs = 0
        Self.appears += 1
        logField("appear", extra: launchInfo().merging(windowState()) { a, _ in a })
        client.flush()  // to the outbox now, as the load record; it also sends the batches that waited
        #endif
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        landed?.cancel()
        caseTask?.cancel()  // the field may be another's when the keyboard comes back
        #if KB_DEV
        shownNow = false
        #endif
        down = []
        logEdit()
        flushWrite()
        endMessage("dismissed")
        pick = nil
        #if KB_DEV
        // How long the keyboard was up, and whether the keys got a touch. A keyboard that appears and goes again with
        // no touch can be one that the user gave up on. The flush puts the record in the outbox now: iOS can end the
        // process while the keyboard is hidden.
        var gone: [String: Any] = [
            "appears": Self.appears, "shown_ms": Int((CACurrentMediaTime() - appearedAt) * 1000),
            "touches": shownTouches,
        ]
        if firstTouchMs > 0 { gone["first_touch_ms"] = Int(firstTouchMs - appearedAt * 1000) }
        // From viewDidAppear: the keys' first draw and the first frame (negative: before it). The frames and the
        // longest gap between them (the first gap from viewWillAppear) cover at most `frameWatchS`.
        if drawnAt > 0 {
            gone["drawn_ms"] = Int((drawnAt - appearedAt) * 1000)
            gone["keys_h"] = Int(drawnH)
        }
        if firstFrame > 0 { gone["first_frame_ms"] = Int((firstFrame - appearedAt) * 1000) }
        gone["frames"] = frames
        gone["frame_gap_max_ms"] = Int(frameGapMax * 1000)
        // The heights now. At the first draw the keys can be as tall as the screen, before the height constraint
        // (viewWillLayoutSubviews) takes effect. A keyboard that stays that tall may be one that shows blank.
        gone["keys_h_end"] = Int(keys.bounds.height)
        gone["view_h"] = Int(view.bounds.height)
        gone["height_c"] = Int(height?.constant ?? -1)
        gone["draws"] = draws
        gone["last_draw_h"] = Int(lastDrawH)
        gone.merge(windowState()) { a, _ in a }
        frameLink?.invalidate()
        frameLink = nil
        logField("disappear", extra: gone)
        client.flush()
        #endif
    }

    override func textDidChange(_ textInput: (any UITextInput)?) {
        super.textDidChange(textInput)
        #if KB_DEV
        defer { checkField() }  // after the message's end below, so that the old field's piece is logged first
        #endif
        defer { checkSelection() }  // after the message's end below: a selection ends the message being typed
        keys.returnLabel = returnLabel()
        noteEdit()
        guard !shown.isEmpty else { return render() }
        let before = textDocumentProxy.documentContextBeforeInput ?? ""
        let after = textDocumentProxy.documentContextAfterInput ?? ""
        if before.isEmpty && after.isEmpty {
            endMessage(movingField() ? "switch" : "cleared")  // "cleared": the app sent the message, or cleared it
        } else if !fieldMatches() {
            endMessage("moved")
        }
    }

    /// Whether iOS is moving the input to another field. For about 15 ms after a tap on another field, iOS shows an
    /// empty field with no document id (seen in Contacts). The message then ends as a "switch", not as a send. When
    /// an app sends a message and empties its field, the id stays. The message ends either way, so only the Debug
    /// build's log tells the two apart.
    private func movingField() -> Bool {
        #if KB_DEV
        return docID().isEmpty
        #else
        return false
        #endif
    }

    // MARK: touches (KeysViewDelegate)

    func touchBegan(layer: String, point: [Double]) -> TouchEvent {
        stopExact()
        caseTask?.cancel()
        pick = nil  // the touches type over the selection
        idle?.cancel()  // a finger is down, so the message is not finished: no exact decode yet
        revealTask?.cancel()  // and the word in progress stays as typed
        revealDue = false
        closeForCursor()
        if !events.isEmpty && !fieldMatches() { endMessage("moved") }
        #if KB_DEV
        checkField()
        shownTouches += 1
        if firstTouchMs == 0 { firstTouchMs = point[2] }
        #endif
        logEdit()  // the edits before this touch go to the log before its message
        if events.isEmpty { startMessage() }
        let e = TouchEvent(id: nextID, layer: layer, pts: [point])
        nextID += 1
        if layer == "abc", let s = shift {
            e.shift = s
            if s == "once" { shift = nil }
        }
        events.append(e)
        down.insert(e.id)
        showSettle()
        return e
    }

    func touchEnded(_ e: TouchEvent) {
        down.remove(e.id)
        // As on iOS: in the 123 and #+= layers, a space or an apostrophe takes the keyboard back to the letters.
        if e.layer != "abc" && e.type == "tap" && keys.layerName == e.layer && [" ", "'"].contains(nearest(e)) {
            keys.layerName = "abc"
        }
        if events.contains(where: { $0 === e }) { changed() }
    }

    func spaceFlick(left: Bool, _ e: TouchEvent?) {
        if let e {
            let began = events.count == 1 && events[0] === e  // the flick began a message: the flick was all of it
            down.remove(e.id)
            events.removeAll { $0 === e }
            if began { resetMessage() }
        }
        // The touch-down stopped the idle timer. A flick left does nothing, and leaves the message as it was.
        if !liveEvents.isEmpty && finalSeq != seq { scheduleIdle() }
        if !left { flickRight() }
        showSettle()
    }

    func cursorBegan(_ e: TouchEvent) {
        down.remove(e.id)
        events.removeAll { $0 === e }  // the hold is not a space
        seq += 1
        showSettle()
        cursorReady = false
        let m = message
        Task { [weak self] in
            guard let self else { return }
            await self.awaitFinal(m)
            await self.awaitWrite(m)
            if m == self.message {
                self.closeForCursor()
            } else {  // the message ended another way (the keyboard went away): drop the moves
                self.cursorReady = true
                self.cursorDue = 0
            }
        }
    }

    /// End the message that the hold on the space bar interrupted, then make the cursor moves that waited. A new
    /// touch calls it too, if the finger came up before the exact decode came back.
    private func closeForCursor() {
        guard !cursorReady else { return }
        if liveEvents.isEmpty {
            apply("", now: true)
            resetMessage()
        } else {
            revealed = true
            apply(target(), now: true)
            endMessage("cursor")
        }
        cursorReady = true
        if cursorDue != 0 { textDocumentProxy.adjustTextPosition(byCharacterOffset: cursorDue) }
        cursorDue = 0
    }

    func cursorMoved(_ n: Int) {
        if cursorReady {
            textDocumentProxy.adjustTextPosition(byCharacterOffset: n)
            render()
            noteEdit()
        } else {
            cursorDue += n
        }
    }

    func controlDown(_ c: String) {
        idle?.cancel()
        closeForCursor()
        guard c == "bksp" else { return }
        stopExact()
        backspace()
        repeatTask?.cancel()
        repeatTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(450))
            while let self, !Task.isCancelled {
                self.backspace()
                try? await Task.sleep(for: .milliseconds(90))
            }
        }
    }

    func controlUp(_ c: String) {
        switch c {
        case "bksp":
            repeatTask?.cancel()
            repeatTask = nil
        case "layer":
            keys.layerName = keys.layerName == "abc" ? "123" : "abc"
            shift = nil
        case "sym", "nums":  // the 123 layer's "#+=" key, and the "123" key that comes back (kb/layout.json)
            keys.layerName = c == "sym" ? "sym" : "123"
        case "shift":
            let now = Date()
            if shift == "lock" {
                shift = nil
            } else if shift == "once" && now.timeIntervalSince(lastShift) < 0.35 {
                shift = "lock"
            } else {
                shift = shift == nil ? "once" : nil
            }
            lastShift = now
        case "send":
            returnKey()
            return
        default:
            break
        }
        if !liveEvents.isEmpty && finalSeq != seq { scheduleIdle() }
    }

    // MARK: the message

    private func startMessage() {
        let text = textDocumentProxy.documentContextBeforeInput ?? ""
        beforeEnd = text.last
        before = String(text.suffix(Self.beforeMax))
        after = String((textDocumentProxy.documentContextAfterInput ?? "").prefix(Self.afterMax))
        msgDeleted = Self.sameEnd(text, deletedAt) ? deletedHere : ""
        (deletedHere, deletedAt) = ("", "")
        edit = Edits.isEdit(after: after, deleted: msgDeleted)
        window = edit ? Edits.window(before: before, after: after, deleted: msgDeleted) : ""
        if !window.isEmpty {  // the window is the message's: the decode may write it again
            before = Edits.str(before.unicodeScalars.dropLast(window.unicodeScalars.count))
            shown = window
        }
        msgID = String(UUID().uuidString.prefix(8)).lowercased()
        #if KB_DEV
        msgDoc = docID()
        msgTraits = traits()
        #endif
    }

    private func backspace() {
        guard let e = events.last(where: { !$0.deleted }) else {
            deleteOutside()  // no touches of this message left: delete the text before it
            render()
            return
        }
        if !fieldMatches() {
            endMessage("moved")
            deleteOutside()
            return
        }
        // A word that shows as decoded stays so: a backspace over the space after it does not bring back its keys.
        let live = liveEvents
        let keep = revealed || runStart(live) == live.count
        e.deleted = true
        e.deletedAt = Int64(Date().timeIntervalSince1970 * 1000)
        changed(keep: keep)
    }

    private func returnKey() {
        let m = message
        Task { [weak self] in
            guard let self else { return }
            await self.awaitFinal(m)
            if m == self.message && !self.liveEvents.isEmpty {  // return ends the word in progress
                self.revealed = true
                self.apply(self.target())
            }
            await self.awaitWrite(m)
            if m == self.message { self.endMessage("return") }
            self.textDocumentProxy.insertText("\n")
            self.lastInsert = CACurrentMediaTime()
        }
    }

    /// Ask for the exact decode of message `m`, and wait for it (up to 3 s).
    private func awaitFinal(_ m: Int) async {
        guard m == message && !liveEvents.isEmpty && finalSeq != seq else { return }
        awaiting += 1
        defer { awaiting -= 1 }
        idle?.cancel()
        decode(final: true)
        let until = Date().addingTimeInterval(3)
        while m == message && finalSeq != seq && failedSeq != seq && Date() < until {
            try? await Task.sleep(for: .milliseconds(30))
        }
    }

    /// `keep`: a word that shows as decoded stays so (a backspace).
    private func changed(keep: Bool = false) {
        seq += 1
        idle?.cancel()
        wantFinal = false
        scheduleReveal(keep: keep)
        if liveEvents.isEmpty {  // every touch of the message is deleted
            apply(window, now: true)  // an edit's window as it was
            let (gone, at) = (msgDeleted, before + window)
            resetMessage()
            (deletedHere, deletedAt) = (gone, at)  // the deletions before the message go on
            return
        }
        render()
        apply(target())
        decode(final: false)
        scheduleIdle()
    }

    /// The word in progress keeps its keys as typed until `revealMs` after this change (revealMs), or stays as
    /// decoded (`keep`).
    private func scheduleReveal(keep: Bool = false) {
        revealed = keep
        revealDue = false
        revealTask?.cancel()
        revealTask = nil
        let p = textDocumentProxy
        if keep || p.keyboardType == .webSearch || [.search, .google, .yahoo].contains(p.returnKeyType ?? .default) {
            return
        }
        let m = message
        revealTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(KeyboardViewController.revealMs))
            guard let self, !Task.isCancelled, m == self.message, self.down.isEmpty else { return }
            self.revealDue = true
            if self.finalSeq == self.seq {
                self.revealed = true
                self.apply(self.target())
            }
        }
    }

    private func scheduleIdle() {
        idle?.cancel()
        idle = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(KeyboardViewController.idleMs))
            guard let self, !Task.isCancelled else { return }
            self.decode(final: true)
        }
    }

    /// What the field should show now: the newest decode of the touches so far, then the nearest keys of the taps
    /// that no decode has covered yet. A swipe shows nothing until a decode covers it.
    private func target() -> String {
        let live = liveEvents
        guard !live.isEmpty else { return window }
        var text = "", used = 0, back = 0
        if let d = newestDecode(live), !d.ids.isEmpty {
            used = d.ids.count
            back = d.back
            // The decode's word in progress (from touch p on) shows its keys, after the decode's text before it,
            // until the decode of its end (a later touch) or `revealed`.
            let p = runStart(Array(live.prefix(used)))
            if let head = d.head, p < used, !revealed {
                var word = live[p..<used].map { $0.shift != nil ? nearest($0).uppercased() : nearest($0) }.joined()
                // The decode's capital at a sentence's start: "also" shows "Also" at once, as iOS's shift gives it.
                if d.text.hasPrefix(head), d.text.dropFirst(head.count).first?.isUppercase == true {
                    word = word.prefix(1).uppercased() + word.dropFirst()
                }
                text = head + word
            } else {
                text = d.text
                if !text.isEmpty && isSpace(live[used - 1]) { text += " " }  // the decode drops a trailing space
            }
        }
        for k in used..<live.count where live[k].type == "tap" {
            let c = nearest(live[k])
            if c == " " && (text.isEmpty || text.hasSuffix(" ")) {
                if text.hasSuffix(" ") && !text.hasSuffix(". ") && isDot(live, k) { text = String(text.dropLast()) + ". " }
                if text.isEmpty && k == 1 && startsWithDot { text = ". " }  // after the word before the message (sep)
                continue
            }
            text += live[k].shift != nil ? c.uppercased() : c
        }
        if edit {  // the decode's text follows the window less `back`; its spaces are its own
            let base = Edits.str(window.unicodeScalars.dropLast(min(back, window.unicodeScalars.count)))
            if text.isEmpty { return base + (live.allSatisfy(isSpace) && base.last.map { !$0.isWhitespace } == true ? " " : "") }
            return base + text
        }
        // A message of space taps only puts its space in at once, as iOS does: the user may be splitting two words.
        // A space that waits for a letter is lost at a cursor move or a dismissal.
        if text.isEmpty { return live.allSatisfy(isSpace) ? sep : "" }
        // After a word in the field, the decode starts with a space when its first word is a new word, not the end of
        // that word (the decoder's word_end). The keyboard's own space for a space tap or a swipe makes it one too many.
        if !sep.isEmpty && text.hasPrefix(" ") { text.removeFirst() }
        return sep + text
    }

    /// An edit's window less what the newest decode takes the place of, and how much that is (in unicode scalars). If
    /// the field does not show that part of the window, the whole window.
    private func windowKept() -> (kept: String, back: Int) {
        let n = window.unicodeScalars.count, back = min(newestDecode(liveEvents)?.back ?? 0, n)
        let kept = Edits.str(window.unicodeScalars.dropLast(back))
        return shown.hasPrefix(kept) ? (kept, back) : ("", n)
    }

    /// The newest decode of the first touches of `live`.
    private func newestDecode(_ live: [TouchEvent]) -> Decoded? {
        let ids = live.map(\.id)
        return decodes.last(where: { $0.ids.count <= ids.count && Array(ids.prefix($0.ids.count)) == $0.ids })
    }

    /// Touches k - 1 and k are two quick space taps after a word: they type ". ", as the decoder will. The word can
    /// be in the field before the message: a cursor move or an edit ends a message.
    private func isDot(_ live: [TouchEvent], _ k: Int) -> Bool {
        guard k >= 1, k < live.count, isSpace(live[k]), isSpace(live[k - 1]),
              live[k].pts[0][2] - live[k - 1].pts[0][2] <= Self.dotMs
        else { return false }
        if k == 1 { return beforeEnd.map { $0.isLetter || $0.isNumber } == true }
        let w = live[k - 2]
        return w.type == "swipe" || nearest(w).first.map { $0.isLetter || $0.isNumber } == true
    }

    /// The first of the message's trailing letter taps: the word in progress (TouchDecoder.runStart).
    private func runStart(_ live: [TouchEvent]) -> Int {
        var p = live.count
        while p > 0, live[p - 1].type == "tap", live[p - 1].layer == "abc", nearest(live[p - 1]).allSatisfy(\.isLetter),
              !nearest(live[p - 1]).isEmpty { p -= 1 }
        return p
    }

    private func nearest(_ e: TouchEvent) -> String {
        layout.nearestChar(CGPoint(x: e.pts[0][0], y: e.pts[0][1]), layer: e.layer)?.c ?? ""
    }

    private func isSpace(_ e: TouchEvent) -> Bool { e.type == "tap" && nearest(e) == " " }

    /// Change the field from `shown` to `target`: delete back to the common start, then type the rest. A write that
    /// deletes within `holdMs` of the last insert waits, unless `now`. The wait then writes the newest `target()`.
    private func apply(_ target: String, now: Bool = false) {
        guard target != shown else {
            holdTask?.cancel()
            holdTask = nil
            return
        }
        if !fieldMatches() {
            endMessage("moved")
            return
        }
        let a = Array(shown), b = Array(target)
        var common = 0
        while common < a.count && common < b.count && a[common] == b[common] { common += 1 }
        let wait = Self.holdMs / 1000 - (CACurrentMediaTime() - lastInsert)
        if common < a.count && wait > 0 && !now {
            if holdTask == nil {
                let m = message
                #if KB_DEV
                heldWrites += 1
                heldMaxMs = max(heldMaxMs, wait * 1000)
                #endif
                holdTask = Task { [weak self] in
                    try? await Task.sleep(for: .seconds(wait))
                    guard let self, !Task.isCancelled else { return }
                    self.holdTask = nil
                    if m == self.message { self.apply(self.target()) }
                }
            }
            return
        }
        holdTask?.cancel()
        holdTask = nil
        for _ in common..<a.count { textDocumentProxy.deleteBackward() }
        if common < b.count {
            textDocumentProxy.insertText(String(b[common...]))
            lastInsert = CACurrentMediaTime()
        }
        #if KB_DEV
        lastWrite = CACurrentMediaTime()
        #endif
        shown = target
    }

    /// Makes the write that waits now, if there is one: before the keyboard goes away.
    private func flushWrite() {
        guard holdTask != nil else { return }
        holdTask?.cancel()
        holdTask = nil
        if !liveEvents.isEmpty { apply(target(), now: true) }
    }

    /// Waits for the write that waits, if there is one, at most `holdMs` and a margin. A send or a cursor move calls
    /// it first: a write at once could race the last insert.
    private func awaitWrite(_ m: Int) async {
        let until = Date().addingTimeInterval(Self.holdMs / 1000 + 0.1)
        while holdTask != nil && m == message && Date() < until {
            try? await Task.sleep(for: .milliseconds(10))
        }
        if m == message { flushWrite() }
    }

    /// Whether the text before the cursor still ends with what this message put there. The proxy can give only
    /// the end of a long text, and the app can change ' into a curly quote (smart punctuation).
    private func fieldMatches() -> Bool {
        guard !shown.isEmpty else { return true }
        let before = Self.plain(textDocumentProxy.documentContextBeforeInput ?? "")
        let mine = Self.plain(shown)
        return before.hasSuffix(mine) || (!before.isEmpty && mine.hasSuffix(before))
    }

    private static func plain(_ s: String) -> String {
        String(s.map { (c: Character) -> Character in
            switch c {
            case "\u{2018}", "\u{2019}": return "'"
            case "\u{201C}", "\u{201D}": return "\""
            default: return c
            }
        })
    }

    /// Deletes before the cursor outside any message: the selection if there is one, else one character. The Debug
    /// build keeps what went for the next "edit" record.
    private func deleteOutside() {
        let selected = textDocumentProxy.selectedText ?? ""
        let b = textDocumentProxy.documentContextBeforeInput ?? ""
        let gone = selected.isEmpty ? String(b.suffix(1)) : selected
        #if KB_DEV
        editDeleted = gone + editDeleted
        #endif
        if !Self.sameEnd(b, deletedAt) {  // the cursor moved since the last deletion: a new run
            deletedHere = ""
            caseWas = selected.isEmpty ? b : b + selected
        }
        deletedHere = gone + deletedHere
        deletedAt = selected.isEmpty ? String(b.dropLast()) : b
        textDocumentProxy.deleteBackward()
        noteEdit()
        scheduleCaseFix(was: caseWas)
    }

    /// Once the field is quiet, the word after the cursor in the case that its place calls for (Edits.fixCase). An
    /// edit's message ends first, as the word changes after it. The word changes only if the field, the message and
    /// the touches are as they were, and only after spaces: the proxy counts a move in characters.
    private func scheduleCaseFix(was: String) {
        caseTask?.cancel()
        let m = message, sq = seq
        caseTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(KeyboardViewController.caseQuietMs))
            guard let self, !Task.isCancelled else { return }
            let p = self.textDocumentProxy
            let before = p.documentContextBeforeInput ?? "", after = p.documentContextAfterInput ?? ""
            func still() -> Bool {
                !Task.isCancelled && self.down.isEmpty && m == self.message && sq == self.seq
                    && self.holdTask == nil && (p.selectedText ?? "").isEmpty
                    && p.documentContextBeforeInput ?? "" == before && p.documentContextAfterInput ?? "" == after
            }
            guard still(), !after.isEmpty,
                  let fix = try? await LocalDecoder.shared.fixCase(before: before, after: after, was: was), still(),
                  after.prefix(fix.lead).allSatisfy({ $0 == " " }) else { return }
            if !self.liveEvents.isEmpty {
                guard self.shown == self.target() else { return }
                self.endMessage("case")
            }
            let n = fix.lead + fix.old.count
            p.adjustTextPosition(byCharacterOffset: n)
            for _ in fix.old { p.deleteBackward() }
            p.insertText(fix.new)
            p.adjustTextPosition(byCharacterOffset: -n)
            self.noteEdit()
        }
    }

    /// Whether two texts before the cursor end alike: the proxy can give only the end of a long text, and how much of
    /// it can change with each edit.
    private static func sameEnd(_ a: String, _ b: String) -> Bool {
        !a.isEmpty && !b.isEmpty ? a.suffix(40) == b.suffix(40) : a.isEmpty && b.isEmpty
    }

    /// The field changed, or the cursor moved, with no message open: the "edit" record waits for a quiet spell.
    private func noteEdit() {
        #if KB_DEV
        guard events.isEmpty else { return }
        editPending = true
        editTask?.cancel()
        editTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(KeyboardViewController.editQuietMs))
            guard let self, !Task.isCancelled else { return }
            self.logEdit()
        }
        #endif
    }

    /// Logs the waiting burst: what it deleted, and the field around the cursor after it. A burst that deleted
    /// nothing and left the field as the last record showed it is skipped.
    private func logEdit() {
        #if KB_DEV
        guard editPending else { return }
        editPending = false
        editTask?.cancel()
        editTask = nil
        let p = textDocumentProxy
        let before = String((p.documentContextBeforeInput ?? "").suffix(Self.editSpan))
        let after = String((p.documentContextAfterInput ?? "").prefix(Self.editSpan))
        let selected = p.selectedText ?? ""
        let deleted = editDeleted
        editDeleted = ""
        let state = [before, selected, after].joined(separator: "\u{0}")
        guard !deleted.isEmpty || state != editLast else { return }
        editLast = state
        var rec: [String: Any] = [
            "kind": "edit", "source": Self.simulator ? "ios-sim" : "ios", "session": session,
            "deleted": deleted, "selected": selected, "before": before, "after": after, "doc": docID(),
            "ts": Date().timeIntervalSince1970,
        ]
        if let m = prevMsg { rec["prev"] = m }
        queue(rec)
        #endif
    }

    #if KB_DEV
    /// Logs the field that the keyboard types into: "appear" when the keyboard appears, "switch" when the document
    /// id changes while it is up. A waiting "edit" record goes to the log first. In the Simulator, the id changes
    /// each time the keyboard appears, even in the same field. So a reader compares the text around the cursor too.
    private func logField(_ why: String, extra: [String: Any] = [:]) {
        logEdit()
        let p = textDocumentProxy
        fieldDoc = docID()
        var rec: [String: Any] = [
            "kind": "field", "source": Self.simulator ? "ios-sim" : "ios", "session": session, "why": why,
            "doc": fieldDoc, "traits": traits(),
            "before": String((p.documentContextBeforeInput ?? "").suffix(Self.editSpan)),
            "after": String((p.documentContextAfterInput ?? "").prefix(Self.editSpan)),
            "ts": Date().timeIntervalSince1970,
        ]
        rec.merge(extra) { _, new in new }
        rec.merge(ProcessEnergy.fields()) { a, _ in a }  // the energy so far: a stretch's energy is a difference
        queue(rec)
    }

    /// How the keyboard came up, for the "field" record of an appearance. A cold start is the first appearance of
    /// a process ("appears": 1); "proc_ms" is then the time from the start of the process, which iOS launches when
    /// a field wants the keyboard. "vc_ms" is from the start of this controller (iOS makes one for each appearance)
    /// to its appearance. "mem_mb" is the process's memory footprint, as iOS counts it when it ends idle processes.
    /// "will_ms" is from viewWillAppear to viewDidAppear, the slide-in. Three points of the launch follow, each as the
    /// time from the start of the process (Launch.h): "ctor_ms", dyld has loaded the binary; "loop_ms", the main
    /// thread runs; "init_ms", iOS makes this controller. On a cold start they split the wait before the keyboard.
    private func launchInfo() -> [String: Any] {
        var out: [String: Any] = [
            "appears": Self.appears, "vc_ms": Int((appearedAt - madeAt) * 1000),
            "will_ms": Int((appearedAt - willAppearAt) * 1000),
        ]
        var kp = kinfo_proc()
        var size = MemoryLayout<kinfo_proc>.stride
        var mib: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid()]
        if sysctl(&mib, 4, &kp, &size, nil, 0) == 0 {
            let t = kp.kp_proc.p_starttime
            let media = CACurrentMediaTime()
            let age = (Date().timeIntervalSince1970 - (Double(t.tv_sec) + Double(t.tv_usec) / 1e6)) * 1000
            out["proc_ms"] = Int(age)
            // A point at `p` (CACurrentMediaTime's clock) came `media - p` before now, so `age` minus that after the start.
            for (key, p) in [("ctor_ms", kb_launch_ctor()), ("loop_ms", kb_launch_loop()), ("init_ms", madeAt)] where p > 0 {
                out[key] = Int(age - (media - p) * 1000)
            }
        }
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        if kr == KERN_SUCCESS { out["mem_mb"] = Int(info.phys_footprint / 1_000_000) }
        return out
    }

    /// Called when the text changes and at each touch. If the app moved the input to another field while the
    /// keyboard is up, it logs a "switch" and empties the flag's pieces, as a hide of the keyboard does. Without
    /// this, a flag tapped in one field went on to the next message sent in another field. The message being typed
    /// does not end here: fieldMatches decides that, as before, in case an app gives a new id with no new field.
    private func checkField() {
        let doc = docID()
        guard shownNow && !doc.isEmpty && doc != fieldDoc else { return }
        // For about 15 ms after a tap on another field, iOS gives no id and default traits (seen in Contacts). A
        // message that began then gets the field's values now.
        if !events.isEmpty && msgDoc.isEmpty {
            msgDoc = doc
            msgTraits = traits()
        }
        pieces = []
        piecesFlagged = false
        logField("switch")
    }

    /// The id of the text input, short as a message id is, or "" when iOS gives none. Swift declares
    /// documentIdentifier as never nil, but iOS returns nil while the input moves to another field (seen in
    /// Contacts), and the conversion to UUID then traps. So this reads the Objective-C object, which can be nil.
    private func docID() -> String {
        let get = #selector(getter: UITextDocumentProxy.documentIdentifier)
        guard let p = textDocumentProxy as? NSObject, p.responds(to: get),
              let id = p.perform(get)?.takeUnretainedValue() as? NSUUID else { return "" }
        return String(id.uuidString.prefix(8)).lowercased()
    }

    /// The field's traits, as the app set them. A trait that the app does not give is left out.
    private func traits() -> [String: String] {
        let p = textDocumentProxy
        var t: [String: String] = [:]
        if let k = p.keyboardType {
            t["keyboard"] = switch k {
            case .default: "default"
            case .asciiCapable: "asciiCapable"
            case .numbersAndPunctuation: "numbersAndPunctuation"
            case .URL: "URL"
            case .numberPad: "numberPad"
            case .phonePad: "phonePad"
            case .namePhonePad: "namePhonePad"
            case .emailAddress: "emailAddress"
            case .decimalPad: "decimalPad"
            case .twitter: "twitter"
            case .webSearch: "webSearch"
            case .asciiCapableNumberPad: "asciiCapableNumberPad"
            @unknown default: String(k.rawValue)
            }
        }
        if let r = p.returnKeyType {
            t["return"] = switch r {
            case .default: "default"
            case .go: "go"
            case .google: "google"
            case .join: "join"
            case .next: "next"
            case .route: "route"
            case .search: "search"
            case .send: "send"
            case .yahoo: "yahoo"
            case .done: "done"
            case .emergencyCall: "emergencyCall"
            case .continue: "continue"
            @unknown default: String(r.rawValue)
            }
        }
        let content: UITextContentType? = p.textContentType ?? nil
        if let c = content { t["content"] = c.rawValue }
        if let a = p.autocorrectionType {
            t["autocorrect"] = switch a {
            case .default: "default"
            case .no: "no"
            case .yes: "yes"
            @unknown default: String(a.rawValue)
            }
        }
        if let a = p.autocapitalizationType {
            t["autocap"] = switch a {
            case .none: "none"
            case .words: "words"
            case .sentences: "sentences"
            case .allCharacters: "allCharacters"
            @unknown default: String(a.rawValue)
            }
        }
        return t
    }
    #endif

    private func endMessage(_ reason: String) {
        #if KB_DEV
        if !liveEvents.isEmpty {
            // An edit's text follows the part of its window that stayed (`back` less than `before`), with its own
            // spaces: only the trailing ones go.
            let (kept, back) = windowKept()
            let text = !edit ? String(shown.dropFirst(sep.count)).trimmingCharacters(in: .whitespacesAndNewlines)
                : String(shown.dropFirst(kept.count)).replacingOccurrences(of: "\\s+$", with: "", options: .regularExpression)
            // Only a message that was sent is a "send" (the yardstick reads those); the others are kept as "end".
            let sent = (reason == "return" || reason == "cleared") && !text.isEmpty
            // "end_before" and "end_after" are the field around the cursor now: after a "moved" end, the cursor's
            // new place. "doc" and "traits" are the field at the message's start, and "end_doc" the field now: a
            // "moved" end with a new "end_doc" went to another field. "prev" names the message logged before this
            // one, so a fix finds the message it fixes.
            var rec: [String: Any] = [
                "kind": !sent ? "end" : Self.simulator ? "test" : "send",
                "source": Self.simulator ? "ios-sim" : "ios", "end": reason, "session": session,
                "events": events.map { $0.json() }, "context": [Any](), "before": before + window, "literal": literal,
                "decoded": decodes.last?.text ?? "", "final": text, "edited": false, "model": model,
                "shorthand": false, "msg": msgID, "after": after,
                "edit": edit, "window": window, "deleted": msgDeleted, "back": back,
                "end_before": String((textDocumentProxy.documentContextBeforeInput ?? "").suffix(Self.beforeMax)),
                "end_after": String((textDocumentProxy.documentContextAfterInput ?? "").prefix(Self.afterMax)),
                "doc": msgDoc, "traits": msgTraits, "end_doc": docID(),
                // From the keyboard's appearance to the message's first touch, on the touches' clock.
                "since_appear_ms": Int((events.first?.pts[0][2] ?? 0) - appearedAt * 1000),
                // The writes that waited for an insert (holdMs), the longest wait, whether one still waited, and
                // the time since the last write. A "moved" end soon after a write, with the field not as `final`
                // says, is text that the app changed.
                "writes_held": heldWrites, "write_wait_max_ms": Int(heldMaxMs), "write_pending": holdTask != nil,
                "since_write_ms": lastWrite > 0 ? Int((CACurrentMediaTime() - lastWrite) * 1000) : -1,
            ]
            if let p = prevMsg {
                rec["prev"] = p
                rec["prev_ms"] = Int(Date().timeIntervalSince(prevEnd) * 1000)
            }
            rec["ts"] = Date().timeIntervalSince1970
            queue(rec)
            // The copy for per-user learning, on the phone (LearnStore; the app trains on it).
            // An edit is left out: the learner decodes `before` and its touches with no window.
            if sent && !Self.simulator && !edit { LearnStore.append(json(rec)) }
            if piecesFlagged { logFlag([msgID], on: true, extra: ["auto": true]) }  // a piece typed after the flag
            if sent {
                saveLastSent(msgs: pieces + [msgID], text: text, flagged: piecesFlagged)
                pieces = []
                piecesFlagged = false
            } else {
                pieces.append(msgID)
                pieceText = text
                if pieces.count > Self.maxPieces { pieces.removeFirst() }
            }
            prevMsg = msgID
            prevEnd = Date()
        }
        if reason == "dismissed" {  // the keyboard went away: the next message is a new one
            pieces = []
            piecesFlagged = false
        }
        client.flush()  // the message's records, in one upload
        #endif
        keepRecent()
        resetMessage()
    }

    // MARK: other words for a selected word

    /// Keeps the ended message's touches and text for checkSelection.
    private func keepRecent() {
        // An edit's text after the part of its window that stayed: the window's words have no touches here.
        let base = windowKept().kept
        let text = String(shown.dropFirst(base.isEmpty ? sep.count : base.count))
            .replacingOccurrences(of: "\\s+$", with: "", options: .regularExpression)
        guard !text.isEmpty, let data = try? JSONSerialization.data(withJSONObject: liveEvents.map { $0.json() }) else { return }
        recent.removeAll { $0.msg == msgID }
        recent.append(Recent(msg: msgID, events: data, before: before + base, text: text))
        if recent.count > Self.recentMax { recent.removeFirst() }
    }

    /// The selection, if it is one word: letters, digits, apostrophes and hyphens, with at least one letter.
    private func selectedWord() -> String? {
        let s = textDocumentProxy.selectedText ?? ""
        guard !s.isEmpty, s.count <= 40, s.contains(where: \.isLetter),
              s.allSatisfy({ $0.isLetter || $0.isNumber || "'’-".contains($0) }) else { return nil }
        return s
    }

    /// The word that ends at the cursor, with nothing selected and more text after the cursor.
    /// A tap on a word in the field puts the cursor there. At the end of the text, the cursor is where the user types
    /// on, so the strip keeps the line there. The characters are as in selectedWord, with a letter or a digit just
    /// before the cursor and none just after it: a cursor inside a word gives nothing. A quote or a dash at the start
    /// is not part of the word.
    private func cursorWord() -> String? {
        let p = textDocumentProxy
        let field = p.documentContextBeforeInput ?? "", rest = p.documentContextAfterInput ?? ""
        guard (p.selectedText ?? "").isEmpty, rest.contains(where: { !$0.isWhitespace }),
              let last = field.last, last.isLetter || last.isNumber else { return nil }
        if let next = rest.first, next.isLetter || next.isNumber { return nil }
        let run = field.reversed().prefix { $0.isLetter || $0.isNumber || "'’-".contains($0) }
        guard run.count <= 40 else { return nil }
        var w = String(run.reversed())
        while let f = w.first, "'’-".contains(f) { w.removeFirst() }
        return w.contains(where: \.isLetter) ? w : nil
    }

    /// Called when the text or the selection changes. With no message being typed, a selection of one word or a
    /// cursor right after a word asks the decoder for other words for it; any other change takes them away.
    private func checkSelection() {
        let sel = selectedWord(), cur = sel == nil ? cursorWord() : nil
        guard liveEvents.isEmpty, let word = sel ?? cur else {
            if pick != nil {
                pick = nil
                render()
            }
            return
        }
        let p = textDocumentProxy
        let field = p.documentContextBeforeInput ?? "", after = p.documentContextAfterInput ?? ""
        let before = cur == nil ? field : String(field.dropLast(word.count))
        let new = Pick(word: word, before: before, after: after, from: findRecent(word, before, after), cursor: cur != nil)
        if let old = pick, old.same(new) { return }
        pick = new
        render()
        askAlternatives()
    }

    /// The recent message that the selection is in, newest first, with the selection's characters in its text. The
    /// field must show the message's text on both sides of the word, as far as the proxy shows the field.
    private func findRecent(_ word: String, _ before: String, _ after: String) -> (msg: String, start: Int, end: Int)? {
        let b = Self.plain(before), a = Self.plain(after), w = Array(Self.plain(word))
        for r in recent.reversed() {
            let t = Array(Self.plain(r.text))
            guard w.count <= t.count else { continue }
            for s in 0...(t.count - w.count) where Array(t[s..<(s + w.count)]) == w {
                let e = s + w.count
                if s > 0 && (t[s - 1].isLetter || t[s - 1].isNumber) { continue }  // inside a longer word
                if e < t.count && (t[e].isLetter || t[e].isNumber) { continue }
                let tb = String(t[..<s]), ta = String(t[e...])
                if (b.hasSuffix(tb) || (!b.isEmpty && tb.hasSuffix(b))) && (a.hasPrefix(ta) || (!a.isEmpty && ta.hasPrefix(a))) {
                    return (r.msg, s, e)
                }
            }
        }
        return nil
    }

    /// Which white-space-separated word of `text` holds character `at`, and how many words the text has.
    private static func wordIndex(_ text: String, _ at: Int) -> (k: Int, n: Int)? {
        var n = 0, inWord = false, k: Int?
        for (i, c) in text.enumerated() {
            if c.isWhitespace {
                inWord = false
                continue
            }
            if !inWord { inWord = true; n += 1 }
            if i == at { k = n - 1 }
        }
        return k.map { ($0, n) }
    }

    /// A word in the case of the selection: all capitals, a capital first letter, or as the decoder gave it.
    private static func matchCase(_ w: String, _ like: String) -> String {
        let letters = like.filter(\.isLetter)
        if letters.count > 1 && letters.allSatisfy(\.isUppercase) { return w.uppercased() }
        if like.first?.isUppercase == true { return w.prefix(1).uppercased() + w.dropFirst() }
        return w
    }

    private func askAlternatives() {
        guard let p = pick else { return }
        let r = p.from.flatMap { f in recent.first { $0.msg == f.msg } }
        let kn = p.from.flatMap { f in r.flatMap { Self.wordIndex($0.text, f.start) } }
        Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(KeyboardViewController.pickWaitMs))
            guard let self, let now = self.pick, now.same(p), now.alts == nil else { return }
            let got = try? await LocalDecoder.shared.alternatives(
                word: p.word, events: kn == nil ? nil : r?.events, k: kn?.k ?? 0, n: kn?.n ?? 0, before: r?.before ?? "",
                spellBefore: String(p.before.suffix(Self.beforeMax)), session: self.session)
            guard var cur = self.pick, cur.same(p), cur.alts == nil else { return }
            var alts: [String] = []
            for w in got?.result.words ?? [] {
                let c = Self.matchCase(w, p.word)
                if c != p.word && !alts.contains(c) { alts.append(c) }
            }
            cur.alts = alts
            cur.route = got?.result.from ?? "failed"
            cur.ms = got?.ms ?? 0
            self.pick = cur
            self.render()
            #if KB_DEV
            self.logPick(cur, nil)
            #endif
        }
    }

    /// A tap on the strip while it shows other words: the nearest one goes in place of the word. A selection is
    /// replaced as it stands; a word before the cursor is deleted first.
    private func pickTapped(_ x: CGFloat) {
        let px = textDocumentProxy
        guard let p = pick,
              let hit = pickCells.min(by: { abs(($0.x0 + $0.x1) / 2 - x) < abs(($1.x0 + $1.x1) / 2 - x) }) else { return }
        if p.cursor {
            guard (px.selectedText ?? "").isEmpty, (px.documentContextBeforeInput ?? "").hasSuffix(p.word) else { return }
            for _ in 0..<p.word.count { px.deleteBackward() }
        } else {
            guard (px.selectedText ?? "") == p.word else { return }
        }
        px.insertText(hit.word)
        if let f = p.from, let i = recent.firstIndex(where: { $0.msg == f.msg }) {
            let t = Array(recent[i].text)
            recent[i].text = String(t[..<f.start]) + hit.word + String(t[f.end...])
        }
        #if KB_DEV
        logPick(p, hit.word)
        #endif
        pick = nil
        render()
        // iOS tells the keyboard nothing of its own edits, so the new word gets its other words from here. Among
        // them is the word it replaced, so a second tap can swap it back.
        checkSelection()
    }

    #if KB_DEV
    /// The typing log gets an "alts" record when the strip shows other words, and a "pick" record when the user taps
    /// one. "msg" names the message that typed the word, if the keyboard still had its touches.
    private func logPick(_ p: Pick, _ used: String?) {
        var rec: [String: Any] = [
            "kind": used == nil ? "alts" : "pick", "source": Self.simulator ? "ios-sim" : "ios", "session": session,
            "word": p.word, "alts": p.alts ?? [], "route": p.route, "ms": (p.ms * 10).rounded() / 10,
            "before": String(p.before.suffix(Self.editSpan)), "after": String(p.after.prefix(Self.editSpan)),
            "doc": docID(), "ts": Date().timeIntervalSince1970,
        ]
        if let used { rec["used"] = used }
        if let m = p.from?.msg { rec["msg"] = m }
        if p.cursor { rec["cursor"] = true }  // the word was before the cursor, not selected
        queue(rec)
    }
    #endif

    /// The strip while a selected word has other words: each in blue, apart, best first, as many as fit.
    private func pickLine(_ alts: [String]) -> NSAttributedString {
        let font = UIFont.systemFont(ofSize: 16, weight: .medium)
        let gap = "   │   "
        let out = NSMutableAttributedString()
        func width(_ t: String) -> CGFloat { (t as NSString).size(withAttributes: [.font: font]).width }
        let room = stripW > 0 ? stripW : 300
        var x: CGFloat = 0
        for w in alts {
            let lead = out.length == 0 ? "" : gap
            if x + width(lead + w) > room { break }
            if !lead.isEmpty {
                out.append(NSAttributedString(string: lead, attributes: [.font: font, .foregroundColor: UIColor.tertiaryLabel]))
                x += width(lead)
            }
            out.append(NSAttributedString(string: w, attributes: [.font: font, .foregroundColor: Palette.accentText]))
            pickCells.append((w, x, x + width(w)))
            x += width(w)
        }
        return out
    }

    #if KB_DEV
    /// What the flag acts on: the message being typed (its logged pieces and the live one), else the last one sent.
    private func flagTarget() -> (msgs: [String], text: String, flagged: Bool, current: Bool)? {
        let live = !liveEvents.isEmpty
        if live || !pieces.isEmpty {
            let text = live ? String(shown.dropFirst(sep.count)) : pieceText
            return (pieces + (live ? [msgID] : []), text, piecesFlagged, true)
        }
        guard let d = UserDefaults.standard.dictionary(forKey: "lastSent"), let msgs = d["msgs"] as? [String],
              !msgs.isEmpty else { return nil }
        return (msgs, d["text"] as? String ?? "", d["flagged"] as? Bool ?? false, false)
    }

    /// The last message sent, kept between launches: the system can end the keyboard's process between two uses.
    private func saveLastSent(msgs: [String], text: String, flagged: Bool) {
        UserDefaults.standard.set(["msgs": msgs, "text": text, "flagged": flagged], forKey: "lastSent")
    }

    /// A tap puts a mark where the user is: the flag goes on the message, and the record keeps the point (flagPoint).
    /// A second tap puts a second mark, so the user can tap at each moment of trouble. A hold takes the flag off.
    @objc private func flagTapped() {
        guard let t = flagTarget() else { return flash("Nothing to flag: type or send a message first.") }
        let point = flagPoint()
        if t.current {
            piecesFlagged = true
        } else {
            saveLastSent(msgs: t.msgs, text: t.text, flagged: true)
        }
        logFlag(t.msgs, on: true, extra: point)
        client.flush()
        let text = t.text.trimmingCharacters(in: .whitespacesAndNewlines)
        flash("Flagged here: " + (text.count > 40 ? "…" + String(text.suffix(40)) : text))
    }

    @objc private func flagHeld(_ g: UILongPressGestureRecognizer) {
        guard g.state == .began, let t = flagTarget() else { return }
        guard t.flagged else { return flash("No flag to take off.") }
        if t.current {
            piecesFlagged = false
        } else {
            saveLastSent(msgs: t.msgs, text: t.text, flagged: false)
        }
        logFlag(t.msgs, on: false)
        client.flush()
        flash("The flag is off.")
    }

    /// Where the user was when they flagged, so that a diagnosis can start there. In a message:
    /// its touches so far ("touches" counts the send record's "events", deleted ones too), the time since the last
    /// touch or deletion, the text the message put in the field, and the strip's keys hit. After a message: the time
    /// since it ended. Always: the state of the bar, and the field around the cursor.
    private func flagPoint() -> [String: Any] {
        let p = textDocumentProxy
        let now = Int64(Date().timeIntervalSince1970 * 1000)
        var d: [String: Any] = [
            "state": String(describing: settleState()), "seq": seq,
            "strip": lineCells().map(\.ch).joined(),
            "field_before": String((p.documentContextBeforeInput ?? "").suffix(Self.editSpan)),
            "field_after": String((p.documentContextAfterInput ?? "").prefix(Self.editSpan)),
        ]
        if !liveEvents.isEmpty {
            d["msg"] = msgID
            d["touches"] = events.count
            d["live"] = liveEvents.count
            if let last = events.map({ max($0.t, $0.deletedAt ?? 0) }).max() { d["since_touch_ms"] = now - last }
            d["shown"] = String(shown.dropFirst(sep.count))
            d["decoded"] = decodes.last?.text ?? ""
        } else if let m = prevMsg {
            d["after_msg"] = m
            d["since_end_ms"] = Int(Date().timeIntervalSince(prevEnd) * 1000)
        }
        return d
    }

    /// A "flag" record names the message ids it flags ("on": true) or unflags. The last one for an id wins. A record
    /// from a tap carries the tap's point (flagPoint); one that the keyboard adds when a flagged piece ends has "auto".
    /// It goes to the typing log and, beside the sends, to LearnStore, so that the app's training leaves the message out.
    private func logFlag(_ msgs: [String], on: Bool, extra: [String: Any] = [:]) {
        var rec: [String: Any] = [
            "kind": "flag", "source": Self.simulator ? "ios-sim" : "ios", "session": session, "msgs": msgs, "on": on,
            "ts": Date().timeIntervalSince1970,
        ]
        rec.merge(extra) { _, new in new }
        queue(rec)
        if !Self.simulator { LearnStore.append(json(rec)) }
    }

    /// The flag button: filled orange while the message being typed is flagged. After a send it is empty again, as a
    /// typist expects, though a tap then still flags the message just sent, and a hold still takes its flag off
    /// (flagTarget).
    private func showFlag() {
        let on = flagTarget().map { $0.current && $0.flagged } ?? false
        flagButton.setImage(UIImage(systemName: on ? "flag.fill" : "flag"), for: .normal)
        flagButton.tintColor = on ? .systemOrange : .secondaryLabel
    }
    #endif

    private func resetMessage() {
        events = []
        shown = ""
        holdTask?.cancel()  // a write that waits is for this message only
        holdTask = nil
        #if KB_DEV
        heldWrites = 0
        heldMaxMs = 0
        #endif
        beforeEnd = nil
        before = ""
        (edit, window, msgDeleted) = (false, "", "")
        decodes = []
        decodedSeq = -1
        finalSeq = -1
        failedSeq = -1
        wantFinal = false
        idle?.cancel()
        idle = nil
        revealTask?.cancel()
        revealTask = nil
        revealed = false
        revealDue = false
        literal = ""
        message += 1
        render()
    }

    // MARK: the flick right

    /// A flick right from the space bar takes the cursor to the end of the text: back to where the user typed before
    /// they moved into the text. An open message ends first, as for a hold on the space bar.
    private func flickRight() {
        guard cursorReady, !(textDocumentProxy.documentContextAfterInput ?? "").isEmpty else { return }
        let m = message
        cursorReady = false
        cursorDue = 0
        Task { [weak self] in
            guard let self else { return }
            await self.awaitFinal(m)
            await self.awaitWrite(m)
            guard m == self.message else {  // the message ended another way (the keyboard went away)
                self.cursorReady = true
                return
            }
            self.closeForCursor()
            self.moveToEnd(after: nil, tries: 10)
        }
    }

    /// One step to the end of the text. The proxy gives the text after the cursor only in part, and it can lag a
    /// move, so each step reads it again a moment later. A read that has not changed since the last move waits.
    private func moveToEnd(after last: String?, tries: Int) {
        let rest = textDocumentProxy.documentContextAfterInput ?? ""
        guard !rest.isEmpty, tries > 0 else {
            noteEdit()
            return checkSelection()
        }
        if rest != last { textDocumentProxy.adjustTextPosition(byCharacterOffset: rest.count) }
        Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(60))
            self?.moveToEnd(after: rest, tries: tries - 1)
        }
    }

    private func flash(_ text: String) {
        note = text
        render()
        Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(1800))
            guard let self, self.note == text else { return }
            self.note = nil
            self.render()
        }
    }

    // MARK: decoding

    /// The exact decode in flight at a pause is stale when a new touch or a backspace comes: stop it. Its work would be
    /// lost, and the touch would wait for it: in one day of typing, such decodes ran 10% of the decode time after the
    /// next touch-down, and that touch waited p50 227 ms, p90 1.7 s (a rough count). The text that is sent does not
    /// change: a send waits for its own exact decode, and no touch stops that one.
    private func stopExact() {
        guard inflight, inflightStoppable, awaiting == 0 else { return }
        LocalDecoder.shared.stopExact()
        inflightStoppable = false
        wantFinal = false
    }

    /// One decode in flight at a time: the decoder takes one request at a time, so stale requests would queue.
    private func decode(final: Bool) {
        let live = liveEvents
        guard !live.isEmpty else { return }
        if final { wantFinal = true }
        guard !inflight else { return }
        inflight = true
        let s = seq, fin = wantFinal, m = message, ids = live.map(\.id)
        let stoppable = fin && awaiting == 0
        inflightStoppable = stoppable
        let body = json([
            "session": session, "seq": s, "events": events.map { $0.json() }, "context": [Any](), "before": before + window,
            "after": edit ? after : "", "deleted": msgDeleted, "shorthand": false, "final": fin,
        ])
        Task { [weak self] in
            guard let self else { return }
            let out: DecodeReply
            if stoppable && !self.inflightStoppable {  // a touch stopped it before it started
                self.inflight = false
                self.pump()
                return
            }
            do {
                let got = try await LocalDecoder.shared.decode(body, stoppable: stoppable)
                out = got.reply
                #if KB_DEV
                // The phone's decode goes to the server's typing log.
                var rec = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] ?? [:]
                rec.merge(got.extra) { _, new in new }
                rec["text"] = got.reply.text ?? ""
                rec["literal"] = got.reply.literal ?? ""
                rec["swipes"] = got.reply.swipes ?? []
                rec["kind"] = "decode"
                rec["ts"] = Date().timeIntervalSince1970
                self.queue(rec)
                #endif
            } catch let stopped as LocalDecoder.Stopped {
                #if KB_DEV
                // A stopped decode goes to the typing log with its time and judge tokens, and with no text.
                var rec = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] ?? [:]
                rec.merge(stopped.extra) { _, new in new }
                rec["kind"] = "decode"
                rec["ts"] = Date().timeIntervalSince1970
                self.queue(rec)
                #else
                _ = stopped
                #endif
                self.inflight = false
                self.inflightStoppable = false
                self.pump()
                return
            } catch {
                let why = (error as? LocalDecoder.Failure)?.what ?? error.localizedDescription
                out = DecodeReply(text: nil, literal: nil, swipes: nil, model: nil, ms: nil, error: "The decoder failed: \(why)")
            }
            if let err = out.error {
                if m == self.message { self.failedSeq = s }
                self.note = err
                self.render()
            } else if m == self.message {
                self.decodes.append((ids, out.text ?? "", out.head, fin, out.back ?? 0))
                if self.decodes.count > 64 { self.decodes.removeFirst(self.decodes.count - 64) }
                self.decodedSeq = s
                if fin { self.finalSeq = s }
                if fin && s == self.seq && self.revealDue { self.revealed = true }
                self.literal = out.literal ?? ""
                self.model = out.model ?? ""
                for (e, w) in zip(live.filter { $0.type == "swipe" }, out.swipes ?? []) { e.word = w }
                self.apply(self.target())
                if fin && self.edit && s == self.seq { self.scheduleCaseFix(was: self.before + self.window) }
                self.note = nil
                self.render()
            }
            self.inflight = false
            self.inflightStoppable = false
            self.pump()
        }
    }

    /// After a reply: decode the newer touches, or get the exact decode if it is wanted and not shown yet.
    private func pump() {
        guard !inflight, !liveEvents.isEmpty else { return }
        if decodedSeq != seq && failedSeq != seq {
            decode(final: false)
        } else if wantFinal && finalSeq != seq && failedSeq != seq {
            decode(final: true)
        }
    }

    // MARK: small parts

    private func json(_ obj: [String: Any]) -> Data { (try? JSONSerialization.data(withJSONObject: obj)) ?? Data() }

    /// The strip: the note if there is one, else the other words for a word in the field (pickLine), else the line
    /// around the cursor. The text before the message and the text after the cursor are grey.
    /// The message shows as the keys hit, before any decode: each tap's nearest key, and each swipe's own word ("~"
    /// until the server has read it). So a backspace visibly takes the last touch away, even when the decoded text
    /// stays the same. Past the message's start, the cursor goes on through the grey text that backspace deletes.
    /// Words kept as typed are blue. When the line is too long, its start gives way to "…": the cursor stays in view.
    /// The text after the cursor runs on to the strip's end, and then gives way to "…". When there is text after the
    /// cursor, the text before it gets at most two thirds of the strip, so that the words after the cursor show too.
    private func render() {
        defer {
            showSettle()
            #if KB_DEV
            showFlag()
            #endif
        }
        stripW = status.bounds.width
        stripCells = []
        pickCells = []
        #if KB_DEV
        guard hasFullAccess else { status.text = Self.noFullAccess; return }
        #endif
        if let note {
            status.attributedText = NSAttributedString(string: note, attributes: [
                .font: UIFont.systemFont(ofSize: 13), .foregroundColor: UIColor.secondaryLabel,
            ])
            return
        }
        if liveEvents.isEmpty, let alts = pick?.alts, !alts.isEmpty {
            status.attributedText = pickLine(alts)
            return
        }
        let font = UIFont.monospacedSystemFont(ofSize: 15, weight: .regular)
        func width(_ t: String) -> CGFloat { (t as NSString).size(withAttributes: [.font: font]).width }
        let cells = lineCells()
        let widths = cells.map { width($0.ch) }
        let tail = afterLine().map { String($0) }
        let tailWidths = tail.map(width)
        let tailNeed = tailWidths.reduce(0, +)
        let room = stripW > 0 ? stripW : 300
        let ellipsis = width("…"), caret = width("▏")
        let headRoom = tail.isEmpty ? room : max(room * 2 / 3, room - tailNeed)  // for the text up to the cursor
        var start = cells.count, used = caret
        while start > 0 && used + widths[start - 1] <= headRoom {
            used += widths[start - 1]
            start -= 1
        }
        let cut = start > 0
        if cut {
            used += ellipsis
            while start < cells.count && used > headRoom {
                used -= widths[start]
                start += 1
            }
        }
        let out = NSMutableAttributedString()
        var x: CGFloat = 0
        if cut {
            out.append(NSAttributedString(string: "…", attributes: [.font: font, .foregroundColor: UIColor.secondaryLabel]))
            x = ellipsis
        }
        for k in start..<cells.count {
            let c = cells[k]
            out.append(NSAttributedString(string: c.ch, attributes: [.font: font, .foregroundColor: c.color]))
            stripCells.append((c.event, x, x + widths[k]))
            x += widths[k]
        }
        out.append(NSAttributedString(string: "▏", attributes: [.font: font, .foregroundColor: Palette.accentText]))
        x += caret
        var end = tail.count
        if x + tailNeed > room {
            end = 0
            var w = x + ellipsis
            while end < tail.count && w + tailWidths[end] <= room {
                w += tailWidths[end]
                end += 1
            }
        }
        let grey: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: UIColor.secondaryLabel]
        if end > 0 { out.append(NSAttributedString(string: tail[..<end].joined(), attributes: grey)) }
        if end < tail.count { out.append(NSAttributedString(string: "…", attributes: grey)) }
        status.attributedText = out
    }

    /// The rest of the cursor's line after the cursor: the field's, or the message's `after` while a message is live.
    private func afterLine() -> Substring {
        let text = liveEvents.isEmpty ? (textDocumentProxy.documentContextAfterInput ?? "") : after
        return text.prefix { !$0.isNewline }.prefix(80)
    }

    /// The state of the text in the field, for the bar along the bottom of the strip.
    /// - busy: a finger is down, or the exact decode of the touches so far is not in the field yet.
    /// - done: nothing changes the text until the next touch.
    /// - failed: the decode of the touches so far failed (the strip shows why).
    /// - none: no message is being typed.
    private enum Settle { case none, busy, done, failed }

    private func settleState() -> Settle {
        if liveEvents.isEmpty { return .none }
        if !down.isEmpty { return .busy }
        if failedSeq == seq { return .failed }
        return finalSeq == seq ? .done : .busy
    }

    private func showSettle() {
        let s = settleState()
        guard s != settled else { return }
        let was = settled
        settled = s
        drawBar(animated: was == .busy)
    }

    /// The bar for the state: busy is orange, and its brightness rises and falls slowly (2.4 s a cycle); done and
    /// none are green; failed is red. After busy, the green or red fills in from the left in 0.15 s, which the eye
    /// catches. The green bar at rest tells this keyboard from the system's. A busy segment that runs across the bar
    /// every 0.9 s is too fast and distracting.
    private func drawBar(animated: Bool) {
        let w = bar.bounds.width, h = bar.bounds.height
        let color: UIColor = settled == .busy ? .systemOrange : settled == .failed ? .systemRed : .systemGreen
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        barFill.removeAllAnimations()
        barFill.bounds = CGRect(x: 0, y: 0, width: w, height: h)
        barFill.position = CGPoint(x: 0, y: h / 2)
        barFill.opacity = 1
        barFill.backgroundColor = color.resolvedColor(with: traitCollection).cgColor
        CATransaction.commit()
        guard w > 0 else { return }
        if settled == .busy {
            let pulse = CABasicAnimation(keyPath: "opacity")
            pulse.fromValue = 0.9
            pulse.toValue = 0.35
            pulse.duration = 1.2
            pulse.autoreverses = true
            pulse.repeatCount = .infinity
            pulse.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            barFill.add(pulse, forKey: "pulse")
        } else if animated {
            let fill = CABasicAnimation(keyPath: "transform.scale.x")
            fill.fromValue = 0
            fill.toValue = 1
            fill.duration = 0.15
            fill.timingFunction = CAMediaTimingFunction(name: .easeOut)
            barFill.add(fill, forKey: "fill")
        }
    }

    /// The characters of the line up to the cursor, each with its colour and the live touch it shows (nil for the
    /// text before the message). The text before is the message's `before` while a message is live, else the
    /// field's. Only its last line shows.
    private struct Cell {
        let ch: String
        let color: UIColor
        var event: TouchEvent? = nil
    }

    private func lineCells() -> [Cell] {
        let live = liveEvents
        let context = live.isEmpty ? (textDocumentProxy.documentContextBeforeInput ?? "") : before
        let line = context.split(separator: "\n", omittingEmptySubsequences: false).last.map(String.init) ?? ""
        var out = line.suffix(80).map { Cell(ch: String($0), color: .secondaryLabel) }
        if !live.isEmpty && !sep.isEmpty { out.append(Cell(ch: sep, color: .secondaryLabel)) }
        var text = "", afterSwipe = false
        for e in live {
            var gap = "", piece: String
            if e.type == "swipe" {
                if !text.isEmpty && !text.hasSuffix(" ") { gap = " " }
                piece = e.kept ?? e.word ?? "~"
            } else {
                let c = nearest(e)
                if afterSwipe && c != " " { gap = " " }
                piece = e.shift != nil ? c.uppercased() : c
            }
            afterSwipe = e.type == "swipe"
            text += gap + piece
            if !gap.isEmpty { out.append(Cell(ch: gap, color: .label)) }
            let color = e.kept != nil ? Palette.accentText : UIColor.label
            out += piece.map { Cell(ch: String($0), color: color, event: e) }
        }
        return out
    }

    private func isLetterTap(_ e: TouchEvent) -> Bool {
        e.type == "tap" && e.layer == "abc" && nearest(e).first?.isLetter == true
    }

    /// A tap on the strip keeps the word under the finger exactly as the strip shows it. For tapped letters, the
    /// word is the run of letter taps around the nearest letter within 14 pt, and the server gets each letter as
    /// "typed". For a swipe, it is the swipe's own word, which the server gets as the swipe's "typed". A second tap
    /// gives the word back to the decoder. A swipe that the server has not read yet ("~") and the grey text before
    /// the message can't be kept. While the strip shows other words for a selected word, a tap picks one instead.
    @objc private func stripTapped(_ g: UITapGestureRecognizer) {
        let x = g.location(in: status).x
        if !pickCells.isEmpty { return pickTapped(x) }
        var best: (d: CGFloat, e: TouchEvent)?
        for c in stripCells {
            guard let e = c.event, isLetterTap(e) || (e.type == "swipe" && (e.kept ?? e.word) != nil) else { continue }
            let d = x < c.x0 ? c.x0 - x : x > c.x1 ? x - c.x1 : 0
            if d <= 14 && d < (best?.d ?? .infinity) { best = (d, e) }
        }
        let live = liveEvents
        guard let hit = best?.e, let i = live.firstIndex(where: { $0 === hit }) else { return }
        if hit.type == "swipe" {
            hit.kept = hit.kept == nil ? hit.word : nil
            changed()
            return
        }
        var lo = i, hi = i
        while lo > 0 && isLetterTap(live[lo - 1]) { lo -= 1 }
        while hi < live.count - 1 && isLetterTap(live[hi + 1]) { hi += 1 }
        let run = live[lo...hi]
        let keep = run.contains { $0.kept == nil }
        for e in run { e.kept = keep ? nearest(e) : nil }
        changed()
    }

    private func returnLabel() -> String {
        switch textDocumentProxy.returnKeyType ?? .default {
        case .go: return "go"
        case .google, .search, .yahoo: return "search"
        case .join: return "join"
        case .next: return "next"
        case .route: return "route"
        case .send: return "send"
        case .done: return "done"
        case .continue: return "continue"
        case .emergencyCall: return "SOS"
        default: return "return"
        }
    }
}
