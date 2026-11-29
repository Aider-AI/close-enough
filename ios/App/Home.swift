import SwiftUI
import UIKit

/// The host app's one screen. It has two states:
/// - The keyboard is not on: the screen shows the steps to turn it on, and nothing else of use.
/// - The keyboard is on: the screen shows a field to try it in, the tips, the privacy note and the credits.
/// The app checks the state at each return to the foreground, so the screen changes when the user comes back from
/// Settings. The Debug build (KB_DEV) adds a Developer screen: per-user learning and the log server.
/// The text on screen is for other people, so it is plain English, not the project's technical style.

/// Whether the user has added the keyboard in Settings.
enum KeyboardSetup {
    enum State { case on, off, unknown }

    /// The bundle ID of the keyboard inside this app (KeyboardLabKeys.appex).
    static let keyboardID: String = {
        if let url = Bundle.main.builtInPlugInsURL?.appendingPathComponent("KeyboardLabKeys.appex"),
           let id = Bundle(url: url)?.bundleIdentifier { return id }
        return (Bundle.main.bundleIdentifier ?? "") + ".Keys"
    }()

    /// iOS has no public API for this check. The global preferences hold "AppleKeyboards", the list of added
    /// keyboards by bundle ID, and an app can read it. If a later iOS hides the list, the state is .unknown, and the
    /// screen shows the steps and the field together.
    static func check() -> State {
        guard let list = UserDefaults.standard.array(forKey: "AppleKeyboards") as? [String] else { return .unknown }
        return list.contains(keyboardID) ? .on : .off
    }
}

enum Route: Hashable {
    case acknowledgements
    #if KB_DEV
    case developer
    #endif
}

struct HomeView: View {
    @Environment(\.scenePhase) private var phase
    @State private var state = KeyboardSetup.check()
    @State private var path: [Route] = HomeView.startPath
    @State private var text = ""
    @FocusState private var typing: Bool
    private let name = Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String ?? "the keyboard"

    var body: some View {
        NavigationStack(path: $path) {
            ScrollView {
                Group {
                    if state == .off { setupScreen } else { homeScreen }
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 32)
            }
            .scrollDismissesKeyboard(.interactively)
            .background(Color(.systemGroupedBackground))
            .navigationTitle(name)
            .toolbar(state == .off ? .hidden : .visible, for: .navigationBar)
            .navigationDestination(for: Route.self) { route in
                switch route {
                case .acknowledgements: AcknowledgementsView(name: name)
                #if KB_DEV
                case .developer: DeveloperView(name: name)
                #endif
                }
            }
        }
        .onChange(of: phase) { _, p in
            guard p == .active else { return }
            let s = KeyboardSetup.check()
            if s != state { withAnimation(.smooth) { state = s } }
            #if KB_DEV
            HomeView.client.sendOutbox()  // the keyboard's log batches that wait for the server
            #endif
        }
    }

    #if KB_DEV
    private static let client = Client()
    #endif

    /// A test from the Mac: `devicectl device process launch ... -- --learn-now` opens the Developer screen, and
    /// LearnSection presses "Train now" (Learner.swift). `-- --developer` opens the Developer screen only: it checks
    /// the server and sends the log's outbox.
    private static var startPath: [Route] {
        #if KB_DEV
        let args = ProcessInfo.processInfo.arguments
        if args.contains("--learn-now") || args.contains("--developer") { return [.developer] }
        #endif
        return []
    }

    // MARK: - The keyboard is not on

    private var setupScreen: some View {
        VStack(spacing: 28) {
            VStack(spacing: 12) {
                AppMark(size: 104)
                    .padding(.bottom, 8)
                Text(name)
                    .font(.largeTitle.bold())
                Text("Type fast without aiming.\nGet the words you meant.")
                    .font(.title3)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
            }
            .padding(.top, 48)
            setupCard
            PrivacyCard(name: name)
            linksCard
        }
    }

    private var setupCard: some View {
        Card {
            Text("Turn on the keyboard")
                .font(.title3.bold())
            VStack(alignment: .leading, spacing: 14) {
                StepRow(number: 1, text: "Tap **Open Settings** below.")
                StepRow(number: 2, text: "Tap **Keyboards**.")
                StepRow(number: 3, text: "Turn on **\(name)**.")
                #if KB_DEV
                StepRow(number: 4, text: "Turn on **Allow Full Access**. This build needs it to send its typing log.")
                #endif
            }
            Button("Open Settings", action: openSettings)
                .buttonStyle(ProminentButtonStyle())
                .padding(.top, 4)
            Text("If Settings opens on its main page, go to Apps › \(name) › Keyboards. Then come back here to try it.")
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
    }

    // MARK: - The keyboard is on

    private var homeScreen: some View {
        VStack(alignment: .leading, spacing: 24) {
            if state == .on {
                Label("Keyboard is on", systemImage: "checkmark.circle.fill")
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(.secondary)
                    .labelStyle(StatusLabelStyle())
                    .padding(.top, -12)
            }
            tryCard
            if state == .unknown { setupCard }
            VStack(alignment: .leading, spacing: 10) {
                Text("How to type")
                    .font(.title3.bold())
                    .padding(.horizontal, 4)
                Card(spacing: 0) {
                    ForEach(Array(tips.enumerated()), id: \.offset) { i, tip in
                        if i > 0 { Divider().padding(.leading, 52) }
                        TipRow(tip: tip)
                            .padding(.vertical, 12)
                    }
                }
            }
            PrivacyCard(name: name)
            linksCard
        }
    }

    private var tryCard: some View {
        Card {
            HStack {
                Text("Try it")
                    .font(.title3.bold())
                Spacer()
                if !text.isEmpty {
                    Button("Clear") { text = "" }
                        .font(.subheadline.weight(.medium))
                }
            }
            TextField("Type or swipe something", text: $text, axis: .vertical)
                .lineLimit(4...8)
                .focused($typing)
                .padding(14)
                .background(Color(.tertiarySystemGroupedBackground),
                            in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            Text("Not seeing \(name)? Hold \(Image(systemName: "globe")) on the keyboard and pick it.")
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
    }

    private var tips: [Tip] {
        [
            Tip(symbol: "hand.tap", title: "Type fast, don't aim",
                body: "Tap, swipe, or mix the two. \(name) reads the whole message and fixes it as you go."),
            Tip(symbol: "text.badge.checkmark", title: "The strip",
                body: "The strip above the keys shows the keys you hit. The line under it pulses orange while the text is still updating."),
            Tip(symbol: "lock", title: "Keep a word as you typed it",
                body: "Tap the word in the strip. Tap it again to let the keyboard fix it."),
            Tip(symbol: "character.cursor.ibeam", title: "Swap a word",
                body: "Double-tap a word in your text, or tap just after a word earlier in the text. The strip shows other words it could be. Tap one to swap it in."),
            Tip(symbol: "arrow.up.left", title: "Fix words afterwards",
                body: "Flick left from the space bar, retype any wrong word and it will get fixed. Flick right to accept and continue typing."),
        ]
    }

    // MARK: - Both states

    private var linksCard: some View {
        VStack(spacing: 8) {
            Card(spacing: 0) {
                NavigationLink(value: Route.acknowledgements) {
                    LinkRow(symbol: "heart.text.square", title: "Acknowledgements")
                }
                .buttonStyle(.plain)
                #if KB_DEV
                Divider().padding(.leading, 40)
                NavigationLink(value: Route.developer) {
                    LinkRow(symbol: "hammer", title: "Developer")
                }
                .buttonStyle(.plain)
                #endif
            }
            Text(versionLine)
                .font(.footnote)
                .foregroundStyle(.tertiary)
        }
    }

    private var versionLine: String {
        let info = Bundle.main.infoDictionary
        let v = info?["CFBundleShortVersionString"] as? String ?? "?"
        let b = info?["CFBundleVersion"] as? String ?? "?"
        let c = info?["KBBuildCommit"] as? String ?? ""
        return "Version \(v) (\(b))" + (c.isEmpty ? "" : ", commit \(c)")
    }

    private func openSettings() {
        if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
    }
}

// MARK: - Parts

/// A rounded panel on the grouped background.
struct Card<Content: View>: View {
    var spacing: CGFloat = 16
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: spacing) { content }
            .padding(.horizontal, 20)
            .padding(.vertical, spacing == 0 ? 6 : 20)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(.secondarySystemGroupedBackground),
                        in: RoundedRectangle(cornerRadius: 24, style: .continuous))
    }
}

/// The app icon, drawn from App/Assets.xcassets/AppMark (scripts/make_icon.sh).
struct AppMark: View {
    let size: CGFloat

    var body: some View {
        Image("AppMark")
            .resizable()
            .interpolation(.high)
            .frame(width: size, height: size)
            .clipShape(RoundedRectangle(cornerRadius: size * 0.225, style: .continuous))
            .shadow(color: .black.opacity(0.18), radius: size * 0.1, y: size * 0.05)
            .accessibilityHidden(true)
    }
}

struct StepRow: View {
    let number: Int
    let text: LocalizedStringKey

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 14) {
            Text("\(number)")
                .font(.subheadline.bold().monospacedDigit())
                .foregroundStyle(Color.onAccent)
                .frame(width: 28, height: 28)
                .background(Color.accentColor, in: Circle())
                .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + 6 }
            Text(text)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

struct Tip {
    let symbol: String
    let title: String
    let body: String
}

struct TipRow: View {
    let tip: Tip

    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            Image(systemName: tip.symbol)
                .font(.system(size: 17, weight: .medium))
                .foregroundStyle(Color.accentColor)
                .frame(width: 38, height: 38)
                .background(Color.accentColor.opacity(0.14),
                            in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                Text(tip.title)
                    .font(.subheadline.weight(.semibold))
                Text(tip.body)
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .accessibilityElement(children: .combine)
    }
}

struct PrivacyCard: View {
    let name: String

    var body: some View {
        Card {
            HStack(alignment: .top, spacing: 14) {
                Image(systemName: "lock.shield")
                    .font(.system(size: 22, weight: .medium))
                    .foregroundStyle(Color.accentColor)
                    .frame(width: 38)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 4) {
                    #if KB_DEV
                    Text("Debug build")
                        .font(.headline)
                    Text("This build sends everything you type with it to the log server. It also keeps the messages you send on this iPhone, to learn from.")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                    #else
                    Text("Your typing stays on your iPhone")
                        .font(.headline)
                    Text("\(name) runs entirely on your iPhone. It has no network access, and it doesn't store or send what you type.")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                    #endif
                }
                .fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

struct LinkRow: View {
    let symbol: String
    let title: String

    var body: some View {
        HStack(spacing: 14) {
            Image(systemName: symbol)
                .font(.system(size: 17, weight: .medium))
                .foregroundStyle(Color.accentColor)
                .frame(width: 26)
            Text(title)
                .foregroundStyle(.primary)
            Spacer()
            Image(systemName: "chevron.right")
                .font(.footnote.weight(.semibold))
                .foregroundStyle(.tertiary)
        }
        .padding(.vertical, 12)
        .contentShape(Rectangle())
    }
}

/// The icon in green, the text in the label's own color.
struct StatusLabelStyle: LabelStyle {
    func makeBody(configuration: Configuration) -> some View {
        HStack(spacing: 6) {
            configuration.icon.foregroundStyle(.green)
            configuration.title
        }
    }
}

/// The main button: a capsule in the accent color.
struct ProminentButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.headline)
            .foregroundStyle(Color.onAccent)
            .frame(maxWidth: .infinity, minHeight: 52)
            .background(Color.accentColor, in: Capsule())
            .opacity(configuration.isPressed ? 0.7 : 1)
            .contentShape(Capsule())
    }
}

extension Color {
    /// Text on an accent fill. The accent (App/Assets.xcassets/AccentColor) is the icon's deep teal in light mode
    /// and its mint in dark mode. White text is clear on the teal; near-black text is clear on the mint.
    static let onAccent = Color(UIColor { t in
        t.userInterfaceStyle == .dark ? UIColor(red: 0.016, green: 0.204, blue: 0.173, alpha: 1) : .white
    })
}

#if KB_DEV
/// The Debug build's tools: Full Access, per-user learning (Learner.swift) and the log server.
struct DeveloperView: View {
    let name: String
    @State private var health = "Checking…"
    @State private var waiting = Outbox.summary()
    private let client = Client()

    var body: some View {
        Form {
            Section("Full Access") {
                Text("This build needs Full Access to send its typing log. Turn it on in Settings › Apps › \(name) › Keyboards.")
                Button("Open Settings") {
                    if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
                }
            }
            LearnSection()
            Section("Server") {
                Text(client.base.absoluteString).font(.footnote.monospaced())
                Text(health)
                // The keyboard keeps each batch of its log until the server takes it (Outbox, Shared/Client.swift).
                Text(waiting.count == 0 ? "No log uploads are waiting."
                     : "\(waiting.count) log uploads are waiting (\(ByteCountFormatter.string(fromByteCount: Int64(waiting.bytes), countStyle: .file))).")
                Button("Check again and send") { Task { await check() } }
            }
        }
        .navigationTitle("Developer")
        .task { await check() }
    }

    /// Checks the server, then sends the waiting batches and shows how many are left.
    private func check() async {
        health = await client.health()
        waiting = Outbox.summary()
        let _: Int = await withCheckedContinuation { c in client.sendOutbox { c.resume(returning: $0) } }
        waiting = Outbox.summary()
    }
}
#endif
