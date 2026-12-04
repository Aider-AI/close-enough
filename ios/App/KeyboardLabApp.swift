import SwiftUI
import UIKit

/// The host app. It holds the keyboard extension. Its screen (Home.swift) says how to turn the keyboard on; once the
/// keyboard is on, it gives a field to try it in and says how to type with it. The Debug build (KB_DEV) also trains
/// the user's own adapter on the phone (Learner.swift) and shows whether the log server answers.
@main
struct KeyboardLabApp: App {
    #if KB_DEV
    init() {
        _ = LearnStore.dir  // makes the shared folder, or moves an earlier build's files into it
        if ProcessInfo.processInfo.arguments.contains("--contend") { Contend.start() }  // a test from the Mac (Contend.swift)
        if ProcessInfo.processInfo.arguments.contains("--replay") { Replay.start() }  // a test from the Mac (Replay.swift)
        if ProcessInfo.processInfo.arguments.contains("--energy") { EnergyTest.start() }  // a test from the Mac (EnergyTest.swift)
    }
    #endif

    var body: some Scene {
        WindowGroup {
            HomeView()
        }
    }
}
