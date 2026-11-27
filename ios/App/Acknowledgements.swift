import SwiftUI

/// The credits and licences for the models, code and data inside the keyboard.
/// Both builds show them. The full Apache and MIT texts are in App/Licences/, copied from the sources:
/// Apache-2.0.txt from the Python package `packaging`, llama.cpp-MIT.txt from vendor/llama.cpp/LICENSE, and
/// FUTO-MIT.txt from data/futo/LICENSE. The Creative Commons and ODC licences are linked.
/// The text on screen is for other people, so it is plain English, not the project's technical style.
struct Credit: Identifiable {
    let id: String
    let body: String
    let licence: String
    let file: String?  // a full licence text in Licences/, without ".txt"
    let links: [String]
}

let credits: [Credit] = [
    Credit(
        id: "SmolLM2",
        body: "The language model that picks the likeliest words is SmolLM2-135M, made by Hugging Face. We converted it to the GGUF format and stored its weights in 8 bits.",
        licence: "Apache License 2.0",
        file: "Apache-2.0",
        links: ["https://huggingface.co/HuggingFaceTB/SmolLM2-135M"]),
    Credit(
        id: "llama.cpp",
        body: "The keyboard runs the language model with llama.cpp. Copyright (c) 2023-2026 The ggml authors.",
        licence: "MIT License",
        file: "llama.cpp-MIT",
        links: ["https://github.com/ggml-org/llama.cpp"]),
    Credit(
        id: "FUTO swipe data",
        body: "The part of the keyboard that reads swipes learned from FUTO's swipe dataset. Copyright (c) 2025 FUTO.",
        licence: "MIT License",
        file: "FUTO-MIT",
        links: ["https://huggingface.co/datasets/futo-org/swipe.futo.org"]),
    Credit(
        id: "wordfreq",
        body: """
        The keyboard's word list and word frequencies are adapted from wordfreq 3.1.1 by Robyn Speer. From its 150,000 most common English words we kept those made of letters and apostrophes, and stored them in our own format. Our adapted list is shared under the same license, CC BY-SA 4.0.

        wordfreq draws on many sources, including the SUBTLEX-US and SUBTLEX-UK word lists by Marc Brysbaert and colleagues (SUBTLEX is freely available data), OpenSubtitles (through OPUS OpenSubtitles 2018), the Google Books Ngram Viewer, Wikipedia, NewsCrawl, GlobalVoices, ParaCrawl, the Leeds Internet Corpus and OSCAR.
        """,
        licence: "CC BY-SA 4.0",
        file: nil,
        links: [
            "https://github.com/rspeer/wordfreq",
            "https://creativecommons.org/licenses/by-sa/4.0/",
            "http://crr.ugent.be/programs-data/subtitle-frequencies",
            "http://www.opensubtitles.org/",
            "http://books.google.com/ngrams",
        ]),
    Credit(
        id: "Capital letters",
        body: "How the keyboard capitalizes words, such as \"USA\" and \"Canada\", comes from counts over three text collections: SODA by the Allen Institute for AI, and FineWeb and FineWeb-Edu by Hugging Face.",
        licence: "SODA: CC BY 4.0. FineWeb and FineWeb-Edu: ODC-By 1.0",
        file: nil,
        links: [
            "https://huggingface.co/datasets/allenai/soda",
            "https://huggingface.co/datasets/HuggingFaceFW/fineweb",
            "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
            "https://creativecommons.org/licenses/by/4.0/",
            "https://opendatacommons.org/licenses/by/1-0/",
        ]),
]

struct AcknowledgementsView: View {
    let name: String

    var body: some View {
        List {
            Section {
                Text("\(name) is built on open models, code and data. Thanks to the people who made them.")
            }
            ForEach(credits) { c in
                Section(c.id) {
                    Text(c.body)
                    Text("License: \(c.licence)").font(.footnote)
                    ForEach(c.links, id: \.self) { s in
                        if let url = URL(string: s) { Link(s, destination: url).font(.footnote) }
                    }
                    if let f = c.file {
                        NavigationLink("Full license text") { LicenceText(file: f) }
                    }
                }
            }
        }
        .navigationTitle("Acknowledgements")
    }
}

struct LicenceText: View {
    let file: String

    var body: some View {
        ScrollView {
            Text(text).font(.footnote).padding()
        }
        .navigationTitle(file)
        .navigationBarTitleDisplayMode(.inline)
    }

    /// The files break their lines at about 80 columns, which wraps twice on a phone. So the lines of each paragraph
    /// are joined; a blank line still ends a paragraph.
    private var text: String {
        guard let url = Bundle.main.url(forResource: file, withExtension: "txt"),
              let s = try? String(contentsOf: url, encoding: .utf8) else { return "The license text is missing." }
        return s.components(separatedBy: "\n\n").map { p in
            p.split(separator: "\n").map { $0.trimmingCharacters(in: .whitespaces) }.joined(separator: " ")
        }.joined(separator: "\n\n").trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
