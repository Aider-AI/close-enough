# Close Enough

Close Enough is an iPhone keyboard that lets you type fast without aiming. You tap or swipe roughly where the
letters are, and the keyboard works out the text you meant. It decodes the whole message rather than one word at a
time.
It runs entirely on the phone, keeping all of your typing fully private.

<p align="center">
  <img src="docs/demo.webp" width="280" alt="The keyboard typing into Messages. The strip above the keys fills with garbled text while the message box fills with the intended sentence.">
</p>

This is a beta project in active development. It is not on the App Store yet, it handles English only, and
the build scripts assume an Apple silicon Mac.

## Install

To try it, [join the TestFlight beta](https://testflight.apple.com/join/WcNzD8pv) on an iPhone running iOS 27 or
later.

## How it decodes

Two models share the work. A small **reader** turns touches into candidate words, and a small language model,
the **judge**, decides which sequence of candidates makes the most sensible message.

![How a sloppy message is decoded, one word at a time: touches, candidate words, the beam search and the final text](docs/decoder.webp)

*An illustrated example of a short sentence, built up one word at a time. Two words are swiped and two are tapped,
each with a slip (a). By touch alone, the best reading is "in mu wsy more" (b). The beam search keeps "on" in play
while "In" leads, and "On my" pulls ahead once "way" arrives (c). The filled path is the best text so far, and the
message shows it (d): "In my" after two words, "On my way" after three, and finally "On my way now".
[Still image](docs/decoder.png).*

- The reader (`kb/reader.py`, about 5M parameters) is a CTC transformer trained on real swipes from FUTO's public
  swipe corpus. It knows nothing about language. For each swipe it scores the words in the lexicon that fit the
  shape.
- Taps go through a separate matcher (`kb/taps.py`). Each key gets a Gaussian with a heavy tail, and the
  typist's offset and spread are fitted from the message itself. The matcher allows a neighbouring key, an extra
  tap, a missing letter or a swapped pair.
- The judge is SmolLM2 135M, quantized to 8 bits and run with llama.cpp. It is never trained on typing. It reads
  the text before the cursor and scores each hypothesis.
- A beam search over a lattice of candidates (`kb/decoder.py`) adds the touch evidence to the judge's
  log-probability. A session cache keeps the judge's work between touches, so each new touch costs about one
  judge pass.

Because every output word is a candidate that fits the touches, the decoder cannot drift into words you didn't
type. The literal reading of a run of taps is always a candidate too, so a carefully typed rare word survives.

The Python code in `kb/` is the reference implementation. `ios/Decoder/` is the Swift port that runs inside the
keyboard extension, and its `kbcheck` tool checks each part against the Python version.

## Building

The same code builds a "release" and "debug" version.
The release version has no network code and keeps no
log, and its privacy policy is [docs/privacy.md](docs/privacy.md). 
The debug version is a developer build that sends everything
you type to a server you run. 
See [docs/building.md](docs/building.md) for information on how to build
both versions.

## Layout

| Path | What it holds |
| --- | --- |
| `kb/` | The Python decoder, reader, judge, log server and yardstick |
| `ios/` | The XcodeGen spec, the app, the keyboard extension, the Swift decoder and the on-phone trainer |
| `scripts/` | Data, training, export, build, evaluation and the leak scan |
| `tests/` | Checks of the decoder, the judge, the server and the outbox |
| `docs/` | How to build and measure, the privacy policy, third-party licences and the README's images |
| `data/`, `models/`, `vendor/` | Downloads, trained models, logs and llama.cpp, all git-ignored |

## Licence

Copyright 2026 Aider AI, LLC. The code is under the Apache License 2.0 ([LICENSE](LICENSE)). The models, word
lists and corpora that the scripts download or that the keyboard ships keep their own licences, listed in
[docs/third-party.md](docs/third-party.md).
