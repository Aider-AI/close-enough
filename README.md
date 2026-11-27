# Close Enough

<img src="docs/demo.webp" align="right" width="280" hspace="12" alt="The keyboard typing into Messages. The strip above the keys fills with garbled text while the message box fills with the intended sentence.">

Close Enough is an iPhone keyboard that lets you type fast without aiming. You tap or swipe roughly where the
letters are, and the keyboard works out the text you meant. It decodes the whole message rather than one word at a
time, and it runs entirely on the phone.

The animation replays scripted, deliberately sloppy touches in the iOS Simulator. The strip above the keys shows
the touches read literally, and the message box shows what the keyboard decoded.

This is a personal project in active development. It is not on the App Store yet, it handles English only, and
the build scripts assume an Apple silicon Mac. To build it yourself, see [docs/building.md](docs/building.md).

<br clear="right">

## How it decodes

Two models share the work. A small **reader** turns touches into candidate words, and a small language model,
the **judge**, decides which sequence of candidates makes the most sensible message.

![How a sloppy message is decoded: touches, candidate words, the beam search and the final text](docs/decoder.png)

*An illustrated example of a short sentence. Two words are swiped and two are tapped, each with a slip (a). By
touch alone, the best reading is "in mu wsy more" (b). The beam search keeps "on" in play while "in" leads, and "On
my" pulls ahead once "way" arrives (c). The message comes out as "On my way now" (d).*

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

In the author's own measurements, the phone's decoder makes about 4.5% word errors (±0.4) on FUTO's swiped test
sentences, and about 2.6% (±0.6) on 70 of the author's own sent messages.

## Two builds

The project builds two configurations of the same code, and they behave very differently.

**Release** is the keyboard for other people. It has no network code at all (the networking is compiled out, not
switched off), it does not ask for Full Access, and it keeps no log. Its privacy policy is
[docs/privacy.md](docs/privacy.md).

**Debug** is a developer build. It asks for Full Access and sends a detailed typing log to a server that you run:
every touch, every decode, the text around the cursor and any selected text, the final text of each message you
send, your edits and fixes, an id and the traits of each text field you type in (keyboard type, return key,
content type), and timing and device details. Only install it on your own phone, and only point it at a server you
control. The log is what makes it possible to measure the decoder on real typing and to train a per-user judge.
The Debug build also has "Train now", which fine-tunes a LoRA adapter for the judge on the phone from your own
messages (`ios/App/Learner.swift`, `ios/Trainer/`).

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
