# Close Enough

<img src="docs/demo.webp" align="right" width="280" hspace="12" alt="The keyboard typing into Messages. The strip above the keys fills with garbled text while the message box fills with the intended sentence.">

Close Enough is an iPhone keyboard that lets you type fast without aiming. You tap or swipe roughly where the
letters are, and the keyboard works out the text you meant. It decodes the whole message rather than one word at a
time, and it runs entirely on the phone.

The animation replays scripted, deliberately sloppy touches in the iOS Simulator. The strip above the keys shows
the touches read literally, and the message box shows what the keyboard decoded.

This is a personal project in active development. It is not on the App Store yet, it handles English only, and
the build scripts assume an Apple silicon Mac.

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
switched off), it does not ask for Full Access, and it keeps no log.

**Debug** is a developer build. It asks for Full Access and sends a detailed typing log to a server that you run:
every touch, every decode, the text around the cursor and any selected text, the final text of each message you
send, your edits and fixes, an id and the traits of each text field you type in (keyboard type, return key,
content type), and timing and device details. Only install it on your own phone, and only point it at a server you
control. The log is what makes it possible to measure the decoder on real typing and to train a per-user judge.
The Debug build also has "Train now", which fine-tunes a LoRA adapter for the judge on the phone from your own
messages (`ios/App/Learner.swift`, `ios/Trainer/`).

## Building

You need macOS on Apple silicon, Xcode with the iOS 27 SDK, [XcodeGen](https://github.com/yonaskolb/XcodeGen) and
[uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
git clone https://github.com/ggml-org/llama.cpp vendor/llama.cpp
git -C vendor/llama.cpp checkout 8af68d4
scripts/build_llama.sh
```

The keyboard needs five files in `data/phone/`: the judge, the lexicon, the lexicon's skeleton index, the reader
and the case forms. Building the swipes and training the reader take about an hour and a half on a recent
MacBook.

```bash
uv run python scripts/build_swipes.py
uv run python scripts/train_reader.py v2
ln -sfn reader-v2 models/reader
scripts/make_phone_assets.sh
```

`make_phone_assets.sh` downloads SmolLM2 135M, converts it with llama.cpp, exports the rest, and checks the
results against `ios/phone-assets.sha256`. A reader that you train yourself will differ from the one that made
those hashes. The script then leaves your `reader.bin` in `data/phone.new/` and stops, so move it into
`data/phone/` yourself.

Then build for the Simulator, or for a phone once `.env` has your signing team and a bundle-ID prefix of your own:

```bash
scripts/ios.sh sim
scripts/ios.sh device
scripts/ios.sh device --release
```

The app lands under `ios/build/Build/Products/`. Install it on a phone with
`xcrun devicectl device install app --device <UDID> ios/build/Build/Products/Debug-iphoneos/KeyboardLab.app`, and
find the UDID with `xcrun devicectl list devices`. A free or personal signing profile expires after 7 days, so
reinstall within a week.

## The Debug build's log server

`kb/server.py` receives the Debug build's log and appends it to `data/log/<date>.jsonl`. It decodes nothing.

```bash
scripts/serve.sh
```

It listens on 127.0.0.1:8000, which the Simulator reaches directly. A phone needs a route to your Mac. One way is
[Tailscale](https://tailscale.com): run `tailscale serve 8000` and set `KB_SERVER_URL` in `.env` to the
`https://<machine>.<tailnet>.ts.net` address it prints. If the server is unreachable, the keyboard keeps each
message's records in an outbox (up to 50 MB) and sends them later.

## Measuring

`scripts/eval_real.py` scores the Python decoder on FUTO's test sentences and, if you have a Debug log, on your own
sent messages. A message sent from the phone counts only once `data/log/labels.json` gives it a label: the
send's timestamp maps to the text you meant, or to `null` to leave it out. The decoder uses a judge in
`data/models/`, which `scripts/fetch_judge.py` downloads from Hugging Face.

```bash
uv run python scripts/fetch_judge.py HuggingFaceTB/SmolLM2-135M --use
uv run python scripts/eval_real.py new --futo 300
```

The tests run one at a time, for example `uv run python tests/test_keys.py`. The decoder tests need the trained
reader and a judge in `models/`. The parts that need your own typing log skip themselves when `data/log/` is
empty. The Swift decoder's `kbcheck` compares the two decoders on cases that `scripts/dump_*_cases.py` writes from a
Debug log, so it needs a log of your own.

## Keeping your typing out of commits

A Debug log is personal. Everything under `data/` is git-ignored, and `scripts/leak_scan.py` checks each commit for
text from your sent messages and for private values from `.env`. Turn the hooks on once per clone:

```bash
git config core.hooksPath scripts/hooks
```

## Layout

| Path | What it holds |
| --- | --- |
| `kb/` | The Python decoder, reader, judge, log server and yardstick |
| `ios/` | The XcodeGen spec, the app, the keyboard extension, the Swift decoder and the on-phone trainer |
| `scripts/` | Data, training, export, build, evaluation and the leak scan |
| `tests/` | Checks of the decoder, the judge, the server and the outbox |
| `data/`, `models/`, `vendor/` | Downloads, trained models, logs and llama.cpp, all git-ignored |

## Licence

The code is under the Apache License 2.0 (`LICENSE`). The models, word lists and corpora that the scripts download
or that the keyboard ships keep their own licences, listed in `THIRD_PARTY.md`.
