# Building Close Enough

## Two builds

The project builds two configurations of the same code, and they behave very differently.

**Release** is the keyboard for other people. It has no network code at all (the networking is compiled out, not
switched off), it does not ask for Full Access, and it keeps no log. Its privacy policy is
[privacy.md](privacy.md).

**Debug** is a developer build. It asks for Full Access and sends a detailed typing log to a server that you run:
every touch, every decode, the text around the cursor and any selected text, the final text of each message you
send, your edits and fixes, an id and the traits of each text field you type in (keyboard type, return key,
content type), and timing and device details. Only install it on your own phone, and only point it at a server you
control. The log is what makes it possible to measure the decoder on real typing and to train a per-user judge.
The Debug build also has "Train now", which fine-tunes a LoRA adapter for the judge on the phone from your own
messages (`ios/App/Learner.swift`, `ios/Trainer/`).

## Build steps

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
reinstall within a week. A paid team's development profile lasts a year. A free team keeps the bundle IDs it
registers, so to move the Debug build to a paid team, give it a new `KB_BUNDLE_ID_PREFIX`. The new app installs
beside the old one with an empty app group: copy the files you want to keep from the old group first
(`xcrun devicectl device copy from --domain-type appGroupDataContainer`), and turn the new keyboard on in Settings.

## Uploading to TestFlight

`scripts/ios.sh ipa` archives the Release build and exports it, signed for App Store Connect, to `ios/build/export`.
`scripts/ios.sh upload` sends the same build to App Store Connect, where TestFlight can hand it out. Both need a
paid developer team. `upload` also needs an app record with the Release bundle ID, and it refuses a tree with
uncommitted changes. A free team keeps the bundle IDs it registers, so a Release build first made on a free team
needs new IDs on the paid one. `KB_RELEASE_TEAM_ID` and `KB_RELEASE_BUNDLE_ID_PREFIX` in `.env` set them.

The upload signs in as the Apple ID in Xcode's Accounts settings, and that sign-in can expire. An App Store Connect
API key avoids it. Make a team key with the Admin role (App Store Connect, Users and Access, Integrations): the
export signs with Apple's cloud-managed distribution certificate, and a key with a lower role may not use it.
Save its `.p8` file as `~/.appstoreconnect/private_keys/AuthKey_<key ID>.p8`, and put `ASC_KEY_ID` and
`ASC_ISSUER_ID` in `.env`. Then `upload` uses the key, and the same key hands the build to testers:

```bash
uv run python scripts/testflight.py status
uv run python scripts/testflight.py release --notes "What to test in this build"
```

`release` waits until App Store Connect has processed the uploaded build, sets its "What to Test" text, adds it to
the external beta group, and sends it to Beta App Review if it needs that.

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
