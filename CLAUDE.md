# Notes for coding agents

Read `README.md` first. It covers the decoder and the two builds. `docs/building.md` covers building, uploading to
TestFlight, the log server and measuring.

- `data/`, `models/`, `vendor/`, `results/` and `.env` are git-ignored. Never add them, and never use `git add -f`
  on anything inside them.
- A Debug build's typing log (`data/log/`) holds everything its user typed. Do not copy text from it, or from a
  saved run, into code, tests, comments or commit messages. Use made-up text in tests.
- Turn on the hooks once per clone: `git config core.hooksPath scripts/hooks`. They run `scripts/leak_scan.py`.
- A comment gives its reason in plain words, so that a reader can follow it with this repo alone. Do not cite
  notes, plans, dates or decisions that live elsewhere. The hooks block the common forms.
- Keep the Release build free of network code. Anything that talks to a server goes inside `#if KB_DEV`.
- The Python decoder in `kb/` is the reference. When a change to it affects the phone, port it to `ios/Decoder/`
  and check the two against each other with `kbcheck` (`ios/Decoder/Sources/kbcheck/`).
- Run a test with `uv run python tests/NAME.py`.
