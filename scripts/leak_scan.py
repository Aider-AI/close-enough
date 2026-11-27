"""Find private text in files or a commit before it reaches the public repo.

The Debug build sends its typing log to a server that you run (kb/server.py), which writes data/log/<date>.jsonl.
That log holds every message you typed. This script stops any of that text, and the private values in .env, from
going into a commit:

- your sent messages: any run of 6 words from a send, and any whole send of 4 or 5 words (18 characters or more),
  from data/log/*.jsonl and from the phone's copies under data/ (sends.jsonl);
- each value in .env of 6 characters or more that has a digit, a dot, a colon or a slash, or is 20 characters or
  more (an ID, a key, a token or a URL), and the host name of each URL value;
- your home folder's path and this machine's name;
- references to notes that live outside this repo: lab notes, a plan or a log, design documents, milestones,
  proposals, other repos' commits, times of day, and decisions credited to "the user" with a date. A comment here
  gives its reason in plain words, so that a reader can follow it with this repo alone (the patterns are in
  RECORD below).

  uv run python scripts/leak_scan.py FILE ...       scan files (a .gz file is read decompressed)
  uv run python scripts/leak_scan.py --staged       scan the files staged for the next commit
  uv run python scripts/leak_scan.py --message F    scan a commit message (the commit-msg hook uses this)

It prints each hit as path:line and the kind of hit, never the private text, unless you add --show. The exit code
is 1 if it finds a hit. A false hit goes in .leak-allow as the 12-character key that --show prints: the key is a
hash, so the file gives nothing away. With no data/log, the scan checks only .env and the paths.
"""

from __future__ import annotations  # the hooks may run the system python3, 3.9 on macOS

import argparse
import glob
import gzip
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

# LEAK_SCAN_ROOT: another checkout's data/ and .env, for example while the public tree is being made.
ROOT = Path(os.environ.get("LEAK_SCAN_ROOT") or Path(__file__).resolve().parent.parent)
WORD = re.compile(r"[a-z0-9']+")
SHINGLE = 6  # words in a run from a long send
SHORT_MIN_WORDS, SHORT_MIN_CHARS = 4, 18  # a short send counts only when it is this long
ENV_MIN_CHARS = 6
# References to notes outside this repo. Each pattern is one kind of reference.
RECORD = [
    (re.compile(r"\blab[ -]?notes?\b", re.I), "a lab note"),
    (re.compile(r"\b(PLAN|LOG|SUMMARY)\.md\b"), "the plan or the log"),
    (re.compile(r"\bdesign/[\w.-]+\.md\b"), "a design document"),
    (re.compile(r"\bopen proposals?\b|\bproposal \d+\b", re.I), "a proposal"),
    (re.compile(r"\b(M[0-5]b?)\b(?! ?(Mac|chip|Pro|Max|Ultra))|\b(phase|gate) [AB]\b"), "a milestone or gate"),
    (re.compile(r"\b\d{1,2}:\d{2}(:\d{2})? ?P[SD]T\b"), "a time of day"),
    (re.compile(r"\(the user\b|\bthe user,? \(?20\d\d-\d\d-\d\d", re.I), "a decision credited to the user"),
    (re.compile(r"\b(at )?commits? [0-9a-f]{7,12}\b"), "a commit of another repo"),
]
SELF = {"scripts/leak_scan.py", ".leak-allow"}  # they name the patterns themselves


def key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def send_texts() -> list[str]:
    """The texts that you sent, from the server's log and the phone's copies."""
    texts = []
    files = sorted(glob.glob(str(ROOT / "data" / "log" / "*.jsonl")))
    files += sorted(glob.glob(str(ROOT / "data" / "**" / "sends.jsonl"), recursive=True))
    for f in files:
        with open(f, errors="replace") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(r, dict):
                    continue
                for field in ("final", "decoded", "text", "sent"):
                    v = r.get(field)
                    if isinstance(v, str) and r.get("kind", "send") in ("send", "end", "test"):
                        texts.append(v)
                for c in r.get("context") or []:
                    v = c.get("text") if isinstance(c, dict) else c
                    if isinstance(v, str):
                        texts.append(v)
    return texts


def env_values() -> dict[str, str]:
    """Private values from .env: each value, and the host of each URL."""
    out = {}
    env = ROOT / ".env"
    if not env.exists():
        return out
    for line in env.read_text().splitlines():
        m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$", line)
        if not m:
            continue
        name, value = m.group(1), m.group(2).strip("'\"")
        # An ID, a key, a token or a URL has a digit, a dot or a colon, or is long. A plain word such as
        # "required" is a setting, and it would match ordinary text.
        if len(value) >= ENV_MIN_CHARS and (re.search(r"[0-9.:/]", value) or len(value) >= 20):
            out[value] = f".env {name}"
        host = urlparse(value).hostname
        if host and len(host) >= ENV_MIN_CHARS:
            out[host] = f".env {name} (host)"
    return out


class Scanner:
    def __init__(self) -> None:
        self.long: dict[tuple, str] = {}  # 6-word run -> its key
        self.short: dict[tuple, str] = {}  # whole short send -> its key
        self.sends = 0
        for t in send_texts():
            w = words(t)
            if len(w) >= SHINGLE:
                self.sends += 1
                for i in range(len(w) - SHINGLE + 1):
                    run = tuple(w[i : i + SHINGLE])
                    self.long.setdefault(run, key(" ".join(run)))
            elif len(w) >= SHORT_MIN_WORDS and len(t.strip()) >= SHORT_MIN_CHARS:
                self.sends += 1
                self.short.setdefault(tuple(w), key(" ".join(w)))
        self.literals = env_values()
        home = str(Path.home())
        if len(home) > len("/Users/"):
            self.literals[home] = "home folder"
        name = socket.gethostname().split(".")[0]
        if len(name) >= ENV_MIN_CHARS and name.lower() not in ("localhost",):
            self.literals[name] = "machine name"
        allow = Path(__file__).resolve().parent.parent / ".leak-allow"  # this checkout's, not LEAK_SCAN_ROOT's
        self.allow = set()
        if allow.exists():
            self.allow = {ln.split("#")[0].strip() for ln in allow.read_text().splitlines()} - {""}

    def scan(self, name: str, text: str, show: bool) -> int:
        hits = 0
        record = name.removeprefix("./") not in SELF
        for n, line in enumerate(text.splitlines(), 1):
            low = line.lower()
            for pattern, kind in RECORD if record else []:
                for m in pattern.finditer(line):
                    if key(m.group(0)) not in self.allow:
                        hits += 1
                        print(f"{name}:{n}: {kind}: {m.group(0)}" + (f", key {key(m.group(0))}" if show else ""))
            for lit, kind in self.literals.items():
                if lit.lower() in low and key(lit) not in self.allow:
                    hits += 1
                    print(f"{name}:{n}: {kind}" + (f": {lit}" if show else ""))
        # A send can wrap across lines, so the runs are taken over the whole text.
        w = words(text)
        lines_at = []  # the line of each word, for the report
        for n, line in enumerate(text.splitlines(), 1):
            lines_at += [n] * len(words(line))
        seen = set()
        for i in range(len(w)):
            for size, table in ((SHINGLE, self.long), (5, self.short), (4, self.short)):
                run = tuple(w[i : i + size])
                k = table.get(run) if len(run) == size else None
                if k and k not in self.allow and k not in seen:
                    seen.add(k)
                    hits += 1
                    at = lines_at[i] if i < len(lines_at) else "?"
                    print(f"{name}:{at}: a sent message, key {k}" + (f": {' '.join(run)}" if show else ""))
        return hits


def read(path: str) -> str | None:
    if not Path(path).is_file():
        return None  # a folder, or a path that is gone
    data = Path(path).read_bytes()
    if path.endswith(".gz"):
        try:
            data = gzip.decompress(data)
        except OSError:
            pass
    if b"\0" in data[:8192]:
        return None  # a binary file
    return data.decode("utf-8", "replace")


def staged() -> list[tuple[str, str]]:
    out = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"], capture_output=True, check=True
    ).stdout.decode()
    files = []
    for name in filter(None, out.split("\0")):
        data = subprocess.run(["git", "show", f":{name}"], capture_output=True, check=True).stdout
        if name.endswith(".gz"):
            try:
                data = gzip.decompress(data)
            except OSError:
                pass
        if b"\0" not in data[:8192]:
            files.append((name, data.decode("utf-8", "replace")))
    return files


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--staged", action="store_true")
    ap.add_argument("--message")
    ap.add_argument("--show", action="store_true", help="print the matched text (on this machine only)")
    a = ap.parse_args()
    s = Scanner()
    items: list[tuple[str, str]] = []
    if a.staged:
        items += staged()
    if a.message:
        # git's comment lines and the diff that `commit -v` adds are not part of the message.
        msg = Path(a.message).read_text(errors="replace").split("# ------------------------ >8")[0]
        items.append(("commit message", "\n".join(ln for ln in msg.splitlines() if not ln.startswith("#"))))
    for f in a.files:
        text = read(f)
        if text is not None:
            items.append((f, text))
    hits = sum(s.scan(name, text, a.show) for name, text in items)
    if s.sends == 0:
        print("leak_scan: no sends found under data/, so only .env and paths were checked", file=sys.stderr)
    if hits:
        print(f"leak_scan: {hits} hit(s) in {len(items)} item(s); see the docstring for .leak-allow", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
