#!/usr/bin/env bash
# The Debug keyboard's log outbox (ios/Shared/Client.swift) against the real server (kb/server.py), on the Mac.
# It compiles Client.swift with KB_DEV and tests/outbox/main.swift, and runs each step as a new process, as the
# keyboard's process ends and starts. The server runs on a free port with a log folder of its own (KB_LOG_DIR),
# never data/log/.
#   tests/test_outbox.sh
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d -t kb-outbox)
srv=
trap '[ -n "$srv" ] && kill "$srv" 2>/dev/null; rm -rf "$work"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }
bin=$work/outbox_test
xcrun swiftc -swift-version 5 -D KB_DEV -O ios/Shared/Client.swift ios/Shared/LearnStore.swift tests/outbox/main.swift \
  -o "$bin"
port=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
url=http://127.0.0.1:$port box=$work/outbox logs=$work/logs
mkdir -p "$box" "$logs" "$work/sent"
# Each record must be in the file of its own day, and the records, read file by file, are the expected "i" values.
check() {
  python3 - "$logs" "$1" <<'EOF'
import json, sys, time
from pathlib import Path
got = []
for f in sorted(Path(sys.argv[1]).glob("*.jsonl")):
    for line in f.read_text().splitlines():
        r = json.loads(line)
        day = time.strftime("%Y-%m-%d", time.localtime(r["ts"]))
        assert f.stem == day, (f.name, day)
        got.append(r["i"])
want = [int(x) for x in sys.argv[2].split()]
assert got == want, (got, want)
EOF
}

# 1. No server: each message's batch waits in the outbox.
[ "$("$bin" fill "$url" "$box" 3)" = 1 ] || fail "one batch should wait"
[ "$("$bin" fill "$url" "$box" 2)" = 2 ] || fail "two batches should wait"
cp "$box"/*.z "$work/sent/"
echo "ok: with no server, 2 batches wait"

# 2. The server comes up: the outbox empties, oldest first, each record once, in the day it was typed.
KB_LOG_DIR=$logs uv run --quiet uvicorn kb.server:app --host 127.0.0.1 --port "$port" > "$work/server.log" 2>&1 &
srv=$!
for _ in $(seq 100); do curl -s -m 1 "$url/api/health" > /dev/null && break; sleep 0.2; done
[ "$("$bin" send "$url" "$box")" = 0 ] || fail "the outbox should be empty"
check "0 1 2 0 1" || fail "the records should arrive once, in order, in their own day"
echo "ok: the server took both batches, in order, in the day they were typed"

# 3. Both batches again, as after a lost answer: the server skips them, and they leave the outbox.
cp "$work"/sent/*.z "$box/"
[ "$("$bin" send "$url" "$box")" = 0 ] || fail "the repeats should leave the outbox"
check "0 1 2 0 1" || fail "a repeat added records"
echo "ok: a batch sent twice is logged once"

# 4. A batch the server can't read gets 400 and leaves; the batch behind it still goes.
"$bin" junk "$box" > /dev/null
[ "$("$bin" fill "$url" "$box" 1)" = 0 ] || fail "the bad batch should leave, and the next should go"
check "0 1 2 0 1 0" || fail "the batch after the bad one should arrive"
echo "ok: a batch the server can't read is dropped, and the next one goes"

# 5. Two clients in one process send at once: one run, one upload, and both calls hear when it ends.
posts() { grep -c "POST /api/batch" "$work/server.log" || true; }
n0=$(posts)
[ "$("$bin" two "$url" "$box")" = "0 0" ] || fail "both calls should hear that nothing waits"
[ "$(($(posts) - n0))" = 1 ] || fail "two clients should make one upload, not $(($(posts) - n0))"
echo "ok: two clients in one process make one upload"

# 6. The cap: the oldest batches go first.
[ "$("$bin" cap "$work/capbox")" = ok ] || fail "the cap should keep the newest 3 batches"
echo "ok: past the cap, the oldest batches go"

# 7. With 4,000 batches waiting, a put still takes about the time of one write. A put that listed and sized the
#    whole outbox took about 200 ms here, and longer on the phone, where it held up the keys as they appeared.
ms=$("$bin" many "$work/manybox")
[ "$ms" -le 10 ] || fail "a put with 4,000 batches waiting took $ms ms"
echo "ok: a put with 4,000 batches waiting takes $ms ms"
echo "all outbox checks passed"
