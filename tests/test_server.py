"""The log server (kb/server.py) takes a batch once, and files each record in the day of its own "ts".

The phone's outbox (ios/Shared/Client.swift) sends a batch again when the server's answer is lost, and it can send a
batch days late. So a batch with an id that the server took before must add nothing, and a late record must go in
the file of the day it was typed. It runs in a folder of its own (KB_LOG_DIR), never in data/log/.

  uv run python tests/test_server.py
"""
import json
import os
import sys
import tempfile
import time
import zlib
from pathlib import Path

tmp = Path(tempfile.mkdtemp(prefix="kb-server-test-"))
os.environ["KB_LOG_DIR"] = str(tmp)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kb import server  # noqa: E402

assert server.LOG_DIR == tmp, server.LOG_DIR


def pack(records: list[dict]) -> bytes:
    c = zlib.compressobj(wbits=-15)  # raw DEFLATE, as Apple's COMPRESSION_ZLIB gives
    return c.compress("".join(json.dumps(r) + "\n" for r in records).encode()) + c.flush()


def lines() -> dict[str, list[dict]]:
    return {f.name: [json.loads(x) for x in f.read_text().splitlines()] for f in sorted(tmp.glob("*.jsonl"))}


# Two days ago at noon, on this machine's clock: a batch that waited in the outbox.
noon = time.mktime(time.localtime(time.time() - 2 * 86400)[:3] + (12, 0, 0, 0, 0, -1))
old_day = time.strftime("%Y-%m-%d", time.localtime(noon))
today = time.strftime("%Y-%m-%d")
batch = [{"kind": "decode", "ts": noon, "text": "a"}, {"kind": "send", "ts": noon + 1, "final": "a"}]

r = server.take_batch(pack(batch), "1795390000000-abcd1234")
assert r == {"ok": True, "records": 2}, r
r = server.take_batch(pack(batch), "1795390000000-abcd1234")  # the same batch again: skipped
assert r.get("repeat") and r["records"] == 0, r
got = lines()
assert list(got) == [f"{old_day}.jsonl"], got
assert [x["kind"] for x in got[f"{old_day}.jsonl"]] == ["decode", "send"], got
assert all(x["via"] == "batch" for x in got[f"{old_day}.jsonl"])

# The ids survive a restart of the server: a new process reads batch-ids.txt.
server._taken = None
r = server.take_batch(pack(batch), "1795390000000-abcd1234")
assert r.get("repeat"), r

# A batch with no id (a build from before the outbox) is always taken; a record with no "ts" goes in today's file.
r = server.take_batch(pack([{"kind": "end", "text": "b"}]), None)
r2 = server.take_batch(pack([{"kind": "end", "text": "b"}]), None)
assert r["records"] == 1 and r2["records"] == 1, (r, r2)
got = lines()
assert len(got.get(f"{today}.jsonl", [])) == 2, got
assert (tmp / "batch-ids.txt").read_text().split() == ["1795390000000-abcd1234"]
# A body that can't be read gets 400, so the phone drops it instead of sending it forever; it writes nothing.
import asyncio  # noqa: E402

from starlette.requests import Request  # noqa: E402


def post(body: bytes, batch_id: str):
    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}
    scope = {"type": "http", "method": "POST", "path": "/api/batch", "headers": [(b"x-batch-id", batch_id.encode())]}
    return asyncio.run(server.api_batch(Request(scope, receive)))


before = lines()
for k, bad in enumerate((b"not deflate", zlib.compress(b"x"))):  # zlib.compress has a header: not raw DEFLATE
    r = post(bad, f"bad{k}")
    assert getattr(r, "status_code", None) == 400, r
r = post(pack([]), "empty")  # an empty batch is a batch: taken, with no records
assert r == {"ok": True, "records": 0}, r
r = post(pack(batch)[:-3] + b"\x00\x00\x00", "cut")
assert getattr(r, "status_code", None) == 400, r
c = zlib.compressobj(wbits=-15)
r = post(c.compress(b'{"kind": "send"}\n[1, 2]\n') + c.flush(), "notobj")
assert getattr(r, "status_code", None) == 400, r
assert lines() == before, "a bad batch wrote records"
assert not {"bad0", "bad1", "cut", "notobj"} & set((tmp / "batch-ids.txt").read_text().split())
r = post(pack(batch), "1795390000000-abcd1234")  # the route itself, with a header: a repeat
assert r.get("repeat"), r

print(f"ok: a repeat batch adds nothing, a late batch goes in {old_day}, a batch with no id is always taken, a bad body gets 400 ({tmp})")
