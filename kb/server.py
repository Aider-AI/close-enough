"""The typing log's server. The Debug build of the iOS keyboard (ios/, KB_DEV) sends the log records of each message
in one upload to /api/batch: its decodes, its fixes, and the message's end. Older builds sent each decode to
/api/decoded and each end to /api/log; the probes still use /api/log. The lines go to data/log/<date>.jsonl, which
the yardstick (kb/yardstick.py) reads. A record's "ts" is the phone's clock if the record has one, else the server's.
A record goes in the file of the day of its "ts", on the server's local clock: a batch that waited on the phone (the
outbox, ios/Shared/Client.swift) goes in the day it was typed, not the day it arrived.

A batch can come twice: the phone sends it again when the server's answer was lost. Each batch carries an id
(the X-Batch-Id header), and the server keeps the ids it took in data/log/batch-ids.txt and skips a repeat.

The server decodes nothing. Both builds of the keyboard decode on the phone alone, and the server keeps only the log.
The Python decoder (kb/decoder.py) stays as the offline reference. Run: scripts/serve.sh (localhost:8000;
`tailscale serve 8000` lets the phone reach it).
"""

import json
import os
import time
import zlib
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = Path(os.environ.get("KB_LOG_DIR") or ROOT / "data" / "log")  # KB_LOG_DIR: a test's own folder

app = FastAPI()


def log(record: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    record = {"ts": time.time(), **record}
    try:
        day = time.strftime("%Y-%m-%d", time.localtime(float(record["ts"])))
    except (TypeError, ValueError, OverflowError, OSError):
        day = time.strftime("%Y-%m-%d")
    with open(LOG_DIR / f"{day}.jsonl", "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


_taken: set[str] | None = None  # the batch ids already taken (batch-ids.txt), read at the first batch


def take_batch(body: bytes, batch_id: str | None) -> dict:
    """Log a batch's records, unless a batch with this id was taken before. The id is kept after the records are
    written: a crash in between gives a repeat at the next send, not a lost batch."""
    global _taken
    ids = LOG_DIR / "batch-ids.txt"
    if _taken is None:
        _taken = set(ids.read_text().split()) if ids.exists() else set()
    if batch_id and batch_id in _taken:
        return {"ok": True, "records": 0, "repeat": True}
    lines = zlib.decompress(body, -15).decode().splitlines()
    records = [json.loads(line) for line in lines if line.strip()]  # all read before any is written
    if not all(isinstance(r, dict) for r in records):
        raise ValueError("a line of the batch is not a JSON object")
    for r in records:
        log({**r, "via": "batch"})  # its "ts" is the phone's
    if batch_id:
        _taken.add(batch_id)
        with open(ids, "a") as f:
            f.write(batch_id + "\n")
    return {"ok": True, "records": len(lines)}


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "takes": "the typing log"}


@app.post("/api/decoded")
async def api_decoded(request: Request) -> dict:
    """A decode that the phone made (ios/Keyboard/LocalDecoder.swift): its touches, its text and its times."""
    log({"kind": "decode", **(await request.json())})
    return {"ok": True}


@app.post("/api/log")
async def api_log(request: Request) -> dict:
    """The keyboard reports each message that ends: its events, the decoded text and the final text."""
    log({"kind": "send", **(await request.json())})
    return {"ok": True}


@app.post("/api/batch")
async def api_batch(request: Request) -> dict:
    """One message's log records in one upload: JSON lines, compressed with raw DEFLATE (Apple's COMPRESSION_ZLIB,
    ios/Shared/Client.swift). Each record carries its own "kind" and "ts". A batch with no id (an older build) is
    always taken. A body that can't be read gets 400: the phone then drops it, where a 5xx keeps it to send again."""
    id_ = request.headers.get("x-batch-id")
    try:
        return take_batch(await request.body(), id_.strip() if id_ and id_.strip() else None)
    except (zlib.error, ValueError, TypeError) as e:  # bad DEFLATE, bad UTF-8 or JSON, a line that is not an object
        return JSONResponse({"ok": False, "error": f"{type(e).__name__}: {e}"}, status_code=400)
