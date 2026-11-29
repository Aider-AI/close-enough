"""Hand an uploaded build to TestFlight testers through the App Store Connect API.

    uv run python scripts/testflight.py status
    uv run python scripts/testflight.py release --notes "What to test in this build"

`release` takes the build that `scripts/ios.sh upload` sent (the build number in ios/build/KeyboardLab.xcarchive, or
--build N). It waits until App Store Connect has processed the build, sets its "What to Test" text, adds it to the
external beta group, and sends it to Beta App Review if it needs that. A new build of a version that passed review
usually goes out to the testers at once.

It needs an App Store Connect API key in .env. The App Manager role is enough here; scripts/ios.sh upload needs the
Admin role, for Apple's cloud-managed distribution certificate.
- ASC_KEY_ID: the key's id;
- ASC_ISSUER_ID: the issuer id above the list of team keys (leave it out for an individual key);
- ASC_KEY_PATH: the .p8 file (default ~/.appstoreconnect/private_keys/AuthKey_<ASC_KEY_ID>.p8).
KB_RELEASE_BUNDLE_ID_PREFIX names the app, as for scripts/ios.sh.

The token is signed with the system's openssl, so the script needs nothing outside Python's standard library.
"""

import argparse
import base64
import json
import os
import plistlib
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "https://api.appstoreconnect.apple.com/v1/"
ARCHIVE = ROOT / "ios/build/KeyboardLab.xcarchive"


def env() -> dict:
    """The keys of .env, under the process environment."""
    out = {}
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
    out.update({k: v for k, v in os.environ.items() if k.startswith(("ASC_", "KB_"))})
    return out


def b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def der_to_raw(der: bytes) -> bytes:
    """An ECDSA signature as openssl gives it (DER: a sequence of two integers) to the 64 bytes r || s of a JWT."""
    assert der[0] == 0x30
    i = 2 if der[1] < 0x80 else 2 + (der[1] & 0x7F)
    out = b""
    for _ in range(2):
        assert der[i] == 0x02
        n = der[i + 1]
        v = der[i + 2:i + 2 + n].lstrip(b"\0")
        out += v.rjust(32, b"\0")
        i += 2 + n
    return out


def token(cfg: dict) -> str:
    """A token for the API, valid for 20 minutes (the most that Apple accepts)."""
    kid = cfg.get("ASC_KEY_ID") or sys.exit("ASC_KEY_ID is not set: add it to .env")
    path = Path(cfg.get("ASC_KEY_PATH") or f"~/.appstoreconnect/private_keys/AuthKey_{kid}.p8").expanduser()
    if not path.exists():
        sys.exit(f"no key file at {path}: set ASC_KEY_PATH in .env")
    now = int(time.time())
    claims = {"iat": now, "exp": now + 1200, "aud": "appstoreconnect-v1"}
    if cfg.get("ASC_ISSUER_ID"):
        claims["iss"] = cfg["ASC_ISSUER_ID"]
    else:
        claims["sub"] = "user"  # an individual key has no issuer
    head = b64(json.dumps({"alg": "ES256", "kid": kid, "typ": "JWT"}).encode())
    body = b64(json.dumps(claims).encode())
    msg = f"{head}.{body}".encode()
    der = subprocess.run(["openssl", "dgst", "-sha256", "-sign", str(path)], input=msg, capture_output=True,
                         check=True).stdout
    return f"{head}.{body}.{b64(der_to_raw(der))}"


class Client:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.tok, self.made = "", 0.0

    def call(self, method: str, path: str, params: dict | None = None, body: dict | None = None) -> dict:
        if time.time() - self.made > 900:  # a fresh token well before the old one ends
            self.tok, self.made = token(self.cfg), time.time()
        url = API + path + ("?" + urllib.parse.urlencode(params) if params else "")
        req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body else None,
                                     headers={"Authorization": f"Bearer {self.tok}",
                                              "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            sys.exit(f"{method} {path}: HTTP {e.code}\n{detail}")
        return json.loads(raw) if raw else {}


def app_id(c: Client) -> str:
    prefix = c.cfg.get("KB_RELEASE_BUNDLE_ID_PREFIX") or sys.exit("KB_RELEASE_BUNDLE_ID_PREFIX is not set in .env")
    bundle = f"{prefix}.KeyboardLab"
    got = c.call("GET", "apps", {"filter[bundleId]": bundle})["data"]
    if not got:
        sys.exit(f"no app with the bundle id {bundle}")
    return got[0]["id"]


def external_group(c: Client, app: str, name: str | None) -> dict:
    groups = [g for g in c.call("GET", f"apps/{app}/betaGroups")["data"] if not g["attributes"]["isInternalGroup"]]
    if name:
        groups = [g for g in groups if g["attributes"]["name"] == name]
    if len(groups) != 1:
        names = [g["attributes"]["name"] for g in groups]
        sys.exit(f"want one external group, found {names or 'none'}: name one with --group")
    return groups[0]


def build_state(c: Client, build: str) -> str:
    return c.call("GET", f"builds/{build}/buildBetaDetail")["data"]["attributes"]["externalBuildState"]


def status(c: Client) -> None:
    app = app_id(c)
    print(f"app {app}")
    for g in c.call("GET", f"apps/{app}/betaGroups")["data"]:
        a = g["attributes"]
        print(f"group {a['name']!r}: {'internal' if a['isInternalGroup'] else 'external'}, "
              f"public link {a.get('publicLink') or 'none'}")
    builds = c.call("GET", "builds", {"filter[app]": app, "sort": "-uploadedDate", "limit": 5})["data"]
    for b in builds:
        a = b["attributes"]
        print(f"build {a['version']}: uploaded {a['uploadedDate']}, {a['processingState']}, "
              f"external {build_state(c, b['id'])}")


def archive_build() -> str:
    info = plistlib.loads((ARCHIVE / "Info.plist").read_bytes())
    return info["ApplicationProperties"]["CFBundleVersion"]


def release(c: Client, number: str, notes: str, group: str | None, wait_min: int) -> None:
    app = app_id(c)
    g = external_group(c, app, group)
    print(f"build {number}, group {g['attributes']['name']!r}")
    until = time.time() + wait_min * 60
    while True:
        got = c.call("GET", "builds", {"filter[app]": app, "filter[version]": number})["data"]
        state = got[0]["attributes"]["processingState"] if got else "not listed yet"
        if state == "VALID":
            break
        if state in ("FAILED", "INVALID"):
            sys.exit(f"build {number}: {state}")
        if time.time() > until:
            sys.exit(f"build {number} still {state} after {wait_min} min: run again later")
        print(f"{time.strftime('%H:%M')} build {number}: {state}; next look in 60 s", flush=True)
        time.sleep(60)
    build = got[0]["id"]

    locs = c.call("GET", f"builds/{build}/betaBuildLocalizations")["data"]
    mine = [x for x in locs if x["attributes"]["locale"] == "en-US"]
    if mine:
        c.call("PATCH", f"betaBuildLocalizations/{mine[0]['id']}",
               body={"data": {"type": "betaBuildLocalizations", "id": mine[0]["id"], "attributes": {"whatsNew": notes}}})
    else:
        c.call("POST", "betaBuildLocalizations",
               body={"data": {"type": "betaBuildLocalizations", "attributes": {"locale": "en-US", "whatsNew": notes},
                              "relationships": {"build": {"data": {"type": "builds", "id": build}}}}})
    print("what to test: set")

    if build_state(c, build) == "MISSING_EXPORT_COMPLIANCE":  # the app uses no encryption beyond the system's
        c.call("PATCH", f"builds/{build}",
               body={"data": {"type": "builds", "id": build, "attributes": {"usesNonExemptEncryption": False}}})
    c.call("POST", f"betaGroups/{g['id']}/relationships/builds", body={"data": [{"type": "builds", "id": build}]})
    print("added to the group")
    state = build_state(c, build)
    if state == "READY_FOR_BETA_SUBMISSION":
        c.call("POST", "betaAppReviewSubmissions",
               body={"data": {"type": "betaAppReviewSubmissions",
                              "relationships": {"build": {"data": {"type": "builds", "id": build}}}}})
        state = build_state(c, build)
    print(f"external state: {state}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="the app's beta groups and its last 5 builds")
    r = sub.add_parser("release", help="hand a processed build to the external group")
    r.add_argument("--notes", required=True, help="the build's What to Test text")
    r.add_argument("--build", help="the build number (default: the one in ios/build/KeyboardLab.xcarchive)")
    r.add_argument("--group", help="the external group's name, if the app has more than one")
    r.add_argument("--wait", type=int, default=60, help="minutes to wait for processing (default 60)")
    a = ap.parse_args()
    c = Client(env())
    if a.cmd == "status":
        status(c)
    else:
        release(c, a.build or archive_build(), a.notes, a.group, a.wait)


if __name__ == "__main__":
    main()
