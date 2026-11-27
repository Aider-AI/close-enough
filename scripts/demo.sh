#!/usr/bin/env bash
# Record the README's demo: the Release keyboard types a message in Messages, in the Simulator, from scripted
# touches, and the recording becomes an animated WebP (docs/demo.webp).
#   scripts/demo.sh [--no-build] [--out docs/demo.webp]
# Run it again after a change to the keyboard's look. Each run:
# 1. makes the touches (scripts/demo_touches.py) and checks them with the Python decoder, if the phone's judge is
#    in data/models/smollm2-135m-q8;
# 2. builds the Release app and the demo's UI test (scripts/ios.sh sim --release --demo), unless --no-build;
# 3. wipes the Simulator "Close Enough Demo" (an iPhone 17, made on the first run), installs the app and turns its
#    keyboard on;
# 4. opens the thread with John Appleseed, one of the Simulator's sample contacts, records the screen, and replays the
#    touches (ios/Demo/DemoTests.m);
# 5. cuts the recording from just before the first touch to a little after the last, keeps the screen from a little
#    above the message box down, puts it on a card with round corners and a grey border (scripts/demo_card.py), and
#    writes the WebP.
# The run's record (the text the field ended with, the times, the commit) goes to ios/build/demo/run.json.
set -euo pipefail
cd "$(dirname "$0")/.."
build=1
out=docs/demo.webp
while [ $# -gt 0 ]; do
  case "$1" in
    --no-build) build=0 ;;
    --out) out=$2; shift ;;
    *) echo "unknown option: $1" >&2; exit 1 ;;
  esac
  shift
done
name="Close Enough Demo"
work=ios/build/demo
mkdir -p "$work"
rm -f "$work"/raw.mov "$work"/test.log
rm -rf "$work"/frames

# The thread: the start of its name in Messages' list. A new message would need a recipient, and Messages on the
# Simulator shows any recipient as a blank "No Name" chip. A thread's title shows the number, not the name.
thread="+1 (888) 555-1212"
# The WebP shows only the message box and the keyboard: the screen from this many points above the box, at its
# tallest, down. The thread's title and the status bar above are cut off.
above_box=16
# The card's corners copy the keyboard's bottom corners. On an iPhone 17 under iOS 27.2 these are circles of 57.6 pt,
# measured on a recording: a circle fits the keyboard's edge there to 0.4 px at 600 px wide.
corner=57.6
border=2   # pixels of the card's grey border, in the WebP
fps=15
lead=0.6   # seconds of the empty field before the first touch
hold=3.5   # seconds of the finished message before the WebP loops
width=600  # pixels of the WebP

judge=()
[ -f data/models/smollm2-135m-q8/llama.json ] && judge=(--judge data/models/smollm2-135m-q8)
uv run python scripts/demo_touches.py --out "$work/touches.json" ${judge[@]+"${judge[@]}"} 2>&1 | grep -v -E "^llama|^init:|^llama_context"

if [ "$build" = 1 ]; then scripts/ios.sh sim --release --demo; fi
products=ios/build/Build/Products
app=$products/Release-iphonesimulator/KeyboardLab.app
xctestrun=$(ls "$products"/KeyboardLabDemo_iphonesimulator*.xctestrun | head -1)
keys=$(/usr/libexec/PlistBuddy -c "Print :CFBundleIdentifier" "$app/PlugIns/KeyboardLabKeys.appex/Info.plist")

udid=$(xcrun simctl list devices -j | uv run python -c "
import json, sys
d = json.load(sys.stdin)['devices']
print(next((x['udid'] for r in d.values() for x in r if x['name'] == '$name' and x['isAvailable']), ''))")
[ -n "$udid" ] || udid=$(xcrun simctl create "$name" "iPhone 17")
xcrun simctl shutdown "$udid" 2>/dev/null || true
xcrun simctl erase "$udid"
xcrun simctl boot "$udid"
xcrun simctl bootstatus "$udid" -b > /dev/null
xcrun simctl install "$udid" "$app"
# The keyboard list in the global preferences: ours first, so that Messages opens with it. iOS reads the list only
# with AppleKeyboardsExpanded set, and only at boot. The other flag skips iOS's one-time card about swipe typing.
xcrun simctl spawn "$udid" defaults write -g AppleKeyboards -array "$keys" "en_US@sw=QWERTY;hw=Automatic"
xcrun simctl spawn "$udid" defaults write -g AppleKeyboardsExpanded -int 1
xcrun simctl spawn "$udid" defaults write com.apple.keyboard.preferences DidShowContinuousPathIntroduction -bool true
xcrun simctl shutdown "$udid"
xcrun simctl boot "$udid"
xcrun simctl bootstatus "$udid" -b > /dev/null
xcrun simctl ui "$udid" appearance light
xcrun simctl status_bar "$udid" override --time 9:41 --batteryState discharging --batteryLevel 100 --wifiBars 3
xcrun simctl launch "$udid" com.apple.MobileSMS > /dev/null
sleep 4

xcrun simctl io "$udid" recordVideo --codec=h264 --force "$work/raw.mov" 2> "$work/record.log" &
rec=$!
for _ in $(seq 50); do grep -q "Recording started" "$work/record.log" 2>/dev/null && break; sleep 0.1; done
t0=$(uv run python -c "import time; print(f'{time.time():.3f}')")
TEST_RUNNER_DEMO_TOUCHES="$PWD/$work/touches.json" TEST_RUNNER_DEMO_THREAD="$thread" \
  xcodebuild test-without-building -xctestrun "$xctestrun" \
  -destination "id=$udid" > "$work/test.log" 2>&1 || { kill -INT $rec; wait $rec || true; tail -30 "$work/test.log" >&2; exit 1; }
# The test ends about 2 s after the last touch. The screen stays on the finished message, so record it for the
# length of the hold as well.
sleep "$hold"
kill -INT $rec
wait $rec || true

start=$(sed -n 's/.*DEMO_REPLAY_START \([0-9.]*\).*/\1/p' "$work/test.log")
end=$(sed -n 's/.*DEMO_REPLAY_END \([0-9.]*\).*/\1/p' "$work/test.log")
result=$(sed -n 's/.*DEMO_RESULT \(.*\)$/\1/p' "$work/test.log")
box_top=$(sed -n 's/.*DEMO_BOX_TOP \([0-9.]*\).*/\1/p' "$work/test.log")
ss=$(uv run python -c "print(f'{$start - $t0 - $lead:.3f}')")
# The last word settles up to about 0.5 s after the last touch: cut 1 s more than the hold, and trim it below.
dur=$(uv run python -c "print(f'{$end - $start + $lead + 1 + $hold:.3f}')")
# Where the crop starts, in pixels of the recording (3 per point); the WebP's height; the corners' radius in the WebP.
IFS=x read -r raw_w raw_h <<< "$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0:s=x "$work/raw.mov")"
read -r top height radius <<< "$(uv run python -c "
top = round(3 * ($box_top - $above_box))
scale = $width / $raw_w
print(top, 2 * round(($raw_h - top) * scale / 2), round(3 * $corner * scale, 2))")"

# Cut in time, crop, scale, and put each frame on the card; then one PNG per frame, and img2webp joins them.
# The recording's decode times run seconds behind its display times (8 s in one recording). When ffmpeg's decoder
# sees display times out of order, it may switch to the decode times, and every later frame then plays that much
# early. igndts drops the decode times, so the display times always win.
mkdir -p "$work/frames"
ffmpeg -loglevel error -fflags +igndts -ss "$ss" -t "$dur" -i "$work/raw.mov" \
  -vf "crop=iw:ih-$top:0:$top,fps=$fps,scale=$width:$height:flags=lanczos" -f rawvideo -pix_fmt rgb24 - |
  uv run python scripts/demo_card.py --size "${width}x$height" --radius "$radius" --border "$border" |
  ffmpeg -loglevel error -f rawvideo -pix_fmt rgba -s "${width}x$height" -r "$fps" -i - "$work/frames/%04d.png"
# Keep $hold seconds after the message settles: after the last frame in which the box or the strip (the top 40% of
# the frame) changes. The caret's blink changes no pixel at this scale.
frames=$(ls "$work"/frames | wc -l | tr -d ' ')
keep=$(ffmpeg -loglevel error -i "$work/frames/%04d.png" -vf "crop=iw:ih*0.4:0:0,scale=150:-2" -f rawvideo -pix_fmt gray - |
  uv run python -c "
import sys, numpy as np
a = np.frombuffer(sys.stdin.buffer.read(), np.uint8).reshape($frames, -1).astype(int)
changed = (np.abs(np.diff(a, axis=0)) > 48).sum(axis=1) > 10
last = int(np.nonzero(changed)[0][-1]) + 2  # the frame's number, from 1
keep = last + round($hold * $fps)
if keep > $frames:
    print(f'the recording ends {(keep - $frames) / $fps:.1f} s before the hold does', file=sys.stderr)
print(min(keep, $frames))")
for f in "$work"/frames/*.png; do
  k=${f##*/}; k=${k%.png}
  if [ $((10#$k)) -gt "$keep" ]; then rm "$f"; fi
done
mkdir -p "$(dirname "$out")"
img2webp -loop 0 -lossy -q 75 -m 6 -d $((1000 / fps)) "$work"/frames/*.png -o "$out" > /dev/null
frames=$(ls "$work"/frames | wc -l | tr -d ' ')
size=$(stat -f %z "$out")

uv run python - "$work" "$out" "$udid" "$result" "$ss" "$dur" "$frames" "$size" "$top" "$width" "$height" <<'EOF'
import json, subprocess, sys, time
work, out, udid, result, ss, dur, frames, size, top, width, height = sys.argv[1:]
touches = json.load(open(f"{work}/touches.json"))
rec = {
    "made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "commit": subprocess.run(["git", "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "dirty": bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()),
    "xcode": subprocess.run(["xcodebuild", "-version"], capture_output=True, text=True).stdout.split("\n")[0],
    "simulator": udid, "text": touches["text"], "seed": touches["seed"], "result": result,
    "python_decode": touches.get("python_decode"), "cut_start_s": float(ss), "cut_s": float(dur),
    "frames": int(frames), "webp": out, "webp_bytes": int(size),
    "crop_top_px": int(top), "webp_size": [int(width), int(height)],
}
json.dump(rec, open(f"{work}/run.json", "w"), indent=1)
print(f"wanted:  {rec['text']}")
print(f"typed:   {result}")
print("match" if result == rec["text"] else "DIFFERENT")
print(f"{out}: {frames} frames, {int(size) / 1e6:.1f} MB")
EOF
