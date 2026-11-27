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
# 5. cuts the recording from just before the first touch to a little after the last, cuts out the empty band between
#    the thread's title and the message box, and writes the WebP.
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
# The empty band between the thread's title and the message box at its tallest is cut out, but for these margins,
# in points. The WebP is then shorter than the screen.
below_title=12
above_box=16
fps=15
lead=0.6   # seconds of the empty field before the first touch
hold=2.5   # seconds of the finished message after the last touch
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
kill -INT $rec
wait $rec || true

start=$(sed -n 's/.*DEMO_REPLAY_START \([0-9.]*\).*/\1/p' "$work/test.log")
end=$(sed -n 's/.*DEMO_REPLAY_END \([0-9.]*\).*/\1/p' "$work/test.log")
result=$(sed -n 's/.*DEMO_RESULT \(.*\)$/\1/p' "$work/test.log")
read -r title_bottom box_top <<< "$(sed -n 's/.*DEMO_LAYOUT \([0-9.]*\) \([0-9.]*\).*/\1 \2/p' "$work/test.log")"
ss=$(uv run python -c "print(f'{$start - $t0 - $lead:.3f}')")
dur=$(uv run python -c "print(f'{$end - $start + $lead + $hold:.3f}')")
# The band to cut out, in pixels of the recording (3 per point); none without a title.
read -r cut_from cut_to <<< "$(uv run python -c "
a, b = $title_bottom + $below_title, $box_top - $above_box
print(*(round(3 * a), round(3 * b)) if $title_bottom > 0 and b > a else (0, 0))")"

# Cut in time, cut out the band, scale; then one PNG per frame, and img2webp joins them.
mkdir -p "$work/frames"
band="null"
[ "$cut_to" -gt "$cut_from" ] && band="split[a][b];[a]crop=iw:$cut_from:0:0[top];[b]crop=iw:ih-$cut_to:0:$cut_to[low];[top][low]vstack"
ffmpeg -loglevel error -ss "$ss" -t "$dur" -i "$work/raw.mov" \
  -vf "$band,fps=$fps,scale=$width:-2:flags=lanczos" "$work/frames/%04d.png"
mkdir -p "$(dirname "$out")"
img2webp -loop 0 -lossy -q 75 -m 6 -d $((1000 / fps)) "$work"/frames/*.png -o "$out" > /dev/null
frames=$(ls "$work"/frames | wc -l | tr -d ' ')
size=$(stat -f %z "$out")

uv run python - "$work" "$out" "$udid" "$result" "$ss" "$dur" "$frames" "$size" "$cut_from" "$cut_to" <<'EOF'
import json, subprocess, sys, time
work, out, udid, result, ss, dur, frames, size, cut_from, cut_to = sys.argv[1:]
touches = json.load(open(f"{work}/touches.json"))
rec = {
    "made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "commit": subprocess.run(["git", "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "dirty": bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()),
    "xcode": subprocess.run(["xcodebuild", "-version"], capture_output=True, text=True).stdout.split("\n")[0],
    "simulator": udid, "text": touches["text"], "seed": touches["seed"], "result": result,
    "python_decode": touches.get("python_decode"), "cut_start_s": float(ss), "cut_s": float(dur),
    "frames": int(frames), "webp": out, "webp_bytes": int(size),
    "band_cut_px": [int(cut_from), int(cut_to)],
}
json.dump(rec, open(f"{work}/run.json", "w"), indent=1)
print(f"wanted:  {rec['text']}")
print(f"typed:   {result}")
print("match" if result == rec["text"] else "DIFFERENT")
print(f"{out}: {frames} frames, {int(size) / 1e6:.1f} MB")
EOF
