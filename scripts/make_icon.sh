#!/usr/bin/env bash
# Draw the app icon: ios/Icon/{light,dark,tinted}.svg to 1024 px PNGs in ios/App/Assets.xcassets/AppIcon.appiconset.
# The light and dark icons also go to AppMark.imageset at 360 px: the app shows the icon on its screen (Home.swift).
# Google Chrome (headless) draws each SVG. ImageMagick then removes the alpha channel (an App Store icon must have
# none) and the date chunks. iOS masks the corners, so the PNGs are full squares.
#   scripts/make_icon.sh
set -euo pipefail
cd "$(dirname "$0")/.."
chrome="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
out=ios/App/Assets.xcassets/AppIcon.appiconset
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for v in light dark tinted; do
  "$chrome" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=1 --window-size=1024,1024 \
    --user-data-dir="$tmp/profile" --screenshot="$tmp/$v.png" "file://$PWD/ios/Icon/$v.svg" >/dev/null 2>&1
  magick "$tmp/$v.png" -alpha off -strip -define png:exclude-chunks=date,time "PNG24:$out/icon-$v.png"
  echo "$out/icon-$v.png: $(magick identify -format '%wx%h %[type] alpha=%A' "$out/icon-$v.png")"
done
for v in light dark; do
  magick "$out/icon-$v.png" -resize 360x360 -strip -define png:exclude-chunks=date,time \
    "PNG24:ios/App/Assets.xcassets/AppMark.imageset/mark-$v.png"
done
