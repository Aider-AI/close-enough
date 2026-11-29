#!/usr/bin/env bash
# Make ios/KeyboardLab.xcodeproj from ios/project.yml (XcodeGen), then build the host app and its keyboard.
#   scripts/ios.sh sim [--release]             for the iOS Simulator. No signing team is needed.
#   scripts/ios.sh device [--release] [UDID]   for an iPhone. It needs APPLE_TEAM_ID and KB_BUNDLE_ID_PREFIX in .env.
#                                              Xcode shows the team ID only after a project picks the team
#                                              (DEVELOPMENT_TEAM in its project.pbxproj).
#     With the phone's UDID (xcrun devicectl list devices), Xcode registers the phone with the team. A free team
#     needs a registered phone before it can make a provisioning profile.
#   scripts/ios.sh ipa                         a Release archive, signed for App Store Connect, in ios/build/export.
#   scripts/ios.sh upload                      the same archive, sent to App Store Connect for TestFlight. It needs a
#                                              clean tree, and an app record with the Release bundle ID.
#     Both sign with the Release team, which must be a paid team. They use the App Store Connect API key in .env
#     (ASC_KEY_ID, ASC_ISSUER_ID, ASC_KEY_PATH; scripts/testflight.py), or else the Apple ID signed in to Xcode.
#     Each archive gets a new build number, the UTC time, because App Store Connect takes a build number only once.
# With no flag it builds Debug: the developer's own keyboard, with the typing log and the server (KB_DEV,
# ios/project.yml). --release builds Release: the keyboard for other people, with no network and no Full Access.
# The values from .env (.env.example lists them; a variable already set in the shell wins):
# - APPLE_TEAM_ID: the signing team, for a phone;
# - KB_BUNDLE_ID_PREFIX: the start of the bundle IDs, for a phone (a Simulator build uses local.closeenough);
# - KB_RELEASE_TEAM_ID, KB_RELEASE_BUNDLE_ID_PREFIX: the Release build's team and start of bundle IDs, if they
#   differ (empty: APPLE_TEAM_ID, and KB_BUNDLE_ID_PREFIX with ".store" added);
# - KB_SERVER_URL: the Debug build's log server (empty: http://127.0.0.1:8000);
# - KB_USER_JUDGE=required: a Debug build without your own judge in data/phone/ is an error, not a warning.
# --demo also builds the README demo's UI test (ios/Demo), for scripts/demo.sh: `scripts/ios.sh sim --release --demo`.
# The products go to ios/build/Build/Products/<Debug or Release>-<iphonesimulator or iphoneos>.
set -euo pipefail
cd "$(dirname "$0")/.."
config=Debug
scheme=KeyboardLab
action=build
args=()
for a in "$@"; do
  case "$a" in
    --release) config=Release ;;
    --demo) scheme=KeyboardLabDemo; action=build-for-testing ;;
    *) args+=("$a") ;;
  esac
done
set -- ${args[@]+"${args[@]}"}
mode=${1:-sim}
case "$mode" in
  sim|device) ;;
  ipa|upload) config=Release; action=archive ;;
  *) echo "unknown mode $mode: use sim, device, ipa or upload" >&2; exit 1 ;;
esac
# A build for a phone: it needs a signing team.
phone=yes
[ "$mode" = sim ] && phone=
for k in APPLE_TEAM_ID KB_BUNDLE_ID_PREFIX KB_RELEASE_TEAM_ID KB_RELEASE_BUNDLE_ID_PREFIX KB_SERVER_URL KB_USER_JUDGE \
    ASC_KEY_ID ASC_ISSUER_ID ASC_KEY_PATH; do
  if [ -z "${!k:-}" ] && [ -f .env ]; then
    printf -v "$k" '%s' "$(sed -n "s/^$k=//p" .env | tail -1)"
  fi
  export "$k=${!k:-}"
done
# xcodebuild takes environment variables as build settings. So the URL goes to XcodeGen as KB_ENV_SERVER_URL, and
# KB_SERVER_URL itself leaves the environment: a Release build must not get it.
export KB_ENV_SERVER_URL="$KB_SERVER_URL"
unset KB_SERVER_URL
if [ -z "$KB_BUNDLE_ID_PREFIX" ]; then
  [ -n "$phone" ] && { echo "KB_BUNDLE_ID_PREFIX is not set: add a prefix of your own to .env" >&2; exit 1; }
  export KB_BUNDLE_ID_PREFIX=local.closeenough
fi
: "${KB_RELEASE_TEAM_ID:=$APPLE_TEAM_ID}"
: "${KB_RELEASE_BUNDLE_ID_PREFIX:=$KB_BUNDLE_ID_PREFIX.store}"
export KB_RELEASE_TEAM_ID KB_RELEASE_BUNDLE_ID_PREFIX
# The commit that the build comes from, for the home screen and each log record. It is read through ios/, so that
# a link to this script from another folder still names this repo's commit. "-dirty": the tree has changes that
# are not committed.
top=$(git -C ios rev-parse --show-toplevel)
commit=$(git -C "$top" rev-parse --short=7 HEAD)
[ -z "$(git -C "$top" status --porcelain)" ] || commit+=-dirty
# A build that goes to testers must name a real commit.
[ "$mode" = upload ] && [[ "$commit" == *-dirty ]] && { echo "upload needs a clean tree: commit first" >&2; exit 1; }
(cd ios && xcodegen generate --quiet)
dest='generic/platform=iOS Simulator'
extra=()
if [ -n "$phone" ]; then
  team=APPLE_TEAM_ID
  [ "$config" = Release ] && team=KB_RELEASE_TEAM_ID
  [ -n "${!team}" ] || { echo "$team is not set: add it to .env" >&2; exit 1; }
  dest='generic/platform=iOS'
  extra=(-allowProvisioningUpdates)
  if [ "$mode" = device ] && [ -n "${2:-}" ]; then
    dest="id=$2"
    extra+=(-allowProvisioningDeviceRegistration)
  fi
fi
# A test build links llama.cpp (ios/project.yml). Its library must be newer than the script that builds it: a
# Simulator library from before the patch to 1,024 sequences failed the probe's context.
sdk=iphonesimulator
[ -n "$phone" ] && sdk=iphoneos
# The packages do not take the project's EXCLUDED_ARCHS. A Release build for the Simulator then builds KBTrain for
# x86_64 too, where MLX has no Float16, and fails. On a Mac with Apple silicon, the Simulator needs arm64 only.
[ "$sdk" = iphonesimulator ] && extra+=(ARCHS=arm64)
if grep -q -- '-lllama' ios/project.yml; then
  lib=vendor/build/$sdk/libllama.a
  [ "$lib" -nt scripts/build_llama.sh ] || { echo "$lib is missing or older than scripts/build_llama.sh: run scripts/build_llama.sh $sdk" >&2; exit 1; }
fi
# The Swift decoder (ios/Decoder) must be optimized: a Debug build runs it many times slower, and its times would
# say nothing. The setting goes to every target, the package's too.
if grep -q 'package: KBDecoder' ios/project.yml; then
  extra+=(SWIFT_OPTIMIZATION_LEVEL=-O GCC_OPTIMIZATION_LEVEL=3)  # the judge's C code too (ios/Judge)
fi
[ -n "$KB_USER_JUDGE" ] && extra+=("KB_USER_JUDGE=$KB_USER_JUDGE")
extra+=("KB_BUILD_COMMIT=$commit")
if [ "$action" = archive ]; then
  archive=ios/build/KeyboardLab.xcarchive
  rm -rf "$archive"
  extra+=(-archivePath "$archive" "CURRENT_PROJECT_VERSION=$(date -u +%Y%m%d%H%M)")
  app="$archive/Products/Applications/KeyboardLab.app"
else
  app="ios/build/Build/Products/$config-$sdk/KeyboardLab.app"
fi
xcodebuild -project ios/KeyboardLab.xcodeproj -scheme "$scheme" -configuration "$config" -destination "$dest" \
  -derivedDataPath ios/build ${extra[@]+"${extra[@]}"} -quiet "$action"
# A Release bundle must name no server and no app group.
if [ "$config" = Release ]; then
  for plist in "$app/Info.plist" "$app/PlugIns/KeyboardLabKeys.appex/Info.plist"; do
    for key in KBServerURL KBAppGroup; do
      v=$(/usr/libexec/PlistBuddy -c "Print :$key" "$plist" 2>/dev/null || true)
      [ -z "$v" ] || { echo "error: $plist has $key set; a Release bundle must not" >&2; exit 1; }
    done
  done
fi
if [ "$action" = archive ]; then
  # Xcode signs the archive again for App Store Connect, and either writes the .ipa or uploads it. The build number
  # stays the one set above.
  destination=export
  [ "$mode" = upload ] && destination=upload
  options=ios/build/ExportOptions.plist
  cat > "$options" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>method</key><string>app-store-connect</string>
	<key>destination</key><string>$destination</string>
	<key>teamID</key><string>$KB_RELEASE_TEAM_ID</string>
	<key>signingStyle</key><string>automatic</string>
	<key>manageAppVersionAndBuildNumber</key><false/>
	<key>uploadSymbols</key><true/>
</dict>
</plist>
EOF
  rm -rf ios/build/export
  # With an API key, the export needs no Apple ID in Xcode, whose sign-in can expire.
  auth=()
  if [ -n "$ASC_KEY_ID" ]; then
    auth=(-authenticationKeyPath "${ASC_KEY_PATH:-$HOME/.appstoreconnect/private_keys/AuthKey_$ASC_KEY_ID.p8}"
          -authenticationKeyID "$ASC_KEY_ID")
    [ -z "$ASC_ISSUER_ID" ] || auth+=(-authenticationKeyIssuerID "$ASC_ISSUER_ID")
  fi
  xcodebuild -exportArchive -archivePath "$archive" -exportOptionsPlist "$options" -exportPath ios/build/export \
    -allowProvisioningUpdates ${auth[@]+"${auth[@]}"}
  version=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$app/Info.plist")
  build=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "$app/Info.plist")
  echo "$mode: $(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$app/Info.plist") $version ($build), commit $commit"
fi
