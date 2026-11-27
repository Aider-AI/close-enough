#!/usr/bin/env bash
# Make ios/KeyboardLab.xcodeproj from ios/project.yml (XcodeGen), then build the host app and its keyboard.
#   scripts/ios.sh sim [--release]             for the iOS Simulator. No signing team is needed.
#   scripts/ios.sh device [--release] [UDID]   for an iPhone. It needs APPLE_TEAM_ID and KB_BUNDLE_ID_PREFIX in .env.
#                                              Xcode shows the team ID only after a project picks the team
#                                              (DEVELOPMENT_TEAM in its project.pbxproj).
#     With the phone's UDID (xcrun devicectl list devices), Xcode registers the phone with the team. A free team
#     needs a registered phone before it can make a provisioning profile.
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
for k in APPLE_TEAM_ID KB_BUNDLE_ID_PREFIX KB_RELEASE_TEAM_ID KB_RELEASE_BUNDLE_ID_PREFIX KB_SERVER_URL KB_USER_JUDGE; do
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
  [ "${1:-sim}" = device ] && { echo "KB_BUNDLE_ID_PREFIX is not set: add a prefix of your own to .env" >&2; exit 1; }
  export KB_BUNDLE_ID_PREFIX=local.closeenough
fi
: "${KB_RELEASE_TEAM_ID:=$APPLE_TEAM_ID}"
: "${KB_RELEASE_BUNDLE_ID_PREFIX:=$KB_BUNDLE_ID_PREFIX.store}"
export KB_RELEASE_TEAM_ID KB_RELEASE_BUNDLE_ID_PREFIX
(cd ios && xcodegen generate --quiet)
dest='generic/platform=iOS Simulator'
extra=()
if [ "${1:-sim}" = device ]; then
  team=APPLE_TEAM_ID
  [ "$config" = Release ] && team=KB_RELEASE_TEAM_ID
  [ -n "${!team}" ] || { echo "$team is not set: add it to .env" >&2; exit 1; }
  dest='generic/platform=iOS'
  extra=(-allowProvisioningUpdates)
  if [ -n "${2:-}" ]; then
    dest="id=$2"
    extra+=(-allowProvisioningDeviceRegistration)
  fi
fi
# A test build links llama.cpp (ios/project.yml). Its library must be newer than the script that builds it: a
# Simulator library from before the patch to 1,024 sequences failed the probe's context.
sdk=iphonesimulator
[ "${1:-sim}" = device ] && sdk=iphoneos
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
# The commit that the build comes from, for the home screen and each log record. It is read through ios/, so that
# a link to this script from another folder still names this repo's commit. "-dirty": the tree has changes that
# are not committed.
top=$(git -C ios rev-parse --show-toplevel)
commit=$(git -C "$top" rev-parse --short=7 HEAD)
[ -z "$(git -C "$top" status --porcelain)" ] || commit+=-dirty
extra+=("KB_BUILD_COMMIT=$commit")
xcodebuild -project ios/KeyboardLab.xcodeproj -scheme "$scheme" -configuration "$config" -destination "$dest" \
  -derivedDataPath ios/build ${extra[@]+"${extra[@]}"} -quiet "$action"
# A Release bundle must name no server and no app group.
if [ "$config" = Release ]; then
  products="ios/build/Build/Products/Release-$sdk"
  for plist in "$products/KeyboardLab.app/Info.plist" "$products/KeyboardLab.app/PlugIns/KeyboardLabKeys.appex/Info.plist"; do
    for key in KBServerURL KBAppGroup; do
      v=$(/usr/libexec/PlistBuddy -c "Print :$key" "$plist" 2>/dev/null || true)
      [ -z "$v" ] || { echo "error: $plist has $key set; a Release bundle must not" >&2; exit 1; }
    done
  done
fi
