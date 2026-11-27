#!/usr/bin/env bash
# Make data/phone/: the four files that the iOS keyboard carries (ios/project.yml). They are not in git (data/ is
# ignored), so a clean clone needs this script before scripts/ios.sh can build.
#
#   scripts/make_phone_assets.sh
#
# It writes into data/phone.new/ and checks each file against ios/phone-assets.sha256: the files that the tested
# builds carry. Only files that match move into data/phone/, so a tested file is never lost.
# Inputs:
# - data/models/smollm2-135m: SmolLM2 135M (Hugging Face), fetched by scripts/fetch_judge.py if missing;
# - vendor/llama.cpp: its convert_hf_to_gguf.py makes the 8-bit judge (Q8_0). Commit 8af68d4 gave the file;
# - models/reader/reader.pt: the swipe reader, from `scripts/train_reader.py v2` (about 1 h on a MacBook's GPU)
#   and `ln -sfn reader-v2 models/reader`. A retrained reader gives another reader.bin, and its check fails;
# - wordfreq 3.1.1 (uv sync) for lexicon.bin, and kb/case_forms.tsv.gz (in git) for case_forms.tsv.
# In a check of this script, all four files came out byte-identical to the ones the phone runs.
set -euo pipefail
cd "$(dirname "$0")/.."
new=data/phone.new
mkdir -p data/phone "$new"

[ -f data/models/smollm2-135m/model.safetensors ] || uv run python scripts/fetch_judge.py HuggingFaceTB/SmolLM2-135M
if [ ! -f models/reader/reader.pt ]; then
  echo "models/reader/reader.pt is missing: run 'uv run python scripts/train_reader.py v2' (about 1 h)," >&2
  echo "then 'ln -sfn reader-v2 models/reader'." >&2
  exit 1
fi
llama=$(git -C vendor/llama.cpp rev-parse --short=7 HEAD 2>/dev/null || echo none)
[ "$llama" = 8af68d4 ] || echo "note: vendor/llama.cpp is at $llama, not 8af68d4; judge.gguf may differ" >&2

uv run python vendor/llama.cpp/convert_hf_to_gguf.py data/models/smollm2-135m --outtype q8_0 \
  --outfile "$new/judge.gguf" > "$new/convert.log" 2>&1 || { tail -5 "$new/convert.log" >&2; exit 1; }
uv run python scripts/export_lexicon.py "$new/lexicon.bin"
uv run python scripts/export_lexicon.py --skeleton "$new/skeleton.bin"
uv run python scripts/export_reader.py "$new/reader.bin"
uv run python scripts/dump_lattice_cases.py --case-forms "$new/case_forms.tsv"

bad=0
while read -r sum name; do
  if [ "$(shasum -a 256 "$new/$name" | cut -d' ' -f1)" = "$sum" ]; then
    mv "$new/$name" "data/phone/$name"
    echo "ok: data/phone/$name"
  else
    echo "DIFFERS: $new/$name (data/phone/$name is unchanged)" >&2
    bad=1
  fi
done < ios/phone-assets.sha256
[ "$bad" = 0 ] && rm -rf "$new"
exit "$bad"
