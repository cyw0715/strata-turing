#!/usr/bin/env bash
set -uo pipefail

root=$PWD
kit="$HOME/strata-opt/tp-dev-20261124/cuda-13.0"
tools="$HOME/strata-opt/tp-dev-20261124/tools/bin"
sanitizer="$HOME/strata-opt/pr-sm75-top64/sanitizer/usr/local/cuda-13.0/bin/compute-sanitizer"
layer="$root/combined-f7b27ef4/build/strata"
layer_reference="$root/whole-hc-435bfc46/00-layer/results.json"
candidate="$root/final-stack-fbec2f8b-build/src/split/strata-split-2"

benchmark=0
python3 full_model.py "$candidate" final-model-fbec2f8b --offline --gdn-row --whole-hc --transport host \
    --layer-engine "$layer" --layer-reference "$layer_reference" --rounds 2 --only layer reference memory dense placement \
    --expert-profile placement-80pc/bytes-0.8.bin || benchmark=$?

numerics=0
LD_LIBRARY_PATH="$kit/lib64" python3 test_final_numerics.py --build "$root/numeric-bddafe0c" \
    --memory-test "$root/reclaim-unit-bb9fbb1b/test" --out "$root/numeric-bddafe0c-results" \
    --ctest "$tools/ctest" --sanitizer "$sanitizer" --check-sync || numerics=$?
printf 'final hardware: model=%s numerics=%s\n' "$benchmark" "$numerics"
(( benchmark == 0 && numerics == 0 ))
