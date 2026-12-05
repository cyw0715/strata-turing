#!/usr/bin/env bash
set -uo pipefail

export PATH="/opt/node:$PATH"
git config --global --add safe.directory /audit
git config --global --add safe.directory /audit/.git

failed=0
for rev in c2347740 bb9fbb1b bddafe0c; do
    path="/tmp/strata-$rev"
    git clone --no-checkout --shared /audit "$path" || exit 1
    git -C "$path" checkout --detach "$rev" || exit 1
    cd "$path" || exit 1
    out="/results/$rev"
    mkdir -p "$out"
    git rev-parse HEAD >"$out/revision.txt"
    if [ "$rev" = c2347740 ]; then
        python -m pytest -q -p no:cacheprovider \
            terminal/tools/test_setup_update_pull.py::UpdatePull::test_u1_a_failing_pull_still_shows_gits_own_words \
            tools/test_keep_symbols.py::ParserTests::test_check_detects_different_code \
            >"$out/baseline-fixtures.log" 2>&1 || failed=1
    else
        python tools/check --only py-tests,py-tools --keep --jobs 1 \
            --scratch "$out/scratch" --json "$out/result.json" >"$out/tools-check.log" 2>&1 || failed=1
    fi
done
exit "$failed"
