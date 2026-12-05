"""Compare CUDA preprocessing of the two feature-off trees to the release."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

root = Path(__file__).resolve().parent
cuda = root.parent / "tp-dev-20261124/cuda-13.0"
units = ["gguf.cpp", "model.cpp", "engine.cu", "engine_common.cu", "prefill.cu", "moe_mma.cu",
         "store.cpp", "session.cpp", "batch.cpp", "../tools/sfnx.cpp"] + [f"kernels.cu:{p}" for p in range(9)]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("candidates", nargs="+")
parser.add_argument("--source-prefix", default="hip-")
parser.add_argument("--only", nargs="+", choices=units)
args = parser.parse_args()
revs = ("c2347740", *args.candidates)

def normalized(rev, unit):
    src = root / ((args.source_prefix if rev != revs[0] else "hip-") + rev) / "source"
    sp = src / "engine/src/split"
    name, _, part = unit.partition(":")
    command = [str(cuda / "bin/nvcc"), "-x", "cu", "-E", "-std=c++17", "-arch=sm_75",
               "--use_fast_math", "--expt-relaxed-constexpr", "-DFNX_NCARD=2", "-DFNX_27B=0",
               "-DFNX_ARCH=75", "-DFNX_HOSTRING=1", "-DFNX_PF_JOB=64", '-DFNX_DIR="split"',
               "-I" + str(sp / "src"), "-I" + str(sp / "tools"), "-I" + str(src / "engine/include")]
    if part: command.append("-DFNX_KPART=" + part)
    command.append(str(sp / "src" / name))
    with tempfile.TemporaryFile() as f:
        subprocess.run(command, check=True, stdout=f)
        f.seek(0)
        raw = b"".join(s for s in f if not s.lstrip().startswith(b"#"))
    return re.sub(rb"\s+", b" ", raw.replace(str(src).encode(), b"SOURCE")).strip()

results = {}
for unit in args.only or units:
    before = normalized(revs[0], unit)
    for rev in revs[1:]:
        after = normalized(rev, unit)
        equal = before == after
        report = results.setdefault(rev, {})
        report[unit] = dict(equal=equal, baseline=hashlib.sha256(before).hexdigest(),
                            candidate=hashlib.sha256(after).hexdigest())
        if not equal:
            # Trim the common prefix and suffix before showing the source differences.
            i = next(i for i, (x, y) in enumerate(zip(before, after)) if x != y) if not (before.startswith(after) or after.startswith(before)) else min(len(before), len(after))
            report[unit]["first_difference"] = [s[max(0,i-50):i+160].decode(errors="replace") for s in (before, after)]
        (root / f"default-sources-{rev}.json").write_text(json.dumps(report, indent=2))
    print(unit, *(results[r][unit]["equal"] for r in revs[1:]), flush=True)
