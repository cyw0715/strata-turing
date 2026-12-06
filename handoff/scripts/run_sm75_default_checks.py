"""Check default release and opt-out builds on both SM75 GPUs without a compatible full pack."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


CPU_SPLIT = (
    "expert_residency", "batch_plan", "pf_ring_plan", "pf_pick", "card_check", "rope",
    "sfnx_input", "peer_policy", "rccl_policy", "selftest_policy", "memlock",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--pr2", type=Path, required=True)
    parser.add_argument("--pr3", type=Path, required=True)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--cuda", type=Path, required=True)
    parser.add_argument("--model-args", type=Path, required=True, help="A matched native benchmark result")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    env = {key: val for key, val in os.environ.items() if not key.startswith("FNX_")}
    env["LD_LIBRARY_PATH"] = str(args.cuda / "lib64")
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip()
    if devices:
        raise RuntimeError("the verification needs the two GPUs to itself")
    cpu = [f"split_{test}_test" for test in CPU_SPLIT]
    gpu = "split_qdot_golden"
    native_args = json.loads(args.model_args.read_text())["native_args"]
    records = {}

    def run(label, command, overrides=None, timeout=90):
        path = args.out / f"{label}.log"
        with path.open("w") as stream:
            result = subprocess.run(command, env=dict(env, **(overrides or {})), stdin=subprocess.DEVNULL,
                                    stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
        return result.returncode, path

    for name in ("release", "pr2", "pr3"):
        build = getattr(args, name).resolve()
        exe = build / "src/split/strata-split-2"
        item = records[name] = {"binary_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(), "cases": {}}
        code, path = run(name + "-build-tests", [args.tools / "cmake", "--build", build, "-j2", "--target", *cpu, gpu],
                         timeout=360)
        item["cases"]["build"] = dict(exit=code, log=path.name)
        if code:
            continue
        ctest = [args.tools / "ctest", "--test-dir", build, "--no-tests=error", "--verbose"]
        code, path = run(name + "-cpu", [*ctest, "-R", "^(" + "|".join(cpu) + ")$"])
        item["cases"]["split_cpu"] = dict(exit=code, log=path.name)
        for device in ("0", "1"):
            code, path = run(name + "-qdot-" + device, [*ctest, "-R", "^" + gpu + "$"],
                             dict(CUDA_VISIBLE_DEVICES=device))
            text = path.read_text(errors="replace")
            summary = re.search(r"qdot_golden: PASS: (\d+) groups, (\d+) differ", text)
            groups, mismatches = map(int, summary.groups()) if summary else (0, None)
            item["cases"]["qdot_gpu" + device] = dict(
                exit=code or int(groups == 0 or mismatches != 0), log=path.name, groups=groups, mismatches=mismatches
            )
        code, path = run(name + "-xxs-load", [exe, "--serve", *native_args],
                         dict(FNX_ARENA="0", FNX_EXPERT_RAM_GIB="off", FNX_PF_GDN_CHUNK="0"))
        text = path.read_text(errors="replace")
        item["cases"]["xxs_load"] = dict(exit=code, log=path.name, ready="READY " in text,
                                         ggml_unknown_17="unknown ggml type 17" in text)
    report = args.out / "results.json"
    report.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    for name, item in records.items():
        print(name, item["cases"], flush=True)
    return int(any(case["exit"] for item in records.values()
                   for key, case in item["cases"].items() if key != "xxs_load"))


if __name__ == "__main__":
    raise SystemExit(main())
