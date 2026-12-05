"""Run the standalone CUDA numerical fixtures on each physical SM75 device."""

import argparse
import json
import os
from pathlib import Path
import subprocess


COMPUTE = (
    "split_convert_parallel_test", "split_qdot_golden", "split_sm75_attention",
    "split_sm75_gate_up", "split_sm75_down", "split_sm75_dense_reference", "split_sm75_dense_tuned",
)
GPU_COMPUTE = COMPUTE[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--memory-test", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ctest", type=Path, required=True)
    parser.add_argument("--sanitizer", type=Path, required=True)
    parser.add_argument("--check-sync", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    specs = json.loads(subprocess.check_output(
        [str(args.ctest), "--test-dir", str(args.build), "--show-only=json-v1"]
    ))["tests"]
    tests = {item["name"]: item for item in specs}
    missing = [name for name in COMPUTE if not tests.get(name, {}).get("command")]
    if missing:
        raise RuntimeError(f"missing fixture commands for {missing}")
    commands = {}
    for name in COMPUTE:
        test = tests[name]
        props = {prop["name"]: prop["value"] for prop in test["properties"]}
        settings = dict(entry.split("=", 1) for entry in props.get("ENVIRONMENT", []))
        commands[name] = (test["command"], settings)
    commands["split_reclaim_experts"] = ([str(args.memory_test.resolve())], {})
    records = {}
    report = args.out / "results.json"

    def run(key, command, device, settings):
        env = dict(os.environ, **settings)
        if device is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(device)
        log = args.out / (key + ".log")
        entry = records[key] = dict(command=list(map(str, command)), device=device, log=log.name)
        with log.open("w") as f:
            try:
                rc = subprocess.run(command, env=env, check=False, stdout=f, stderr=subprocess.STDOUT, timeout=300).returncode
                entry.update(exit_code=rc, status="Passed" if rc == 0 else "Failed")
            except subprocess.TimeoutExpired:
                entry["status"] = "Timeout"
        report.write_text(json.dumps(records, indent=2) + "\n")

    cpu_fixture = COMPUTE[0]
    command, settings = commands[cpu_fixture]
    run(cpu_fixture, command, None, settings)
    for device in (0, 1):
        for name in (*GPU_COMPUTE, "split_reclaim_experts"):
            command, settings = commands[name]
            prefix = f"gpu{device}-{name}"
            run(prefix, command, device, settings)
            # The qdot golden test exercises the existing kernels. Run the
            # sanitizer on the new compute paths and reclamation instead.
            if name == "split_qdot_golden":
                continue
            memcheck = [str(args.sanitizer), "--tool", "memcheck", "--leak-check", "full", "--error-exitcode", "97"]
            run(prefix + "-memcheck", memcheck + command, device, settings)
    if args.check_sync:
        # These fixtures execute the SM75 warp/block cooperation on both cards.
        # Check the synchronization protocol on one of the identical devices.
        for name in COMPUTE[2:]:
            command, settings = commands[name]
            for tool in ("synccheck", "racecheck"):
                check = [str(args.sanitizer), "--tool", tool, "--error-exitcode", "97"]
                run(f"gpu0-{name}-{tool}", check + command, 0, settings)
    return int(any(row["status"] != "Passed" for row in records.values()))


if __name__ == "__main__":
    raise SystemExit(main())
