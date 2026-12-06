"""Check whether CUDA can vary code generation on the exact same release source."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import subprocess

from compare_sm75_default import differences, gpu_payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ninja", type=Path, required=True)
    parser.add_argument("--cuobjdump", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--relocate", action="store_true")
    args = parser.parse_args()
    build, out = args.build.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    target = "src/split/CMakeFiles/strata-split-2.dir/kernels_p3.cu.o"
    commands = subprocess.check_output([args.ninja, "-t", "commands", target], cwd=build, text=True)
    matches = [shlex.split(line) for line in commands.splitlines() if line.endswith(f" -o {target}")]
    if len(matches) != 1:
        raise RuntimeError("expected a single CMake compile command for split kernels_p3")
    wrapper = Path(matches[0][matches[0].index("-c") + 1])
    relocated = out / wrapper.name
    if args.relocate:
        relocated.write_bytes(wrapper.read_bytes())

    def compile_again(index):
        result = out / f"repeat-{index}.o"
        command = matches[0].copy()
        command[command.index("-o") + 1] = str(result)
        if args.relocate and index == 2:
            command[command.index("-c") + 1] = str(relocated)
        if "-MF" in command:
            command[command.index("-MF") + 1] = str(result.with_suffix(".d"))
        with result.with_suffix(".log").open("w") as stream:
            subprocess.run(command, cwd=build, env=dict(os.environ, NVCC_APPEND_FLAGS="--split-compile=2"),
                           check=True, stdout=stream, stderr=subprocess.STDOUT)
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = [build / target, *pool.map(compile_again, (1, 2))]
    payload = [gpu_payload(args.cuobjdump.resolve(), path) for path in paths]
    report = {}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        item = report[f"{a}-{b}"] = {
            "code_changes": differences(payload[a][1], payload[b][1]),
            "resource_changes": differences(payload[a][2], payload[b][2]),
            "kernel_count": len(payload[a][1]),
        }
        print(f"{a}-{b}: {len(item['code_changes'])} code, {len(item['resource_changes'])} resources",
              flush=True)
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
