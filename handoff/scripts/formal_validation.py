"""Run explicitly selected, isolated PR2 and PR3 validation checks in sequence."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
GROUPS = ("cpu", "py-tests", "py-serve", "py-tools", "split-tests", "hip", "cuda-off", "cuda-on")
SPLIT_CPU = (
    "expert_residency", "batch_plan", "pf_ring_plan", "pf_pick", "card_check",
    "rope", "sfnx_input", "peer_policy", "rccl_policy", "selftest_policy", "memlock",
)
CPU_SPLIT_TARGETS = [f"split_{name}_test" for name in SPLIT_CPU]
COMPUTE_TESTS = {
    "split_sm75_dense_reference": "split_sm75_dense_test",
    "split_sm75_dense_tuned": "split_sm75_dense_test",
    "split_sm75_attention": "split_sm75_attention_test",
    "split_sm75_down": "split_sm75_down_test",
    "split_sm75_gate_up": "split_sm75_gate_up_test",
}


def git(repo, *args):
    return ["git", "-C", str(repo), *args]


def junit(path):
    tests = {}
    for test in ET.parse(path).iter("testcase"):
        name = test.get("name", "<unnamed>")
        if test.find("failure") is not None or test.find("error") is not None:
            status = "Failed"
        elif test.find("skipped") is not None or test.get("status") in {"notrun", "disabled"}:
            status = "Not run"
        else:
            status = "Passed"
        tests[name] = status
    return tests


class Queue:
    def __init__(self, args, logs):
        self.args, self.logs = args, logs
        self.records = {}
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("FNX_")}
        p = [str(x.resolve()) for x in args.tool_bin]
        self.env["PATH"] = os.pathsep.join(p + [self.env["PATH"]])

    def record(self, name, status, **fields):
        self.records[name] = dict(status=status, **fields)
        pending = self.logs / "status.tmp"
        pending.write_text(json.dumps(self.records, indent=2) + "\n")
        pending.replace(self.logs / "status.json")
        if status != "Not run" or fields.get("reason") != "not selected":
            print(f"{name}: {status}", fields.get("reason", ""), flush=True)
        return status == "Passed"

    def run(self, name, command, cwd, env=None, requires=None, junit_path=None, tools_result=None, peer_filter=False):
        if requires and self.records[requires]["status"] != "Passed":
            return self.record(name, "Not run", reason=f"depends on {requires}")
        log = self.logs / f"{name}.log"
        command = list(map(str, command))
        details = dict(command=command, cwd=str(cwd), log=str(log))
        start = time.monotonic()
        print(f"{name}: running ({log})", flush=True)
        try:
            with log.open("w", encoding="utf-8") as stream:
                print("$ " + shlex.join(command), file=stream, flush=True)
                if peer_filter:
                    raw = self.logs / f"{name}.stdout"
                    details["raw_stdout"] = str(raw)
                    with raw.open("w", encoding="utf-8") as output:
                        result = subprocess.run(command, cwd=cwd, env=env or self.env, stdout=output,
                                                stderr=stream, timeout=self.args.timeout)
                else:
                    result = subprocess.run(command, cwd=cwd, env=env or self.env, stdout=stream,
                                            stderr=subprocess.STDOUT, timeout=self.args.timeout)
            status = "Passed" if result.returncode == 0 else "Failed"
            details["exit_code"] = result.returncode
            if peer_filter:
                # Packaging uses a case-insensitive substring grep on nm stdout.
                matches = [line for line in raw.read_text(encoding="utf-8", errors="replace").splitlines()
                           if "peer" in line.casefold()]
                filtered = self.logs / f"{name}.matches"
                filtered.write_text("\n".join(matches) + ("\n" if matches else ""), encoding="utf-8")
                details.update(filtered=str(filtered), matching_symbols=len(matches))
                if matches:
                    status = "Failed"
                    details["reason"] = "CUDA dynamic imports match packaging's case-insensitive peer check"
            if junit_path and junit_path.is_file():
                tests = junit(junit_path)
                details["test_results"] = tests
                if status == "Passed" and "Passed" not in tests.values():
                    status = "Not run"
                    details["reason"] = "all reported test cases were skipped"
            if tools_result and tools_result.is_file():
                rows = json.loads(tools_result.read_text())
                details["test_results"] = rows
                statuses = {str(row.get("status", "")).lower() for row in rows}
                if "failed" in statuses:
                    status = "Failed"
                elif statuses and statuses <= {"skipped", "skip", "not run"}:
                    status = "Not run"
                    details["reason"] = "tools/check skipped the selected suite"
        except (OSError, ValueError, ET.ParseError, subprocess.TimeoutExpired) as exc:
            status = "Failed"
            details["reason"] = str(exc)
        return self.record(name, status, seconds=round(time.monotonic() - start, 2), **details)

    def ctest(self, name, source, build, after, tests=None, env=None):
        result = self.logs / f"{name}.xml"
        command = ["ctest", "--test-dir", build, "--output-on-failure", "--no-tests=error",
                   "--parallel", "1", "--output-junit", result]
        if tests:
            command += ["-R", "^(" + "|".join(map(re.escape, tests)) + ")$"]
        return self.run(name, command, source, env, requires=after, junit_path=result)


def resolve_source(queue, lane, revision, snapshot, name=None):
    name = name or f"{lane}.source"
    repo = queue.args.audit_repo
    log = queue.logs / f"{name}.log"
    try:
        with log.open("w", encoding="utf-8") as stream:
            # Snapshots are explicit operator-verified inputs. They are never silently selected.
            if snapshot:
                source = snapshot.resolve()
                if not source.name == "source" or not source.parent.name.startswith("hip-"):
                    raise ValueError("snapshot must be a verified hip-<sha>/source directory")
                sha = source.parent.name.removeprefix("hip-")
                if not (re.fullmatch("[0-9a-f]{7,40}", sha) and
                        re.fullmatch("[0-9a-f]{7,40}", revision) and
                        (revision.startswith(sha) or sha.startswith(revision))):
                    raise ValueError("verified snapshot directory does not match the revision")
                resolved = revision
                print(f"operator-verified snapshot: {source}", file=stream)
            else:
                command = git(repo, "rev-parse", "--verify", f"{revision}^{{commit}}")
                print("$ " + shlex.join(command), file=stream, flush=True)
                resolved = subprocess.check_output(command, stderr=stream, text=True).strip()
                source = queue.args.out / "git-sources" / resolved
                if not source.exists():
                    source.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
                        unpacked = Path(tmp) / "source"
                        commands = [["git", "clone", "--no-checkout", "--shared", str(repo), str(unpacked)],
                                    git(unpacked, "checkout", "--detach", resolved),
                                    git(unpacked, "rev-parse", "HEAD")]
                        for cmd in commands:
                            print("$ " + shlex.join(cmd), file=stream, flush=True)
                            subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT)
                        unpacked.rename(source)
            if snapshot is None:
                head = subprocess.check_output(git(source, "rev-parse", "HEAD"), stderr=stream, text=True).strip()
                if head != resolved:
                    raise ValueError(f"{source} has HEAD {head}, expected {resolved}")
                changes = subprocess.check_output(git(source, "status", "--porcelain", "--untracked-files=no"),
                                                  stderr=stream, text=True)
                if changes:
                    raise ValueError(f"tracked source files changed in {source}")
            if not (source / "engine/CMakeLists.txt").is_file():
                raise FileNotFoundError(source / "engine/CMakeLists.txt")
        queue.record(name, "Passed", revision=resolved, source=str(source), log=str(log))
        return resolved, source
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        queue.record(name, "Failed", reason=str(exc), log=str(log))
        return None, None


def cpu(queue, prefix, source, build):
    configure, compile_step, check = (f"{prefix}.{suffix}" for suffix in ("configure", "build", "ctest"))
    engine = source / "engine"
    queue.run(configure, ["cmake", "--preset", "cpu-check", "-B", build], engine)
    queue.run(compile_step, ["cmake", "--build", build, "-j", queue.args.jobs], engine, requires=configure)
    queue.ctest(check, engine, build, compile_step)


def python_check(queue, prefix, suite, source):
    if suite == "split-tests":
        xml = queue.logs / f"{prefix}.xml"
        command = [queue.args.python, "-m", "pytest", "-q", str(source / "terminal/tests/split"),
                   "--junitxml", xml]
        queue.run(prefix, command, source / "terminal", junit_path=xml)
        return
    scratch = queue.logs / f"{prefix}-scratch"
    result = queue.logs / f"{prefix}-tools-result.json"
    command = [queue.args.python, "tools/check", "--only", suite, "--keep", "--scratch", scratch,
               "--json", result, "--jobs", queue.args.jobs]
    queue.run(prefix, command, source, tools_result=result)


def sdk_options(queue, mode):
    env = dict(queue.env)
    if mode == "hip":
        checks = json.loads(queue.args.hip_result.read_text())["checks"]
        configure = next((row["command"] for row in checks if row.get("name") == "configure"
                          and row.get("exit_code") == 0), None)
        if not configure or "-DCMAKE_HIP_ARCHITECTURES=gfx1201" not in configure:
            raise ValueError(f"no completed gfx1201 configure command in {queue.args.hip_result}")
        saved = [arg for arg in configure if arg.startswith("-D") and not arg.startswith(
                 ("-DSTRATA_SPLIT_CUDA_PEER", "-DSTRATA_SPLIT_SM75_", "-DCMAKE_JOB_POOL"))]
        root = next((arg.split("=", 1)[1] for arg in saved if
                     arg.startswith("-DCMAKE_HIP_COMPILER_ROCM_ROOT=")), None)
        if not root:
            raise ValueError(f"no saved ROCm root in {queue.args.hip_result}")
        sdk = queue.args.rocm.resolve() if queue.args.rocm else Path(root)
        if queue.args.rocm and str(sdk) != root:
            old = Path(root)
            saved = [arg.replace(root, str(sdk)).replace(
                     str(old.parent / "_rocm_sdk_libraries_gfx120X_all"),
                     str(sdk.parent / "_rocm_sdk_libraries_gfx120X_all")) for arg in saved]
        libs = sdk.parent / "_rocm_sdk_libraries_gfx120X_all"
        lib_dirs = [sdk / "lib", libs / "lib", sdk / "lib/rocm_sysdeps/lib"]
        opts = saved
        env.update(HIP_PLATFORM="amd", ROCM_PATH=str(sdk), HIP_PATH=str(sdk))
    else:
        sdk = queue.args.cuda.resolve()
        lib_dirs = [sdk / "lib64"]
        opts = ["-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_ENABLE_HIP=OFF", "-DSTRATA_SPLIT_ARCH=75",
                "-DCMAKE_CUDA_ARCHITECTURES=75", "-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared",
                f"-DCMAKE_CUDA_COMPILER={sdk / 'bin/nvcc'}", f"-DCUDAToolkit_ROOT={sdk}"]
        env.setdefault("NVCC_APPEND_FLAGS", "--split-compile=2")
    env["PATH"] = os.pathsep.join([str(sdk / "bin"), env["PATH"]])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(list(map(str, lib_dirs)) +
                                           ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    return opts, env


def device(queue, lane, mode, source, build):
    prefix = f"{lane}.{mode}"
    configure, compile_step, nm = (f"{prefix}.{suffix}" for suffix in ("configure", "build", "nm"))
    opts, env = sdk_options(queue, mode)
    feature = "MEMORY" if lane == "pr2" else "COMPUTE"
    other = "COMPUTE" if lane == "pr2" else "MEMORY"
    split_cmake = (source / "engine/src/split/CMakeLists.txt").read_text(encoding="utf-8")
    enable = mode == "cuda-on"
    for option, value in ((f"STRATA_SPLIT_SM75_{feature}", enable),
                          (f"STRATA_SPLIT_SM75_{other}", False), ("STRATA_SPLIT_CUDA_PEER", False)):
        if f"option({option} " in split_cmake:
            opts.append(f"-D{option}={'ON' if value else 'OFF'}")
        elif value:
            queue.record(configure, "Failed", reason=f"requested revision lacks {option}")
            break
    else:
        queue.run(configure, ["cmake", "-S", source / "engine", "-B", build, "-G", "Ninja",
                              "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_BUILD_TESTS=ON", "-DSTRATA_BUILD_SPLIT=ON",
                              "-DSTRATA_SPLIT_CARDS=2", "-DSTRATA_NATIVE_EXPERTS=ON",
                              f"-DCMAKE_JOB_POOLS=compile_pool={queue.args.jobs}",
                              "-DCMAKE_JOB_POOL_COMPILE=compile_pool", *opts], source, env)
    queue.run(compile_step, ["cmake", "--build", build, "--target", "strata-split-2", "-j", queue.args.jobs],
              source, env, requires=configure)
    binary = build / "src/split/strata-split-2"
    queue.run(nm, ["nm", "-C", "--defined-only", binary], source, env, requires=compile_step)
    if mode != "hip":
        queue.run(f"{prefix}.cuda-no-peer", ["nm", "-D", "--undefined-only", binary],
                  source, env, requires=compile_step, peer_filter=True)


    # GPU validation executables are separate from the linked engine. Build only selected tests.
    tests = {name: name for name in CPU_SPLIT_TARGETS}
    if mode != "hip":
        tests["split_qdot_golden"] = "split_qdot_golden"
    if enable:
        tests.update({"split_reclaim_experts": "split_reclaim_experts_test"} if lane == "pr2" else COMPUTE_TESTS)
    cpu_tests = [name for name in tests if name in CPU_SPLIT_TARGETS]
    suites = {"split-cpu": cpu_tests}
    for target in dict.fromkeys(tests.values()):
        if target not in CPU_SPLIT_TARGETS:
            if queue.args.skip_gpu_tests:
                queue.record(f"{prefix}.{target}.ctest", "Not run", reason="GPUs reserved for another workload")
            else:
                suites[target] = [name for name in tests if tests[name] == target]
    for label, names in suites.items():
        test_build = f"{prefix}.{label}.build"
        targets = list(dict.fromkeys(tests[name] for name in names))
        queue.run(test_build, ["cmake", "--build", build, "--target", *targets, "-j", queue.args.jobs],
                  source, env, requires=configure)
        queue.ctest(f"{prefix}.{label}.ctest", source, build, test_build, names, env)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rev1", help="Exact PR2 revision")
    p.add_argument("--rev2", help="Exact PR3 revision")
    p.add_argument("--source1", type=Path, help="Operator-verified PR2 hip-<sha>/source alternative to audit repo")
    p.add_argument("--source2", type=Path, help="Operator-verified PR3 hip-<sha>/source alternative to audit repo")
    p.add_argument("--audit-repo", type=Path, default=ROOT / "audit-repo")
    p.add_argument("--out", type=Path, default=ROOT / "formal-validation")
    p.add_argument("--python", type=Path, default=ROOT / "check-env/bin/python")
    p.add_argument("--cuda", type=Path, default=ROOT.parent / "tp-dev-20261124/cuda-13.0")
    p.add_argument("--rocm", type=Path, help="Override the ROCm SDK root from the saved configure")
    p.add_argument("--hip-result", type=Path,
                   default=ROOT.parent / "pr-sm75-transport-20261127/hip-validation/result.json",
                   help="Passed gfx1201 configure record used by hip_branches.py")
    p.add_argument("--tool-bin", type=Path, action="append", default=[ROOT.parent / "tp-dev-20261124/tools/bin"],
                   help="Additional PATH entry, for example a Node bin directory")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--skip-gpu-tests", action="store_true", help="leave GPU execution for a separate idle window")
    p.add_argument("--timeout", type=int, default=10800, help="Per-command timeout in seconds")
    p.add_argument("--only", help="Comma-separated group or pr2.GROUP/pr3.GROUP names. Specify all explicitly.")
    args = p.parse_args()
    available = {f"{lane}.{group}" for lane in ("pr2", "pr3") for group in GROUPS}
    if not args.only:
        print("No checks scheduled. Pass --only all or select from " + ", ".join(sorted(available)))
        return 0
    requested = {entry.strip() for entry in args.only.split(",")}
    unknown = requested - set(GROUPS) - available - {"all"}
    if unknown or args.jobs < 1 or args.timeout < 1:
        p.error(f"invalid --only, --jobs or --timeout values: {sorted(unknown)}")
    selected = {item for item in available if item in requested or item.split(".", 1)[1] in requested or "all" in requested}
    args.out = args.out.resolve()
    args.audit_repo = args.audit_repo.resolve()
    args.python = args.python.absolute()
    args.hip_result = args.hip_result.absolute()
    for lane, rev in (("pr2", args.rev1), ("pr3", args.rev2)):
        if any(item.startswith(lane + ".") for item in selected) and not rev:
            p.error(f"{lane} was selected without its revision")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    logs = args.out / "runs" / stamp
    logs.mkdir(parents=True)
    print(f"Run records: {logs}", flush=True)
    queue = Queue(args, logs)
    for lane, rev, snapshot in (("pr2", args.rev1, args.source1), ("pr3", args.rev2, args.source2)):
        checks = [group for group in GROUPS if f"{lane}.{group}" in selected]
        if checks:
            resolved, source = resolve_source(queue, lane, rev, snapshot)
        else:
            resolved, source = None, None
            queue.record(f"{lane}.source", "Not run", reason="not selected")
        python_groups = {"py-tests", "py-serve", "py-tools", "split-tests"}
        python_source = source
        if source is not None and snapshot and python_groups.intersection(checks):
            _, python_source = resolve_source(queue, lane, resolved, None, f"{lane}.python-source")
        for group in GROUPS:
            key = f"{lane}.{group}"
            if group not in checks:
                queue.record(key, "Not run", reason="not selected")
                continue
            if source is None:
                queue.record(key, "Not run", reason=f"depends on {lane}.source")
                continue
            build = args.out / "builds" / lane / resolved / group
            try:
                if group == "cpu":
                    cpu(queue, key, source, build)
                elif group in ("hip", "cuda-off", "cuda-on"):
                    device(queue, lane, group, source, build)
                else:
                    if python_source is None:
                        queue.record(key, "Not run", reason=f"depends on {lane}.python-source")
                    else:
                        python_check(queue, key, group, python_source)
            except (KeyError, TypeError, ValueError, OSError) as exc:
                queue.record(key, "Failed", reason=str(exc))
    return int(any(row["status"] == "Failed" for row in queue.records.values()))


if __name__ == "__main__":
    sys.exit(main())
