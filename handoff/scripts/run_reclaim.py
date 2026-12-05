"""Run the two SM75 reclamation checks on the idle production GPU pair."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request


def restore(unit, service, production):
    subprocess.run([*unit, "start", service], timeout=90, check=True)
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    headers = {"Content-Type": "application/json"}
    if production.get("api_key"):
        headers["Authorization"] = "Bearer " + production["api_key"]
    model = production["model_name"]
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        try:
            request = urllib.request.Request("http://127.0.0.1:8080/health", headers=headers)
            with client.open(request, timeout=2) as response:
                if json.load(response).get("model") == model:
                    break
        except (OSError, ValueError):
            pass
        time.sleep(1)
    else:
        raise RuntimeError("production health timeout")
    payload = dict(model=model, messages=[dict(role="user", content="Reply OK.")],
                   temperature=0, max_tokens=8, stream=False,
                   chat_template_kwargs=dict(enable_thinking=False))
    request = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", headers=headers,
                                     data=json.dumps(payload).encode())
    with client.open(request, timeout=120) as response:
        message = json.load(response)["choices"][0]["message"]
        if not (message.get("content") or message.get("reasoning_content") or "").strip():
            raise RuntimeError("production completion returned empty content")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path, help="combined validation split_fnx_run")
    parser.add_argument("out", type=Path)
    parser.add_argument("--pr2-runner", type=Path, help="optional unmodified PR2 split_fnx_run")
    parser.add_argument("--offline", action="store_true", help="the caller owns the service and GPU window")
    args = parser.parse_args()
    runner = args.runner.resolve(strict=True)
    pr2_runner = args.pr2_runner.resolve(strict=True) if args.pr2_runner else None
    home = Path.home()
    work = home / "strata-opt"
    evidence = work / "pr-sm75-transport-20261127/validation-068c40eb/three-rounds/results.json"
    prior = json.loads(evidence.read_text())
    prompt = work / "pr-sm75-integration-20261126/public-workload-v1/prompt-32768.i32"
    prompt_data = prompt.read_bytes()
    if len(prompt_data) != 32768 * 4:
        raise RuntimeError(f"expected 32768 little-endian int32 IDs in {prompt}")
    native_args = prior["native_args"]
    gguf = Path(native_args[native_args.index("--native") + 1]).resolve(strict=True)
    config = json.loads((home / ".local/state/strata/launch/qwen-iq3_xxs.json").read_text())
    production = None if args.offline else json.loads((home / ".local/share/strata/install/strata-iq3_xxs.json").read_text())
    if any(binary and not os.access(binary, os.X_OK) for binary in (runner, pr2_runner)):
        raise RuntimeError("runner is not executable")
    settings = {key: str(prior["settings"][key]) for key in (
        "FNX_STATIC_EXPERTS", "FNX_EXPERT_RAM_GIB", "FNX_ARENA", "FNX_KV8", "FNX_PLE_DIRECT",
        "FNX_PF_GDN_CHUNK", "FNX_EXPERT_PROFILE", "FNX_PF_STAGE_MIB", "FNX_PF_ROWS")}
    if int(settings["FNX_PF_STAGE_MIB"]) <= 0:
        raise RuntimeError("stage-only arm requires a positive FNX_PF_STAGE_MIB")
    settings.update(FNX_NATIVE_Q2_0="1", FNX_PF_PASS="4", FNX_PF_STAGE_ROWS="0",
                    FNX_PF_DECODE_CACHE="1", FNX_PF_DECODE_CACHE_KV_KEEP_PAGES="2")
    arms = {
        "stage-only": dict(settings, FNX_PF_DECODE_CACHE_KV="0"),
        "kv-only": dict(settings, FNX_PF_DECODE_CACHE_KV="1", FNX_PF_STAGE_MIB="0"),
    }
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(model=str(gguf), prompt=str(prompt), prompt_sha256=hashlib.sha256(prompt_data).hexdigest(),
                  runner=str(runner), runner_sha256=hashlib.sha256(runner.read_bytes()).hexdigest(),
                  settings=arms, runs={}, restored=False)
    report_path = args.out / "report.json"

    def save():
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    base_env = {key: val for key, val in os.environ.items()
                if key != "LD_PRELOAD" and not key.startswith(("FNX_", "STRATA_", "SFNX_", "NCCL_"))}
    cuda = work / "tp-dev-20261124/cuda-13.0/lib64"
    base_env.update(LD_LIBRARY_PATH=":".join([str(cuda), *config["lib_dirs"]]),
                    CUDA_MODULE_LOADING="EAGER", STRATA_CONVERT_THREADS="2")
    unit = ["systemctl", "--user"]
    service = "strata-iq3.service"

    def run(label, executable, setting, expected=None):
        path = args.out / f"{label}.log"
        result = dict(log=str(path), executable=str(executable), passed=False)
        report["runs"][label] = result
        print(f"reclaim: running {label}, log {path}", flush=True)
        try:
            with path.open("w") as stream:
                proc = subprocess.run([str(executable), str(gguf), "reclaim", str(prompt)],
                                      env=dict(base_env, **setting), stdout=stream,
                                      stderr=subprocess.STDOUT, timeout=900)
            result["returncode"] = proc.returncode
            log = path.read_text(errors="replace")
            if expected:
                if not proc.returncode or expected not in log:
                    raise RuntimeError(f"expected diagnostic {expected!r}")
                result["expected_diagnostic"] = expected
            else:
                lines = [line for line in log.splitlines() if line.startswith("reclaim:")]
                result["reclamation"] = lines
                if (proc.returncode or sum("occupied borrowed slots" in line for line in lines) != 2 or
                        sum("owner addresses restored" in line for line in lines) != 2 or
                        "reclaim: both prefills and decode after reclamation passed" not in lines):
                    raise RuntimeError(f"missing successful reclamation evidence, exit {proc.returncode}")
            result["passed"] = True
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            save()

    import fcntl

    lock_context = nullcontext() if args.offline else (work / "pr23-model-validation.lock").open("a")
    with lock_context as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        power = subprocess.check_output(["nvidia-smi", "--query-gpu=power.limit",
                                         "--format=csv,noheader,nounits"], text=True)
        report["power_limits_watts"] = [float(line) for line in power.splitlines()]
        save()
        if report["power_limits_watts"] != [280, 280]:
            raise RuntimeError(f"expected both GPU power limits at 280 W, got {power.strip()}")
        if production:
            subprocess.run([*unit, "is-active", "--quiet", service], check=True)
        try:
            if production:
                subprocess.run([*unit, "stop", service], timeout=90, check=True)
            if pr2_runner:
                run("standalone-pr2", pr2_runner, arms["stage-only"], "gguf: unknown ggml type 17")
            for label, setting in arms.items():
                run(label, runner, setting)
        finally:
            try:
                if production:
                    restore(unit, service, production)
                    report["restored"] = True
                    (args.out / "restored.json").write_text(json.dumps({"health": True, "completion": True}) + "\n")
            except Exception as exc:
                report["restoration_error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                save()
    failures = [label for label, result in report["runs"].items() if not result["passed"]]
    if failures:
        raise SystemExit(f"reclaim: failed {', '.join(failures)}; see {report_path}")


if __name__ == "__main__":
    main()
