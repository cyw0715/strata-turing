"""Run a paired 32K/4K memory/compute experiment using the same XXS executable."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run_reclaim import restore

args = argparse.ArgumentParser()
args.add_argument("engine", type=Path)
args.add_argument("out", type=Path)
args.add_argument("--rounds", type=int, default=1)
args.add_argument("--layer-engine", type=Path)
args.add_argument("--whole-hc", action="store_true", help="Run each card's usual full-row HC prefill read")
args.add_argument("--only", nargs="+", choices=["layer", "reference", "memory", "memory-compute", "dense", "placement", "hc-whole", "hc-split", "hc-decode-reference", "hc-decode-tuned"])
args.add_argument("--transport", choices=("host-off", "host", "nccl", "peer"))
args.add_argument("--hc", choices=("default", "whole", "split-exact", "split"), default="default")
args.add_argument("--output", type=int, default=4096)
args.add_argument("--cupti", type=Path)
args.add_argument("--nccl-lib", type=Path)
args.add_argument("--expert-profile", type=Path, help="alternative profile for the placement arm")
args.add_argument("--expert-ram-gib", type=float, help="override the cold expert budget for split arms")
args.add_argument("--layer-reference", type=Path, help="read the layer baseline arguments from an existing result")
args.add_argument("--offline", action="store_true", help="the caller owns the service and GPU window")
args.add_argument("--route-trace", action="store_true", help="record decode expert picks for offline replay")
args.add_argument("--gdn-row", action="store_true", help="use the upstream row GDN recurrence on SM75")
a = args.parse_args()
if a.whole_hc and a.hc != "default":
    args.error("use --whole-hc or --hc")
if (a.whole_hc or a.hc != "default") and set(a.only or ()) & {"hc-whole", "hc-split", "hc-decode-reference", "hc-decode-tuned"}:
    args.error("paired HC arms select their own HC setting")
if a.rounds < 1 or a.output < 1:
    args.error("rounds and output must be positive")
if a.expert_ram_gib is not None and not (0 <= a.expert_ram_gib < float("inf")):
    args.error("expert RAM budget must be finite and nonnegative")
if a.cupti and (a.output <= 384 or not a.cupti.is_file()):
    args.error("CUPTI requires an existing tracer and more than 384 output tokens")
if a.nccl_lib and (a.transport != "nccl" or not a.nccl_lib.is_file()):
    args.error("--nccl-lib requires --transport nccl and an existing library")
if "placement" in (a.only or ()) and (not a.expert_profile or not a.expert_profile.is_file()):
    args.error("placement requires --expert-profile")
if a.offline and "layer" in (a.only or ()) and not a.layer_reference:
    args.error("offline layer comparison needs --layer-reference")
if a.route_trace and (a.cupti or "layer" in (a.only or ())):
    args.error("trace split routing separately from CUPTI and layer benchmarks")
home = Path.home()
work = home / "strata-opt"
transport = work / "pr-sm75-transport-20261127/validation-068c40eb"
integration = work / "pr-sm75-integration-20261126"
prior = json.loads((transport / "three-rounds/results.json").read_text())
assert a.engine.is_file() and os.access(a.engine, os.X_OK)
assert a.rounds > 0
power = subprocess.check_output(["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits"], text=True)
assert [float(s) for s in power.splitlines()] == [280, 280]
cfg = json.loads((home / ".local/state/strata/launch/qwen-iq3_xxs.json").read_text())
prod = json.loads((home / ".local/share/strata/install/strata-iq3_xxs.json").read_text())
prompt = integration / "public-workload-v1/prompt-32768.i32"
assert prompt.stat().st_size == 32768 * 4
driver = Path(__file__).with_name("benchmark_native.py") if (a.layer_engine or a.transport or a.cupti or a.route_trace or a.hc != "default" or a.output != 4096) else integration / "benchmark_public_transport.py"
assert driver.is_file()
a.out.mkdir(parents=True, exist_ok=False)
runtime = work / "tp-dev-20261124/cuda-13.0/lib64"
base = {k: prior["settings"][k] for k in (
    "FNX_STATIC_EXPERTS","FNX_EXPERT_RAM_GIB","FNX_ARENA","FNX_KV8","FNX_PLE_DIRECT",
    "FNX_PF_GDN_CHUNK","FNX_EXPERT_PROFILE","FNX_PF_STAGE_MIB","FNX_PF_TIMING","FNX_PF_ROWS")}
base.update(FNX_NATIVE_Q2_0="1", FNX_PF_PASS="4")
if a.expert_ram_gib is not None:
    base["FNX_EXPERT_RAM_GIB"] = str(a.expert_ram_gib)
if a.gdn_row:
    base["FNX_PF_GDN_CHUNK"] = "0"
unit = ["systemctl", "--user"]
service = "strata-iq3.service"
layer_args = []
if a.only and "layer" in a.only:
    assert a.layer_engine and a.layer_engine.is_file()
    if a.layer_reference:
        layer_args = json.loads(a.layer_reference.read_text())["native_args"]
    else:
        pid = subprocess.check_output(["pgrep", "-xo", "strata-host"], text=True).strip()
        layer_args = Path(f"/proc/{pid}/cmdline").read_bytes().decode().strip("\0").split("\0")[1:]
        assert layer_args[0] == "--serve"
        layer_args = layer_args[1:]
    assert "--layer-split" in layer_args
    for flag in ("--native", "--mtp"):
        assert layer_args[layer_args.index(flag)+1] == prior["native_args"][prior["native_args"].index(flag)+1]
    layer_args[layer_args.index("--max-context")+1] = prior["native_args"][prior["native_args"].index("--max-context")+1]
# Keep production serving until the host has finished compiling. The compiler
# competes with the split loader for RAM and with host exchange for CPU time.
while subprocess.run([*unit, "is-active", "--quiet", "pr2-hip-ab37d5cc.service"]).returncode == 0:
    time.sleep(5)
# Keep two managed comparisons from stopping or restoring the same service at once.
import fcntl

if not a.offline:
    lock = (work / "pr23-model-validation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    subprocess.run([*unit, "is-active", "--quiet", service], check=True)
try:
    if not a.offline:
        subprocess.run([*unit, "stop", service], timeout=90, check=True)
    for i in range(a.rounds):
        modes = {"reference": (0, 0), "memory": (1, 0), "memory-compute": (1, 1)}
        order = list(a.only or modes)
        for label in (order if i % 2 == 0 else reversed(order)):
            lend, compute = (1, 1) if label in ("dense", "placement") else modes.get(label, (0, 0))
            if label in ("hc-whole", "hc-split"):
                lend = 1
            decode_hc = label in ("hc-decode-reference", "hc-decode-tuned")
            if decode_hc:
                lend, compute = 1, 1
            stem = f"{i:02d}-{label}"
            envfile = a.out / (stem + ".json")
            settings = dict(base, FNX_PF_DECODE_CACHE=str(lend), FNX_PF_DECODE_CACHE_KV=str(lend),
                            FNX_TC_DOWN=str(compute), FNX_ATTN_WARPS=str(compute), FNX_TC_GU=str(compute))
            if label in ("memory-compute", "dense", "placement"):
                settings["FNX_DENSE_TUNED"] = str(int(label != "memory-compute"))
            if label == "placement":
                settings["FNX_EXPERT_PROFILE"] = str(a.expert_profile.resolve())
            if a.route_trace:
                settings.update(FNX_ROUTE_TRACE="5", FNX_ROUTE_TRACE_FILE=str((a.out / (stem + ".u32")).resolve()))
            if a.nccl_lib:
                settings["FNX_RCCL_LIB"] = str(a.nccl_lib.resolve())
            layer = label == "layer"
            if layer:
                settings = {k:v for k,v in prod.get("env", {}).items() if k in ("STRATA_MMQ_TIER_SORT", "STRATA_P2P_HANDOFF", "STRATA_SM75_PERF")}
            elif decode_hc:
                settings.update(FNX_HC_MMA=str(int(label == "hc-decode-tuned")),
                                FNX_PF_HCSPLIT="0", FNX_DENSE_TUNED="1")
            elif label in ("hc-whole", "hc-split"):
                settings["FNX_PF_HCSPLIT"] = "2" if label == "hc-split" else "0"
            elif a.whole_hc or a.hc != "default":
                settings["FNX_PF_HCSPLIT"] = {"default": "0", "whole": "0", "split-exact": "1", "split": "2"}[a.hc]
            exe = str((a.layer_engine if layer else a.engine).resolve())
            envfile.write_text(json.dumps(settings))
            cmd = [sys.executable, str(driver), "--engine-on", exe, "--engine-off", exe,
                   "--env", str(envfile), "--prompt", str(prompt), "--out", str(a.out / stem),
                   "--rounds", "1", "--modes", "layer" if layer else (a.transport or "host-off"),
                   "--library-path", ":".join([str(runtime), *cfg["lib_dirs"]])]
            if a.output != 4096:
                cmd.extend(["--output", str(a.output)])
            if a.cupti:
                cmd.extend(["--cupti", str(a.cupti.resolve())])
            cmd.extend(["--", *(layer_args if layer else prior["native_args"])])
            subprocess.run(cmd, check=True)
            if a.route_trace and not Path(settings["FNX_ROUTE_TRACE_FILE"]).stat().st_size:
                raise RuntimeError("split engine produced an empty decode route trace")
finally:
    if not a.offline:
        restore(unit, service, prod)
        (a.out / "restored.json").write_text(json.dumps({"health": True, "completion": True}))
