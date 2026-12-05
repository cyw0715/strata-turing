"""Standalone native-protocol reproduction; no HTTP credentials or services.

Example: python benchmark_public_transport.py --engine-on ./split-on \
  --engine-off ./split-off --env settings.json --prompt prompt-32768.i32 \
  --out measurements -- --native MODEL --mtp MTP --draft-vocab VOCAB \
  --max-context 262144 --spec 6 --lookup 15 --conversation-cache-mib 0 --batch 1

Use an otherwise idle two-card SM75 pair. Paths and FNX settings are supplied
explicitly. The original measurement driver is retained separately as evidence.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import queue
import signal
import struct
import subprocess
import threading
import time

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--engine-on", type=Path, required=True)
ap.add_argument("--engine-off", type=Path, required=True)
ap.add_argument("--env", type=Path, required=True, help="JSON object of FNX_* settings")
ap.add_argument("--prompt", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--library-path", default="")
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--modes", nargs="+", choices=["layer", "host-off", "host", "peer", "peer-host", "nccl"],
                default=["host-off", "host", "peer", "nccl"])
ap.add_argument("--output", type=int, default=4096)
ap.add_argument("--cupti", type=Path, help="Activity tracer shared library, injected into the engine only")
ap.add_argument("--profile-start", type=int, default=32, help="Start after this many emitted tokens")
ap.add_argument("--profile-stop", type=int, default=384, help="Stop after this many emitted tokens")
ap.add_argument("native_args", nargs=argparse.REMAINDER)
a = ap.parse_args()
assert a.rounds > 0 and a.output > 0
if a.cupti:
    a.cupti = a.cupti.resolve()
    if not a.cupti.is_file():
        ap.error(f"CUPTI tracer not found: {a.cupti}")
    if not 0 < a.profile_start < a.profile_stop < a.output:
        ap.error("CUPTI needs 0 < profile-start < profile-stop < output")
args = a.native_args[1:] if a.native_args[:1] == ["--"] else a.native_args
assert "--native" in args and "--max-context" in args
prompt_raw = a.prompt.read_bytes()
assert len(prompt_raw) == 32768 * 4
prompt = struct.unpack("<32768i", prompt_raw)
settings = json.loads(a.env.read_text())
layer_env = {"STRATA_CONVERT_THREADS", "STRATA_MMQ_TIER_SORT", "STRATA_P2P_HANDOFF", "STRATA_SM75_PERF"}
assert isinstance(settings, dict) and all((k in layer_env if a.modes == ["layer"] else k.startswith("FNX_")) and isinstance(v, (str, int)) for k, v in settings.items())
settings = {k: str(v) for k, v in settings.items()}
a.out.mkdir(parents=True, exist_ok=False)
base_env = {k:v for k,v in os.environ.items() if k != "LD_PRELOAD" and not k.startswith(("FNX_", "NCCL_", "STRATA_", "SFNX_", "TP_CUPTI_"))}
base_env.update(settings, CUDA_MODULE_LOADING="EAGER", NCCL_COMM_BLOCKING="0", STRATA_CONVERT_THREADS="2")
if a.library_path:
    base_env["LD_LIBRARY_PATH"] = a.library_path
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
purpose = "cupti-decode" if a.cupti else "routing-trace" if int(settings.get("FNX_ROUTE_TRACE", "0")) else "throughput"
report = {"passed": False, "purpose": purpose, "runs": [], "settings": settings, "native_args": args,
          "driver_sha256": sha(Path(__file__)), "prompt_sha256": hashlib.sha256(prompt_raw).hexdigest(),
          "binary_sha256": {"on":sha(a.engine_on), "off":sha(a.engine_off)},
          "sampling":{"seed":42,"temperature":0.4,"top_p":0.95,"top_k":20},
          "environment":{"CUDA_MODULE_LOADING":"EAGER","NCCL_COMM_BLOCKING":"0","STRATA_CONVERT_THREADS":"2"}}

if a.cupti:
    report["cupti"] = {"library_sha256": sha(a.cupti), "start_after_tokens": a.profile_start,
                       "stop_after_tokens": a.profile_stop}

def save():
    (a.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")

def gpu():
    return subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,driver_version,power.limit,temperature.gpu,clocks.sm,clocks.mem,memory.used",
                                    "--format=csv,noheader"], text=True).splitlines()

def memory(pid):
    wanted = {"VmRSS:", "VmHWM:", "VmSwap:"}
    return {s.split()[0].rstrip(":"):int(s.split()[1]) for s in (Path("/proc")/str(pid)/"status").read_text().splitlines()
            if s.split() and s.split()[0] in wanted}

def profile_result(prefix, start, stop):
    if start is None or stop is None:
        raise RuntimeError("native token stream did not delimit a CUPTI decode window")
    deadline = time.monotonic() + 30
    while not prefix.with_suffix(".done").is_file():
        if time.monotonic() >= deadline:
            raise RuntimeError("CUPTI decode trace did not finish")
        time.sleep(0.1)
    trace = prefix.with_suffix(".csv")
    with trace.open(newline="") as handle:
        records = list(csv.DictReader(handle))
    if not any(int(row["calls"]) > 0 and float(row["total_ms"]) > 0 for row in records):
        raise RuntimeError("CUPTI decode trace contains no kernel timings")
    hc_calls = sum(int(row["calls"]) for row in records if "k_hc_sm75_down" in row["name"])
    hc_setting = settings.get("FNX_HC_MMA")
    if hc_setting in ("0", "1") and bool(hc_calls) != (hc_setting == "1"):
        raise RuntimeError(f"CUPTI for FNX_HC_MMA={hc_setting} captured {hc_calls} SM75 HC launches")
    return {"trace": trace.name, "sm75_hc_down_calls": hc_calls, "started_after_tokens": start, "stopped_after_tokens": stop,
            "devices": sorted({int(row["device"]) for row in records}), "kernel_rows": len(records)}


def run(mode, iteration):
    flags = dict(FNX_PEER="0" if mode.startswith("host") else "1",
                 FNX_PF_RCCL="1" if mode == "nccl" else "0",
                 FNX_PF_PEER="1" if mode == "peer" else "0", FNX_PF_RING_SM="0",
                 FNX_HC_MMA_CHECK="0", FNX_ATTN_MMA_CHECK="0", FNX_GU_SUBWARP_CHECK="0")
    if mode == "layer": flags = {}
    env = dict(base_env, **flags)
    messages = queue.Queue()
    log_name = f"{len(report['runs']):02d}-{mode}.engine.log"
    prefix = (a.out / f"{len(report['runs']):02d}-{mode}-cupti").resolve()
    marker = prefix.with_suffix(".on")
    if a.cupti:
        env.update(LD_PRELOAD=str(a.cupti), TP_CUPTI_PREFIX=str(prefix))
    with (a.out / log_name).open("w") as log:
        engine = (a.engine_off if mode == "host-off" else a.engine_on).resolve()
        p = subprocess.Popen([str(engine), "--serve", *args], env=env, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1, start_new_session=True)
        def read():
            for line in p.stdout: messages.put(line.rstrip())
            messages.put(None)
        threading.Thread(target=read, daemon=True).start()
        def receive(end):
            remaining = end-time.monotonic()
            if remaining <= 0: raise TimeoutError("native protocol deadline")
            try: line = messages.get(timeout=remaining)
            except queue.Empty: raise TimeoutError("native protocol deadline")
            if line is None: raise RuntimeError("native engine exited")
            if line.startswith("ERR"): raise RuntimeError(line)
            return line
        try:
            end = time.monotonic()+600
            while not receive(end).startswith("READY "): pass
            before = gpu()
            ram_before = memory(p.pid)
            p.stdin.write(f"GEN {a.output} temperature=0.4 top_p=0.95 top_k=20 seed=42 " + ",".join(map(str,prompt)) + "\n")
            p.stdin.flush()
            start = time.monotonic()
            end = start+900
            output = []
            profile_start = profile_stop = None
            while True:
                line = receive(end)
                if line.startswith("T "):
                    output.extend(map(int, line.split()[1:]))
                    if a.cupti:
                        if profile_start is None and a.profile_start < len(output) <= a.profile_stop:
                            marker.touch(exist_ok=False)
                            profile_start = len(output)
                        if profile_stop is None and len(output) > a.profile_stop:
                            marker.unlink(missing_ok=True)
                            profile_stop = len(output)
                if line.startswith("DONE "):
                    f = line.split(); break
            item = {"mode":mode,"iteration":iteration,"generated":int(f[1]),"prompt_tokens":int(f[2]),
                    "prefill_ms":float(f[3]),"decode_ms":float(f[4]),"finish":f[5],
                    "accepted":int(f[6]),"offered":int(f[7]),"reused":int(f[8]),
                    "wall_seconds":time.monotonic()-start,"gpu_before":before,"gpu_after":gpu(),
                    "process_memory_kib_before":ram_before,"process_memory_kib_after":memory(p.pid),
                    "mode_flags":flags,"log":log_name,
                    "tokens_sha256":hashlib.sha256(struct.pack("<"+str(len(output))+"i",*output)).hexdigest()}
            assert item["generated"] == a.output == len(output) and item["prompt_tokens"] == 32768
            assert item["reused"] == 0 and item["finish"] == "length"
            if a.cupti:
                item["profile"] = profile_result(prefix, profile_start, profile_stop)
                for key in ("prefill_ms", "decode_ms", "wall_seconds"):
                    del item[key]
            else:
                item["prefill_tps"] = 32768*1000/item["prefill_ms"]
                item["decode_tps"] = (a.output-1)*1000/item["decode_ms"] if a.output > 1 and item["decode_ms"] > 0 else None
        finally:
            marker.unlink(missing_ok=True)
            if p.poll() is None:
                p.stdin.close()
                try: p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL);p.wait()
        assert p.returncode == 0
    text = (a.out / log_name).read_text()
    if mode == "layer": assert "strata serve: layer split: layers " in text
    elif mode == "host-off": assert "HOSTRING build:" in text
    elif mode == "host": assert "CUDA peer transport is off:" in text
    else:
        assert "Peer push between the cards is on (all 2 directed pairs:" in text
        assert ("The prompt sums use NCCL (" in text) == (mode == "nccl")
    item["observed"] = {
        "hostring_build": "HOSTRING build:" in text,
        "cuda_peer": "Peer push between the cards is on (all 2 directed pairs:" in text,
        "prompt_nccl": "The prompt sums use NCCL (" in text,
        "prefill_hc_split": "the hyper-connection read is split between the cards" in text,
    }
    report["runs"].append(item); save()
    if settings.get("FNX_PF_HCSPLIT") == "2" and not item["observed"]["prefill_hc_split"]:
        raise RuntimeError("requested split HC did not activate")
    if settings.get("FNX_PF_HCSPLIT") == "0" and item["observed"]["prefill_hc_split"]:
        raise RuntimeError("requested whole HC but split HC activated")
    keys = ("mode", "iteration", "generated", "profile") if a.cupti else ("mode", "iteration", "prefill_tps", "decode_tps", "generated")
    print(json.dumps({k: item[k] for k in keys}), flush=True)

save()
try:
    for iteration in range(a.rounds):
        for mode in a.modes: run(mode,iteration)
    report["passed"] = True
except Exception as e:
    report["error"] = str(e)
    raise
finally: save()
