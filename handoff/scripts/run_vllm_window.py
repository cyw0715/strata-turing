"""Give the benchmark the GPU pair temporarily, then restart the same vLLM container."""

import argparse
import fcntl
import json
from pathlib import Path
import signal
import subprocess
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("supply a validation command")
    lock_path = Path.home() / "strata-opt/pr23-model-validation.lock"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def interrupt(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupt)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        container = json.loads(subprocess.check_output(["docker", "inspect", args.container]))[0]
        container_id = container["Id"]
        if container["HostConfig"]["AutoRemove"] or not container["State"]["Running"]:
            raise RuntimeError("expected a running container that can be restarted")
        env = dict(entry.split("=", 1) for entry in container["Config"]["Env"] if "=" in entry)
        headers = {"Content-Type": "application/json"}
        key = env.get("VLLM_API_KEY")
        if "--api-key" in container["Args"]:
            key = container["Args"][container["Args"].index("--api-key") + 1]
        if key:
            headers["Authorization"] = "Bearer " + key

        def request(path, body=None, timeout=5):
            data = json.dumps(body).encode() if body else None
            return opener.open(urllib.request.Request(args.url + path, data=data, headers=headers), timeout=timeout)

        with request("/v1/models") as response:
            model = json.load(response)["data"][0]["id"]
        result = dict(container=container_id, model=model, command_status=None, restored=False)
        args.result.parent.mkdir(parents=True, exist_ok=True)

        def save():
            args.result.write_text(json.dumps(result, indent=2) + "\n")

        save()
        try:
            subprocess.run(["docker", "stop", "--time", "90", container_id], check=True, timeout=120)
            running = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
            ).strip()
            if running:
                raise RuntimeError("another GPU process is still present")
            result["command_status"] = subprocess.run(command, check=False).returncode
        finally:
            try:
                subprocess.run(["docker", "start", container_id], check=True, timeout=120)
                deadline = time.monotonic() + 600
                while time.monotonic() < deadline:
                    try:
                        with request("/v1/models") as response:
                            if model in {item["id"] for item in json.load(response)["data"]}:
                                break
                    except (OSError, ValueError):
                        pass
                    time.sleep(2)
                else:
                    raise RuntimeError("vLLM restart timed out")
                with request("/v1/completions", dict(model=model, prompt="The capital of France is",
                                                   temperature=0, max_tokens=8), timeout=120) as response:
                    if json.load(response)["usage"]["completion_tokens"] <= 0:
                        raise RuntimeError("restarted vLLM emitted no tokens")
                result["restored"] = True
            finally:
                save()
    return result["command_status"]


if __name__ == "__main__":
    raise SystemExit(main())
