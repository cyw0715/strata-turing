"""Compare static expert placement against held-out route tallies."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import sys


LAYERS, EXPERTS, FLOOR = 48, 512, 320
CELLS = LAYERS * EXPERTS


def load_routes(path):
    raw = path.read_bytes()
    values = struct.unpack(f"<{2 * CELLS}I", raw)
    decode, prompt = values[:CELLS], values[CELLS:]
    if not sum(decode) or not sum(prompt):
        raise ValueError(f"missing decode or prompt tallies in {path}")
    return hashlib.sha256(raw).hexdigest(), decode, prompt


def sizes(gguf_paths, tools):
    sys.path.insert(0, str(tools))
    from gguf_reader import GGUFFile

    tensors = {}
    for path in gguf_paths:
        for tensor in GGUFFile(path).tensors:
            if tensor.name in tensors:
                raise ValueError(f"duplicate tensor {tensor.name}")
            tensors[tensor.name] = tensor

    def size(layer, projection):
        tensor = tensors[f"blk.{layer}.ffn_{projection}_exps.weight"]
        if tensor.shape[-1] != EXPERTS:
            raise ValueError(f"unexpected expert shape {tensor.name}: {tensor.shape}")
        total = tensor.expected_bytes()
        if total is None or total % EXPERTS:
            raise ValueError(f"unknown expert layout {tensor.name}: {tensor.type_name}")
        return total // EXPERTS

    return [(size(layer, "gate") + size(layer, "up"), size(layer, "down")) for layer in range(LAYERS)]


def place(layer_sizes, scores, target):
    remaining = Counter(layer_sizes)
    for shape in remaining:
        remaining[shape] *= EXPERTS
    cold, moved = [], 0
    for expert in sorted(range(CELLS), key=scores.__getitem__):
        shape = layer_sizes[expert // EXPERTS]
        if remaining[shape] <= FLOOR:
            continue
        remaining[shape] -= 1
        moved += sum(shape)
        cold.append(expert)
        if moved >= target:
            return cold, moved
    raise ValueError("RAM budget exceeds the capacity permitted by the cache floor")


def use_shares(cold, counts, expert_bytes):
    return {
        "cold_pick_share": sum(counts[i] for i in cold) / sum(counts),
        "cold_byte_weighted_pick_share": (
            sum(counts[i] * expert_bytes[i] for i in cold)
            / sum(n * width for n, width in zip(counts, expert_bytes))
        ),
    }


def encode_as_stock_profile(scores, expert_bytes):
    # The stock engine adds two separately normalized tally arrays, then
    # divides by the expert size. Two copies of score * size preserve rank.
    values = [score * width for score, width in zip(scores, expert_bytes)]
    largest = max(values)
    tallies = [round(4_000_000_000 * value / largest) for value in values]
    return struct.pack(f"<{2 * CELLS}I", *tallies, *tallies), tallies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools", type=Path, required=True, help="Strata terminal/tools directory")
    parser.add_argument("--gguf", type=Path, nargs="+", required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, nargs="+", required=True)
    parser.add_argument("--ram-gib", type=float, default=20.0)
    parser.add_argument("--profile-dir", type=Path, help="Write a reusable 80%% decode-weight profile for each metric")
    args = parser.parse_args()
    if not args.ram_gib > 0:
        parser.error("--ram-gib must be positive")
    layer_sizes = sizes(args.gguf, args.tools)
    expert_bytes = [sum(shape) for shape in layer_sizes for _ in range(EXPERTS)]
    training_sha, decode, prompt = load_routes(args.train)
    references = {path.name + ":" + str(path.parent.name): load_routes(path) for path in args.holdout}
    if any(sha == training_sha for sha, _, _ in references.values()):
        raise ValueError("training and holdout tallies must differ")
    total_decode, total_prompt = sum(decode), sum(prompt)
    decode_share = [value / total_decode for value in decode]
    prompt_share = [value / total_prompt for value in prompt]
    if args.profile_dir:
        args.profile_dir.mkdir(parents=True, exist_ok=False)
    policies = {}
    for weight in (0.5, 0.8, 0.95, 1.0):
        for byte_metric in ("picks", "bytes"):
            scores = [
                (weight * d + (1 - weight) * p) / (width if byte_metric == "picks" else 1)
                for d, p, width in zip(decode_share, prompt_share, expert_bytes)
            ]
            cold, moved = place(layer_sizes, scores, args.ram_gib * (1 << 30))
            policies[f"{byte_metric}-{weight}"] = {
                "cold_experts": len(cold), "cold_bytes": moved,
                "layout_sha256": hashlib.sha256(struct.pack(f"<{len(cold)}I", *sorted(cold))).hexdigest(),
                "holdout": {
                    name: {"decode": use_shares(cold, d, expert_bytes),
                           "prompt": use_shares(cold, p, expert_bytes)}
                    for name, (_, d, p) in references.items()
                },
            }
            if args.profile_dir and weight == 0.8:
                packed, tallies = encode_as_stock_profile(scores, expert_bytes)
                normalizer = sum(tallies)
                encoded_scores = [2 * (n / normalizer) / width for n, width in zip(tallies, expert_bytes)]
                encoded_cold, _ = place(layer_sizes, encoded_scores, args.ram_gib * (1 << 30))
                if set(cold) != set(encoded_cold):
                    raise RuntimeError("encoding changed the expert placement at the requested budget")
                path = args.profile_dir / f"{byte_metric}-0.8.bin"
                path.write_bytes(packed)
                policies[f"{byte_metric}-{weight}"]["profile_sha256"] = hashlib.sha256(packed).hexdigest()
    print(json.dumps({
        "scope": "Static placement only. Tallies omit reuse order and cache misses.",
        "training_sha256": training_sha,
        "held_out_sha256": {name: info[0] for name, info in references.items()},
        "policies": policies,
    }, indent=2))


if __name__ == "__main__":
    main()
