"""Replay ordered split-engine route picks through the fixed cold-expert pool."""

import argparse
from array import array
from collections import OrderedDict
from itertools import groupby
import json
from pathlib import Path
import sys

from score_expert_profiles import CELLS, EXPERTS, LAYERS, load_routes, place, sizes


def windows(path):
    picks = array("I")
    with path.open("rb") as stream:
        remaining = path.stat().st_size
        if not remaining or remaining % 4:
            raise ValueError("expected a nonempty uint32 route trace")
        picks.fromfile(stream, remaining // 4)
    if sys.byteorder == "big":
        picks.byteswap()
    for layer, group in groupby(picks, key=lambda code: code >> 16):
        experts = [code & 0xFFFF for code in group]
        if layer >= LAYERS or len(experts) % 10 or any(expert >= EXPERTS for expert in experts):
            raise ValueError(f"invalid split route window for layer {layer}")
        yield dict.fromkeys(layer * EXPERTS + expert for expert in experts)


class Clock:
    def __init__(self, capacity, initial):
        self.owner = list(initial) + [-1] * (capacity - len(initial))
        self.slot = {owner: i for i, owner in enumerate(initial)}
        self.ref = [0] * capacity
        self.hand = 0

    def touch(self, requested):
        misses = []
        for expert in requested:
            if expert in self.slot:
                self.ref[self.slot[expert]] = 2
        for expert in requested:
            if expert in self.slot:
                continue
            misses.append(expert)
            while self.ref[self.hand]:
                if self.ref[self.hand] == 1:
                    self.ref[self.hand] = 0
                self.hand = (self.hand + 1) % len(self.owner)
            if self.owner[self.hand] >= 0:
                del self.slot[self.owner[self.hand]]
            self.owner[self.hand] = expert
            self.slot[expert] = self.hand
            self.ref[self.hand] = 2
            self.hand = (self.hand + 1) % len(self.owner)
        for expert in requested:
            self.ref[self.slot[expert]] = 1
        return misses


class Lru:
    def __init__(self, capacity, initial):
        self.owner = OrderedDict.fromkeys(initial)
        self.capacity = capacity

    def touch(self, requested):
        misses = []
        for expert in requested:
            if expert in self.owner:
                self.owner.move_to_end(expert)
        for expert in requested:
            if expert in self.owner:
                continue
            misses.append(expert)
            if len(self.owner) == self.capacity:
                victim, _ = self.owner.popitem(last=False)
                if victim in requested:
                    raise ValueError("no unpinned LRU victim")
            self.owner[expert] = None
        return misses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, nargs="+", required=True)
    parser.add_argument("--extra-slots", type=int, nargs="+", required=True)
    parser.add_argument("--ram-gib", type=float, default=20.0)
    args = parser.parse_args()
    if args.ram_gib <= 0 or min(args.extra_slots) < 0:
        parser.error("RAM budget must be positive and extra slots nonnegative")
    shapes = sizes(args.gguf, args.tools)
    expert_bytes = [sum(shape) for shape in shapes for _ in range(EXPERTS)]
    sha, decode, prompt = load_routes(args.profile)
    td, tp = max(1, sum(decode)), max(1, sum(prompt))
    stocks = [(decode[i] / td + prompt[i] / tp) / expert_bytes[i] for i in range(CELLS)]
    cold_order, moved = place(shapes, stocks, args.ram_gib * (1 << 30))
    cold = set(cold_order)
    # static_cache starts with the first cold experts in flat layer order.
    initial = sorted(cold)[:320]
    models = {}
    for extra in sorted(set(args.extra_slots)):
        capacity = len(initial) + min(extra, len(cold) - len(initial))
        models[extra] = [
            (Class.__name__, Class(capacity, initial), {"slots": capacity, "misses": 0, "whole_weight_bytes": 0})
            for Class in (Clock, Lru)
        ]
    count = 0
    for picks in windows(args.trace):
        count += 1
        requested = {expert: None for expert in picks if expert in cold}
        for instances in models.values():
            for _, model, report in instances:
                if len(requested) > report["slots"]:
                    raise ValueError("trace window exceeds slot count")
                misses = model.touch(requested)
                report["misses"] += len(misses)
                report["whole_weight_bytes"] += sum(expert_bytes[e] for e in misses)
    print(json.dumps({
        "windows": count, "profile_sha256": sha, "cold_experts": len(cold), "cold_bytes": moved,
        "models": {extra: {label: report for label, _, report in group} for extra, group in models.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
