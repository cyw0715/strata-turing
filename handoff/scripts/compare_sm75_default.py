"""Compare GPU instructions and resource declarations in the release and opt-out binaries."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile


SOURCE_ID = re.compile(r"(?<=_GLOBAL__N__)[0-9a-f]{8}(?=_)")
RESOURCE_FUNCTION = re.compile(r"^\s*Function\s+(\S+):\s*$")
RESOURCE_LINE = re.compile(r"^\s*(?:REG|STACK|SHARED|LOCAL|CONSTANT|TEXTURE|SURFACE|SAMPLER):")


def elf_sections(path):
    data = path.read_bytes()
    if data[:7] != b"\x7fELF\x02\x01\x01" or struct.unpack_from("<H", data, 18)[0] != 190:
        raise ValueError(f"expected a 64-bit CUDA cubin: {path.name}")
    table_offset = struct.unpack_from("<Q", data, 40)[0]
    entry_size, count, names_index = struct.unpack_from("<HHH", data, 58)
    if entry_size != 64 or not 0 < names_index < count or table_offset + entry_size * count > len(data):
        raise ValueError(f"invalid section table: {path.name}")
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, table_offset + i * entry_size) for i in range(count)]

    def contents(header):
        offset, size = header[4:6]
        if offset + size > len(data):
            raise ValueError(f"truncated section: {path.name}")
        return data[offset:offset + size]

    names = contents(headers[names_index])
    for header in headers:
        start = header[0]
        end = names.find(b"\0", start)
        if end < start:
            raise ValueError(f"invalid section name: {path.name}")
        name = names[start:end].decode("ascii")
        if name.startswith(".text."):
            yield SOURCE_ID.sub("FILEHASH", name.removeprefix(".text.")), contents(header)


def gpu_payload(cuobjdump, binary):
    sections = defaultdict(list)
    with tempfile.TemporaryDirectory(prefix="split-default-") as scratch:
        subprocess.run([str(cuobjdump), "--extract-elf", "all", str(binary)], cwd=scratch, check=True,
                       stdout=subprocess.PIPE, text=True)
        cubins = sorted(Path(scratch).glob("*.sm_75.cubin"))
        if not cubins:
            raise ValueError(f"no SM75 cubins extracted from {binary}")
        for cubin in cubins:
            for name, code in elf_sections(cubin):
                sections[name].append(f"{len(code)}:{hashlib.sha256(code).hexdigest()}")
        resources = defaultdict(list)
        function = None
        usage = subprocess.check_output([str(cuobjdump), "--dump-resource-usage", str(binary)], text=True)
        for line in usage.splitlines():
            if match := RESOURCE_FUNCTION.fullmatch(line):
                function = SOURCE_ID.sub("FILEHASH", match[1])
            elif function is not None and RESOURCE_LINE.match(line):
                resources[function].append(line.strip())
        if sections.keys() != resources.keys():
            raise ValueError(f"instruction and resource symbols differ for {binary}")
        return len(cubins), {k: sorted(v) for k, v in sections.items()}, {k: sorted(v) for k, v in resources.items()}


def differences(before, after):
    return {key: {"release": before.get(key), "candidate": after.get(key)}
            for key in sorted(before.keys() | after.keys()) if before.get(key) != after.get(key)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuobjdump", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--pr2", type=Path, required=True)
    parser.add_argument("--pr3", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    cuobjdump = args.cuobjdump.resolve()
    reference = gpu_payload(cuobjdump, args.release.resolve())
    report = {}
    for name in ("pr2", "pr3"):
        candidate = gpu_payload(cuobjdump, getattr(args, name).resolve())
        report[name] = {"cubins": [reference[0], candidate[0]],
                        "kernel_instances": [sum(map(len, obj[1].values())) for obj in (reference, candidate)],
                        "code_changes": differences(reference[1], candidate[1]),
                        "resource_changes": differences(reference[2], candidate[2])}
        print(name, {k: len(v) if isinstance(v, dict) else v for k, v in report[name].items()})
    args.result.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(any(item["code_changes"] or item["resource_changes"] for item in report.values()))


if __name__ == "__main__":
    raise SystemExit(main())
