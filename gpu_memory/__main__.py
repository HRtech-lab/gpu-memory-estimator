"""Estimate peak GPU memory and maximum batch size from a JSON tensor plan."""

import argparse
import json
from pathlib import Path

from . import GIB, MIB, build_plan

# Nominal planning budgets in GiB. Use the device's measured capacity when known.
PRESETS = {"a100-40": 40, "a100-80": 80, "h100-80": 80}


def unique_keys(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f"duplicate key {key!r}")
        values[key] = value
    return values


def read_device(name):
    if name in PRESETS:
        return PRESETS[name] * GIB
    if name.endswith("MiB") and name[:-3].isascii() and name[:-3].isdigit():
        return int(name[:-3]) * MIB
    raise ValueError(f"invalid device {name!r}, use a preset or an integer like 24576MiB")


def describe(report):
    largest = max(report["phase_peak_bytes"].values())
    scale, unit = (GIB, "GiB") if largest >= GIB else (MIB, "MiB")
    if largest < MIB:
        scale, unit = 1024, "KiB"
    print(f"Batch {report['batch']} | memory in {unit} | reserve {report['reserve_bytes'] / scale:.3f}")
    print("\nResident tensors")
    for name, size in report["resident_bytes"].items():
        print(f"  {name:<32} {size / scale:9.3f}")
    print("\nPhase totals including resident tensors")
    for name, size in report["phase_peak_bytes"].items():
        print(f"  {name:<32} {size / scale:9.3f}")
    print(f"\n{'Device':<16} {'Peak':>9} {'Headroom':>10} {'Max batch':>12} {'Fits':>6}")
    for device, data in report["devices"].items():
        limit = data["max_batch"]
        limit_text = str(limit) if limit is not None else "unbounded"
        fits = "yes" if data["fits"] else "no"
        print(f"{device:<16} {data['peak_bytes'] / scale:9.3f} "
              f"{data['headroom_bytes'] / scale:10.3f} {limit_text:>12} {fits:>6}")
    print("\nEstimates depend on the listed tensors and reserve. Verify on the target GPU.")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gpu-memory", description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--batch", type=int, default=1, help="microbatch size (default 1)")
    parser.add_argument("--reserve-mib", type=int, default=2048, help="headroom per GPU (default 2048)")
    parser.add_argument("--device", action="append",
                        help="a100-40, a100-80, h100-80 or e.g. 24576MiB. Repeat to compare.")
    parser.add_argument("--json", action="store_true", help="write exact byte counts to stdout")
    args = parser.parse_args(argv)
    try:
        plan = build_plan(json.loads(args.plan.read_text(encoding="utf-8"),
                                     object_pairs_hook=unique_keys))
        reserve = args.reserve_mib * MIB
        devices = {
            device: plan.estimate(args.batch, read_device(device), reserve)
            for device in args.device or PRESETS
        }
    except (OSError, ValueError) as error:
        parser.error(str(error))
    report = {
        "batch": args.batch,
        "reserve_bytes": reserve,
        "resident_bytes": plan.resident,
        "phases": {
            name: {"fixed_bytes": phase.fixed, "bytes_per_sample": phase.per_sample}
            for name, phase in plan.phases.items()
        },
        "phase_peak_bytes": next(iter(devices.values()))["phase_peak_bytes"],
        "devices": devices,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        describe(report)


if __name__ == "__main__":
    main()
