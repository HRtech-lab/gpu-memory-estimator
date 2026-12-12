"""Single-device memory budgets for explicit tensor lifetimes."""

from dataclasses import dataclass
from math import prod

GIB = 1 << 30
MIB = 1 << 20
BITS = {"fp32": 32, "fp16": 16, "bf16": 16, "int8": 8, "int4": 4, "bool": 8}


def fields(obj, required, optional=()):
    if not isinstance(obj, dict):
        raise ValueError("expected an object")
    missing = set(required) - obj.keys()
    extra = obj.keys() - set(required) - set(optional)
    if missing:
        raise ValueError(f"missing fields: {', '.join(sorted(missing))}")
    if extra:
        raise ValueError(f"unknown fields: {', '.join(sorted(extra))}")


def integer(value, label, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def named(obj, label):
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f"{label} must be a non-empty object")
    if any(not isinstance(key, str) or not key.strip() for key in obj):
        raise ValueError(f"empty name in {label}")
    return obj.items()


def width(dtype):
    if not isinstance(dtype, str) or dtype not in BITS:
        raise ValueError(f"unsupported dtype {dtype!r}")
    return BITS[dtype]


def parameter_bytes(group):
    """Count a packed group, including one optional scale per quantisation block."""
    fields(group, ("count", "dtype"), ("trainable", "block_size", "scale_dtype"))
    count = integer(group["count"], "count")
    dtype = group["dtype"]
    bits = width(dtype)
    if dtype == "bool":
        raise ValueError("boolean masks belong in tensor phases")
    trainable = group.get("trainable", False)
    if type(trainable) is not bool:
        raise ValueError("trainable must be a boolean")
    if trainable and bits < 16:
        raise ValueError("use a separate floating-point group for trainable parameters")
    size = (count * bits + 7) // 8
    if "block_size" in group or "scale_dtype" in group:
        if dtype not in ("int4", "int8") or "block_size" not in group:
            raise ValueError("scales require integer weights and a block_size")
        block = integer(group["block_size"], "block_size")
        scale_bits = width(group.get("scale_dtype", "fp16"))
        if scale_bits < 16:
            raise ValueError("scales must use a floating-point dtype")
        size += ((count + block - 1) // block) * (scale_bits // 8)
    return size


@dataclass(frozen=True)
class Phase:
    fixed: dict[str, int]
    per_sample: dict[str, int]

    def total(self, batch):
        return sum(self.fixed.values()) + batch * sum(self.per_sample.values())

    def limit(self, available):
        remaining = available - sum(self.fixed.values())
        if remaining < 0:
            return 0
        slope = sum(self.per_sample.values())
        return remaining // slope if slope else None


def parse_phase(config, dimensions):
    if not isinstance(config, dict):
        raise ValueError("each phase must map names to live tensors")
    fixed, per_sample = {}, {}
    for label, tensor in config.items():
        if not label.strip():
            raise ValueError("tensor names must be non-empty")
        fields(tensor, ("shape", "dtype"), ("copies",))
        shape = tensor["shape"]
        if not isinstance(shape, list) or not shape:
            raise ValueError(f"{label} requires a non-empty shape")
        if shape.count("batch") > 1:
            raise ValueError(f"{label} must be at most linear in batch size")
        sizes = []
        for axis in shape:
            if axis == "batch":
                continue
            if isinstance(axis, str):
                if axis not in dimensions:
                    raise ValueError(f"unknown dimension {axis!r}")
                axis = dimensions[axis]
            sizes.append(integer(axis, f"{label} dimension"))
        bits = width(tensor["dtype"])
        if bits < 8:
            raise ValueError("packed int4 is supported for weights only")
        copies = integer(tensor.get("copies", 1), "copies")
        destination = per_sample if "batch" in shape else fixed
        destination[label] = prod(sizes) * copies * (bits // 8)
    return Phase(fixed, per_sample)


@dataclass(frozen=True)
class Plan:
    resident: dict[str, int]
    phases: dict[str, Phase]

    def estimate(self, batch, capacity, reserve=0):
        integer(batch, "batch")
        integer(capacity, "capacity")
        integer(reserve, "reserve", 0)
        resident = sum(self.resident.values())
        peaks = {name: resident + phase.total(batch) for name, phase in self.phases.items()}
        peak = max(peaks.values())
        available = capacity - reserve - resident
        limits = {name: phase.limit(available) for name, phase in self.phases.items()}
        largest = min((x for x in limits.values() if x is not None), default=None)
        return {
            "capacity_bytes": capacity,
            "reserve_bytes": reserve,
            "phase_peak_bytes": peaks,
            "limiting_phases": [name for name, value in peaks.items() if value == peak],
            "peak_bytes": peak,
            "headroom_bytes": capacity - reserve - peak,
            "fits": peak + reserve <= capacity,
            "max_batch": largest,
            "phase_batch_limits": limits,
        }


def build_plan(config):
    fields(config, ("parameters", "phases"), ("dimensions", "optimizer", "master_weights"))
    optimizer = config.get("optimizer", "none")
    if optimizer not in ("none", "sgd", "adamw"):
        raise ValueError("optimizer must be none, sgd or adamw")
    master = config.get("master_weights", False)
    if type(master) is not bool:
        raise ValueError("master_weights must be a boolean")
    dimensions = config.get("dimensions", {})
    if not isinstance(dimensions, dict) or "batch" in dimensions:
        raise ValueError("dimensions must be an object with batch reserved")
    for name, size in dimensions.items():
        integer(size, name)

    resident = {}
    trainable = 0
    gradients = 0
    masters = 0
    for name, group in named(config["parameters"], "parameters"):
        size = parameter_bytes(group)
        resident[f"weights/{name}"] = size
        if group.get("trainable"):
            trainable += group["count"]
            gradients += size
            if master and group["dtype"] != "fp32":
                masters += 4 * group["count"]
    if (optimizer != "none") != bool(trainable):
        raise ValueError("training needs both a trainable group and an optimizer")
    if master and not masters:
        raise ValueError("master_weights requires trainable fp16 or bf16 weights")
    if trainable:
        resident["gradients"] = gradients
    if masters:
        resident["fp32_master_weights"] = masters
    if optimizer == "adamw":
        resident["adamw_moments"] = 8 * trainable
    phases = {
        name: parse_phase(phase, dimensions)
        for name, phase in named(config["phases"], "phases")
    }
    return Plan(resident, phases)
