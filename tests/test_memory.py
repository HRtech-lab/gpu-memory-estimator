import json
import subprocess
import sys
import unittest
from array import array
from pathlib import Path

from gpu_memory import GIB, build_plan, parameter_bytes
from gpu_memory.__main__ import unique_keys

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def example(name):
    return json.loads((EXAMPLES / f"{name}.json").read_text())


class MemoryTests(unittest.TestCase):
    def test_explicit_cpu_tensor_payload(self):
        # Allocate the weights, bias, gradients and backward tensors independently.
        def allocate(count):
            return memoryview(array("f", [0.0]) * count)

        for batch in [1, 32, 127]:
            with self.subTest(batch=batch):
                buffers = [
                    allocate(128 * 64), allocate(64), allocate(128 * 64), allocate(64),
                    allocate(batch * 128), allocate(batch * 64), allocate(batch * 128),
                ]
                actual = sum(buf.nbytes for buf in buffers)
                result = build_plan(example("custom")).estimate(batch, GIB)
                self.assertEqual(result["peak_bytes"], actual)
                self.assertEqual(result["limiting_phases"], ["backward"])

    def test_frozen_encoder_and_adamw(self):
        plan = build_plan(example("jepa"))
        self.assertEqual(plan.resident["weights/target_encoder"], 172_000_000)
        self.assertEqual(plan.resident["gradients"], 196_000_000)
        self.assertEqual(plan.resident["fp32_master_weights"], 392_000_000)
        self.assertEqual(plan.resident["adamw_moments"], 784_000_000)
        self.assertEqual(sum(plan.resident.values()), 1_740_000_000)

    def test_odd_packing_and_partial_block(self):
        group = {"count": 65, "dtype": "int4", "block_size": 64}
        self.assertEqual(parameter_bytes(group), 33 + 4)
        self.assertEqual(parameter_bytes(dict(group, dtype="int8", scale_dtype="fp32")), 65 + 8)

    def test_decoder_capacity_boundary(self):
        plan = build_plan(example("decoder"))
        self.assertEqual(plan.phases["decode"].per_sample["kv_cache"], GIB)
        for capacity, limit in [(40, 34), (80, 74)]:
            result = plan.estimate(limit, capacity * GIB, 2 * GIB)
            self.assertTrue(result["fits"])
            self.assertEqual(result["max_batch"], limit)
            self.assertFalse(plan.estimate(limit + 1, capacity * GIB, 2 * GIB)["fits"])

    def test_changing_peak_and_exact_fit(self):
        plan = build_plan({
            "parameters": {"w": {"count": 1, "dtype": "fp32"}},
            "phases": {
                "prepare": {"temporary": {"shape": [10], "dtype": "fp16"}},
                "run": {"x": {"shape": ["batch", 2], "dtype": "fp16"}},
            },
        })
        self.assertEqual(plan.estimate(1, 44)["limiting_phases"], ["prepare"])
        self.assertEqual(plan.estimate(5, 44)["limiting_phases"], ["prepare", "run"])
        self.assertEqual(plan.estimate(1, 44)["max_batch"], 10)
        self.assertEqual(plan.estimate(10, 44)["headroom_bytes"], 0)
        self.assertEqual(plan.estimate(10, 44, 1)["max_batch"], 9)
        self.assertEqual(plan.estimate(1, 23)["max_batch"], 0)

    def test_fixed_only(self):
        config = example("decoder")
        config["phases"] = {"load": {}}
        plan = build_plan(config)
        self.assertIsNone(plan.estimate(1, 8 * GIB)["max_batch"])
        self.assertEqual(plan.estimate(1, GIB)["max_batch"], 0)

    def test_rejects_invalid_parameters(self):
        for group in [
            {"count": True, "dtype": "fp32"}, {"count": 0, "dtype": "fp16"},
            {"count": 1, "dtype": "int4", "trainable": True},
            {"count": 1, "dtype": "int8", "block_size": 0},
            {"count": 1, "dtype": "fp16", "block_size": 8},
            {"count": 1, "dtype": "fp8"}, {"count": 1, "dtype": "bf16", "typo": 1},
        ]:
            with self.subTest(group=group), self.assertRaises(ValueError):
                parameter_bytes(group)

    def test_rejects_invalid_dimensions(self):
        for shape in [[], [0], ["batch", "batch"], ["unknown"], [-1], [True]]:
            config = example("custom")
            config["phases"]["forward"]["inputs"]["shape"] = shape
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                build_plan(config)

    def test_rejects_duplicate_names(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            json.loads('{"w": 1, "w": 2}', object_pairs_hook=unique_keys)

    def test_cli_json(self):
        result = subprocess.run(
            [sys.executable, "-m", "gpu_memory", str(EXAMPLES / "decoder.json"),
             "--batch", "35", "--device", "a100-40", "--device", "81920MiB", "--json"],
            capture_output=True, text=True, check=True,
        )
        devices = json.loads(result.stdout)["devices"]
        self.assertFalse(devices["a100-40"]["fits"])
        self.assertTrue(devices["81920MiB"]["fits"])

    def test_cli_invalid_batch(self):
        result = subprocess.run(
            [sys.executable, "-m", "gpu_memory", str(EXAMPLES / "jepa.json"), "--batch", "0"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("batch must be", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
