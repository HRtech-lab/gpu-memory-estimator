# GPU Memory Estimator

Estimate peak tensor memory and the largest microbatch that fits a single GPU.
Compare a decoder's prompt processing and token generation, budget for a frozen
JEPA target encoder, or describe your own model in JSON. The CLI runs on a CPU
with Python 3.10+ and the standard library.

## Quick start

Run from the project directory.

```sh
python -m gpu_memory examples/decoder.json --batch 35
python -m gpu_memory examples/jepa.json --batch 128 --device a100-40
python -m gpu_memory examples/custom.json --batch 32 --device 1MiB --reserve-mib 0
```

The decoder example models seven billion packed 4-bit weights and a growing
BF16 key-value cache. At batch 35 the estimated peak is **38.468 GiB** during
token generation. With a 2 GiB reserve, the 40 GiB budget falls short by
0.468 GiB. Reducing the batch by one makes the plan fit.

| Nominal budget | Peak at batch 35 | Headroom after reserve | Maximum batch |
| --- | ---: | ---: | ---: |
| A100 40 GiB | 38.468 GiB | −0.468 GiB | 34 |
| A100 80 GiB | 38.468 GiB | 39.532 GiB | 74 |
| H100 80 GiB | 38.468 GiB | 39.532 GiB | 74 |

The presets compare capacity only. For a particular device, use the available
memory in MiB and reserve additional space for unmodelled allocations.
The default reserve is 2048 MiB. Repeat `--device` to compare budgets.

```sh
python -m gpu_memory examples/decoder.json --batch 35 --device 39500MiB --device 79800MiB --reserve-mib 3072 --json
```

JSON output includes exact byte counts per tensor, headroom, a `fits` flag,
peak phases and the batch limit for each phase. A valid over-budget plan
exits successfully so scripts can inspect the result. Malformed input exits
with code 2. To install the `gpu-memory` command, run `python -m pip install .`.

## Adapt a plan

Start from [the custom linear layer](examples/custom.json). In this example
a 128 by 64 weight matrix and 64 biases give 8,256 parameters. Each row
of the microbatch needs 128 input values, 64 output gradients and 128 input
gradients during backward. Count each live storage allocation once per phase.

| Field | Meaning |
| --- | --- |
| `parameters` | Named groups with a scalar `count`, a `dtype` and optional `trainable` flag. Groups default to frozen. Count tied weights once. |
| `optimizer` | `none` for inference, `sgd` without momentum, or `adamw` with two FP32 moments per trainable scalar. |
| `master_weights` | Set to true for an extra FP32 copy of trainable FP16 or BF16 weights. |
| `dimensions` | Optional names for positive integer dimensions used in shapes. |
| `phases` | Named sets of simultaneously live tensors. Each tensor has a `shape`, a `dtype` and optionally a positive integer `copies` count. |

Use `fp32`, `fp16`, `bf16` or `int8` for tensor storage. Masks may use
`bool` at one byte per element. Frozen weights also accept `int4`, rounded up
to whole bytes per group. For quantised weights, `block_size` adds one scale per
block including the final partial block. The default `scale_dtype` is `fp16`.
Account separately for zero points, padding or extra dequantisation buffers.

A shape can include `"batch"` once. For each phase, the planner adds the
resident bytes R, fixed workspace F and per-sample bytes S times the batch B.
The estimated peak is the largest of these phase totals. For a usable budget U,
each phase with S > 0 permits at most `floor((U - R - F) / S)` samples. The
smallest limit governs, even if a different phase peaks at the requested batch.
A limit of zero means no positive batch fits. A null limit means all costs
are fixed and within budget.

## Model assumptions

[Decoder inference](examples/decoder.json) uses 32 layers, eight key-value
heads and 128 elements per head. Keys and values for 8,192 tokens take
`2 × 32 × 8 × 128 × 8192 × 2` bytes per sample, exactly 1 GiB. The example
assumes a growing cache, four hidden buffers during prefill, a 512 MiB
prefill workspace and last-token logits during decoding. Adjust the cache
shape for a preallocated cache and add attention scores if materialised.

[JEPA training](examples/jepa.json) counts 98 million trainable parameters
and a separate frozen 86 million parameter target encoder. Gradients match
the trainable weights' dtype. The example budgets 1,740,000,000 resident
bytes including master weights and moments. It assumes the target branch
runs first. Saved activation counts are illustrative and should be adjusted
for the implementation and checkpointing policy.

The estimates depend on the supplied tensor lifetimes. The model assumes
training state stays resident throughout the step. Device runtime overhead,
allocator fragmentation, other processes, communication and kernel workspaces
require explicit allowances. Use a measured peak on the target hardware
to calibrate the plan. Multi-device sharding and automatic graph tracing
are outside the model.

## Validation

```sh
python -m unittest discover -s tests -v
```

The tests compare the custom layer against independently allocated CPU
buffers at three batch sizes. At batch 32 their payload totals 107,008 bytes
(104.5 KiB). Other tests cover changing peak phases, exact capacity boundaries,
partial quantisation blocks, frozen groups, malformed plans and CLI output.
The example results are analytical estimates. GPU peak memory was unmeasured.

## Background

[Model training memory](https://huggingface.co/docs/transformers/v4.57.0/en/model_memory_anatomy) ·
[Key-value cache sizing](https://huggingface.co/blog/kv-cache-quantization) ·
[A100 specifications](https://www.nvidia.com/en-gb/data-center/a100/) ·
[H100 specifications](https://www.nvidia.com/en-gb/data-center/h100/)
