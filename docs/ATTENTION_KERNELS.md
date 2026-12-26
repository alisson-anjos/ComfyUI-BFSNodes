# Attention kernels: speed and quality

TARA can run on several attention kernels. **You normally do not have to choose:** with `attention_backend = auto (fastest)` in redistribute mode, the node times the available kernels once on the first block, uses the best one, and shows the result in the *Kernel speed* panel.

> The timings and memory on this page need **TARA 0.8.1 or newer**, which downloads a temporal kernel about twice as fast as before. Restart ComfyUI after updating. If an older official kernel is installed in Comfy Kitchen, TARA uses the new one instead. Only the RTX 5090 (Linux) was tested on a real GPU; the builds for other cards passed the automatic checks only.

## Which kernels keep the full attention?

| Kernel | Attention | Needs |
|---|---|---|
| kitchen full | Full | Comfy Kitchen with the TARA temporal kernel |
| sage fused | Full | SageAttention and Triton |
| sage partitions | Full | SageAttention |
| flash partitions | Full | Nothing extra |
| spark-attn, sol-attn | **Approximate** (skips part of the attention) | Comfy Kitchen with the TARA temporal kernel, and a connected Model Sparse Attention node |

"Full" means that no part of the attention is skipped. Some full kernels use INT8 rounding, so two of them do not give identical pixels.

## Is sparse attention faster with TARA?

Only a little, and only on larger videos. Time for one attention block on an **RTX 5090**, 243 frames, spark-attn keeping 20 %:

| Video size | Tokens | sage fused | kitchen full | spark-attn | spark-attn vs kitchen full |
|---|---|---|---|---|---|
| 288 × 512 | 13.7k | 18.3 ms | **15.2 ms** | 18.2 ms | 19 % slower |
| 480 × 864 | 32k | 103.4 ms | 85.1 ms | **78.8 ms** | 7 % faster |
| 720 × 1280 | 67k | 461.7 ms | 377.0 ms | **345.3 ms** | 8 % faster |

These are synthetic attention inputs, and other GPUs can give a different order.

Total time for real 10 s videos on the same GPU (Pika turbo, 6 steps, context windows on, models already loaded):

| Video size | TARA 0.7.12 with spark-attn | TARA 0.8.1 `auto` |
|---|---|---|
| 512 × 288 | 71 to 73 s | 41 to 47 s |
| 864 × 480 | 262 s | 165 s |

With `use connected`, TARA 0.8.1 gives the same pixels as TARA 0.7.12 for the same seed. `auto` normally picks full attention, so the same seed gives a slightly different video.

Why the gain is small: TARA always computes the reference tokens in full, and with a motion video they are a large part of the sequence. There is not much left to skip.

**Quality cost.** Average error against an exact 64-bit calculation at 288 × 512, `reference_mass` 1.0 (lower is better):

| Kernel | Average error |
|---|---|
| sage fused | 0.0042 |
| kitchen full | 0.0045 |
| spark-attn | 0.0201 |

spark-attn is about 4 to 5 times less accurate. Attention error is not the same as visible damage, but it does give a different result for the same seed.

**Without TARA the comparison is different**: these numbers do not say anything about sparse attention in a normal workflow.

## What `auto` does

- It prefers full attention. A sparse kernel is used only when it is at least 20 % faster than the best full one.
- Among full kernels, a later one must be at least 5 % faster, so small timing changes do not change your result between runs.
- A kernel that cannot run is skipped, and the panel shows *not available on this system*. This is normal: for example, many PyTorch builds for Windows do not include FlashAttention. Hover over the text, or look for `auto kernel:` in the log, to see the exact reason.

The `sparse_attention` option changes this:

| Value | Meaning |
|---|---|
| `auto` | The rules above |
| `use connected` | Always use the connected sparse node |
| `off (dense)` | Never use it |

One sparse node is enough. If several are connected to the model, TARA uses the last one, ignores the others and says so in the log (BFSNodes 1.125.1 or newer; older versions stop with *Use only one Model Sparse Attention node*).

## Extra memory

Extra VRAM for one attention call:

| Video size | sage fused | kitchen full | spark-attn |
|---|---|---|---|
| 288 × 512 | 562 MB | 510 MB | 513 MB |
| 480 × 864 | 1316 MB | 1203 MB | 1210 MB |
| 720 × 1280 | 2757 MB | 2586 MB | 2600 MB |
