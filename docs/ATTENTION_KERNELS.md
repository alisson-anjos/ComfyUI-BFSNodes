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

## Temporal pruning for long clips (spark-attn)

> **Experimental.** The end-to-end numbers come from a few clips on one RTX 5090. Three of them are 10 s long: one calm scene and two with fast motion. The kernel that TARA downloads automatically includes pruning since v0.8.6.

With standard `spark-attn`, the target tokens are grouped globally across the whole video (`sol_key_order`), so every 64-query tile mixes queries from many different timestamps. Because of that, almost every motion-reference frame `<Video 1>` can still be relevant to at least one query in the tile, forcing the exact loop to walk through nearly all `<Video 1>` blocks on every query tile.

The optional **`temporal_pruning`** setting (off by default, under advanced options on **TARA-H3 Temporal Alignment**) removes that bottleneck in two steps:

1. **Local temporal chunked key grouping** (`4096` or `2048` tokens per chunk): keeps Spark-Attn's 64-token feature clustering *inside* contiguous local time windows instead of across the whole video, so each 64-query tile stays tightly localized in time without mixing distant background and small faces/signs like naive raster order does.
2. **Far-field `<Video 1>` summary folding** (`PRUNE`-gated CUDA path in `comfy-kitchen`): each CTA computes its exact active frame range `[qf_min, qf_max]` and skips pure-far `<Video 1>` blocks (where the temporal penalty is already capped at `-max_penalty`) in both the exact attention loop and the `redistribute` `preserve_mass` pre-pass, folding them once through their deduplicated summary keys instead (preserving the temporal mass balance).

### Safety and automatic skip

- Default is **`off`**: zero change to existing workflows or output pixels.
- Automatically skips and runs the unchanged standard kernel when:
  - the clip has fewer than **24 latent frames**,
  - target tokens after the sink prefix are `<= chunk_tokens * 4`,
  - `strength == 0` or `max_penalty == 0`,
  - per-key biases are active (e.g. Reference Attention Binding or Token Weight Editor), or
  - the loaded `comfy-kitchen` temporal kernel does not report pruning support (and no local sidecar binary is present).
- When pruning is on and can run, TARA uses `spark-attn` directly, also with `sparse_attention = auto`: the kernels are not measured. When it cannot run, `auto` chooses as usual. `off (dense)` always wins.
- When pruning is on but cannot run, the console prints `temporal pruning NOT used:` with the reason; when it runs, it prints `temporal pruning ACTIVE`.
- All 9 compatibility modes verified against the production `6eba2cd` SM120 kernel (`max_abs=0.0` whenever pruning is off, `key_bias != None`, `dense`, `sol`, `kitchen full`, `sink_q=(0,8)`, `strength=0`, or `cap=0`).

### Measured speedup (RTX 5090, Linux SM120)

Standalone attention kernel (`H=56, D=128, bf16`, `redistribute`, `cap=10.0`, median per block and `×50` blocks per step) compared directly against the production `6eba2cd` kernel:

| Clip | `keep` | `6eba2cd` (prod) | `PRN 4096` | `PRN 2048` | Speedup (`4096` / `2048`) |
|---|---:|---:|---:|---:|---:|
| 5 s (37 f, 55.8k rows) | 20 % | 123.10 ms (6.16 s) | 80.75 ms (4.04 s) | 77.63 ms (3.88 s) | **1.53× / 1.59×** |
| 10 s (72 f, 108.2k rows) | 20 % | 449.88 ms (22.49 s) | 238.47 ms (11.92 s) | 232.87 ms (11.64 s) | **1.89× / 1.93×** |
| 14.4 s (102 f, 153.0k rows) | 20 % | 902.54 ms (45.13 s) | 443.75 ms (22.19 s) | 432.89 ms (21.64 s) | **2.03× / 2.09×** |
| 5 s (37 f, 55.8k rows) | 5 % | 104.77 ms (5.24 s) | 57.97 ms (2.90 s) | 55.37 ms (2.77 s) | **1.81× / 1.89×** |
| 10 s (72 f, 108.2k rows) | 5 % | 370.03 ms (18.50 s) | 150.17 ms (7.51 s) | 144.15 ms (7.21 s) | **2.46× / 2.57×** |
| 14.4 s (102 f, 153.0k rows) | 5 % | 738.48 ms (36.92 s) | 264.83 ms (13.24 s) | 254.65 ms (12.73 s) | **2.79× / 2.90×** |

Real end-to-end ComfyUI runs (`sparse_attention = use connected`, `keep_percent = 20 %`, `auto (balanced 4096)` vs production `6eba2cd`, steady step time):

| Video | `6eba2cd` (prod) | `temporal_pruning` | Speedup | Visual / Pixel check |
|---|---:|---:|---:|---|
| 10 s (243 f, 1472 × 832) | 32.72 s/it | **22.39 s/it** | **1.46×** | No visible loss in the frames we compared, one calm scene (`MAE=12.31`, `PSNR=21.76 dB`) |
| Fast drift, moving camera, 10 s (243 f, 832 × 1472) | 33.5 s/it | **23 s/it** | **~1.45×** | Motion, plate, badge and smoke match; the pruned video has a small sticker and text on the car windows that the other one does not. With a second seed they did not appear, but the pruned car kept the rear wing of the source car and the image was softer |
| Fast shuffle dance, 10 s (243 f, 832 × 1472) | 34 s/it | **23 s/it** | **~1.5×** | Feet, hands and face match in consecutive frames; slightly softer image |
| 5 s (124 f, 1472 × 832) | 10.97 s/it | 8.89–8.91 s/it\* | **~1.23×\*** | Not compared in motion (`MAE=6.17`, `PSNR=26.93 dB`) |
| Dance (39 f, 1536 × 864) | 2.64 s/it | 2.65 s/it | 1.00× | **Bit-exact auto-skip** (`MAE=0.00/255`, `max_diff=0.0`) |

*\*Clean steady steps 3 and 5 were 8.89 s and 8.91 s; step 4 hit a transient 35.7 s host stall (median 11.08 s).*

The two fast-motion rows compare pruning off and on with the same kernel and seed. Their whole runs, with loading and decoding, gain less than the steps: the drift scene went from 234 s to 191 s (about 1.2×).

### Quality and hardware notes

- Use **`keep_percent >= 20 %`** for clean quality; very aggressive `keep_percent` (e.g. 5 %) introduces sparse-routing artifacts in both baseline and pruned spark-attn.
- Pixel differences on pruned runs (`PSNR ~22–27 dB`) mean that the result is a different video, not the same pixels. In the 10 s scene, 1:1 crops at three moments showed similar detail on faces, hair and clothing. That is not a general quality guarantee.
- With pruning active against an exact FP32 dense reference on localized-patch inputs: `cos = 0.999940` overall and `0.999700` on patches.
- Available in **TARA 0.8.6+** via the pinned `comfy-kitchen` temporal kernel (`temporal-native-8e98183`, Linux sm80–sm120 and Windows sm86/89/120; runtime-tested on **RTX 5090 Linux SM120**, other architectures passed CI ABI checks); without a pruning-capable kernel, TARA runs standard `spark-attn` and says so in the console.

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
