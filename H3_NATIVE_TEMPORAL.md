> **Development history.** This page records the first experimental versions (1.115.x). Its timings, defaults and limitations are no longer current. For today's behaviour see [TARA parameters](TARA_PARAMETERS.md) and [ATTENTION_KERNELS.md](docs/ATTENTION_KERNELS.md).

> **Experimental:** TARA - Native Temporal Alignment is opt-in. The Planner default remains aligned guide (Add Guide). Existing saved workflows keep their chosen mode.

# Experimental H3 native temporal alignment

Matches ai-toolkit branch [`feat/h3-native-temporal-motion`](https://github.com/alisson-anjos/ai-toolkit/tree/feat/h3-native-temporal-motion), implementation `native_temporal_v1` (commit e0ecf3a). This mode retains a native video reference, aligns its temporal RoPE coordinates with the target, and softly penalizes target queries attending to distant guide times. It preserves native image-reference coordinates and native spatial geometry. It does not add learned weights or load a LoRA.

Existing Add Guide motion-transfer LoRAs were trained under a different conditioning contract, but the step-10500 example below shows useful transfer to this native temporal mode. This is an experimental observation, not a guarantee for every LoRA. CPU math/routing tests alone do not validate video quality.

## Any LoRA: `reference_mode = redistribute` (1.124.0)

The default mode aligns the generated video with `<Video N>` for the base model and any LoRA, without a TARA-trained LoRA. The reference keeps its native RoPE positions. The temporal bias decides where inside the reference the attention goes, while the reference keeps its native share of the attention. Use `content (TARA LoRA)` with a LoRA trained with TARA. Explanation with illustrations and measurements: [TARA_REDISTRIBUTE.md](https://github.com/alisson-anjos/TARA-H3/blob/main/docs/TARA_REDISTRIBUTE.md).
Example: [examples/h3_tara_redistribute_any_lora.comfy.json](examples/h3_tara_redistribute_any_lora.comfy.json) (Ref2VA + turbo LoRA + any `<Video 1>` LoRA). The other `h3_tara_*` examples use the TARA LoRA and set `content (TARA LoRA)` explicitly.

## Video comparison: an Add Guide-trained LoRA with native temporal alignment

[**Play the synchronized side-by-side video**](https://github.com/alisson-anjos/ComfyUI-BFSNodes/raw/refs/heads/feat/h3-native-temporal/docs/media/h3_native_temporal_comparison.mp4)

All six columns play together in one 15-second video, starting at the beginning of each supplied export. From left to right:

1. Original guide.
2. Step-10500 motion-transfer LoRA + native temporal alignment, with guide scale **1.0**.
3. The same step-10500 LoRA + native temporal alignment, with guide scale **0.5**.
4. The same step-10500 LoRA + guide latents / Add Guide.
5. The same step-10500 LoRA + native reference, without the temporal patch.
6. Base model + native reference, without a LoRA or temporal patch.

The temporal columns are labeled **NEW**. The footer includes the character and setting reference thumbnails extracted from the supplied exports. The user confirmed that all supplied runs used the **same seed**. At guide scale 0.5, character appearance remains consistent in the reviewed samples, but some source poses are reproduced less closely than at 1.0 (for example, the raised-arm gesture around 3.7 seconds). Other generation settings were not fully captured in the exports.

**Apparently, a LoRA trained with guide latents can also work with this new native temporal method.** In this example, the step-10500 Add Guide-trained LoRA follows the source poses and camera framing with the temporal patch, while maintaining the reference dog's white T-shirt and jeans through the sampled beginning, middle and end. Its Add Guide result also follows the performance. Native reference without the temporal patch preserves the character more successfully with this LoRA than without it, but reproduces the choreography less closely. The base native-reference result loses the reference T-shirt.

A plausible explanation is that the LoRA's learned appearance and motion-transfer behavior can be reused through shared model weights, while the runtime patch supplies temporal correspondence through native reference attention. This example does not isolate that mechanism experimentally or establish universal compatibility. The temporal mode still uses native video-reference latents; it does **not** inject Add Guide latents.

**The reported identity drift concerns the separate, fresh native-temporal LoRA at step 750, not the step-10500 LoRA shown here.** The 750 checkpoint is not included in this comparison. Comparing those checkpoints would also compare different training histories and training durations.

The requested background replacement is partial: source architecture and layout remain mixed with the new street reference. The seed is confirmed equal by the user, but these supplied exports do not include complete prompt and configuration metadata, so this is a qualitative demonstration rather than a controlled benchmark. Pixel difference and PSNR against the guide cannot rank replacement quality when character and background changes are intentional. The 30 fps comparison export does not establish the model's generation frame rate.

## Standalone native workflow

1. Load the native MiniMax H3 base and the native-temporal LoRA.
2. Pass the guide as `<Video 1>` to **MiniMax H3 Reference to Video**, alongside any number of identity reference pictures supported by that native node. Picture and video numbering are independent.
3. Place **BFS MiniMax H3 Native Temporal Alignment (Experimental)** on the MODEL path, after LoRA loading. Route its MODEL output to your guider/sampler. Keep Reference to Video's positive and AV latent outputs connected normally.
4. Select `motion_video_index = 1` (or the actual `<Video N>` supplying motion).
5. Use the same 24 fps frame window for guide and output. H3 may trim frame counts to its supported cadence; use a matching valid count such as 107.

Do not add Add Guide, first-frame guides, VSA, SLA, or unknown attention/block replacements. Model Sparse Attention with sol-attn is experimentally supported from 1.115.14; see its limitations below. The official Model Attention Backend node is supported from 1.115.13; see the Kitchen section below. The node raises a clear error for incompatible layouts and temporal lengths instead of silently stretching motion. Source video audio is supported by native packing but is not temporally biased by this patch. For CFG paths, every conditioning branch evaluated by the patched model must retain the native motion reference; an empty negative branch without references cannot provide its timeline. Training preview uses CFG 1.

## Planner

In **BFS Shot H3 Conditioning** (Advanced or Simple), choose:

```text
guide_mode = native temporal alignment (experimental)
```

Connect MODEL from your LoRA loader to the conditioning node, then connect the conditioning node's MODEL output to the guider. Advanced keeps its existing output order. Simple appends MODEL after positive/latent/prompt; old links keep their indices. Reload older nodes or recreate them if the new socket does not appear.

The shot is encoded as native `<Video 1>`, with identity pictures unchanged. The patch is applied separately to the returned model for each shot, and the current shot's packed temporal grid is used at sampling. Use 24 fps, first_frame none, mask_guide off and continuity off. Full-frame or ordinary native generation masks may still be used; masks do not create a temporal guide. Colored source overlays are retained if enabled, but color/mesh datasets have not yet been validated with this fresh experiment.

The Planner option uses the training defaults. To tune the policy manually, instead choose the ordinary `native reference video (Video 1)` conditioning mode and place the standalone node on the model path. Never install both patches on the same model path.

## Exact policy

Only target-video query to selected-motion-video key edges receive:

```text
score -= min(strength * (max(abs(t_target - t_guide) - window_seconds, 0) / falloff_seconds)^2, max_penalty)
```

Defaults: strength 2.0, window 0.20 s, falloff 0.25 s, maximum penalty 6.0. Set strength 0 to test temporal RoPE alignment alone. Bypass the node to test fully native baseline. Text, image references, target self-attention, reference audio, and token-refiner attention retain their normal behavior.

As of 1.115.11 the default backend is **flash partitions (no compile)**: it uses native CUDA FlashAttention with log-sum-exp outputs, positive partition merging and bounded frame chunks. No dense S×S bias tensor or torch.compile is used in this backend. CUDA FP16/BF16 and PyTorch's native FlashAttention-with-LSE primitive are required. The original compiled FlexAttention remains selectable for comparison. Start with model compilation/malloc graph optimizations disabled until validated on your local ComfyUI build.

Runtime confirmation:

```text
[BFS H3 native temporal] native_temporal_v1: <Video 1>, ... motion rows; temporal RoPE aligned; soft window=0.2s strength=2.0 cap=6.0; images remain native; Add Guide OFF
```

This log confirms the patch ran, not that visual motion or identity quality is correct.

## Validation

Tests compare an audited native ComfyUI layout with positions exported by the actual training implementation, including image references and reference audio. They verify original conditioning/layout immutability, temporal-length rejection, attention score math/output shapes, token-refiner fallback, per-model routing and incompatible patches. Planner tests verify native-video conditioning and returned MODEL routing. The user has since reported completed RTX 5090 model evaluations; the timings and limitations are documented in the illustrated explanation. Full visual-quality validation remains incomplete. The active training process is not restarted or modified by this source change.


## Performance changes in 1.115.11

See the [illustrated Flash Partitions explanation](docs/H3_FLASH_PARTITIONS.md) for attention scope, derivation, log-sum-exp merging, measurements and limitations.

The temporal rule and RoPE policy are unchanged. For motion keys, the modified softmax weight is decomposed exactly as `exp(-cap) + (exp(-penalty) - exp(-cap))`. The first term is ordinary attention over all motion keys. The positive correction is zero for distant times and can be computed with short per-frame batches. Non-motion keys keep weight one. All partitions are recombined with their log-sum-exp normalizers. This is not a hard temporal window or sparse approximation. BF16 partition merging has normal floating-point rounding differences; the small CUDA comparison against SDPA measured relative output error 0.00452.

A synthetic long-sequence benchmark on RTX PRO 6000 Blackwell / PyTorch 2.12.0+cu130, 107126 tokens, 8 heads, head dimension 128 measured approximately 0.628 s for original FlexAttention, 0.422 s for Flash partitions and 0.327 s for unmodified native FlashAttention. Training was running concurrently, so these are indicative isolated-kernel timings, not whole-model inference results or RTX 5090 speed guarantees. Small sequences have additional partition-launch overhead and can favor FlexAttention. No full-model GPU generation is claimed here.

Standalone node: `attention_backend` selects the implementation. Planner conditioning: `native_temporal_backend` selects it. Neither setting loads a LoRA or changes its weights. Defaults select Flash partitions; choose `flex (original)` for an A/B comparison.

Planner `native_guide_scale` defaults to 1.0 for compatibility. Try 0.5 on VRAM-constrained GPUs: it reduces only the motion-reference spatial dimensions (about four times fewer guide tokens), keeping all timestamps/frames, output dimensions and identity images unchanged. This changes the visual detail supplied by the guide and must be evaluated for quality. In standalone workflows resize only the motion video before Reference to Video to get the same effect.

The console logs the first attention's input shape and completion time and the first two full model evaluation times. If attention is fast but a full model evaluation remains slow, investigate model loading/offload and the remaining blocks rather than assuming compilation. These timings synchronize CUDA at those diagnostic points only. The active training code and its backend are unchanged.

## Understanding the temporal controls

[Animated explanation and interactive sliders for free window, falloff, strength and cap](TARA_PARAMETERS.md). These tune temporal preference, not LoRA strength or identity-reference strength.

## Kernel downloads

**Recommended:** update BFSNodes **main, 1.115.22+**, restart ComfyUI, select Kitchen/sol-attn for TARA and let the node download the matching library **and Python API**. A standalone binary file is not the complete extension. The driver must support **CUDA 13**; PyTorch itself may use CUDA 12.x.

[All binaries, build manifest and checksums](https://github.com/alisson-anjos/comfy-kitchen/releases/tag/temporal-native-0413d43878606425a84aa400f1e5da50ed9dcdad). Direct downloads:

| Architecture | Example GPUs | Linux x86_64 | Windows x86_64 |
| --- | --- | --- | --- |
| SM80 | A100 | [libck_temporal_sm80.so](https://github.com/alisson-anjos/comfy-kitchen/releases/download/temporal-native-0413d43878606425a84aa400f1e5da50ed9dcdad/libck_temporal_sm80.so) | Not published |
| SM86 | RTX 30 / A6000 | [libck_temporal_sm86.so](https://github.com/alisson-anjos/comfy-kitchen/releases/download/temporal-native-0413d43878606425a84aa400f1e5da50ed9dcdad/libck_temporal_sm86.so) | [libck_temporal_sm86.dll](https://github.com/alisson-anjos/comfy-kitchen/releases/download/temporal-native-0413d43878606425a84aa400f1e5da50ed9dcdad/libck_temporal_sm86.dll) |
| SM89 | RTX 40 / 4090 / RTX 6000 Ada | [libck_temporal_sm89.so](https://github.com/alisson-anjos/comfy-kitchen/releases/download/temporal-native-0413d43878606425a84aa400f1e5da50ed9dcdad/libck_temporal_sm89.so) | [libck_temporal_sm89.dll](https://github.com/alisson-anjos/comfy-kitchen/releases/download/temporal-native-0413d43878606425a84aa400f1e5da50ed9dcdad/libck_temporal_sm89.dll) |
| SM90 | H100 | [libck_temporal_sm90.so](https://github.com/alisson-anjos/comfy-kitchen/releases/download/temporal-native-0413d43878606425a84aa400f1e5da50ed9dcdad/libck_temporal_sm90.so) | Not published |
| SM100 | B200 | [libck_temporal_sm100.so](https://github.com/alisson-anjos/comfy-kitchen/releases/download/temporal-native-0413d43878606425a84aa400f1e5da50ed9dcdad/libck_temporal_sm100.so) | Not published |
| SM120 | RTX 50 / 5090 / RTX PRO 6000 Blackwell | [libck_temporal_sm120.so](https://github.com/alisson-anjos/comfy-kitchen/releases/download/temporal-native-0413d43878606425a84aa400f1e5da50ed9dcdad/libck_temporal_sm120.so) | [libck_temporal_sm120.dll](https://github.com/alisson-anjos/comfy-kitchen/releases/download/temporal-native-0413d43878606425a84aa400f1e5da50ed9dcdad/libck_temporal_sm120.dll) |

Confirm the fused path in the sampling log: **`Kitchen ONE-PASS dense kernel ACTIVE`** or **`Kitchen ONE-PASS sol kernel ACTIVE`**. A successful render without this message does not confirm the fused kernel ran; the slower compatibility path may have been used. These published files passed compilation/ABI checks, not GPU workflow validation on every listed card. The separate Flash Partitions backend does not require this extension.

For manual Linux or Windows installation, follow the [step-by-step manual guide](https://github.com/alisson-anjos/comfy-kitchen/blob/feat/h3-native-temporal/MANUAL_TEMPORAL_INSTALL.md). It also explains the native H3 integration required when not using BFS. Verify downloads against SHA256SUMS in the release and never rename a different architecture's binary to make it appear compatible.

## One-pass native Kitchen kernels (1.115.16)

**From 1.115.22, BFS selects a pinned one-pass extension automatically for Linux x86_64 SM80/86/89/90/100/120 and Windows x86_64 SM86/89/120, with a driver supporting CUDA 13.** It downloads a fixed release into ComfyUI’s user cache, verifies embedded SHA256 hashes and ABI/architecture, and activates it in that execution. No pip install, package replacement or sampling-time compilation is required. Other systems retain the compatibility backends or can use an explicitly built manual overlay.

For an explicit installation or source build, use the [Kitchen fork's setup guide](https://github.com/alisson-anjos/comfy-kitchen/blob/feat/h3-native-temporal/H3_NATIVE_TEMPORAL_KERNELS.md). The [experimental nine-binary release](https://github.com/alisson-anjos/comfy-kitchen/releases/tag/temporal-native-0413d43878606425a84aa400f1e5da50ed9dcdad) is available, including SHA256SUMS, so sampling need not compile anything. RTX 5090 shares SM120 with the tested RTX PRO 6000, but full video behavior/performance on the 5090 still requires validation. The installer adds a separate temporal module/library while preserving ordinary Kitchen's `_C` and operators. Source builds use `nvcc` explicitly; no per-shape torch.compile is used.

Keep the existing MODEL wiring and native temporal guide mode. Model Attention Backend's Kitchen choice selects native dense when available. Model Sparse Attention's sol-attn choice selects native Sol during its eligible sparse window; its dense fallback retains the temporal policy too. No new UI switch is required. Console confirmation:

```text
Kitchen ONE-PASS dense kernel ACTIVE
Kitchen ONE-PASS sol kernel ACTIVE
```

Both kernels evaluate the same query-dependent bounded temporal penalty inside their native score/softmax work. Dense INT8 quantizes once and runs one attention launch, using exact constant-tile shortcuts plus per-score handling at mixed boundaries. Sol preprocesses/routes/consumes once with the penalty fused into its exact consumer. All conditioning keys remain exact for Sol, and its remaining video keys retain the usual sparse/pooled approximation. Sol still has its normal multi-kernel stages: "one pass" means one attention pipeline, not literally one CUDA launch total. The streaming QKV producer remains bypassed by the current BFS integration.

Synthetic isolated BF16 attention `[1,56,42836,128]`, 22 latent frames, 7,062 guide rows; RTX PRO 6000 Blackwell, PyTorch 2.12.0+cu130, Kitchen 0.2.35, concurrent training, one warmup plus one timed evaluation:

| Backend | Seconds |
| --- | ---: |
| Flash Partitions | 0.4232 |
| Kitchen dense, earlier frame-wise path | 0.5413 |
| **Kitchen dense, one-pass kernel** | **0.2463** |
| sol-attn, earlier frame-wise path | 2.6752 |
| **sol-attn, one-pass kernel** | **0.2163** |

These are not full-model/video or RTX 5090 timings. Full video speed can still be limited by offloading and other work. INT8 and Sol are approximate, so these measurements do not establish visual quality or dense-equivalent output.

GPU checks covered FP16/BF16, partial frames/tiles, nonuniform timestamps, zero strength/cap, the real BFS dense/Sol entry points and different policies on concurrent streams. Dense relative output norm error versus FP32 was approximately 1.2–1.6% in small cases; Sol with every key exact approximately 1.1–1.4%. Native one-pass Sol versus the same native pipeline repeated per frame differed by at most about 0.0022% in those initial cases. Each BFS bridge made one native API call. [Recorded diagnostics](docs/benchmarks/h3_onepass_temporal_kernels.json) and the Kitchen fork's source document the scope. Full ComfyUI generated-video validation remains pending.

The sections below retain the earlier compatibility implementations and measurements for comparison. The active training process/backend is unchanged.

## Automatic first-use setup (1.115.17)

Choose Kitchen or sol-attn normally and run the native temporal node. On supported Linux/Windows x86_64 / NVIDIA architectures in the matrix below / CUDA-13-driver systems, it prepares the extension during node execution when the model's load device is known, before sampling. A lazy fallback can prepare it on the first attention call too. The ordinary Flash/Flex path does not request an installation.

The default cache is `ComfyUI user directory/bfs/h3_temporal_kernels/`; standalone use falls back to `~/.cache/bfsnodes/h3_temporal_kernels/`. Only the pinned Python API (~10 KB), the matching platform/GPU library (~2.1–3.4 MB), LICENSE and NOTICE are downloaded. The OS, architecture, release hash and ABI select the cache; Linux libraries and Windows DLLs are never substituted for one another. The implementation writes to its own cache, not `site-packages`, and leaves ordinary Kitchen's `_C` untouched. Existing compatible manual overlays are preferred.

Security/correctness properties: immutable source commit and embedded hashes; bounded download sizes; temporary downloads replaced atomically only after SHA256 validation; native ABI and GPU architecture checks before Python entry-point execution; thread/process installation locks; one setup attempt per device/cache location per process. An incomplete, incompatible or offline first installation logs its reason and retains the previous backend. A verified cache works in a new process without network access. No model, prompt or reference data is uploaded.

Expected console messages:

```text
First-use setup: downloading verified Linux SM89 one-pass extension (3.2 MB). No compilation or pip install.
Verified Linux SM89 one-pass extension ready: ...
Kitchen ONE-PASS dense kernel ACTIVE
# or: Kitchen ONE-PASS sol kernel ACTIVE
```

The addon activates without a second restart during that first workflow. Restarting ComfyUI is still required after updating BFS's own Python code. `BFS_H3_TEMPORAL_AUTO_INSTALL=0` disables automatic setup; `BFS_H3_TEMPORAL_CACHE_DIR=/path/to/cache` chooses another cache location. For a failed setup, restart to retry or use the manual installer linked above. Unsupported systems do not trigger an automatic source build.

The original SM120-only release passed a real first-use download, ABI check, and dense/Sol GPU calls. This does not GPU-validate the newer multi-architecture binaries. A separate fresh process with network requests deliberately disabled reused the verified cache successfully. [Recorded first-use/offline checks](docs/benchmarks/h3_temporal_auto_setup.json).

### Published architecture matrix (1.115.22)

| OS, 64-bit x86 | Published GPU architectures | CI checks | GPU execution of this release |
| --- | --- | --- | --- |
| Linux | SM80, SM86, SM89, SM90, SM100, SM120 | CUDA13 compilation, SHA256, native ABI/arch exports | Not established across the matrix |
| Windows | SM86, SM89, SM120 | CUDA13 compilation, SHA256, native ABI/arch exports on Windows runners | Not established |

[Download binaries](https://github.com/alisson-anjos/comfy-kitchen/releases/tag/temporal-native-0413d43878606425a84aa400f1e5da50ed9dcdad). The release contains BUILD_MANIFEST.json and SHA256SUMS. BFS uses the reviewed local [pinned manifest](h3_temporal_binaries.json), not an unverified remote latest-release lookup. The [CI workflow](https://github.com/alisson-anjos/comfy-kitchen/blob/0413d43878606425a84aa400f1e5da50ed9dcdad/.github/workflows/temporal-windows.yml) rebuilds/publishes per-commit experimental assets on relevant source changes; adopting a new release requires updating BFS's pin.

All nine asset sizes/hashes were independently checked; all six Linux ABI/arch exports were loaded without kernel execution. A real SM89 Linux download, checksum, ABI check and Python-API import also passed with CUDA disabled: [record](docs/benchmarks/h3_temporal_matrix_setup.json). CPU fixtures cover Windows DLL selection, driver lookup and locking; these do not replace a real Windows/GPU workflow test. Old SM120 numerical/timing results are not validation of every new binary.

The NVIDIA driver must support CUDA13 even if PyTorch uses CUDA12.x. Linux needs a compatible glibc/libstdc++ runtime; Windows may need the Microsoft Visual C++ runtime. A missing driver/runtime, incompatible ABI, unsupported GPU/OS or download failure logs the reason and keeps the compatibility backend; no pip install, system-library replacement or compiler launch is attempted. Frame-wise Kitchen fallback can be slower; Flash Partitions remains a separate explicit selection. ARM, macOS and AMD are not covered by these CUDA prebuilts.

Examples: SM89 covers RTX40 and RTX6000Ada; SM120 covers RTX50 and RTXPRO6000Blackwell; A6000 is SM86. A card name containing “6000” does not identify one architecture.

## Comfy Kitchen and Model Attention Backend (1.115.13)

The official **Model Attention Backend** node is now recognized automatically. Select **comfy kitchen attention** there and route its MODEL through native temporal conditioning to the guider. Its official PyTorch selection is also accepted. Unrelated attention overrides remain incompatible. Model Sparse Attention with sol-attn is supported separately from 1.115.14, as documented below. The runtime MODEL wrapper recognizes a supported dense selection applied before or after the temporal patch; keep only one temporal patch on the path.

With Kitchen selected, the console reports `backend=comfy kitchen (experimental)`. You can also explicitly select this backend in the standalone node or Planner conditioning. Without an upstream Kitchen selection, the existing default remains Flash Partitions. If ComfyUI itself falls back from unavailable Kitchen to PyTorch, the temporal patch does not claim Kitchen was selected. A supported selection from Model Attention Backend takes precedence over the BFS backend selector.

This backend calls `comfy_kitchen.int8_attention(attn_mask=...)` directly. Each target latent frame's spatial queries share one broadcast key bias. Non-target queries use ordinary Kitchen attention, while target-to-guide scores receive the same bounded temporal penalty as the original rule. Native temporal RoPE alignment remains active. It uses no Add Guide injection, no partition log-sum-exp, and no full sequence-by-sequence bias allocation: bias storage is `latent_frames * packed_rows`. It retains full-key attention, not sparse attention. Multiple frame calls can repeat Kitchen quantization work, so compatibility does not imply acceleration.

Initial isolated tests on an RTX PRO 6000 Blackwell with PyTorch 2.12.0+cu130 and comfy-kitchen 0.2.35:

- CPU tests compare the frame-wise policy against the dense mathematical oracle, including zero strength/cap and unchanged non-target queries. Routing tests cover automatic detection of the official dense node.
- A real CUDA BF16 test at `[1, 2, 1248, 128]` measured relative output norm error **0.01506** against the FP32 oracle, with finite outputs. INT8 quantization is approximate; this is not a visual quality measurement.
- At `[1, 2, 42836, 128]`, 22 latent frames and 7,062 guide rows, one warmed evaluation measured **0.1043 s Kitchen** versus **0.01739 s Flash Partitions**. This initial Kitchen path was slower. The test used two heads rather than H3's full 56, with concurrent training; these are diagnostics, not end-to-end or RTX 5090 timings. No speed claim or default-backend change follows from this result.

The active training backend is unchanged. Full ComfyUI video output and local performance still require validation. Version 1.115.14 adds a separate experimental sol-attn compatibility path below; SLA and VSA remain unsupported.

## Model Sparse Attention: sol-attn compatibility (1.115.14)

Use **1.115.15 or newer**: 1.115.15 fixes recognition when ComfyUI loads `nodes_sparse_attention.py` under its extensionless absolute file path instead of a dotted module name. The regression test uses extracted official node factories under that loader name.

**This is an experimental compatibility implementation, not a speed optimization.** It automatically recognizes the official **Model Sparse Attention** node with `method = sol-attn`, keeps native temporal RoPE alignment and applies the temporal score penalty through Comfy Kitchen's `sol_attn(key_bias=...)`. The runtime banner identifies `backend=sol-attn frame bias (experimental)`; an `sol-attn ACTIVE` line confirms a sparse call actually ran. Dense windows can use the previously selected dense temporal backend, and the first attention log identifies that actual backend.

Suggested MODEL wiring:

```text
LoRA loader -> Model Attention Backend (optional dense fallback)
            -> Model Sparse Attention (sol-attn)
            -> BFS native temporal node / Shot H3 Conditioning -> guider
```

The official dense and sparse selections are detected, including owned H3 hooks when a later dense node hides the sparse override. Unrecognized replacements still raise an error. `tau`, `extra_tokens`, `start_percent`, `end_percent`, `dense_blocks` and `min_tokens` retain their sparse-node meanings. Outside eligible sparse calls, the bounded temporal rule still runs through the dense temporal backend. SLA and VSA are rejected.

ComfyUI's usual H3 sparse producer hooks would bypass BFS's temporal score modification. BFS therefore bypasses **only the hooks owned by that exact official sol-attn patch**, in a per-evaluation options copy, and performs attention through its temporal override. Other model clones and unrelated block hooks are not removed. This compatibility path does not retain the native sparse producer's streamed QKV memory optimization.

The public sol-attn kernel currently accepts equal-length Q/K/V and a **key-only** bias; it does not accept the query-dependent temporal bias in one pass. BFS runs one unbiased full-sequence pass for non-target queries, then one full-sequence pass per target latent frame with that frame's key bias, retaining only its target query rows. All conditioning keys are forced into sol-attn's exact branch, since its pooled branch does not honor `key_bias`. This exact-conditioning requirement takes precedence over `sink_conditioning = off`. Other video keys retain sol-attn's routing/pooled approximation. Bias storage is compact `latent_frames * packed_rows`, but sequence computation is repeated `latent_frames + 1` times when the temporal penalty is enabled. This is not equivalent to dense attention and can be substantially slower than Flash Partitions.

Measured diagnostics with PyTorch 2.12.0+cu130, comfy-kitchen 0.2.35, RTX PRO 6000 Blackwell, and concurrent Swap Anything training:

| Packed shape | Flash Partitions | sol-attn frame-wise compatibility |
| --- | ---: | ---: |
| `[1, 2, 42836, 128]` | 0.01742 s | 0.1604 s |
| `[1, 56, 42836, 128]` | 0.4191 s | 2.6490 s |

Both tests used 22 latent frames, 7,062 guide rows, one warmup and one timed evaluation per backend. They measure isolated attention, not full video generation or an RTX 5090. **The initial full-head implementation was about 6.3 times slower; Flash Partitions remains the recommended default.** A fast one-pass implementation would require extending the sparse kernel with query-dependent temporal bias, not merely enabling the existing node.

CPU tests validate the temporal policy against the dense oracle, official-node recognition, owned-hook isolation and dense-window fallback. A CUDA random-input test at `[1, 2, 1248, 128]` produced finite output. Forcing all keys exact gave relative output norm error 0.01332 against FP32; the ordinary tau=1.3 sparse/pooled version gave 0.46068 on those random inputs. The latter is a substantial numerical difference, not evidence of visual quality or a universal model error. Real H3 video quality still requires evaluation. Diagnostics are recorded in [the initial sol-attn benchmark data](docs/benchmarks/h3_sol_temporal_initial.json).

Neither this feature nor its tests change the active training backend.
