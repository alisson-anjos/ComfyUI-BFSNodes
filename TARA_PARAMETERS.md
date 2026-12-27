# TARA parameters, visually explained

TARA encourages an output moment to consult the **corresponding moment in the native reference video**, while leaving other moments available. These four controls shape that preference. They do not replace a suitable LoRA, accurate reference bindings or a correctly aligned time grid.

![Animation showing the four temporal controls](docs/illustrations/tara_parameters.gif)

[Interactive version with sliders](docs/illustrations/tara_parameters_interactive.html): download the HTML file and open it in a browser; it is self-contained and works offline. GitHub's source view does not execute HTML. [Static diagram](docs/illustrations/tara_parameters_poster.png) · [Technical report](https://github.com/alisson-anjos/ai-toolkit/tree/tara-h3-v0.1.2/research/tara-h3).

## Start here

Use **w=0.20s, f=0.25s, λ=2.0, c=6.0** as the initial settings. Keep the seed, LoRA, prompt, source and output fixed while changing one control. More temporal pressure does not guarantee better video quality or identity.

| Parameter | Plain-language meaning | When increased |
| --- | --- | --- |
| **Free window w** (`window_seconds`), 0.20 s | Time tolerance with **no penalty**. At output time 5 s, reference times 4.8–5.2 s are inside the free window. | More nearby moments can be consulted freely; alignment becomes less selective within that band. |
| **Falloff f** (`falloff_seconds`), 0.25 s | How gradually the penalty grows **outside** the free window. It is a scale, not a second free interval. | Suppression grows more gently; smaller values make it grow more sharply. |
| **Strength λ** (`strength`), 2.0 | Multiplier for the temporal penalty outside the window. This is **not LoRA strength or reference-identity strength**. | Distant reference moments receive more suppression until the cap is reached. |
| **Cap c** (`max_penalty`), 6.0 | Ceiling on the penalty. Distant moments remain available rather than being hard-masked. | A larger maximum suppression is permitted. Raising it does not strengthen already-unpenalized matching moments. |

The animation's dots represent illustrative times, not the kernel's actual latent-frame sampling. The real rule acts on the packed latent timestamps. The graph is a **relative key-weight multiplier before attention normalization**, not a probability or a measurement of generated-video accuracy.

## One concrete example

For output time 5.0 s and reference time 5.4 s, the difference is 0.4 s. With defaults:

1. The first 0.2 s is inside the free window.
2. The remaining 0.2 s is divided by falloff 0.25 s and squared.
3. Strength 2 multiplies it: the penalty is 1.28.
4. This is below cap 6, so it stays 1.28. Its unnormalized contribution is multiplied by `exp(-1.28)`, about 0.278.

That does **not** mean attention has a 27.8% probability of picking that frame: other logits and normalization still matter. At cap 6, the multiplier is about 0.00248, which is small but nonzero. This is why TARA is a soft preference rather than a frame-deletion mask.

## Adjusting them without guessing

- **Start with the defaults.** Check the whole clip, especially the ending and quick actions.
- **Motion drifts:** first check that the correct Video 1 is selected and source/output use matching FPS, timestamps and frame windows. Stronger bias cannot repair a wrong source or shifted timeline. Only then experiment with a modest strength increase or smaller window/falloff, one at a time.
- **The performance looks constrained or artifacts increase:** try less strength or a wider window/larger falloff. These are tuning directions, not validated quality presets.
- **Identity/clothes drift:** inspect reference assignment, prompt, LoRA and image conditioning. These temporal controls do not directly increase identity-reference strength.
- **Need lower memory/cost:** change motion-reference resolution separately, starting at scale 1.0. A scale 0.5 gives roughly one quarter of the reference's spatial area, not one quarter of the entire model cost. Fine motions can be lost. Output resolution, LoRA strength, reference scale and these four temporal controls are different settings.
- **Backend selection:** Flash Partitions, Kitchen and sol-attn are execution implementations with different numerical/performance properties. Picking a faster backend does not change the meaning of w,f,λ,c or prove equivalent visual quality.

## Guide weight, kernels and shorter guides (1.125.0)

- **`reference_mass`** (0.05 to 4.0, `redistribute` mode): how much attention the guide video gets in total. 1.0 is normal, below 1 leaves more room for your prompt and pictures, above 1 favours the guide. A higher value does not guarantee closer motion; 0.8 to 1.0 is a good start.
- **`sparse_attention`**: what to do with a connected sparse attention node. `auto` measures the kernels once and uses sparse only when it is clearly faster, `use connected` always uses it, and `off (dense)` ignores it. See [ATTENTION_KERNELS.md](docs/ATTENTION_KERNELS.md).
- **`temporal_pruning`** (advanced, experimental, default `off`): optional `spark-attn` speedup for long clips (`>= 24` latent frames) that groups target keys inside local time windows (`4096` or `2048` tokens) and folds pure-far `<Video 1>` blocks through their summary keys. `auto (balanced 4096)` made each step about 1.45× faster in three 10 s scenes at `1472×832` or `832×1472` (RTX 5090, `keep=20%`). While it can run, spark-attn is used even when `sparse_attention` is `auto`; `off (dense)` turns both off. It changes the result, skips short clips, and the console says why when it does not run. See [ATTENTION_KERNELS.md](docs/ATTENTION_KERNELS.md#temporal-pruning-for-long-clips-spark-attn).
- **A guide shorter than the output** is aligned while it lasts; the rest of the video uses normal H3 attention.

## Important: zero strength is not full TARA OFF

`strength=0` or `max_penalty=0` removes the temporal **bias**. The patch can still align temporal **RoPE** coordinates. For a proper native-reference TARA-OFF comparison, bypass the entire MODEL patch and route the original MODEL to both guider and scheduler, retaining the same native reference conditioning and LoRA. Switching to Add Guide is a different conditioning comparison.

Kernel downloads are optional for the optimized Kitchen/Sol path; they are not the method itself. [Kernel downloads and activation](H3_NATIVE_TEMPORAL.md#kernel-downloads) · [Manual installation / using an implementation without BFS](https://github.com/alisson-anjos/comfy-kitchen/blob/feat/h3-native-temporal/MANUAL_TEMPORAL_INSTALL.md).

## Em português

- **Janela livre 0,20 s:** para gerar o instante 5 s, os momentos 4,8–5,2 s do guia ficam sem penalização temporal.
- **Falloff 0,25 s:** controla a suavidade da queda fora da janela. Menor faz a penalização crescer mais rápido.
- **Força 2:** multiplica a penalização dos momentos distantes. Não é a força do LoRA nem da identidade.
- **Limite 6:** impede que a penalização cresça indefinidamente. Momentos distantes continuam disponíveis.
- **Poda temporal (`temporal_pruning`, avançado, experimental, padrão `off`):** aceleração opcional para `spark-attn` em vídeos longos (`>= 24` frames latentes). Agrupa os tokens em janelas locais no tempo (`4096` ou `2048`) e resume os frames distantes de `<Video 1>` onde a penalidade já está no limite. Em três cenas de 10 s (`1472×832` ou `832×1472`, `keep=20%`, RTX 5090), cada passo ficou cerca de 1,45× mais rápido. Muda o resultado, pula clipes curtos, e o console diz o motivo quando não roda.

Comece nos padrões e ajuste um de cada vez. A imagem mostra uma preferência temporal, não uma garantia de sincronização. Zerar força ou limite desliga só o viés; para desligar TARA inteiro é necessário remover/bypassar o patch do MODEL.

## The preview on the node

With **Show TARA preview** on, the node shows two panels while it generates:

- **Kernel speed:** the kernels measured on your GPU, whether each one keeps the full attention, and which one is in use. If you choose the kernel yourself, only that one is shown, because nothing is measured.
- **Guide sync:** how much of your video reads the guide at the right moment, without and with TARA. The top strip is the guide and the bottom bar is your video; straight lines mean the same timing. The bar below shows whether `reference_mass` pulls toward your prompt or toward the guide.

The numbers come from the attention of the current run. They measure timing, not image quality. Turning the preview off hides both panels and does not change the video.

If the panels do not appear after an update, restart ComfyUI and reload the browser page with Ctrl+F5.
