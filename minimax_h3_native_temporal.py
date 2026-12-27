"""Experimental native H3 temporal inference, matching ai-toolkit native_temporal_v1.

Per-model wrappers only: no global ComfyUI monkey patches or extra weights.
"""
import copy
import importlib.util
import inspect
import math
import time
import torch
try:
    from . import minimax_h3_reference_binding as binding
    from . import minimax_h3_token_weights as token_weights
    from . import minimax_h3_native_temporal_core as core
    from . import minimax_h3_temporal_fast as fast
    from . import minimax_h3_temporal_kitchen as kitchen
    from . import minimax_h3_temporal_sol as sol
    from . import minimax_h3_sparse_compat as sparse_compat
    from . import minimax_h3_run_metrics as run_metrics
    from . import minimax_h3_block_activity as block_activity
    from . import minimax_h3_token_drop as token_drop
    from . import minimax_h3_temporal_augmented as augmented
except ImportError:
    import minimax_h3_reference_binding as binding
    import minimax_h3_token_weights as token_weights
    import minimax_h3_native_temporal_core as core
    import minimax_h3_temporal_fast as fast
    import minimax_h3_temporal_kitchen as kitchen
    import minimax_h3_temporal_sol as sol
    import minimax_h3_sparse_compat as sparse_compat
    import minimax_h3_run_metrics as run_metrics
    import minimax_h3_block_activity as block_activity
    import minimax_h3_token_drop as token_drop
    import minimax_h3_temporal_augmented as augmented
try:
    from . import minimax_h3_temporal_probe as probe
except ImportError:
    import minimax_h3_temporal_probe as probe
try:
    from .minimax_h3_temporal_pruned import PRUNING_MODES, log_skipped
except ImportError:
    from minimax_h3_temporal_pruned import PRUNING_MODES, log_skipped
try:
    from . import minimax_h3_temporal_triton as fused
except ImportError:
    try:
        import minimax_h3_temporal_triton as fused
    except ImportError:  # no triton or sageattention: fused backend falls back to partitions
        fused = None

MARKER = 'bfs_h3_native_temporal_v1'
SOL_BACKEND = 'sol-attn frame bias (experimental)'
BACKENDS = ['flash partitions (no compile)', 'flex (original)', 'comfy kitchen (experimental)', 'sage partitions', 'sage fused (triton)', 'auto (fastest)', 'flash augmented (one pass)']
AUGMENTED = BACKENDS[6]
AUTO = BACKENDS[5]
SPARSE_MODES = ['auto', 'use connected', 'off (dense)']
STRENGTH_SCALES = ['fixed', 'auto (reference resolution)']
# TARA v1.0 was trained at 672x384: a 21x12 grid of 32 px tokens per reference latent frame.
TRAIN_MOTION_ROWS = 252


# Kernel measurements per setup, taken once with the real Q/K/V (see pick_kernel).
KERNEL_CHOICES = {}
# A kernel later in the list must be clearly faster to replace an earlier one, so timing noise does not change the
# kernel (and the exact pixels) between runs, and sparse, which skips part of the attention, must earn its place.
KERNEL_MARGIN = 0.95
# Sparse skips part of the attention, so it must be much faster than the best complete kernel.
SPARSE_MARGIN = 0.80
KITCHEN_FULL = 'kitchen full'


def pick_kernel(key, candidates, sync=lambda: None, clock=time.perf_counter, memory=None):
    """Time every candidate once and remember the report for `key`: (chosen name, rows for the node panel).

    candidates: ordered (name, run, reason); `reason` says why a kernel cannot run here (run is then ignored).
    memory(run): optional, returns the extra bytes that one call allocates.
    """
    if key in KERNEL_CHOICES:
        return KERNEL_CHOICES[key]
    rows, best = [], None
    for name, run, reason in candidates:
        row = dict(name=name, ms=None, extra_mb=None, note=reason or '', used=False)
        rows.append(row)
        if reason:
            continue
        try:
            extra = memory(run) if memory else run()  # also compiles and warms up
            sync()
            started = clock()
            run()
            sync()
            row['ms'] = (clock()-started)*1000
            if memory and extra > 0:  # 0: ComfyUI's dynamic VRAM bypasses the PyTorch counters
                row['extra_mb'] = extra/2**20
        except Exception as exc:
            # Not available here (GPU, driver, package or memory): never pick it.
            if not _is_kernel_error(exc):
                raise
            # Normal on many systems (e.g. PyTorch for Windows has no FlashAttention), so the panel
            # stays calm; the exact reason goes to the log and to the tooltip.
            row['note'] = ('not enough memory' if isinstance(exc, torch.cuda.OutOfMemoryError) else
                           'not available on this system')
            row['detail'] = str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__
            continue
        if best is None or row['ms'] < best['ms']*(SPARSE_MARGIN if name in ('spark-attn', 'sol-attn') else KERNEL_MARGIN):
            best = row
    if best is None:
        raise RuntimeError('No TARA attention kernel works on this GPU. Try attention_backend = flex (original).')
    best['used'] = True
    KERNEL_CHOICES[key] = (best['name'], rows)
    print('[TARA-H3] auto kernel: ' + ', '.join(
        f"{x['name']} {x['ms']:.1f} ms" if x['ms'] is not None else
        f"{x['name']} ({x['note']}{': '+x['detail'] if x.get('detail') else ''})" for x in rows)
        + f" per block -> {best['name']}", flush=True)
    return KERNEL_CHOICES[key]


def extra_memory(device):
    def measure(run):
        base = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        run()
        return torch.cuda.max_memory_allocated(device)-base
    return measure


def effective_strength(strength, rows_per_frame, mode=STRENGTH_SCALES[0]):
    """auto lowers the bias for reference videos with more tokens per frame than in training (never raises it).

    Measured on MiniMax H3 + TARA v1.0, one 704x1280 clip (880 rows/frame), three seeds: auto (2 -> 1.07)
    raised timing correlation 0.55 -> 0.67 on one seed and matched fixed strength 2 on the others, with the
    same identity retention. Opt-in until it is evaluated on more clips.
    """
    if mode != STRENGTH_SCALES[1] or rows_per_frame <= TRAIN_MOTION_ROWS:
        return strength
    return strength * math.sqrt(TRAIN_MOTION_ROWS / rows_per_frame)
# bias_preset -> (bias_block_start, bias_block_end, bias_sigma_min); 'custom' reads the three inputs.
REFERENCE_MODES = ['content (TARA LoRA)', 'bias only (any LoRA)', 'redistribute (any LoRA)']
BIAS_PRESETS = {'full': (0, 99, 0.0), 'blocks 0-11 (fast)': (0, 11, 0.0), 'sigma >= 0.90 (fast)': (0, 99, 0.90), 'custom': None}

def dense_backend_selection(override):
    if override is None:
        return None
    # Recognize only ComfyUI's actual ModelPatcher setter wrapper and official
    # registered dense kernels, never arbitrary attention replacements by name.
    if getattr(override, '__module__', '') != 'comfy.model_patcher' or not getattr(override, '__qualname__', '').endswith('set_model_optimized_attention.<locals>.optimized_attention_override'):
        raise ValueError('Native temporal alignment conflicts with another attention replacement. Remove VSA/sparse or unknown attention patches.')
    try:
        from comfy.ldm.modules.attention import get_attention_function
        selected = inspect.getclosurevars(override).nonlocals['optimized_attention']
    except (ImportError, KeyError, TypeError) as exc:
        raise ValueError('Unable to identify the Model Attention Backend selection.') from exc
    for name in ('comfy_kitchen_int8', 'pytorch'):
        if selected is get_attention_function(name, None) and selected is not None:
            return name
    raise ValueError('Unsupported Model Attention Backend for native temporal alignment.')



def _latent_pixel_starts(latent_t):
    starts = [0]
    for k in range(latent_t):
        starts.append(starts[-1] + token_drop.FRAME_PER_TOKEN[k % 5])
    return starts


def slice_frames_for_window(frames, window, target_latent_t):
    if window is None or frames is None:
        return frames
    indices = [int(i) for i in window.index_list]
    if not indices:
        return frames
    need = sum(token_drop.frame_groups(target_latent_t))
    if frames.shape[0] <= need and indices[0] == 0:
        return frames
    starts = _latent_pixel_starts(int(window.total_frames))
    chunks = [frames[starts[i]:starts[i + 1]] for i in indices if starts[i] < frames.shape[0]]
    if not chunks:
        return frames
    out = torch.cat(chunks, dim=0)
    if 0 < out.shape[0] < need:
        pad = out[-1:].expand(need - out.shape[0], *out.shape[1:])
        out = torch.cat([out, pad], dim=0)
    return out


def _ref_layout_key(refs):
    if not refs:
        return ()
    return tuple(
        (r.get('kind'), r.get('latent_t'), r.get('latent_h'), r.get('latent_w'), r.get('ref_audio_t', 0))
        for r in refs
    )


def _kf_layout_key(keyframes):
    if not keyframes:
        return ()
    items = []
    for kf in keyframes:
        lat = kf.get('latent')
        aud = kf.get('audio_latent')
        items.append((
            kf.get('resolved_frame_index'),
            tuple(lat.shape[2:]) if lat is not None else None,
            int(aud.shape[-1]) if aud is not None else None,
        ))
    return tuple(items)


def _expected_layout_signature(conds):
    cross_attn = conds.get('c_crossattn')
    latent_shapes = conds.get('latent_shapes')
    if cross_attn is None or latent_shapes is None or len(latent_shapes) < 2:
        return None
    vs = latent_shapes[0]
    return (
        int(cross_attn.shape[1]),
        int(vs[2]),
        (int(vs[3]) + 1) // 2 * 2,
        (int(vs[4]) + 1) // 2 * 2,
        int(latent_shapes[1][-1]),
    )


def resolve_native_layout(conds, payload, layout_cache=None):
    native = payload.get('layout')
    sig = _expected_layout_signature(conds)
    if native is not None and (sig is None or getattr(native, 'signature', None) == sig):
        return native
    if sig is None:
        raise RuntimeError('Native H3 layout missing. Update ComfyUI and use native AV latent conditioning.')
    if native is not None:
        layout_cls = type(native)
    else:
        try:
            from comfy.ldm.minimax.model import PackedLayout as layout_cls
        except ImportError as exc:
            raise RuntimeError('Native H3 layout missing. Update ComfyUI and use native AV latent conditioning.') from exc
    refs = payload.get('refs')
    keyframes = payload.get('keyframes')
    key = (sig, _ref_layout_key(refs), _kf_layout_key(keyframes))
    if layout_cache is not None and key in layout_cache:
        return layout_cache[key]
    rebuilt = layout_cls(*sig, keyframes=keyframes, refs=refs)
    if layout_cache is not None:
        if len(layout_cache) >= 16:
            layout_cache.clear()
        layout_cache[key] = rebuilt
    return rebuilt


def short_guide_payload(payload, window, target_frames, video_index=1):
    """Cut a guide shorter than the whole output to the context window, on the same timeline.

    ComfyUI only cuts guides as long as the output, so every window would get the whole short guide from its start.
    Returns (payload, True) when the window has guide frames, (payload, False) when the guide ended before it.
    """
    refs = payload.get('refs') or []
    position = videos = 0
    for position, ref in enumerate(refs):
        if ref['kind'] in ('video', 'video_audio'):
            videos += 1
            if videos == video_index:
                break
    else:
        return payload, True
    indices = [int(i) for i in window.index_list]
    total, length = int(window.total_frames), ref['latent_t']
    if len(indices) != target_frames or 'latent' not in ref or length >= total or ref['latent'].shape[2] != length:
        return payload, True
    # ComfyUI cuts a guide as long as the output to exactly this window and drops the layout of the full video.
    # Cutting it again would show later windows the wrong part of the guide.
    if length == len(indices) and 'layout' not in payload:
        return payload, True
    inside = [i for i in indices if i < length]
    if not inside:
        return payload, False
    latent = ref['latent'][:, :, inside[0]:inside[-1]+1]
    cut = dict(ref, latent=latent, latent_t=latent.shape[2])
    if ref.get('ref_audio_t') and ref.get('audio_latent') is not None:
        starts = _latent_pixel_starts(length)
        scale = ref['ref_audio_t']/starts[-1]
        audio = ref['audio_latent'][..., round(starts[inside[0]]*scale):round(starts[inside[-1]+1]*scale)]
        cut.update(audio_latent=audio if audio.shape[-1] else None, ref_audio_t=audio.shape[-1])
    refs = [cut if i == position else x for i, x in enumerate(refs)]
    keyframes = payload.get('keyframes') or []
    result = {k: v for k, v in payload.items() if k != 'layout'}
    result.update(refs=refs,
                  cond_video_latents=[x['latent'] for x in keyframes if x.get('latent') is not None]+[x['latent'] for x in refs if 'latent' in x],
                  cond_audio_latents=[x['audio_latent'] for x in keyframes if x.get('audio_latent') is not None]+[x['audio_latent'] for x in refs if x.get('audio_latent') is not None])
    return result, True


def temporal_layout(native, refs, keyframes, video_index=1, allow_keyframes=False):
    if keyframes and not allow_keyframes:
        raise ValueError('Native temporal mode cannot be combined with Add Guide, first-frame guides or history. Remove those guides.')
    required = ('position_ids', 'segments', 'seq_len', 'signature')
    if any(not hasattr(native, x) for x in required):
        raise RuntimeError('Unsupported H3 PackedLayout API; update ComfyUI.')
    result = copy.copy(native)
    result.position_ids = native.position_ids.clone()
    target = torch.zeros(native.seq_len, dtype=torch.bool)
    ta, tb, _ = next(s for s in native.segments if s[2] == 'video')
    target[ta:tb] = True
    source = token_drop.motion_rows(native, refs, video_index)
    start = int(torch.nonzero(source)[0])
    result.position_ids[source, 0] += native.position_ids[ta, 0] - native.position_ids[start, 0]
    st = torch.unique_consecutive(result.position_ids[source, 0])
    tt = torch.unique_consecutive(result.position_ids[target, 0])
    if 0 < st.numel() < tt.numel() and torch.allclose(st, tt[:st.numel()], atol=1e-9, rtol=0):
        # A guide shorter than the output: align the part it covers, the remaining output frames stay native H3.
        rows = int(target.sum())//tt.numel()
        target[ta+st.numel()*rows:tb] = False
        tt = tt[:st.numel()]
    if st.shape != tt.shape or not torch.allclose(st, tt, atol=1e-9, rtol=0):
        raise ValueError('Native temporal guide and output must have identical temporal grids. Use the same frame window, 24 fps and the same H3 frame count for both (17n+5, e.g. 107, 124 or 141). No automatic motion stretching is applied.')
    return result, source, target


def preserve_plan(plan):
    return bool(getattr(plan, 'preserve_mass', False))


def _is_kernel_error(exc):
    return isinstance(exc, (ImportError, RuntimeError, OSError)) or type(exc).__module__.startswith('triton')


def attention_override(ctx, previous=None, backend=BACKENDS[1], plan=None, log_first=False, sparse_patch=None, dense_backend=None, reference_biases=None, blocks=(0, 10**6), failed=None, auto_sparse=False, auto_dense=False, report=None, live=None, activity=None, used=None, temporal_pruning=PRUNING_MODES[0]):
    used = {} if used is None else used
    def count(name):  # which attention really ran, for the metrics
        used[name] = used.get(name, 0)+1
    first=[log_first]
    failed = set() if failed is None else failed
    def partitions(q, k, v, biases=None, kind=None):
        kind = kind or backend
        if kind in (BACKENDS[4], AUTO) and fused is not None and 'fused' not in failed and not biases:
            try:
                out = fused.attention(q,k,v,plan,ctx.strength,ctx.window,ctx.falloff,ctx.cap)
                count('sage fused')
                return out
            except Exception as exc:
                if not _is_kernel_error(exc):
                    raise
                failed.add('fused')
                print(f'[TARA-H3] sage fused failed ({exc}); falling back to sage partitions.',flush=True)
        extra = {'reference_biases': biases} if biases else {}
        if kind in (BACKENDS[3], BACKENDS[4], AUTO) and 'sage' not in failed:
            try:
                out = fast.attention(q,k,v,plan,flash=fast.sage_with_lse,**extra)
                count('sage partitions')
                return out
            except Exception as exc:
                if not _is_kernel_error(exc):
                    raise
                failed.add('sage')
                print(f'[TARA-H3] sage partitions failed ({exc}); falling back to flash partitions.',flush=True)
        if 'flash' not in failed:
            try:
                out = fast.attention(q,k,v,plan,**extra)
                count('flash partitions')
                return out
            except Exception as exc:
                if not _is_kernel_error(exc):
                    raise
                failed.add('flash')
                print(f'[TARA-H3] flash partitions failed ({exc}); falling back to efficient partitions.',flush=True)
        out = fast.attention(q,k,v,plan,flash=fast.efficient_with_lse,**extra)
        count('efficient partitions')
        return out
    def override(original, q, k, v, heads, mask=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        # Token refiner and other attention paths retain their original backend.
        n = q.shape[-2] if skip_reshape else q.shape[1]
        block = (kwargs.get('transformer_options') or {}).get('block_index', blocks[0])
        if n != ctx.times.shape[1] or k.shape[-2 if skip_reshape else 1] != n or not blocks[0] <= block <= blocks[1]:
            if previous:
                return previous(original, q, k, v, heads, mask=mask, skip_reshape=skip_reshape,
                                skip_output_reshape=skip_output_reshape, **kwargs)
            return original(q, k, v, heads, mask=mask, skip_reshape=skip_reshape,
                            skip_output_reshape=skip_output_reshape, **kwargs)
        if mask is not None:
            raise ValueError('Native temporal attention does not support another attention mask override.')
        if not (ctx.strength and ctx.cap) and not reference_biases:
            # No temporal bias (clock alignment only): the selected attention backend runs unchanged.
            if first[0] and temporal_pruning != PRUNING_MODES[0]:
                log_skipped('strength or max_penalty is 0')
                first[0] = False
            if previous:
                return previous(original, q, k, v, heads, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
            return original(q, k, v, heads, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
        if not skip_reshape:
            q, k, v = [x.view(x.shape[0], x.shape[1], heads, -1).transpose(1, 2) for x in (q,k,v)]
        chosen = backend
        reason = None
        prune_blocked = None
        if temporal_pruning != PRUNING_MODES[0]:
            if reference_biases:
                prune_blocked = 'prompt or reference weights are active'
            elif backend != SOL_BACKEND or not sparse_compat.is_spark(sparse_patch):
                prune_blocked = 'it needs a connected Model Sparse Attention node set to spark-attn, and sparse_attention not set to off'
        pruning = False  # pruning asked for and possible: spark-attn runs without competing with the other kernels
        if backend == SOL_BACKEND:
            options = kwargs.get('transformer_options') or {}
            is_spark = sparse_compat.is_spark(sparse_patch)
            sparse_name = 'spark-attn' if is_spark else 'sol-attn'
            preserve_mass = bool(getattr(plan, 'preserve_mass', False))
            mass_log = float(getattr(plan, 'mass_log', 0.0)) if not torch.is_tensor(getattr(plan, 'mass_log', 0.0)) else 0.0
            reason = sparse_patch.dense_reason(options, n, options.get('block_index'))
            if reason is None:
                import comfy_kitchen as ck
                if q.shape[-1] != 128 or not ck.sol_attn_is_available(q.device):
                    reason = f'{sparse_name} requires head dimension 128 and an available CUDA kernel'
                elif (is_spark or preserve_mass) and ((ctx.strength and ctx.cap) or (preserve_mass and mass_log != 0.0)) and not sol.native_kernel.supports_spark(q):
                    reason = f'{sparse_name} temporal {"redistribute" if preserve_mass else "bias"} requires the Kitchen ONE-PASS native extension with Spark support'
            if reason is not None:
                sparse_patch.log_once(('temporal_dense', n, reason), f'temporal dense fallback: {reason}')
                chosen = dense_backend
            else:
                if temporal_pruning != PRUNING_MODES[0] and prune_blocked is None:
                    prune_blocked = sol.pruning_blocked(q, plan, ctx, temporal_pruning)
                    pruning = prune_blocked is None
                def sparse_attention():
                    _, sink_q = sparse_patch.sinks(options, n)
                    return sol.attention(q,k,v,plan,ctx,tau=sparse_patch.tau,
                                         token_aug=0 if is_spark else sparse_patch.extra_tokens,sink_q=sink_q,
                                         spark_attn=is_spark,topk_ratio=float(sparse_patch.topk_ratio) if is_spark else 0.0,
                                         preserve_mass=preserve_mass,mass_log=mass_log,
                                         temporal_pruning=temporal_pruning if pruning else PRUNING_MODES[0])
        def kitchen_full():
            # Every key exact: same precision as sage fused, without Triton or SageAttention.
            if preserve_plan(plan):
                full = sol.native_kernel.run('spark',q,k,v,plan,ctx,token_aug=0,preserve_mass=True,
                                             mass_log=float(getattr(plan,'mass_log',0.0)),_exact_all_keys=True)
            else:
                full = sol.native_kernel.run('dense',q,k,v,plan,ctx)
            if full is None:
                raise RuntimeError('needs the Comfy Kitchen temporal kernel')
            return full
        measured = (auto_sparse and backend == SOL_BACKEND and not pruning) or (auto_dense and chosen == BACKENDS[4])
        if measured and dense_backend == BACKENDS[4] and not reference_biases:
            chain = {'sage fused': BACKENDS[4], 'sage partitions': BACKENDS[3], 'flash partitions': BACKENDS[0]}
            candidates = [
                ('sage fused', lambda: fused.attention(q,k,v,plan,ctx.strength,ctx.window,ctx.falloff,ctx.cap),
                 'not available: needs triton and sageattention' if fused is None else 'failed earlier' if 'fused' in failed else None),
                ('sage partitions', lambda: fast.attention(q,k,v,plan,flash=fast.sage_with_lse),
                 'not available: needs sageattention' if importlib.util.find_spec('sageattention') is None else 'failed earlier' if 'sage' in failed else None),
                (KITCHEN_FULL, kitchen_full, 'not available: needs head dimension 128' if q.shape[-1] != 128 else
                 'failed earlier' if 'kitchen_full' in failed else None),
                ('flash partitions', lambda: fast.attention(q,k,v,plan), 'failed earlier' if 'flash' in failed else None)]
            sparse_key = None
            if backend == SOL_BACKEND:
                candidates.append((sparse_name, sparse_attention if reason is None else None, reason and f'not used: {reason}'))
                sparse_key = (sparse_name, float(sparse_patch.topk_ratio), float(sparse_patch.tau), reason is None)
            # Rows are bucketed so a slightly longer prompt keeps the same choice.
            key = (str(q.device), n//2048, q.shape[1], preserve_plan(plan), sparse_key)
            sync = (lambda: torch.cuda.synchronize(q.device)) if q.is_cuda else (lambda: None)
            try:
                name, rows = pick_kernel(key, candidates, sync, memory=extra_memory(q.device) if q.is_cuda else None)
                chosen = KITCHEN_FULL if name == KITCHEN_FULL else chain.get(name, SOL_BACKEND)
                if first[0] and report:
                    report(dict(phase='kernels', kernels=rows, rows=n))
            except RuntimeError as exc:
                if 'No TARA attention kernel' not in str(exc): raise
                chosen = BACKENDS[4]  # the fallback chain still has PyTorch efficient attention (older GPUs)
        timing=first[0]
        if timing and report and not (measured and dense_backend == BACKENDS[4] and not reference_biases):
            # Chosen by the user, not measured: tell the panel, or it keeps showing the previous run.
            report(dict(phase='kernels', rows=n, kernels=[dict(
                name=sparse_name if chosen == SOL_BACKEND else chosen, ms=None, extra_mb=None, used=True,
                note='forced by temporal_pruning' if pruning and auto_sparse else 'forced by sparse_attention' if chosen == SOL_BACKEND else 'not measured')]))
        if timing:
            if reason is not None:
                sparse_name = 'spark-attn' if (sparse_patch is not None and sparse_compat.is_spark(sparse_patch)) else 'sol-attn'
                print(f'[TARA-H3] {sparse_name} dense fallback: {reason}',flush=True)
            display_backend=chosen
            if chosen == SOL_BACKEND and sparse_compat.is_spark(sparse_patch) and sol.native_kernel.supports_spark(q):
                display_backend='spark-attn one-pass (native Kitchen)'
            elif chosen in (SOL_BACKEND,BACKENDS[2],AUTO) and sol.native_kernel.api_for(q) is not None:
                display_backend='sol-attn one-pass (native Kitchen)' if chosen==SOL_BACKEND else 'comfy kitchen one-pass (native)'
            elif chosen==AUTO:
                display_backend='auto: sage fused (no Kitchen one-pass binary for this GPU)'
            elif chosen==AUGMENTED and getattr(plan, 'prefer_fused', False) and fused is not None:
                display_backend='sage fused, per-row times (token drop)'
            if temporal_pruning != PRUNING_MODES[0] and not pruning:
                log_skipped(prune_blocked or reason)
            print(f'[TARA-H3] first attention starting: backend={display_backend}, Q={tuple(q.shape)}, dtype={q.dtype}',flush=True)
            if q.is_cuda: torch.cuda.synchronize(q.device)
            started=time.perf_counter()
        if live is not None and block in probe.BLOCKS and getattr(plan, 'frame_times', None):
            try:
                live.add(q,k,plan,ctx.strength,ctx.window,ctx.falloff,ctx.cap,
                         float(getattr(plan,'mass_log',0.0)) if preserve_plan(plan) else 0.0)
            except Exception as exc:  # the view must never stop a generation
                failed.add('live')
                live.parts.clear()
                print(f'[TARA-H3] live view skipped: {exc}',flush=True)
        if activity is not None and 'activity' not in failed and getattr(plan, 'frame_times', None):
            try:
                activity.add(block,q,k,plan,ctx.strength,ctx.window,ctx.falloff,ctx.cap,
                             float(getattr(plan,'mass_log',0.0)) if preserve_plan(plan) else 0.0)
            except Exception as exc:  # the view must never stop a generation
                failed.add('activity')
                print(f'[TARA-H3] block activity skipped: {exc}',flush=True)
        if plan is not None:
            try:
                plan._current_block = block
            except AttributeError:
                pass
        if reference_biases:
            out = partitions(q,k,v,reference_biases)
        elif chosen == AUGMENTED:
            out = None
            if (fused is not None and getattr(plan, 'prefer_fused', False) and 'fused_rows' not in failed
                    and q.shape[-1] == 128):
                try:
                    times, sa, sb, ta, tb = plan.rows(q.device)
                    if getattr(plan, 'preserve_mass', False):
                        out = fused.attention_preserve(q,k,v,times,sa,sb,ta,tb,ctx.strength,ctx.window,ctx.falloff,
                                                       ctx.cap,getattr(plan,'mass_log',0.0))
                    else:
                        out = fused.attention_rows(q,k,v,times,sa,sb,ta,tb,ctx.strength,ctx.window,ctx.falloff,ctx.cap)
                except Exception as exc:
                    if not _is_kernel_error(exc):
                        raise
                    failed.add('fused_rows')
                    print(f'[TARA-H3] sage fused (per-row) failed ({exc}); using flash augmented.',flush=True)
            if out is None and getattr(plan, 'preserve_mass', False):
                raise RuntimeError('redistribute with reference_token_drop needs the Sage fused Triton kernel '
                                   '(Triton + SageAttention, head dim 128); use bias only or turn token drop off.')
            if out is None:
                out = augmented.attention(q,k,v,plan)
                count('flash augmented')
            else:
                count('sage fused')
        elif chosen == SOL_BACKEND:
            is_spark = sparse_compat.is_spark(sparse_patch)
            preserve_mass = bool(getattr(plan, 'preserve_mass', False))
            mass_log = float(getattr(plan, 'mass_log', 0.0)) if not torch.is_tensor(getattr(plan, 'mass_log', 0.0)) else 0.0
            if not getattr(plan, '_sol_active_logged', False):
                mode_tag = ', mode=redistribute' if preserve_mass else ''
                if is_spark:
                    print(f'[TARA-H3] spark-attn ACTIVE: keep={sparse_patch.topk_ratio*100:.1f}%{mode_tag}, exact conditioning keys, 1 attention pipeline pass(es).',flush=True)
                else:
                    passes = 1 if sol.native_kernel.api_for(q) is not None else (plan.frames+1 if ctx.strength and ctx.cap else 1)
                    print(f'[TARA-H3] sol-attn ACTIVE: tau={sparse_patch.tau}{mode_tag}, exact conditioning keys, {passes} attention pipeline pass(es).',flush=True)
                plan._sol_active_logged = True
            out = sparse_attention()
            count(sparse_name)
        elif chosen == KITCHEN_FULL:
            try:
                out = kitchen_full()
                count(KITCHEN_FULL)
            except Exception as exc:
                if not _is_kernel_error(exc):
                    raise
                failed.add('kitchen_full')
                KERNEL_CHOICES.pop(key, None)
                print(f'[TARA-H3] kitchen full failed ({exc}); using sage fused.',flush=True)
                out = partitions(q,k,v,kind=BACKENDS[4])
        elif chosen == BACKENDS[2]:
            out = kitchen.attention(q,k,v,plan,ctx)
            count('comfy kitchen')
        elif chosen == AUTO:
            out = None
            if 'kitchen' not in failed:
                try:
                    out = sol.native_kernel.run('dense',q,k,v,plan,ctx)
                except (ImportError, OSError, RuntimeError) as exc:
                    print(f'[TARA-H3] Kitchen one-pass failed ({exc}); using sage fused.',flush=True)
                if out is None:
                    failed.add('kitchen')
            if out is None:
                out = partitions(q,k,v,kind=chosen)
            else:
                count('comfy kitchen')
        elif chosen in (BACKENDS[0], BACKENDS[3], BACKENDS[4]):
            out = partitions(q,k,v,kind=chosen)
        else:
            out = core.attention(q,k,v,ctx)
            count(chosen)
        if timing:
            if q.is_cuda: torch.cuda.synchronize(q.device)
            print(f'[TARA-H3] first attention finished in {time.perf_counter()-started:.3f}s',flush=True)
            first[0]=False
        return out if skip_output_reshape else out.transpose(1, 2).reshape(out.shape[0], -1, out.shape[1]*out.shape[3])
    return override


def structure_free_payload(payload, native, video_index):
    """The payload with motion <Video N> (and its audio rows) taken out; text, pictures and keyframes kept."""
    refs, videos = [], 0
    for ref in payload.get('refs', []):
        if ref['kind'] in ('video', 'video_audio'):
            videos += 1
            if videos == video_index:
                continue
        refs.append(ref)
    keyframes = payload.get('keyframes') or []
    return dict(payload, refs=refs,
        cond_video_latents=[k['latent'] for k in keyframes if k.get('latent') is not None]+[r['latent'] for r in refs if 'latent' in r],
        cond_audio_latents=[k['audio_latent'] for k in keyframes if k.get('audio_latent') is not None]+[r['audio_latent'] for r in refs if r.get('audio_latent') is not None],
        layout=type(native)(*native.signature, keyframes=payload.get('keyframes'), refs=refs))


def structure_guided(real, free, guidance):
    """real + (w-1)(real-free): SolarRenderer's structure-guided answer (arXiv 2610.28630, Sec. 3.3), here at inference."""
    if isinstance(real, (list, tuple)):
        return type(real)(structure_guided(r, f, guidance) for r, f in zip(real, free))
    return real + (guidance - 1.0) * (real - free)


def patch_temporal_model(model, video_index=1, strength=2.0, window=0.2, falloff=0.25, cap=6.0, backend=BACKENDS[0], telemetry=None,
                         structure_guidance=1.0, structure_sigma_min=0.0, bias_block_start=0, bias_block_end=10**6, bias_sigma_min=0.0,
                         strength_scale=STRENGTH_SCALES[0], token_drop_share=0.0, reference_frames=None,
                         reference_mode=REFERENCE_MODES[0], reference_mass=1.0,
                         sparse_attention=SPARSE_MODES[1], watched=None, temporal_pruning=PRUNING_MODES[0]):
    if sparse_attention not in SPARSE_MODES: raise ValueError('Unknown sparse_attention mode')
    if temporal_pruning not in PRUNING_MODES: raise ValueError('Unknown temporal_pruning mode')
    if not 0.0 <= token_drop_share < 1.0: raise ValueError('reference_token_drop must be in [0, 1)')
    if token_drop_share > 0 and reference_frames is None:
        raise ValueError('reference_token_drop needs reference_frames: connect the same frames that go into Reference to Video as <Video N>.')
    if backend not in BACKENDS: raise ValueError("Unknown native temporal attention backend")
    if reference_mode not in REFERENCE_MODES: raise ValueError('Unknown reference_mode')
    # bias only: the bias still uses the aligned clock, but the model keeps the native reference RoPE, so models and
    # LoRAs not trained with TARA read the motion video as an ordinary reference instead of copying it.
    native_rope = reference_mode in REFERENCE_MODES[1:]
    # redistribute: the bias only reorders the attention given to the motion video in time; its total share stays
    # the native one, so the model does not lean on (copy) the video more than without TARA.
    preserve_mass = reference_mode == REFERENCE_MODES[2]
    if not 0.0 < reference_mass <= 4.0: raise ValueError('reference_mass must be in (0, 4]')
    if not math.isfinite(structure_guidance) or structure_guidance < 1.0: raise ValueError('structure_guidance must be >= 1 (1 = off)')
    if backend==BACKENDS[4] and fused is None:
        print('[TARA-H3] sage fused needs triton and sageattention; using sage partitions.',flush=True)
        backend=BACKENDS[3]
    if backend==BACKENDS[3]:
        try:
            import sageattention  # noqa: F401
        except ImportError:
            print('[TARA-H3] sageattention is not installed; using flash partitions.',flush=True)
            backend=BACKENDS[0]
    if backend==BACKENDS[0] and not hasattr(torch.ops.aten, '_scaled_dot_product_flash_attention'):
        raise RuntimeError("This PyTorch build lacks native FlashAttention with LSE. Update PyTorch or select flex (original).")
    cfg = core.options(dict(native_temporal_alignment=True, native_temporal_strength=strength,
                            native_temporal_window_seconds=window, native_temporal_falloff_seconds=falloff,
                            native_temporal_max_penalty=cap, native_temporal_pruning=temporal_pruning))
    if isinstance(video_index, bool) or not isinstance(video_index, int) or video_index < 1:
        raise ValueError('motion_video_index must be a positive integer')
    if model is None:
        raise ValueError('Native temporal mode needs the MODEL input. Route this node MODEL output to the sampler/guider.')
    upstream_drop = model.model_options.get(token_drop.DROP_MARKER)
    if upstream_drop:
        # A Reference Token Drop node before TARA: apply its drop here, with the bias, on the same <Video N>.
        if token_drop_share > 0:
            raise ValueError('Reference Token Drop is already connected before this node; set reference_token_drop here to 0.')
        if upstream_drop['video_index'] != video_index:
            raise ValueError('Reference Token Drop and TARA must use the same motion_video_index.')
        token_drop_share, reference_frames = upstream_drop['drop'], upstream_drop['frames'].frames
    if model.model_options.get(MARKER):
        raise ValueError('Native temporal alignment is already installed. Use only one native temporal node per model path.')
    net = model.get_model_object('diffusion_model')
    if net.__class__.__name__ != 'MiniMaxH3Model':
        raise ValueError('Native temporal alignment requires a native ComfyUI MiniMaxH3 model.')
    opts = model.model_options.get('transformer_options', {})
    dense_override, sparse_patch = sparse_compat.selection(opts)
    selected_dense_at_setup=dense_backend_selection(dense_override)
    sparse_compat.without_owned_blocks(opts, sparse_patch)
    if backend in (BACKENDS[2], AUTO) or selected_dense_at_setup=='comfy_kitchen_int8' or sparse_patch is not None:
        sol.native_kernel.prepare_model(model)
    patched = model.clone()
    previous = patched.model_options.get('model_function_wrapper')
    layout_cache = {}
    cache = {}
    logged = [False]
    sg_logged = [False]
    short_logged = [False]
    plan_cache = {}
    calls = [0]
    reference_cache = {}
    token_cache = {}
    free_cache = {}
    drop_cache = {}
    failed_backends = set()
    live = probe.Probe()
    used = {}
    if token_drop_share > 0:
        token_drop.install_gather(net)

    def pruned(native, payload, layout, source, target, device, ctx_window=None):
        refs, videos = payload.get('refs', []), 0
        blk = None
        for ref in refs:
            if ref['kind'] in ('video', 'video_audio'):
                videos += 1
                if videos == video_index:
                    blk = ref
        win_frames = slice_frames_for_window(reference_frames, ctx_window, blk['latent_t'])
        keep_src = token_drop.keep_mask(win_frames.to(device), blk['latent_t'], blk['latent_h']//2, blk['latent_w']//2, token_drop_share)
        if keep_src.numel() != int(source.sum()):
            raise RuntimeError('reference token drop: mask size does not match the motion rows')
        keep = torch.ones(layout.seq_len, dtype=torch.bool)
        src_idx = torch.nonzero(source).flatten()
        keep[src_idx[~keep_src]] = False
        print(f'[TARA-H3] reference token drop: kept {int(keep_src.sum())}/{keep_src.numel()} motion rows '
              f'({100*(1-keep_src.float().mean()):.0f}% dropped); packed rows {layout.seq_len} -> {int(keep.sum())}', flush=True)
        return token_drop.prune_layout(layout, keep), source[keep], target[keep], token_drop.prune_layout(native, keep)

    def wrapper(model_function, args):
        conds = args.get('c', {})
        payload = conds.get('minimax_payload') or {}
        to = dict(conds.get('transformer_options', {}))
        ctx_window = to.get('context_window')
        window_key = tuple(int(i) for i in ctx_window.index_list) if ctx_window is not None else None
        if ctx_window is not None:
            shapes = conds.get('latent_shapes')
            frames_here = int(shapes[0][2]) if shapes is not None and len(shapes) else len(ctx_window.index_list)
            cut, covered = short_guide_payload(payload, ctx_window, frames_here, video_index)
            if not covered:
                if not short_logged[0]:
                    print(f'[TARA-H3] <Video {video_index}> ends before this context window: native H3 attention here.', flush=True)
                    short_logged[0] = True
                return previous(model_function, args) if previous else model_function(args['input'], args['timestep'], **conds)
            if cut is not payload:
                payload = cut
                conds = dict(conds, minimax_payload=payload)
        native = resolve_native_layout(conds, payload, layout_cache)
        c_key = id(native)
        c_hit = cache.get(c_key)
        if c_hit is None or c_hit[0] is not native:
            if len(cache) >= 16:
                cache.clear()
            c_hit = (native, temporal_layout(native, payload.get('refs', []), payload.get('keyframes'), video_index, allow_keyframes=native_rope))
            cache[c_key] = c_hit
        layout, source, target = c_hit[1]
        dropping = token_drop_share > 0
        model_native = native
        if dropping:
            d_key = (id(native), window_key)
            d_hit = drop_cache.get(d_key)
            if d_hit is None or d_hit[0] is not native:
                if len(drop_cache) >= 16:
                    drop_cache.clear()
                dev = args['input'][0].device if isinstance(args['input'], (list, tuple)) else args['input'].device
                d_hit = (native, pruned(native, payload, layout, source, target, dev, ctx_window=ctx_window))
                drop_cache[d_key] = d_hit
            layout, source, target, model_native = d_hit[1]
        frames = torch.unique_consecutive(layout.position_ids[source, 0]).numel()
        bias_strength = effective_strength(strength, int(source.sum()) // max(frames, 1), strength_scale)
        device = args['input'][0].device if isinstance(args['input'], (list, tuple)) else args['input'].device
        incoming = to.get('optimized_attention_override')
        dense_override, sparse_patch = sparse_compat.selection(to)
        selected_dense = dense_backend_selection(dense_override)
        active_backend = (BACKENDS[2] if selected_dense == 'comfy_kitchen_int8' else
                          BACKENDS[0] if selected_dense == 'pytorch' else backend)
        dense_backend = active_backend
        to = sparse_compat.without_owned_blocks(to, sparse_patch)
        if sparse_patch is not None and sparse_attention == SPARSE_MODES[2]:
            if not logged[0]:
                print(f'[TARA-H3] sparse attention is connected but turned off here (sparse_attention={sparse_attention}); '
                      'using the dense kernels.', flush=True)
            # Attention that TARA does not handle must also skip the sparse wrapper.
            sparse_patch, incoming = None, dense_override
        if sparse_patch is not None:
            active_backend = SOL_BACKEND
        times = layout.position_ids[:, 0].float()[None].to(device)/40.0
        ctx = core.TemporalContext(times, source[None].to(device), target[None].to(device),
                                  torch.ones_like(source[None], device=device), bias_strength, window, falloff, cap,
                                  torch.tensor([bias_strength,window,falloff,cap],device=device,dtype=torch.float32))
        if dropping:
            # Pruned motion rows: no fixed grid per frame, so the partition kernels do not apply. The bias (if any)
            # runs as one augmented-head-dim FlashAttention pass; strength 0 keeps the selected backend.
            if (bias_strength and cap) or (preserve_mass and reference_mass != 1.0):
                active_backend = AUGMENTED
            p_key = (id(layout), True)
            p_hit = plan_cache.get(p_key)
            if p_hit is None or p_hit[0] is not layout:
                if len(plan_cache) >= 16:
                    plan_cache.clear()
                p_hit = (layout, None)
                plan_cache[p_key] = p_hit
            plan = p_hit[1]
            if to.get(binding.OPTION) or to.get(token_weights.OPTION) or sparse_patch is not None:
                raise ValueError('reference_token_drop does not support Reference Binding, Token Weights or sparse attention yet.')
        elif active_backend == AUGMENTED:
            p_key = (id(layout), True)
            p_hit = plan_cache.get(p_key)
            if p_hit is None or p_hit[0] is not layout:
                if len(plan_cache) >= 16:
                    plan_cache.clear()
                p_hit = (layout, None)
                plan_cache[p_key] = p_hit
            plan = p_hit[1]
        else:
            p_key = (id(layout), False)
            p_hit = plan_cache.get(p_key)
            if p_hit is None or p_hit[0] is not layout:
                if len(plan_cache) >= 16:
                    plan_cache.clear()
                new_plan = fast.make_plan(layout.position_ids,source,target,bias_strength,window,falloff,cap)
                new_plan.preserve_mass = preserve_mass
                new_plan.mass_log = math.log(reference_mass) if preserve_mass else 0.0
                p_hit = (layout, new_plan)
                plan_cache[p_key] = p_hit
            plan = p_hit[1]
        if preserve_mass and not dropping:
            # one-pass Sage fused kernel with a separate motion-video normalizer (falls back to sage partitions);
            # an explicit flash/sage partitions choice is kept. When Model Sparse Attention (spark-attn / sol-attn)
            # is connected, keep SOL_BACKEND so redistribute runs in the one-pass sparse CUDA kernel (falling back
            # to sage fused / partitions outside the sparse window or when the Spark kernel is unavailable).
            # When LFH3LocalMassControl is active, force partitions so per-token local mass/halo/boost hooks execute.
            if to.get('_tara_local_mass_active'):
                active_backend = BACKENDS[0] if dense_backend == BACKENDS[0] else BACKENDS[3]
            elif sparse_patch is not None:
                active_backend = SOL_BACKEND
                dense_backend = dense_backend if dense_backend in (BACKENDS[0], BACKENDS[3]) else BACKENDS[4]
            else:
                active_backend = dense_backend if dense_backend in (BACKENDS[0], BACKENDS[3]) else BACKENDS[4]
        if active_backend == AUGMENTED and not isinstance(plan, augmented.LazyPlan):
            plan = augmented.LazyPlan(layout.position_ids[:, 0].float()/40.0, source, target, bias_strength,
                                      window, falloff, cap)
            # With token drop and a fast backend selected, prefer the per-row Sage fused kernel (INT8, one pass).
            plan.prefer_fused = dropping and (preserve_mass or backend in (AUTO, BACKENDS[3], BACKENDS[4]))
            # redistribute with token drop: per-row Sage fused kernel with a separate motion-video normalizer
            plan.preserve_mass = preserve_mass
            plan.mass_log = math.log(reference_mass) if preserve_mass else 0.0
            plan_cache[(id(layout), True)] = (layout, plan)
        reference_biases=None
        controls=to.get(binding.OPTION)
        if controls:
            if sparse_patch is not None:
                raise ValueError('Reference Attention Binding does not support sparse attention yet. Remove Model Sparse Attention for this experiment.')
            r_key = (id(layout), id(controls), device, window_key)
            r_hit = reference_cache.get(r_key)
            if r_hit is None or r_hit[0] is not layout or r_hit[1] is not controls:
                if len(reference_cache) >= 16:
                    reference_cache.clear()
                r_hit = (layout, controls, binding.build_biases(layout,payload.get('refs',[]),plan,controls,device,context_window=ctx_window))
                reference_cache[r_key] = r_hit
            reference_biases=r_hit[2]
            if reference_biases and active_backend not in (BACKENDS[3], BACKENDS[4], AUTO):
                active_backend=BACKENDS[0]
                if not logged[0]:
                    print('[TARA-H3 reference binding] ACTIVE: exact Picture logit gains, optional target masks; using Flash Partitions (Kitchen/Sol one-pass bypassed).',flush=True)
        token_control=to.get(token_weights.OPTION)
        if token_control:
            if sparse_patch is not None:
                raise ValueError('Token attention weighting does not support Model Sparse Attention yet')
            t_key = (id(layout), id(token_control), device)
            t_hit = token_cache.get(t_key)
            if t_hit is None or t_hit[0] is not layout or t_hit[1] is not token_control:
                if len(token_cache) >= 16:
                    token_cache.clear()
                t_hit = (layout, token_control, token_weights.attention_biases(layout,plan,token_control,device))
                token_cache[t_key] = t_hit
            reference_biases=list(reference_biases or [])+t_hit[2]
            if active_backend not in (BACKENDS[3], BACKENDS[4], AUTO):active_backend=BACKENDS[0]
            if not logged[0]:print('[TARA-H3 token weights] ACTIVE: prompt text-key logit gains, Flash Partitions; visual rows unchanged.',flush=True)
        activity = None
        if float(args['timestep'].flatten()[0]) >= bias_sigma_min:
            if telemetry and watched and watched() and bias_strength and cap and 'activity' not in failed_backends:
                activity = block_activity.Activity(telemetry, len(net.blocks), bias_block_start, bias_block_end)
            to['optimized_attention_override'] = attention_override(ctx,reference_biases=reference_biases, previous=incoming, backend=active_backend, plan=plan, log_first=not logged[0], sparse_patch=sparse_patch, dense_backend=dense_backend,
                                                                    blocks=(bias_block_start, bias_block_end), failed=failed_backends,
                                                                    auto_sparse=sparse_attention == SPARSE_MODES[0],
                                                                    auto_dense=backend == AUTO, report=telemetry,
                                                                    live=live if telemetry and 'live' not in failed_backends else None,
                                                                    activity=activity, used=used,
                                                                    temporal_pruning=temporal_pruning)
        copied = dict(args, c=dict(conds, minimax_payload=dict(payload, layout=model_native if native_rope else layout), transformer_options=to))
        if not logged[0]:
            rows = int(source.sum()) // max(frames, 1)
            scale_note = f' (auto from {strength:g}: {rows} reference rows/frame, {TRAIN_MOTION_ROWS} in training)' if bias_strength != strength else ''
            win_note = f'; context_window={len(ctx_window.index_list)}/{ctx_window.total_frames} latents' if ctx_window is not None else ''
            print(f'[TARA-H3] {core.VERSION}: <Video {video_index}>, {int(source.sum())} motion rows; {"native RoPE, bias on the aligned clock" if native_rope else "temporal RoPE aligned"}; soft window={window}s strength={bias_strength:.2f}{scale_note} cap={cap}; images remain native; Add Guide {"kept (native)" if payload.get("keyframes") else "OFF"}; backend={"sage fused, per-row times (token drop)" if getattr(plan, "prefer_fused", False) and fused is not None else active_backend}; packed_rows={layout.seq_len}{win_note}', flush=True)
            if sparse_patch is not None:
                if sparse_compat.is_spark(sparse_patch):
                    print('[TARA-H3] spark-attn uses the native one-pass Kitchen extension (falls back to dense when unavailable). Watch for Kitchen ONE-PASS spark kernel ACTIVE.', flush=True)
                else:
                    print('[TARA-H3] sol-attn uses the native one-pass extension when installed; otherwise frame-wise compatibility repeats work. Watch for Kitchen ONE-PASS sol kernel ACTIVE.', flush=True)
            logged[0] = True
        calls[0]+=1
        if telemetry:
            telemetry(dict(phase='evaluating', evaluation=calls[0], backend=active_backend,
                           motion_rows=int(source.sum()), packed_rows=layout.seq_len,
                           duration_seconds=float((layout.position_ids[target, 0].max()-layout.position_ids[target, 0].min())/40.0)))
        if telemetry and calls[0] == 1:
            try:
                telemetry(dict(phase='guide', thumbnails=probe.thumbnails(reference_frames) if reference_frames is not None else []))
            except Exception as exc:
                print(f'[TARA-H3] guide thumbnails skipped: {exc}',flush=True)
        started=time.perf_counter()
        result=previous(model_function, copied) if previous else model_function(copied['input'], copied['timestep'], **copied['c'])
        sigma=float(args['timestep'].flatten()[0])
        if activity is not None and 'activity' not in failed_backends:
            try:
                activity.finish()
            except Exception as exc:
                failed_backends.add('activity')
                print(f'[TARA-H3] block activity skipped: {exc}',flush=True)
        if structure_guidance > 1.0 and sigma >= structure_sigma_min:
            # Second pass without the motion video and without the temporal patch (no source rows to bias).
            f_key = id(native)
            f_hit = free_cache.get(f_key)
            if f_hit is None or f_hit[0] is not native:
                if len(free_cache) >= 16:
                    free_cache.clear()
                f_hit = (native, structure_free_payload(payload, native, video_index))
                free_cache[f_key] = f_hit
                if not sg_logged[0]:
                    print(f'[TARA-H3] structure guidance w={structure_guidance:g} at sigma >= {structure_sigma_min:g}: one extra pass without <Video {video_index}> per step', flush=True)
                    sg_logged[0] = True
            free_args = dict(args, c=dict(conds, minimax_payload=f_hit[1]))
            free = previous(model_function, free_args) if previous else model_function(free_args['input'], free_args['timestep'], **free_args['c'])
            result = structure_guided(result, free, structure_guidance)
        if calls[0]<=2:
            if device.type=='cuda':torch.cuda.synchronize(device)
            print(f'[TARA-H3] model evaluation {calls[0]} finished in {time.perf_counter()-started:.2f}s (includes weights/offload and all blocks)',flush=True)
        if telemetry:
            view = live.report(plan.frame_times) if live.parts else None
            if view:
                sigmas = to.get('sample_sigmas')
                step = int((sigmas.to('cpu')-sigma).abs().argmin())+1 if sigmas is not None and len(sigmas) > 1 else None
                index = [int(i) for i in ctx_window.index_list] if ctx_window is not None else list(range(len(view['tara'])))
                telemetry(dict(view, phase='live', index=index, total=ctx_window.total_frames if ctx_window is not None else len(index),
                               step=step, steps=len(sigmas)-1 if step else None))
            telemetry(dict(phase='evaluation_complete', evaluation=calls[0],
                           elapsed_seconds=time.perf_counter()-started))
        return result

    patched.set_model_unet_function_wrapper(wrapper)
    run_metrics.install(patched, telemetry, used, dict(
        strength=strength, reference_mode=reference_mode, reference_mass=reference_mass, attention_backend=backend,
        sparse_attention=sparse_attention, blocks=[bias_block_start, min(bias_block_end, len(getattr(net, 'blocks', ()))-1)],
        reference_token_drop=token_drop_share, structure_guidance=structure_guidance,
        temporal_pruning=temporal_pruning))
    patched.model_options[MARKER] = dict(version=core.VERSION, video_index=video_index, backend=backend, **cfg)
    return patched


class BFSMiniMaxH3NativeTemporal:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'model': ('MODEL',),
            'motion_video_index': ('INT', {'default':1, 'min':1, 'max':100,
                'tooltip':'Native <Video N> supplying motion. Picture numbering is independent.'}),
            'strength': ('FLOAT', {'default':2.0,'min':0.0,'max':20.0,'step':0.1}),
            'window_seconds': ('FLOAT', {'default':0.2,'min':0.0,'max':10.0,'step':0.01}),
            'falloff_seconds': ('FLOAT', {'default':0.25,'min':0.01,'max':10.0,'step':0.01}),
            'max_penalty': ('FLOAT', {'default':6.0,'min':0.0,'max':30.0,'step':0.1})},
            'hidden': {'unique_id': 'UNIQUE_ID'},
            'optional': {'attention_backend': (BACKENDS, {'default': AUTO, 'tooltip':'auto (default): the Kitchen one-pass CUDA kernel when a verified binary exists for this GPU, otherwise sage fused (one SageAttention Triton pass with the bias inside the kernel), then sage partitions, then flash partitions. With Model Sparse Attention (sol-attn) connected, the sol one-pass kernel is used. An official Model Attention Backend Kitchen selection is detected automatically. Kitchen uses an optional one-pass temporal extension when installed, otherwise frame-wise compatibility. Flex is the original implementation. Sage partitions keep the same exact bias with SageAttention kernels (~2x faster attention than flash partitions). Flash augmented: one FlashAttention pass with the bias carried in extra head dimensions (frames + 128); works with any tokens per frame and is used automatically with reference_token_drop.'}),
                'structure_guidance': ('FLOAT', {'default':1.0,'min':1.0,'max':5.0,'step':0.05,
                    'tooltip':'Experimental structure CFG (SolarRenderer): output + (w-1)*(output - output without <Video N>). 1 = off; ~1.5 follows the motion video more. Costs one extra model pass per step where active.'}),
                'structure_sigma_min': ('FLOAT', {'default':0.0,'min':0.0,'max':1.0,'step':0.01,
                    'tooltip':'Structure guidance only at noise levels >= this (structure is laid down at high noise); lower-noise steps skip the extra pass.'}),
                'strength_scale': (STRENGTH_SCALES, {'default': STRENGTH_SCALES[0],
                    'tooltip':'fixed (default): use strength as given. auto: when the reference video has more tokens per frame than in training (672x384), lower the bias as strength*sqrt(252/rows), e.g. 2.0 -> 1.07 for a 704x1280 reference; never raises it. Try auto for references above ~0.4 MP.'}),
                'bias_preset': (list(BIAS_PRESETS), {'default': 'full',
                    'tooltip':'Where the temporal bias is applied. full = every block and step (training default). blocks 0-11 = early blocks only, other blocks run native attention. sigma >= 0.90 = high-noise steps only. custom = bias_block_start/end and bias_sigma_min below.'}),
                'bias_block_start': ('INT', {'default':0,'min':0,'max':99,
                    'tooltip':'First transformer block that receives the temporal bias. Other blocks run the native attention backend (faster).'}),
                'bias_block_end': ('INT', {'default':99,'min':0,'max':99,
                    'tooltip':'Last transformer block that receives the temporal bias (H3 has 50 blocks, 0-49).'}),
                'bias_sigma_min': ('FLOAT', {'default':0.0,'min':0.0,'max':1.0,'step':0.01,
                    'tooltip':'Apply the temporal bias only at noise levels >= this; later steps run native attention (motion is laid down at high noise).'}),
                'reference_token_drop': ('FLOAT', {'default':0.0,'min':0.0,'max':0.95,'step':0.05,
                    'tooltip':'Experimental (idea from CodecOPSD, arXiv 2611.31184): leave out this share of the motion video tokens that are most predictable from the previous frame (static background), so the DiT sequence is shorter. 0 = off. Needs reference_frames. With strength > 0 the exact bias runs in one pass: sage fused with per-row times (flash augmented as fallback); strength 0 keeps the selected backend.'}),
                'reference_mode': (REFERENCE_MODES, {'default': REFERENCE_MODES[2], 'tooltip': 'redistribute (any LoRA, default): the motion video keeps its native RoPE positions, so the base model and any LoRA read it as an ordinary reference; the temporal bias on the aligned clock only redistributes the attention the output gives the motion video in time, its total share stays the native one (no extra copying). content (TARA LoRA): the motion video moves onto the output clock (shared RoPE time) plus the temporal bias; only for a LoRA trained with TARA. bias only (any LoRA): like redistribute without keeping the share; slightly faster, but the base model copies the video more. All three modes work with reference_token_drop.'}),
                'reference_mass': ('FLOAT', {'default': 1.0, 'min': 0.05, 'max': 4.0, 'step': 0.05, 'tooltip': 'redistribute only: share of attention the output gives the motion video, relative to native H3 (1 = native). Lower = follows the prompt/LoRA more and copies the video less; the timing still comes from the bias.'}),
                'sparse_attention': (SPARSE_MODES, {'default': SPARSE_MODES[0], 'advanced': True,
                    'tooltip': 'What to do with a connected Model Sparse Attention node. Sparse attention skips part of the attention: with TARA it is only a little faster, only on larger videos, and it changes the result. auto: use it only when it is at least 20% faster than full attention on this GPU (measured once, see the panel). use connected: always use it. off (dense): never use it. No effect when no sparse node is connected. One sparse node is enough: with several, the last one is used and the others are ignored. Numbers: docs/ATTENTION_KERNELS.md'}),
                'reference_frames': ('IMAGE', {'tooltip':'The frames of the motion video, the same ones connected to Reference to Video as <Video N>. Only needed for reference_token_drop.'}),
                'temporal_pruning': (PRUNING_MODES, {'default': PRUNING_MODES[0], 'advanced': True,
                    'tooltip': 'Experimental speedup for long clips (24 latent frames or more) with spark-attn: distant moments of the motion video are read through summaries. While it can run, spark-attn is used even with sparse_attention on auto. Needs a connected spark-attn node. It changes the result: fast motion held up in two 10 s tests, but small invented details are possible. off (default): standard kernel. auto (balanced 4096): steps about 1.45x faster in three 10 s tests on an RTX 5090. fast (2048): slightly faster. When it cannot run, the console says why. Details: docs/ATTENTION_KERNELS.md'})}}
    RETURN_TYPES = ('MODEL',)
    FUNCTION = 'apply'
    CATEGORY = 'BFS/MiniMax H3'
    DESCRIPTION = ('Experimental native_temporal_v1 inference for the matching motion-transfer LoRA. '
        'Keep the motion video in MiniMax H3 Reference to Video positive conditioning; route this MODEL '
        'to the guider. No Add Guide or VSA. Guide/output must share a 24fps temporal grid. '
        'Does not encode video or load the LoRA. Defaults match training.')

    def apply(self, model, motion_video_index=1, strength=2.0, window_seconds=0.2, falloff_seconds=0.25, max_penalty=6.0, attention_backend=AUTO, unique_id=None,
              structure_guidance=1.0, structure_sigma_min=0.0, strength_scale=STRENGTH_SCALES[0], bias_preset='full', bias_block_start=0, bias_block_end=99, bias_sigma_min=0.0,
              reference_token_drop=0.0, reference_frames=None, reference_mode=REFERENCE_MODES[2], reference_mass=1.0,
              sparse_attention=SPARSE_MODES[0], temporal_pruning=PRUNING_MODES[0]):
        if BIAS_PRESETS.get(bias_preset) is not None:
            bias_block_start, bias_block_end, bias_sigma_min = BIAS_PRESETS[bias_preset]
        def report(data):
            # Optional UI telemetry must never prevent inference (including API-only use).
            try:
                from server import PromptServer
                PromptServer.instance.send_sync('bfs-tara-monitor', dict(data, node=str(unique_id)))
            except Exception:
                pass
        return (patch_temporal_model(model,motion_video_index,strength,window_seconds,falloff_seconds,max_penalty,attention_backend,
                                     telemetry=report if unique_id is not None else None,
                                     structure_guidance=structure_guidance, structure_sigma_min=structure_sigma_min,
                                     bias_block_start=bias_block_start, bias_block_end=bias_block_end, bias_sigma_min=bias_sigma_min,
                                     strength_scale=strength_scale, token_drop_share=reference_token_drop,
                                     reference_frames=reference_frames, reference_mode=reference_mode, reference_mass=reference_mass,
                                     sparse_attention=sparse_attention,
                                     watched=lambda: str(unique_id) in block_activity.WATCHED,
                                     temporal_pruning=temporal_pruning),)

NODE_CLASS_MAPPINGS = {'BFSMiniMaxH3NativeTemporal': BFSMiniMaxH3NativeTemporal}
NODE_DISPLAY_NAME_MAPPINGS = {'BFSMiniMaxH3NativeTemporal': 'BFS MiniMax H3 TARA - Native Temporal Alignment'}
