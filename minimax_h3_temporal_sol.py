"""Prefer the optional one-pass temporal Sol kernel; preserve legacy fallback.

Without that extension, the public kernel accepts equal-length Q/K/V and a key-only bias. Therefore
this compatibility path runs one unbiased pass and one full-sequence pass per
latent target frame, retaining only that frame's query rows. It is deliberately
not advertised as a fast one-pass temporal sparse kernel.
"""
import inspect
import torch
try:
    from . import minimax_h3_temporal_kernel as native_kernel
    from . import minimax_h3_temporal_pruned as pruned_kernel
except ImportError:
    import minimax_h3_temporal_kernel as native_kernel
    import minimax_h3_temporal_pruned as pruned_kernel


def sol_function():
    try:
        import comfy_kitchen as ck
    except ImportError as exc:
        raise RuntimeError('Temporal sol-attn requires Comfy Kitchen.') from exc
    fn = getattr(ck, 'sol_attn', None)
    if fn is None or 'key_bias' not in inspect.signature(fn).parameters:
        raise RuntimeError('Update comfy-kitchen: temporal sol-attn requires sol_attn(key_bias=...).')
    return fn


def pruning_blocked(q, plan, ctx, mode):
    """Why temporal pruning cannot run for this attention call, or None when it can."""
    key_order_from = (plan.target_start+63)//64*64
    reason = pruned_kernel.skip_reason(plan, ctx, q.shape[2], key_order_from, pruned_kernel.chunk_for(mode))
    if reason is None and not native_kernel.supports_pruning(q) and not pruned_kernel.sidecar_ready(q):
        reason = 'the installed temporal kernel has no pruning for this GPU and system'
    return reason


def attention(q, k, v, plan, ctx, *, tau=1.3, token_aug=0, sink_q=(0, 0), spark_attn=False, topk_ratio=0.0, preserve_mass=False, mass_log=0.0, temporal_pruning='off', kernel=None):
    kind = 'spark' if spark_attn else 'sol'
    if q.shape[0] != 1 or q.shape != k.shape or q.shape != v.shape or q.shape[-1] != 128:
        raise ValueError(f'Temporal {kind}-attn requires one packed self-attention sequence with head dimension 128.')
    if plan.source_stop > plan.target_start:
        raise ValueError(f'Temporal {kind}-attn requires native motion references before the target video.')
    sink_blocks = [0, (plan.target_start+63)//64]
    key_order_from = sink_blocks[1]*64 if spark_attn else None
    if kernel is None:
        extra_native = {'preserve_mass': True, 'mass_log': float(mass_log)} if preserve_mass else {}
        if spark_attn and temporal_pruning != 'off':
            chunk = pruned_kernel.chunk_for(temporal_pruning)
            reason = pruning_blocked(q, plan, ctx, temporal_pruning)
            if reason is None:
                if native_kernel.supports_pruning(q):
                    extra_native['temporal_pruning_chunk'] = chunk
                    if not getattr(plan, '_pruned_active_logged', False):
                        print(
                            f'[TARA-H3] temporal pruning ACTIVE: mode={temporal_pruning}, chunk={chunk}, '
                            f'frames={plan.frames}, N={q.shape[2]} (far-field <Video 1> summary folding).',
                            flush=True,
                        )
                        plan._pruned_active_logged = True
                else:
                    pruned = pruned_kernel.run_spark(
                        q, k, v, plan, ctx,
                        tau=tau, sink_q=sink_q, topk_ratio=float(topk_ratio),
                        key_order_from=key_order_from, preserve_mass=preserve_mass,
                        mass_log=float(mass_log), mode=temporal_pruning,
                    )
                    if pruned is not None:
                        return pruned
                    reason = 'the pruned kernel could not group the video tokens'
            if reason and not getattr(plan, '_pruned_skip_logged', False):
                pruned_kernel.log_skipped(reason)
                plan._pruned_skip_logged = True
        if spark_attn:
            native = native_kernel.run('spark',q,k,v,plan,ctx,tau=tau,token_aug=0,sink_q=sink_q,
                                       topk_ratio=float(topk_ratio),key_order_from=key_order_from,**extra_native)
        else:
            native = native_kernel.run('sol',q,k,v,plan,ctx,tau=tau,token_aug=token_aug,sink_q=sink_q,**extra_native)
        if native is not None:
            return native
    fn = sol_function() if kernel is None else kernel
    # Sol/Spark's key bias is applied only in the exact branch: all conditioning keys,
    # including the selected motion video, must be forced exact regardless of
    # the ordinary sparse node's sink_conditioning setting.
    common = dict(tau=float(tau), sink_blocks=sink_blocks, topk_ratio=float(topk_ratio) if spark_attn else 0.,
                  tail=True, token_aug=0 if spark_attn else int(token_aug))
    if spark_attn:
        common['key_order_from'] = key_order_from
    qs, ks, vs = [x.transpose(1, 2) for x in (q, k, v)]
    if kernel is None and q.dtype == torch.float32:
        qs, ks, vs = [x.to(torch.bfloat16) for x in (qs, ks, vs)]
    if (ctx.strength == 0 or ctx.cap == 0) and not (preserve_mass and float(mass_log) != 0.0):
        return fn(qs, ks, vs, sink_q=list(sink_q), **common).transpose(1, 2).to(q.dtype)
    if (spark_attn or preserve_mass) and kernel is None:
        raise RuntimeError(f'Temporal {kind}-attn{" redistribute" if preserve_mass else ""} requires the Kitchen ONE-PASS native extension with Spark support.')
    out = fn(qs, ks, vs, sink_q=list(sink_q), **common).transpose(1, 2).clone()
    cache_key = (q.device, q.shape[2], float(ctx.strength), float(ctx.window), float(ctx.falloff), float(ctx.cap))
    if getattr(plan, '_sol_bias_key', None) != cache_key:
        ft = ctx.times[0, plan.target_start:plan.target_stop:plan.target_frame_rows]
        st = ctx.times[0, plan.source_start:plan.source_stop]
        penalty = (ctx.strength*(torch.relu((ft[:, None]-st[None, :]).abs()-ctx.window)/ctx.falloff).square()).clamp(max=ctx.cap)
        bias = torch.zeros((plan.frames, q.shape[2]), device=q.device, dtype=torch.float32)
        bias[:, plan.source_start:plan.source_stop] = -penalty
        plan._sol_bias, plan._sol_bias_key = bias, cache_key
    for frame in range(plan.frames):
        lo = plan.target_start+frame*plan.target_frame_rows
        hi = lo+plan.target_frame_rows
        # Outputs for other frames are discarded: their temporal bias differs.
        result = fn(qs, ks, vs, key_bias=plan._sol_bias[frame], sink_q=[0, 0], **common)
        out[:, :, lo:hi] = result[:, lo:hi].transpose(1, 2)
    return out.to(q.dtype)
