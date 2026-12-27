"""Optional far-field <Video 1> temporal pruning helper for TARA-H3 Spark-Attn.

Default is 'off' (zero behavior change). When enabled on sufficiently long clips
(>= 24 latent frames and target tokens > chunk_tokens * 4) with Spark-Attn and an
active temporal bias (strength > 0, cap > 0), pure-far <Video 1> blocks are
folded through their summary keys instead of running full exact QK/PV tiles.

Primary path: passes temporal_pruning_chunk to comfy_kitchen.temporal_attention.sol_attn
when the loaded binary reports pruning support (see comfy-kitchen feat/h3-temporal-pruning).

Fallback path: if a local sidecar binary exists at
native_pruned/libck_temporal_pruned_sm{major}{minor}.so (ignored by git),
uses it directly with zero-copy aligned views. Otherwise returns None, and the caller
logs the reason once and runs the standard Kitchen ONE-PASS Spark kernel.
"""
import ctypes as C
from pathlib import Path
import platform
import threading
import torch

PRUNING_MODES = ['off', 'auto (balanced 4096)', 'fast (2048)']
MODE_CHUNKS = {
    'auto (balanced 4096)': 4096,
    'fast (2048)': 2048,
}
MIN_FRAMES = 24
_NATIVE_ABI = 1

_LOCK = threading.Lock()
_LIBS = {}
_FAILED = set()
_GROUP_API = None


def chunk_for(mode):
    """Return the temporal chunk size in tokens for `mode`, or 0 when disabled."""
    return int(MODE_CHUNKS.get(mode, 0))


def skip_reason(plan, ctx, rows, key_order_from, chunk_tokens):
    """Why this clip cannot be pruned, or None when it can."""
    frames = getattr(plan, 'frames', 0)
    if frames < MIN_FRAMES:
        return f'the clip is short ({frames} latent frames, needs {MIN_FRAMES})'
    if float(ctx.strength) <= 0.0 or float(ctx.cap) <= 0.0:
        return 'strength or max_penalty is 0'
    if key_order_from is None or rows - int(key_order_from) <= chunk_tokens * 4:
        return f'the video has too few tokens (needs more than {chunk_tokens * 4})'
    return None


def sidecar_ready(q):
    return q.device.type == 'cuda' and _load_lib(q.device) is not None and _get_group_api() is not None


def log_skipped(reason):
    print(f'[TARA-H3] temporal pruning NOT used: {reason}. The standard kernel runs instead.', flush=True)


def _get_group_api():
    global _GROUP_API
    if _GROUP_API is None:
        try:
            from comfy_kitchen.backends import cuda as ck_cuda
            api = (
                ck_cuda._SOL_GROUP_BASIS_ROWS,
                ck_cuda._SOL_GROUP_DIMS,
                ck_cuda._feature_basis,
                ck_cuda._group_rows,
                ck_cuda.sol_key_order,
            )
            _GROUP_API = api if all(x is not None for x in api) else False
        except Exception:
            _GROUP_API = False
    return _GROUP_API if _GROUP_API else None


def _load_lib(device):
    if platform.system() != 'Linux' or platform.machine().lower() not in ('x86_64', 'amd64'):
        return None
    if getattr(torch.version, 'hip', None) is not None:
        return None
    major, minor = torch.cuda.get_device_capability(device)
    arch = int(major) * 10 + int(minor)
    with _LOCK:
        if arch in _LIBS:
            return _LIBS[arch]
        if arch in _FAILED:
            return None
        path = Path(__file__).parent / 'native_pruned' / f'libck_temporal_pruned_sm{major}{minor}.so'
        if not path.is_file():
            _FAILED.add(arch)
            return None
        try:
            lib = C.CDLL(str(path))
            lib.ck_temporal_abi_version.restype = C.c_int
            lib.ck_temporal_arch.restype = C.c_int
            lib.ck_temporal_last_error.restype = C.c_char_p
            if lib.ck_temporal_abi_version() != _NATIVE_ABI or lib.ck_temporal_arch() != arch:
                _FAILED.add(arch)
                return None
            ptr = C.c_void_p
            meta = C.POINTER(C.c_int64)
            lib.ck_temporal_sol_workspace.argtypes = [C.c_int, C.c_int, C.c_int]
            lib.ck_temporal_sol_workspace.restype = C.c_int64
            lib.ck_temporal_spark.argtypes = [ptr] * 8 + [meta, C.c_float, C.c_float, C.c_float, C.c_uint64]
            lib.ck_temporal_spark.restype = C.c_int
            _LIBS[arch] = lib
            return lib
        except Exception as exc:
            print(f'[TARA-H3] temporal pruning library unavailable ({exc}); using standard Spark kernel.', flush=True)
            _FAILED.add(arch)
            return None


def _sol_key_order_chunked(q, k, start, chunk_tokens):
    api = _get_group_api()
    if api is None:
        return None
    basis_rows, group_dims, feature_basis, group_rows, orig_sol_key_order = api
    if q.dim() != 4 or k.shape != q.shape:
        return None
    if chunk_tokens <= 64 or (chunk_tokens % 64) != 0:
        return None
    batch, t, h, d = q.shape
    if start < 0 or (start % 64) != 0 or start >= t:
        return None
    n, bh, dev = t - start, batch * h, q.device
    if n <= chunk_tokens:
        return orig_sol_key_order(q, k, start)

    order = torch.arange(t, device=dev, dtype=torch.int32).expand(bh, t).contiguous()
    r = min(group_dims, d)
    head_rows = lambda x, b, step: x[b, start::step].transpose(0, 1)  # noqa: E731
    step = max(1, n // basis_rows)
    w = feature_basis(
        lambda: torch.cat([head_rows(q, b, step) for b in range(batch)]).float(),
        lambda: torch.cat([head_rows(k, b, step) for b in range(batch)]).float(),
        r,
    ).to(k.dtype)

    feat = torch.empty(bh, n, r, dtype=k.dtype, device=dev)
    for b in range(batch):
        torch.bmm(head_rows(k, b, 1), w[b * h:(b + 1) * h], out=feat[b * h:(b + 1) * h])
    feat /= torch.linalg.vector_norm(feat, dim=-1, keepdim=True, dtype=torch.float32).clamp_(min=1e-12)

    n_full = n // chunk_tokens
    full_n = n_full * chunk_tokens
    if n_full > 0:
        max_chunks_per_call = max(1, 65535 // max(bh, 1))
        feat_full = feat[:, :full_n].view(bh, n_full, chunk_tokens, r)
        for c0 in range(0, n_full, max_chunks_per_call):
            c1 = min(n_full, c0 + max_chunks_per_call)
            nc = c1 - c0
            feat_c = torch.empty(bh * nc, chunk_tokens + 1, r, dtype=k.dtype, device=dev)
            feat_c[:, :chunk_tokens] = feat_full[:, c0:c1].reshape(bh * nc, chunk_tokens, r)
            feat_c[:, chunk_tokens] = 0
            sub_ord = group_rows(feat_c).to(torch.int32).view(bh, nc, chunk_tokens)
            offsets = start + torch.arange(c0, c1, device=dev, dtype=torch.int32) * chunk_tokens
            sub_ord.add_(offsets.view(1, nc, 1))
            order[:, start + c0 * chunk_tokens : start + c1 * chunk_tokens] = sub_ord.reshape(bh, nc * chunk_tokens)

    rem = n - full_n
    if rem > 64:
        feat_r = torch.empty(bh, rem + 1, r, dtype=k.dtype, device=dev)
        feat_r[:, :rem] = feat[:, full_n:]
        feat_r[:, rem] = 0
        order[:, start + full_n : t] = (group_rows(feat_r) + (start + full_n)).to(torch.int32)

    return order.view(batch, h, t)


def _policy_tensor(plan, ctx, device):
    key = (float(ctx.strength), float(ctx.window), float(ctx.falloff), float(ctx.cap), device)
    if getattr(plan, '_pruned_policy_key', None) != key:
        times = getattr(plan, 'frame_times', ())
        if not times:
            times = tuple(ctx.times[0, plan.target_start:plan.target_stop:plan.target_frame_rows].detach().cpu().tolist())
        vals = [
            float(plan.source_start), float(plan.source_stop),
            float(plan.target_start), float(plan.target_stop),
            float(plan.source_frame_rows), float(plan.target_frame_rows),
            float(ctx.strength), float(ctx.window), float(ctx.falloff), float(ctx.cap),
            *times,
        ]
        plan._pruned_policy_tensor = torch.tensor(vals, dtype=torch.float32, device=device)
        plan._pruned_policy_key = key
    return plan._pruned_policy_tensor


def run_spark(q, k, v, plan, ctx, *, tau=1.3, sink_q=(0, 0), topk_ratio=0.0,
              key_order_from=None, preserve_mass=False, mass_log=0.0, mode='off'):
    """Run local sidecar pruned Spark-Attn kernel when eligible; return None to fall through."""
    chunk_tokens = chunk_for(mode)
    if not chunk_tokens:
        return None
    if q.device.type != 'cuda' or key_order_from is None:
        return None
    n = int(q.shape[2])
    if (key_order_from % 64) != 0 or skip_reason(plan, ctx, n, key_order_from, chunk_tokens):
        return None
    lib = _load_lib(q.device)
    if lib is None or _get_group_api() is None:
        return None

    in_dtype = q.dtype
    with torch.cuda.device(q.device):
        qn, kn, vn = [t.transpose(1, 2) for t in (q, k, v)]
        if qn.dtype == torch.float32:
            qn, kn, vn = qn.to(torch.bfloat16), kn.to(torch.bfloat16), vn.to(torch.bfloat16)
        qn, kn, vn = [
            t if t.stride(-1) == 1 and t.data_ptr() % 16 == 0 and all(t.shape[i] <= 1 or t.stride(i) % 8 == 0 for i in range(3)) else t.contiguous()
            for t in (qn, kn, vn)
        ]

        order = _sol_key_order_chunked(qn, kn, int(key_order_from), int(chunk_tokens))
        if order is None:
            return None

        heads = int(qn.shape[2])
        blocks = (n + 63) // 64
        sink_end = int(key_order_from) // 64
        non_sink = max(0, blocks - sink_end)
        topk_count = max(0, min(non_sink - 1, max(1, round(float(topk_ratio) * non_sink)))) if float(topk_ratio) > 0.0 else -1
        elem = 1 if qn.dtype == torch.float16 else 0
        flags = (1 if preserve_mass else 0) | 2
        values = [
            n, heads, elem, sink_end, int(sink_q[0]), int(sink_q[1]), 0,
            *qn.stride()[:3], *kn.stride()[:3], *vn.stride()[:3],
            topk_count, 2, flags,
        ]
        metadata = (C.c_int64 * len(values))(*values)
        policy_t = _policy_tensor(plan, ctx, qn.device)
        need = int(lib.ck_temporal_sol_workspace(int(n), int(heads), 0))
        if need < 0:
            err = lib.ck_temporal_last_error()
            raise RuntimeError(err.decode(errors='replace') if err else 'ck_temporal_sol_workspace failed')
        ws = torch.empty(need, dtype=torch.uint8, device=qn.device)
        out = torch.empty((1, n, heads, 128), dtype=qn.dtype, device=qn.device)
        stream = torch.cuda.current_stream(qn.device).cuda_stream
        st = lib.ck_temporal_spark(
            qn.data_ptr(), kn.data_ptr(), vn.data_ptr(),
            order.data_ptr(), out.data_ptr(), ws.data_ptr(),
            policy_t.data_ptr(), None, metadata,
            float(tau), 128 ** -0.5, float(mass_log), stream,
        )
        if st < 0:
            err = lib.ck_temporal_last_error()
            raise RuntimeError(err.decode(errors='replace') if err else 'ck_temporal_spark (pruned) failed')

    if not getattr(plan, '_pruned_active_logged', False):
        print(
            f'[TARA-H3] temporal pruning ACTIVE: mode={mode}, chunk={chunk_tokens}, '
            f'frames={plan.frames}, N={n} (far-field <Video 1> summary folding).',
            flush=True,
        )
        plan._pruned_active_logged = True
    return out.transpose(1, 2).to(in_dtype)
