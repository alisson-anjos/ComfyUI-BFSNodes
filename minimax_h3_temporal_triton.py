"""One-pass TARA attention: SageAttention's Triton INT8 kernel with the temporal bias fused in.

Derived from SageAttention (Apache-2.0, https://github.com/thu-ml/SageAttention,
triton/attn_qk_int8_per_block.py). The key loop is split at the motion-video rows:
keys before and after it run the unmodified Sage loop; motion keys of target-query
tiles add the TARA penalty, computed in registers from each latent frame's time.
Same bias as the partition backends, one pass. Times are read per packed row, so the motion video may have any
number of rows per frame (reference_token_drop).
"""
import torch
import triton
import triton.language as tl
from sageattention.triton.quant_per_block import per_block_int8

LOG2E = 1.44269504


@triton.jit
def _inner(acc, l_i, m_i, q, q_scale, kv_len, K, V, K_scale, stride_kn, stride_vn, lo, hi,
           q_time, q_target, Times, SA, SB, WINDOW, INV_FALLOFF, STRENGTH, CAP,
           BIAS: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr):
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, HEAD_DIM)
    K_ptrs = K + (lo + offs_n[None, :]) * stride_kn + offs_k[:, None]
    V_ptrs = V + (lo + offs_n[:, None]) * stride_vn + offs_k[None, :]
    K_scale_ptr = K_scale + lo // BLOCK_N
    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        k_mask = offs_n[None, :] < (kv_len - start_n)
        k = tl.load(K_ptrs, mask=k_mask)
        k_scale = tl.load(K_scale_ptr)
        qk = tl.dot(q, k).to(tl.float32) * (q_scale * k_scale)
        qk += tl.where(k_mask, 0, -1.0e6)
        if BIAS:
            cols = start_n + offs_n
            k_source = (cols >= SA) & (cols < SB)
            k_time = tl.load(Times + tl.where(k_source, cols, 0))
            gap = tl.maximum(tl.abs(q_time[:, None] - k_time[None, :]) - WINDOW, 0.0) * INV_FALLOFF
            penalty = tl.minimum(STRENGTH * gap * gap, CAP)
            qk -= tl.where(q_target[:, None] & k_source[None, :], penalty * 1.44269504, 0.0)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        qk = qk - m_ij[:, None]
        p = tl.math.exp2(qk)
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]
        v = tl.load(V_ptrs, mask=offs_n[:, None] < (kv_len - start_n))
        acc += tl.dot(p.to(tl.float16), v, out_dtype=tl.float16)
        m_i = m_ij
        K_ptrs += BLOCK_N * stride_kn
        K_scale_ptr += 1
        V_ptrs += BLOCK_N * stride_vn
    return acc, l_i, m_i


@triton.jit
def _tara_fwd(Q, K, V, Q_scale, K_scale, Out, Times,
              stride_qh, stride_qn, stride_kh, stride_kn, stride_vh, stride_vn, stride_oh, stride_on,
              qo_len, kv_len, TA, TB, SA, SB, WINDOW, INV_FALLOFF, STRENGTH, CAP,
              HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    start_m = tl.program_id(0)
    off_h = tl.program_id(1).to(tl.int64)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + off_h * stride_qh + offs_m[:, None] * stride_qn + offs_k[None, :], mask=offs_m[:, None] < qo_len)
    q_scale = tl.load(Q_scale + off_h * tl.cdiv(qo_len, BLOCK_M) + start_m)
    K = K + off_h * stride_kh
    V = V + off_h * stride_vh
    K_scale = K_scale + off_h * tl.cdiv(kv_len, BLOCK_N)

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    q_target = (offs_m >= TA) & (offs_m < TB)
    q_time = tl.load(Times + tl.where(q_target, offs_m, 0))

    lo = (SA // BLOCK_N) * BLOCK_N
    hi = tl.cdiv(SB, BLOCK_N) * BLOCK_N
    acc, l_i, m_i = _inner(acc, l_i, m_i, q, q_scale, kv_len, K, V, K_scale, stride_kn, stride_vn, 0, lo,
                           q_time, q_target, Times, SA, SB, WINDOW, INV_FALLOFF, STRENGTH, CAP,
                           False, HEAD_DIM, BLOCK_N)
    if (start_m * BLOCK_M + BLOCK_M > TA) & (start_m * BLOCK_M < TB):
        acc, l_i, m_i = _inner(acc, l_i, m_i, q, q_scale, kv_len, K, V, K_scale, stride_kn, stride_vn, lo, hi,
                               q_time, q_target, Times, SA, SB, WINDOW, INV_FALLOFF, STRENGTH, CAP,
                               True, HEAD_DIM, BLOCK_N)
    else:
        acc, l_i, m_i = _inner(acc, l_i, m_i, q, q_scale, kv_len, K, V, K_scale, stride_kn, stride_vn, lo, hi,
                               q_time, q_target, Times, SA, SB, WINDOW, INV_FALLOFF, STRENGTH, CAP,
                               False, HEAD_DIM, BLOCK_N)
    acc, l_i, m_i = _inner(acc, l_i, m_i, q, q_scale, kv_len, K, V, K_scale, stride_kn, stride_vn, hi, kv_len,
                           q_time, q_target, Times, SA, SB, WINDOW, INV_FALLOFF, STRENGTH, CAP,
                           False, HEAD_DIM, BLOCK_N)
    acc = acc / l_i[:, None]
    O_ptrs = Out + off_h * stride_oh + offs_m[:, None] * stride_on + offs_k[None, :]
    tl.store(O_ptrs, acc.to(Out.type.element_ty), mask=offs_m[:, None] < qo_len)


@triton.jit
def _inner_preserve(acc, l_i, m_i, acc2, l2, m2, l0, m0, q, q_scale, kv_len, K, V, K_scale, stride_kn, stride_vn, lo, hi,
                    q_time, q_target, Times, SA, SB, WINDOW, INV_FALLOFF, STRENGTH, CAP,
                    HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr):
    """Motion-video key range for redistribute: motion keys go to a biased accumulator (acc2) and an unbiased
    normalizer (l0, m0); other keys in edge blocks go to the regular accumulator."""
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, HEAD_DIM)
    K_ptrs = K + (lo + offs_n[None, :]) * stride_kn + offs_k[:, None]
    V_ptrs = V + (lo + offs_n[:, None]) * stride_vn + offs_k[None, :]
    K_scale_ptr = K_scale + lo // BLOCK_N
    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        k_mask = offs_n[None, :] < (kv_len - start_n)
        k = tl.load(K_ptrs, mask=k_mask)
        k_scale = tl.load(K_scale_ptr)
        qk = tl.dot(q, k).to(tl.float32) * (q_scale * k_scale)
        cols = start_n + offs_n
        k_source = (cols >= SA) & (cols < SB) & (cols < kv_len)
        src = k_source[None, :]
        v = tl.load(V_ptrs, mask=offs_n[:, None] < (kv_len - start_n))
        # unbiased normalizer of the motion keys
        qk_u = tl.where(src, qk, -1.0e6)
        m0n = tl.maximum(m0, tl.max(qk_u, 1))
        l0 = l0 * tl.math.exp2(m0 - m0n) + tl.sum(tl.math.exp2(qk_u - m0n[:, None]), 1)
        m0 = m0n
        # biased motion accumulator
        k_time = tl.load(Times + tl.where(k_source, cols, 0))
        gap = tl.maximum(tl.abs(q_time[:, None] - k_time[None, :]) - WINDOW, 0.0) * INV_FALLOFF
        penalty = tl.minimum(STRENGTH * gap * gap, CAP)
        qk_b = qk_u - tl.where(q_target[:, None] & src, penalty * 1.44269504, 0.0)
        m2n = tl.maximum(m2, tl.max(qk_b, 1))
        p = tl.math.exp2(qk_b - m2n[:, None])
        alpha = tl.math.exp2(m2 - m2n)
        l2 = l2 * alpha + tl.sum(p, 1)
        acc2 = acc2 * alpha[:, None] + tl.dot(p.to(tl.float16), v, out_dtype=tl.float16)
        m2 = m2n
        if (start_n < SA) | (start_n + BLOCK_N > SB):
            qk_r = tl.where(src | (offs_n[None, :] >= (kv_len - start_n)), -1.0e6, qk)
            m_ij = tl.maximum(m_i, tl.max(qk_r, 1))
            p = tl.math.exp2(qk_r - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v, out_dtype=tl.float16)
            m_i = m_ij
        K_ptrs += BLOCK_N * stride_kn
        K_scale_ptr += 1
        V_ptrs += BLOCK_N * stride_vn
    return acc, l_i, m_i, acc2, l2, m2, l0, m0


@triton.jit
def _tara_fwd_preserve(Q, K, V, Q_scale, K_scale, Out, Times,
                       stride_qh, stride_qn, stride_kh, stride_kn, stride_vh, stride_vn, stride_oh, stride_on,
                       qo_len, kv_len, TA, TB, SA, SB, WINDOW, INV_FALLOFF, STRENGTH, CAP, MASS_LOG2,
                       HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    start_m = tl.program_id(0)
    off_h = tl.program_id(1).to(tl.int64)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + off_h * stride_qh + offs_m[:, None] * stride_qn + offs_k[None, :], mask=offs_m[:, None] < qo_len)
    q_scale = tl.load(Q_scale + off_h * tl.cdiv(qo_len, BLOCK_M) + start_m)
    K = K + off_h * stride_kh
    V = V + off_h * stride_vh
    K_scale = K_scale + off_h * tl.cdiv(kv_len, BLOCK_N)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    q_target = (offs_m >= TA) & (offs_m < TB)
    q_time = tl.load(Times + tl.where(q_target, offs_m, 0))
    lo = (SA // BLOCK_N) * BLOCK_N
    hi = tl.cdiv(SB, BLOCK_N) * BLOCK_N
    acc, l_i, m_i = _inner(acc, l_i, m_i, q, q_scale, kv_len, K, V, K_scale, stride_kn, stride_vn, 0, lo,
                           q_time, q_target, Times, SA, SB, WINDOW, INV_FALLOFF, STRENGTH, CAP,
                           False, HEAD_DIM, BLOCK_N)
    acc, l_i, m_i = _inner(acc, l_i, m_i, q, q_scale, kv_len, K, V, K_scale, stride_kn, stride_vn, hi, kv_len,
                           q_time, q_target, Times, SA, SB, WINDOW, INV_FALLOFF, STRENGTH, CAP,
                           False, HEAD_DIM, BLOCK_N)
    if (start_m * BLOCK_M + BLOCK_M > TA) & (start_m * BLOCK_M < TB):
        acc2 = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        l2 = tl.zeros([BLOCK_M], dtype=tl.float32)
        m2 = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
        l0 = tl.zeros([BLOCK_M], dtype=tl.float32)
        m0 = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
        acc, l_i, m_i, acc2, l2, m2, l0, m0 = _inner_preserve(acc, l_i, m_i, acc2, l2, m2, l0, m0, q, q_scale, kv_len,
                                                              K, V, K_scale, stride_kn, stride_vn, lo, hi,
                                                              q_time, q_target, Times, SA, SB, WINDOW, INV_FALLOFF,
                                                              STRENGTH, CAP, HEAD_DIM, BLOCK_N)
        # the motion video keeps its native (unbiased) share, scaled by reference_mass; base-2 log domain
        lr = m_i + tl.math.log2(l_i)
        lm = m0 + tl.math.log2(l0) + tl.where(q_target, MASS_LOG2, 0.0)
        top = tl.maximum(lr, lm)
        wr = tl.math.exp2(lr - top)
        wm = tl.math.exp2(lm - top)
        acc = (acc / l_i[:, None] * wr[:, None] + acc2 / l2[:, None] * wm[:, None]) / (wr + wm)[:, None]
    else:
        acc, l_i, m_i = _inner(acc, l_i, m_i, q, q_scale, kv_len, K, V, K_scale, stride_kn, stride_vn, lo, hi,
                               q_time, q_target, Times, SA, SB, WINDOW, INV_FALLOFF, STRENGTH, CAP,
                               False, HEAD_DIM, BLOCK_N)
        acc = acc / l_i[:, None]
    O_ptrs = Out + off_h * stride_oh + offs_m[:, None] * stride_on + offs_k[None, :]
    tl.store(O_ptrs, acc.to(Out.type.element_ty), mask=offs_m[:, None] < qo_len)


def row_times(plan, n, device):
    """Seconds per packed row for the plan's motion and target rows (fixed rows per frame); 0 elsewhere."""
    times = getattr(plan, '_fused_row_times', None)
    if times is None or times.device != device or times.numel() != n:
        frame = torch.tensor(plan.frame_times, dtype=torch.float32)
        times = torch.zeros(n, dtype=torch.float32)
        times[plan.source_start:plan.source_stop] = frame.repeat_interleave(plan.source_frame_rows)
        times[plan.target_start:plan.target_stop] = frame.repeat_interleave(plan.target_frame_rows)
        times = plan._fused_row_times = times.to(device)
    return times


def attention(q, k, v, plan, strength, window, falloff, cap):
    """q, k, v: [1, heads, seq, 128] (HND). Same contract as fast.attention without reference biases."""
    times = row_times(plan, q.shape[2], q.device)
    if getattr(plan, 'preserve_mass', False):
        return attention_preserve(q, k, v, times, plan.source_start, plan.source_stop, plan.target_start,
                                  plan.target_stop, strength, window, falloff, cap, getattr(plan, 'mass_log', 0.0))
    return attention_rows(q, k, v, times, plan.source_start, plan.source_stop, plan.target_start, plan.target_stop,
                          strength, window, falloff, cap)


def attention_rows(q, k, v, times, sa, sb, ta, tb, strength, window, falloff, cap):
    """Rows sa:sb are motion keys, ta:tb target queries; times [seq] float32 seconds on q's device."""
    if q.shape[0] != 1 or q.shape[-1] != 128 or q.shape != k.shape or q.shape != v.shape:
        raise RuntimeError('TARA one-pass kernel needs one packed sequence with head dim 128')
    k = k.contiguous()
    q_int8, q_scale, k_int8, k_scale = per_block_int8(q.contiguous(), k, km=k.mean(dim=2, keepdim=True),
                                                      sm_scale=q.shape[-1] ** -0.5, tensor_layout="HND")
    v = v.to(torch.float16).contiguous()
    o = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    n = q.shape[2]
    grid = (triton.cdiv(n, 128), q.shape[1])
    _tara_fwd[grid](q_int8, k_int8, v, q_scale, k_scale, o, times,
                    q_int8.stride(1), q_int8.stride(2), k_int8.stride(1), k_int8.stride(2),
                    v.stride(1), v.stride(2), o.stride(1), o.stride(2),
                    n, n, ta, tb, sa, sb,
                    float(window), 1.0 / float(falloff), float(strength), float(cap),
                    HEAD_DIM=128, BLOCK_M=128, BLOCK_N=64, num_warps=8, num_stages=2)
    return o


def attention_preserve(q, k, v, times, sa, sb, ta, tb, strength, window, falloff, cap, mass_log=0.0):
    """redistribute in one pass: motion keys biased in time, their total share kept at the unbiased one."""
    if q.shape[0] != 1 or q.shape[-1] != 128 or q.shape != k.shape or q.shape != v.shape:
        raise RuntimeError('TARA one-pass kernel needs one packed sequence with head dim 128')
    k = k.contiguous()
    q_int8, q_scale, k_int8, k_scale = per_block_int8(q.contiguous(), k, km=k.mean(dim=2, keepdim=True),
                                                      sm_scale=q.shape[-1] ** -0.5, tensor_layout="HND")
    v = v.to(torch.float16).contiguous()
    o = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    n = q.shape[2]
    grid = (triton.cdiv(n, 128), q.shape[1])
    _tara_fwd_preserve[grid](q_int8, k_int8, v, q_scale, k_scale, o, times,
                             q_int8.stride(1), q_int8.stride(2), k_int8.stride(1), k_int8.stride(2),
                             v.stride(1), v.stride(2), o.stride(1), o.stride(2),
                             n, n, ta, tb, sa, sb,
                             float(window), 1.0 / float(falloff), float(strength), float(cap), float(mass_log) * LOG2E,
                             HEAD_DIM=128, BLOCK_M=128, BLOCK_N=64, num_warps=8, num_stages=2)
    return o
