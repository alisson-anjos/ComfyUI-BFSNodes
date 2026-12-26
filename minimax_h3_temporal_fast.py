"""Exact bounded temporal bias through FlashAttention partitions; inference only.

The guide's weights are exp(-cap) globally plus positive local corrections
exp(-penalty)-exp(-cap). Other keys have weight 1. Merge partitions by logsumexp.
No compiled score modifier, dense score matrix, or subtraction of attention sums.
"""
from dataclasses import dataclass
import math
import torch


@dataclass
class Plan:
    source_start: int
    source_stop: int
    target_start: int
    target_stop: int
    source_frame_rows: int
    target_frame_rows: int
    frames: int
    cap: float
    corrections: list
    frame_times: tuple = ()


def make_plan(positions, source, target, strength, window, falloff, cap):
    si=torch.where(source)[0];ti=torch.where(target)[0]
    sa,sb=int(si[0]),int(si[-1])+1;ta,tb=int(ti[0]),int(ti[-1])+1
    if si.numel()!=sb-sa or ti.numel()!=tb-ta:
        raise ValueError('Fast temporal attention requires contiguous source and target video rows')
    st,sc=torch.unique_consecutive(positions[sa:sb,0],return_counts=True)
    tt,tc=torch.unique_consecutive(positions[ta:tb,0],return_counts=True)
    if not torch.equal(sc,sc[:1].expand_as(sc)) or not torch.equal(tc,tc[:1].expand_as(tc)):
        raise ValueError('Fast temporal attention requires a fixed spatial grid per video')
    if st.shape!=tt.shape or not torch.allclose(st,tt,rtol=0,atol=1e-9):
        raise ValueError('Fast temporal attention requires matching temporal grids')
    frames=st.numel();corrections=[]
    if strength>0 and cap>0:
        times=st.double()/40
        for offset in range(1-frames,frames):
            lo=max(0,-offset);hi=min(frames,frames-offset)
            dt=(times[lo:hi]-times[lo+offset:hi+offset]).abs()
            penalty=(strength*(torch.relu(dt-window)/falloff).square()).clamp(max=cap)
            # Stable log(exp(-penalty)-exp(-cap)); zero correction becomes -inf.
            logs=-penalty+torch.log(-torch.expm1(penalty-cap))
            if torch.isfinite(logs).any():corrections.append((offset,lo,hi,logs.float()))
    return Plan(sa,sb,ta,tb,int(sc[0]),int(tc[0]),frames,cap if strength>0 else 0.,corrections,tuple((st.float()/40).tolist()))


def flash_with_lse(q,k,v):
    # PyTorch's native FlashAttention primitive returns natural-log normalizers.
    if q.device.type!='cuda' or q.dtype not in (torch.float16,torch.bfloat16):
        raise RuntimeError('Fast temporal attention requires CUDA FP16/BF16. Choose flex backend for other configurations.')
    result=torch.ops.aten._scaled_dot_product_flash_attention.default(q,k,v,0.0,False,False)
    return result[0],result[1]


def sage_with_lse(q,k,v):
    # SageAttention returns the natural-log normalizer like FlashAttention (INT8 QK, ~sage dense accuracy).
    from sageattention import sageattn
    try:
        result=sageattn(q.contiguous(),k.contiguous(),v.contiguous(),tensor_layout='HND',return_lse=True)
    except TypeError as exc:
        raise RuntimeError(f'Installed sageattention does not support return_lse=True ({exc}); upgrade to SageAttention 2.x.') from exc
    if not isinstance(result,(tuple,list)) or len(result)!=2 or result[1] is None:
        raise RuntimeError('Installed sageattention ignored return_lse=True (did not return (out, lse)); upgrade to SageAttention 2.x.')
    out,lse=result
    return out,lse.float()


def efficient_with_lse(q,k,v):
    # PyTorch Memory-Efficient (CUTLASS/xFormers) attention: supports SM 7.0+ (e.g. RTX 2080) and FP32/FP16/BF16.
    if q.device.type!='cuda':
        raise RuntimeError('Fast temporal attention requires CUDA. Choose flex backend for CPU.')
    result=torch.ops.aten._scaled_dot_product_efficient_attention.default(
        q.contiguous(),k.contiguous(),v.contiguous(),None,True,0.0,False)
    # CUTLASS pads log_sumexp along query length to a multiple of 32; slice to exact query length.
    return result[0],result[1][...,:q.shape[-2]].float()


def merge(a,la,b,lb):
    """Stable positive weighted merge. Outputs retain model dtype; LSE stays FP32."""
    total=torch.logaddexp(la,lb)
    result=a.float()*torch.exp(la-total)[...,None]+b.float()*torch.exp(lb-total)[...,None]
    return result.to(a.dtype),total


# Shot isolation (set per model call by TARA H3 Shot Isolation): latent-frame ranges [(first, last), ...]; generated frames
# read the generated video only inside their own shot (other shots at weight `cross`). None keeps the plain behaviour.
SHOTS={'ranges':None,'cross':0.0}


def attention(q,k,v,plan,flash=flash_with_lse,frame_chunk=8,reference_biases=None,ref_key_masks=None):
    if q.shape[0]!=1 or q.shape[2]!=k.shape[2] or q.shape!=v.shape:
        raise ValueError('Fast native temporal attention currently requires one packed self-attention sequence')
    shots=SHOTS['ranges'];cross=SHOTS['cross']
    if plan.cap==0 and not reference_biases and not ref_key_masks and not shots:
        return flash(q,k,v)[0]
    out=torch.empty_like(q)
    sa,sb,ta,tb=plan.source_start,plan.source_stop,plan.target_start,plan.target_stop
    # Queries outside the target retain ordinary attention, including token refs/audio.
    for lo,hi in ((0,ta),(tb,q.shape[2])):
        if hi>lo:out[:,:,lo:hi]=flash(q[:,:,lo:hi],k,v)[0]
    # Split non-motion keys at native image boundaries. Log gains can vary by
    # target query (tracked mask), while each partition retains an exact LSE.
    cuts=sorted({
        0,sa,sb,k.shape[2],
        *[x for a,b,_ in (reference_biases or []) for x in (a,b)],
        *[x for a,b,_ in (ref_key_masks or []) for x in (a,b)],
        *((ta,tb) if shots else ()),
    })
    key_parts=[]
    for lo,hi in zip(cuts,cuts[1:]):
        if hi<=lo or (lo>=sa and hi<=sb):continue
        gain=next((g for a,b,g in (reference_biases or []) if a<=lo and hi<=b),None)
        km=next((m[lo-a:hi-a] for a,b,m in (ref_key_masks or []) if a<=lo and hi<=b),None)
        key_parts.append((lo,hi,gain,km))
    heads,dim=q.shape[1],q.shape[-1]
    qframes=q[:,:,ta:tb].reshape(1,heads,plan.frames,plan.target_frame_rows,dim)[0].permute(1,0,2,3)
    kframes=k[:,:,sa:sb].reshape(1,heads,plan.frames,plan.source_frame_rows,dim)[0].permute(1,0,2,3)
    vframes=v[:,:,sa:sb].reshape(1,heads,plan.frames,plan.source_frame_rows,dim)[0].permute(1,0,2,3)
    if getattr(plan, '_correction_device', None) != q.device:
        plan._device_corrections=[(off,lo,hi,logs.to(device=q.device)) for off,lo,hi,logs in plan.corrections]
        plan._correction_device=q.device
    corrections=plan._device_corrections
    preserve=getattr(plan,'preserve_mass',False)
    R=plan.target_frame_rows
    groups=[(a,min(b,plan.frames-1)) for a,b in shots] if shots else [(0,plan.frames-1)]
    for s0,s1 in groups:
      if s1<s0:continue
      shot_lo,shot_hi=ta+s0*R,ta+(s1+1)*R
      for first in range(s0,s1+1,frame_chunk):
        last=min(s1+1,first+frame_chunk)
        start=ta+first*R;stop=ta+last*R
        query=q[:,:,start:stop]
        # Positive baseline: all motion keys downweighted by exp(-cap).
        acc,lse=flash(query,k[:,:,sa:sb],v[:,:,sa:sb]);native_lse=lse;lse=lse-plan.cap
        rest=None
        for lo,hi,gain,km in key_parts:
            pieces=[(lo,hi,0.0)]
            if shots and lo>=ta and hi<=tb:   # generated video: own shot, other shots at weight `cross`
                pieces=[(max(lo,shot_lo),min(hi,shot_hi),0.0)]
                if cross>0:pieces+=[(lo,min(hi,shot_lo),math.log(cross)),(max(lo,shot_hi),hi,math.log(cross))]
            for plo,phi,bias in pieces:
                if phi<=plo:continue
                kk=k[:,:,plo:phi];vv=v[:,:,plo:phi]
                if km is not None and plo==lo and phi==hi:
                    km_dev=km.to(kk.device)
                    if not km_dev.any():continue
                    kk=kk[:,:,km_dev];vv=vv[:,:,km_dev]
                part,pl=flash(query,kk,vv)
                if bias:pl=pl+bias
                if gain is not None:
                    pl=pl+gain[start-ta:stop-ta][None,None,:]
                if preserve:
                    # keep the motion video separate: its total weight is restored to the native one below
                    rest=(part,pl) if rest is None else merge(*rest,part,pl)
                else:
                    acc,lse=merge(acc,lse,part,pl)
        acc=acc.reshape(1,heads,last-first,plan.target_frame_rows,dim)[0].permute(1,0,2,3)
        lse=lse.reshape(1,heads,last-first,plan.target_frame_rows)[0].permute(1,0,2)
        for off,lo,hi,logs in corrections:
            a=max(first,lo);b=min(last,hi)
            if b<=a:continue
            part,pl=flash(qframes[a:b],kframes[a+off:b+off],vframes[a+off:b+off])
            pl=pl+logs[a-lo:b-lo,None,None]
            merged,ml=merge(acc[a-first:b-first],lse[a-first:b-first],part,pl)
            acc[a-first:b-first]=merged;lse[a-first:b-first]=ml
        acc=acc.permute(1,0,2,3).reshape(1,heads,stop-start,dim)
        if preserve:
            # Redistribute only: the bias reorders the motion video's attention in time, but the share of attention
            # the output gives the motion video stays the native one (its unbiased logsumexp), so it copies no more.
            ml=getattr(plan,'mass_log',0.0)
            if torch.is_tensor(ml):ml=ml[start-ta:stop-ta][None,None,:]
            acc,_=merge(rest[0],rest[1],acc,native_lse+ml)
        out[:,:,start:stop]=acc
    return out
