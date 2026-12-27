"""Native Kitchen extension: existing installation or verified first-use cache."""
import importlib
import inspect
try:
    from . import minimax_h3_temporal_bootstrap as bootstrap
except ImportError:
    import minimax_h3_temporal_bootstrap as bootstrap


def api_for(q):
    if q.device.type != 'cuda':
        return None
    try:
        api = importlib.import_module('comfy_kitchen.temporal_attention')
    except ImportError:
        return bootstrap.ensure(q.device)
    if getattr(api, 'VERSION', None) != 'h3_native_temporal_kernel_v1':
        raise RuntimeError('Unsupported Comfy Kitchen temporal extension version; update the temporal overlay.')
    if not api.is_available(q.device):
        return bootstrap.ensure(q.device)
    return newer_release(api, q.device)


_INSTALLED = {}


def newer_release(api, device):
    """Use the pinned kernel instead of an older official one installed in Comfy Kitchen.

    Only versions listed as superseded are replaced, so a kernel you changed yourself is kept. If the download is
    not possible, the installed kernel still works.
    """
    key = (str(device), id(api))
    if key not in _INSTALLED:
        chosen = api
        path = bootstrap.installed_binary(api, device)
        # The source next to the binary identifies older versions that were compiled on this machine.
        files = [] if path is None else [path, path.with_name('sol_attn_exact_temporal.cu')]
        if any(x.is_file() and bootstrap.digest(x) in bootstrap.MANIFEST.get('superseded', ()) for x in files):
            newer = bootstrap.ensure(device)
            if newer is not None:
                chosen = newer
                print('[TARA-H3] The installed temporal kernel is an older release; using the newer verified one.', flush=True)
        _INSTALLED[key] = chosen
    return _INSTALLED[key]


def policy_for(api, plan, ctx):
    key=(api.VERSION,ctx.strength,ctx.window,ctx.falloff,ctx.cap)
    if getattr(plan,'_native_temporal_policy_key',None)!=key:
        times = getattr(plan, 'frame_times', ())
        if not times:
            times = tuple(ctx.times[0, plan.target_start:plan.target_stop:plan.target_frame_rows].detach().cpu().tolist())
        plan._native_temporal_policy = api.TemporalPolicy(
            plan.source_start, plan.source_stop, plan.target_start, plan.target_stop,
            plan.source_frame_rows, plan.target_frame_rows, tuple(times),
            ctx.strength, ctx.window, ctx.falloff, ctx.cap)
        plan._native_temporal_policy_key=key
    return plan._native_temporal_policy


def supports_spark(q):
    api = api_for(q)
    if api is None:
        return False
    check = getattr(api, 'supports_spark', None)
    if callable(check):
        return bool(check(q.device))
    sol_fn = getattr(api, 'sol_attn', None)
    return sol_fn is not None and 'key_order_from' in inspect.signature(sol_fn).parameters


def supports_pruning(q):
    """Ask the loaded binary, not only the Python API: an older one reads the pruning flag as preserve_mass."""
    if not supports_spark(q):
        return False
    check = getattr(api_for(q), 'supports_temporal_pruning', None)
    return callable(check) and bool(check(q.device))


def run(kind, q, k, v, plan, ctx, **kwargs):
    api = api_for(q)
    if api is None:
        return None
    if (kind == 'spark' or kwargs.get('preserve_mass')) and not supports_spark(q):
        return None
    policy = policy_for(api, plan, ctx)
    if not getattr(plan, '_native_'+kind+'_logged', False):
        print(f'[TARA-H3] Kitchen ONE-PASS {kind} kernel ACTIVE; temporal bias fused; no per-frame attention loop.', flush=True)
        setattr(plan, '_native_'+kind+'_logged', True)
    dtype=q.dtype
    if str(dtype)=='torch.float32':
        import torch
        q,k,v=[t.to(torch.bfloat16) for t in (q,k,v)]
    fn = api.int8_attention if kind == 'dense' else api.sol_attn
    return fn(q,k,v,policy,**kwargs).to(dtype)


def prepare_model(model):
    """Prepare a selected native backend during node execution, before sampling."""
    device=getattr(model,'load_device',None)
    if getattr(device,'type',None)=='cuda':
        from types import SimpleNamespace
        return api_for(SimpleNamespace(device=device))
    return None
