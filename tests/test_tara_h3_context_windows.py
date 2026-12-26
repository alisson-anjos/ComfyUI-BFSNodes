import copy
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import minimax_h3_native_temporal as nt
import minimax_h3_token_drop as td
import minimax_h3_reference_binding as rb


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CORE = _load("ctx_win_comfy_fixture", ROOT / "tests/fixtures/comfy_h3_layout_8cfe5e1.py")


class _Model:
    def __init__(self, net=None):
        self.model_options = {}
        self._net = net if net is not None else type(
            "MiniMaxH3Model", (), {"_embed_and_pack": lambda self, *a: None}
        )()

    def clone(self):
        m = _Model(net=self._net)
        m.model_options = copy.deepcopy(self.model_options)
        return m

    def get_model_object(self, key):
        return self._net

    def set_model_unet_function_wrapper(self, w):
        self.model_options["model_function_wrapper"] = w


def _install_fake_comfy_packed_layout(monkeypatch):
    comfy = ModuleType("comfy")
    ldm = ModuleType("comfy.ldm")
    minimax = ModuleType("comfy.ldm.minimax")
    model = ModuleType("comfy.ldm.minimax.model")
    model.PackedLayout = CORE.PackedLayout
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.ldm", ldm)
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax", minimax)
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax.model", model)


def _window_conds(indices, total_frames=7, audio_t=2, text_len=3, h=8, w=8, refs=None):
    refs = refs or [
        dict(kind="image", latent_h=4, latent_w=4),
        dict(kind="video_audio", latent_h=8, latent_w=4, latent_t=len(indices), ref_audio_t=audio_t),
    ]
    window = SimpleNamespace(index_list=list(indices), total_frames=total_frames)
    # ComfyUI strips payload["layout"] in MiniMaxH3._window_payload
    payload = dict(refs=refs)
    return dict(
        c_crossattn=torch.zeros(1, text_len, 4),
        latent_shapes=[(1, 16, len(indices), h, w), (1, 8, 2, audio_t)],
        minimax_payload=payload,
        transformer_options={"context_window": window},
    )


def _synthetic_frames(n_frames, h=64, w=64):
    # First half: gentle motion; second half: strong vertical stripe motion
    frames = torch.zeros(n_frames, h, w, 3)
    for t in range(n_frames):
        if t < 17:
            x0 = (t * 2) % (w - 16)
            frames[t, 8:24, x0:x0 + 16, :] = 1.0
        else:
            y0 = ((t - 17) * 4) % (h - 20)
            frames[t, y0:y0 + 20, 4:w - 4, :] = 0.9
    return frames


@pytest.mark.parametrize("ref_mode", ["content (TARA LoRA)", "redistribute (any LoRA)"])
def test_tara_rebuilds_layout_under_context_windows_and_caches_per_window(monkeypatch, ref_mode):
    _install_fake_comfy_packed_layout(monkeypatch)
    m = _Model()
    patched = nt.patch_temporal_model(m, reference_mode=ref_mode, backend="flash partitions (no compile)")
    wrapper = patched.model_options["model_function_wrapper"]

    seen = []

    def fn(x, t, **c):
        seen.append(c["minimax_payload"]["layout"])
        return x

    c1 = _window_conds([0, 1, 2, 3, 4], total_frames=7, audio_t=3)
    c2 = _window_conds([3, 4, 5, 6], total_frames=7, audio_t=2)

    wrapper(fn, dict(input=torch.zeros(1), timestep=torch.ones(1), c=c1))
    wrapper(fn, dict(input=torch.zeros(1), timestep=torch.ones(1), c=c2))
    wrapper(fn, dict(input=torch.zeros(1), timestep=torch.ones(1), c=c1))

    assert seen[0].signature == (3, 5, 8, 8, 3)
    assert seen[1].signature == (3, 4, 8, 8, 2)
    assert seen[2] is seen[0]
    assert "layout" not in c1["minimax_payload"]


def test_tara_context_windows_structure_guidance(monkeypatch):
    _install_fake_comfy_packed_layout(monkeypatch)
    m = _Model()
    patched = nt.patch_temporal_model(
        m, structure_guidance=1.5, structure_sigma_min=0.5, backend="flash partitions (no compile)"
    )
    wrapper = patched.model_options["model_function_wrapper"]

    calls = []

    def fn(x, t, **c):
        has_vid = any(r["kind"] in ("video", "video_audio") for r in c["minimax_payload"]["refs"])
        calls.append((c["minimax_payload"]["layout"].signature, has_vid))
        return torch.full_like(x, 2.0 if has_vid else 1.0)

    c1 = _window_conds([0, 1, 2, 3, 4], total_frames=7, audio_t=3)
    c2 = _window_conds([3, 4, 5, 6], total_frames=7, audio_t=2)
    out1 = wrapper(fn, dict(input=torch.zeros(1), timestep=torch.ones(1), c=c1))
    out2 = wrapper(fn, dict(input=torch.zeros(1), timestep=torch.ones(1), c=c2))

    assert float(out1) == pytest.approx(2.5)
    assert float(out2) == pytest.approx(2.5)
    assert calls == [
        ((3, 5, 8, 8, 3), True),
        ((3, 5, 8, 8, 3), False),
        ((3, 4, 8, 8, 2), True),
        ((3, 4, 8, 8, 2), False),
    ]


def test_tara_context_windows_token_drop_slices_frames_per_window(monkeypatch):
    _install_fake_comfy_packed_layout(monkeypatch)
    # 10 latent frames = 2 full 17-frame chunks = 34 pixel frames
    frames = _synthetic_frames(34, h=128, w=128)
    m = _Model()
    patched = nt.patch_temporal_model(
        m,
        token_drop_share=0.5,
        reference_frames=frames,
        reference_mode="bias only (any LoRA)",
        backend="flash augmented (one pass)",
    )
    wrapper = patched.model_options["model_function_wrapper"]

    seen = []

    def fn(x, t, **c):
        seen.append(c["minimax_payload"]["layout"])
        return x

    c1 = _window_conds([0, 1, 2, 3, 4], total_frames=10, audio_t=2, h=4, w=4, refs=[
        dict(kind="image", latent_h=4, latent_w=4),
        dict(kind="video_audio", latent_h=4, latent_w=4, latent_t=5, ref_audio_t=2),
    ])
    c2 = _window_conds([5, 6, 7, 8, 9], total_frames=10, audio_t=2, h=4, w=4, refs=[
        dict(kind="image", latent_h=4, latent_w=4),
        dict(kind="video_audio", latent_h=4, latent_w=4, latent_t=5, ref_audio_t=2),
    ])

    wrapper(fn, dict(input=torch.zeros(1), timestep=torch.ones(1), c=c1))
    wrapper(fn, dict(input=torch.zeros(1), timestep=torch.ones(1), c=c2))

    # Same window shape (5 latents), different pixel chunks -> distinct keep masks!
    assert seen[0]._tara_keep is not None
    assert seen[1]._tara_keep is not None
    assert not torch.equal(seen[0]._tara_keep, seen[1]._tara_keep)


def test_standalone_token_drop_context_windows(monkeypatch):
    _install_fake_comfy_packed_layout(monkeypatch)
    frames = _synthetic_frames(34, h=128, w=128)
    m = _Model()
    patched = td.patch_token_drop(m, frames=frames, drop=0.5, video_index=1)
    wrapper = patched.model_options["model_function_wrapper"]

    seen = []

    def fn(x, t, **c):
        seen.append(c["minimax_payload"]["layout"])
        return x

    c1 = _window_conds([0, 1, 2, 3, 4], total_frames=10, audio_t=2, h=4, w=4, refs=[
        dict(kind="image", latent_h=4, latent_w=4),
        dict(kind="video_audio", latent_h=4, latent_w=4, latent_t=5, ref_audio_t=2),
    ])
    c2 = _window_conds([5, 6, 7, 8, 9], total_frames=10, audio_t=2, h=4, w=4, refs=[
        dict(kind="image", latent_h=4, latent_w=4),
        dict(kind="video_audio", latent_h=4, latent_w=4, latent_t=5, ref_audio_t=2),
    ])

    wrapper(fn, dict(input=torch.zeros(1), timestep=torch.ones(1), c=c1))
    wrapper(fn, dict(input=torch.zeros(1), timestep=torch.ones(1), c=c2))

    assert seen[0]._tara_keep is not None
    assert seen[1]._tara_keep is not None
    assert not torch.equal(seen[0]._tara_keep, seen[1]._tara_keep)


def test_reference_binding_context_windows_slices_target_mask():
    # 7 latent frames -> (1, 4, 4, 4, 4, 1, 4) = 22 pixel frames
    full_mask = torch.zeros(22, 8, 8)
    full_mask[:17] = 0.0   # window [0..4]
    full_mask[17:] = 1.0   # window [5..6]

    refs1 = [dict(kind="image", latent_h=4, latent_w=4), dict(kind="video", latent_h=4, latent_w=4, latent_t=5, ref_audio_t=0)]
    l1 = CORE.PackedLayout(3, 5, 4, 4, 0, refs=refs1)
    a1, s1, t1 = nt.temporal_layout(l1, refs1, None)
    p1 = nt.fast.make_plan(a1.position_ids, s1, t1, 2.0, 0.2, 0.25, 6.0)
    w1 = SimpleNamespace(index_list=[0, 1, 2, 3, 4], total_frames=7)
    m1 = rb.target_mask(full_mask, a1, p1, context_window=w1)
    assert torch.all(m1 == 0.0)

    refs2 = [dict(kind="image", latent_h=4, latent_w=4), dict(kind="video", latent_h=4, latent_w=4, latent_t=2, ref_audio_t=0)]
    l2 = CORE.PackedLayout(3, 2, 4, 4, 0, refs=refs2)
    a2, s2, t2 = nt.temporal_layout(l2, refs2, None)
    p2 = nt.fast.make_plan(a2.position_ids, s2, t2, 2.0, 0.2, 0.25, 6.0)
    w2 = SimpleNamespace(index_list=[5, 6], total_frames=7)
    m2 = rb.target_mask(full_mask, a2, p2, context_window=w2)
    assert torch.all(m2 == 1.0)


def test_missing_layout_without_latent_shapes_still_raises():
    m = _Model()
    patched = nt.patch_temporal_model(m, backend="flash partitions (no compile)")
    wrapper = patched.model_options["model_function_wrapper"]
    args = dict(input=torch.zeros(1), timestep=torch.ones(1), c=dict(minimax_payload=dict(refs=[])))
    with pytest.raises(RuntimeError, match="Native H3 layout missing"):
        wrapper(lambda x, t, **c: x, args)
