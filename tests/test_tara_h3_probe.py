import pathlib
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import minimax_h3_temporal_probe as probe


def setup(shift):
    """Output frame f matches guide frame f+shift; 8 frames, 6 rows each, 10 text rows."""
    f, r, d = 8, 6, 128
    basis = torch.eye(d)[:f]*40
    k = torch.zeros(1, 4, 10+2*f*r, d)
    k[:, :, 10:10+f*r] = basis.repeat_interleave(r, 0)
    q = torch.zeros_like(k)
    q[:, :, 10+f*r:] = basis[(torch.arange(f)+shift).clamp(max=f-1)].repeat_interleave(r, 0)/30
    plan = SimpleNamespace(target_start=10+f*r, target_frame_rows=r, source_start=10, source_stop=10+f*r,
                           source_frame_rows=r, frames=f, frame_times=tuple(i/6 for i in range(f)))
    return q, k, plan


def run(shift, mass_log=0.0):
    q, k, plan = setup(shift)
    p = probe.Probe()
    for _ in range(3):
        p.add(q, k, plan, 2.0, 0.2, 0.25, 10.0, mass_log)
    out = p.report(plan.frame_times)
    assert p.parts == []
    return out


def test_aligned_guide_is_on_time_and_share_is_kept():
    out = run(0)
    assert out['native'] == out['tara'] == list(range(8))
    assert out['on_time'][1] >= out['on_time'][0] and abs(out['share'][0]-out['share'][1]) < 1e-3


def test_tara_moves_a_late_look_towards_the_matching_moment():
    q, k, plan = setup(5)
    native, tara, _ = probe.sample(q, k, plan, 2.0, 0.2, 0.25, 10.0)
    t = torch.arange(8.)
    gap = lambda p: ((p*t).sum(1)-t).abs()[:3].mean()
    assert gap(tara) < gap(native)


def test_lower_mass_lowers_the_share():
    out = run(0, mass_log=-0.7)
    assert out['share'][1] < out['share'][0]


def test_thumbnails():
    urls = probe.thumbnails(torch.rand(30, 32, 48, 3))
    assert len(urls) == 10 and all(u.startswith('data:image/jpeg;base64,') for u in urls)
