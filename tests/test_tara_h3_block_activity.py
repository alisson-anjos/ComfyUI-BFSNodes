import pathlib
import sys
import torch
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1]), str(pathlib.Path(__file__).parent)]
import minimax_h3_block_activity as activity
from test_tara_h3_probe import setup


def one(shift, mass_log=0.0, blocks=(0, 1, 2)):
    q, k, plan = setup(shift)
    events = []
    a = activity.Activity(events.append, 50, 0, 99)
    for b in blocks: a.add(b, q, k, plan, 2.0, 0.2, 0.25, 10.0, mass_log)
    a.finish()
    return events


def test_every_block_is_reported_once_and_in_order():
    events = one(0)
    assert events[0]['state'] == 'start' and events[-1]['state'] == 'end'
    assert [b[0] for e in events for b in e['blocks']] == [0, 1, 2]
    assert all(e['total'] == 50 and e['range'] == [0, 49] for e in events)


def test_tara_puts_a_late_block_on_time():
    _, share, share_tara, before, after = one(5)[1]['blocks'][0]
    assert after > before and abs(share-share_tara) < 1e-3


def test_lower_mass_lowers_the_share():
    _, share, share_tara, *_ = one(0, mass_log=-.7)[1]['blocks'][0]
    assert share_tara < share


def test_matches_the_attention_computed_in_full():
    q, k, plan = setup(2)
    q, k = q+torch.randn(q.shape, generator=torch.Generator().manual_seed(1))*.1, k
    t = torch.tensor(plan.frame_times); gap = (t[:, None]-t[None]).abs(); near = (gap <= .25).float()
    penalty = (2*((gap-.2).clamp(min=0)/.25)**2).clamp(max=10)
    got = activity.measure(q, k, plan, near, penalty)
    r = plan.source_frame_rows
    rows = plan.target_start+torch.arange(plan.frames)*r+r//2
    scores = q[0][:, rows]@k[0].transpose(1, 2)/q.shape[-1]**.5
    motion = scores[..., plan.source_start:plan.source_stop]
    frames = lambda x: (x.softmax(-1).unflatten(-1, (plan.frames, r)).sum(-1)*near).sum(-1).mean()
    want = [scores.softmax(-1)[..., plan.source_start:plan.source_stop].sum(-1).mean()]*2+[
        frames(motion), frames(motion-penalty.repeat_interleave(r, 1))]
    assert torch.allclose(got, torch.stack(want), atol=1e-5)


def test_switch():
    activity.watch(12, True); assert '12' in activity.WATCHED
    activity.watch('12', False); activity.watch('12', False); assert '12' not in activity.WATCHED
