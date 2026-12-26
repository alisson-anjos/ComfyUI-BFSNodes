"""Live activity of every block: how much it looks at the motion video, and at the right moment, without and with TARA.

It runs only while the switch on the node is on. Each block reads a few rows of the Q/K the model already has; results
are collected when the GPU has finished them, so the sampler never waits. The video does not change.
"""
import math
import time
import torch

try:
    from . import minimax_h3_temporal_probe as probe
except ImportError:
    import minimax_h3_temporal_probe as probe

ROUTE = '/bfs/tara/block_activity'
HEADS = 4
SEND_EVERY = .1
WATCHED = set()


def watch(node, on):
    (WATCHED.add if on else WATCHED.discard)(str(node))


@torch.no_grad()
def measure(q, k, plan, near, penalty, mass_log=0.0):
    """[share without TARA, share with TARA, on time without TARA, on time with TARA], one middle row per output frame."""
    heads = torch.linspace(0, q.shape[1]-1, min(HEADS, q.shape[1]), device=q.device).long()
    rows = plan.target_start+torch.arange(plan.frames, device=q.device)*plan.target_frame_rows+plan.target_frame_rows//2
    scores = q[0][heads[:, None], rows].float() @ k[0, heads].float().transpose(1, 2)*q.shape[-1]**-.5
    guide = scores[..., plan.source_start:plan.source_stop].unflatten(-1, (-1, plan.source_frame_rows)).logsumexp(-1)
    share = (guide.logsumexp(-1)-scores.logsumexp(-1)).exp()
    kept = share*math.exp(mass_log)
    on_time = lambda x: (x.softmax(-1)*near).sum(-1).mean()
    return torch.stack([share.mean(), (kept/(1-share+kept)).mean(), on_time(guide), on_time(guide-penalty)])


class Activity:
    """One model evaluation. `add` is called by each block; `finish` after the last one."""
    def __init__(self, report, total, start, end, clock=time.perf_counter):
        self.report, self.clock = report, clock
        self.waiting, self.ready, self.sent, self.tables = [], [], clock(), None
        self.base = dict(phase='blocks', total=total, range=[start, min(end, total-1)])
        report(dict(self.base, state='start', blocks=[]))

    def add(self, block, q, k, plan, strength, window, falloff, cap, mass_log=0.0):
        if self.tables is None:
            t = torch.tensor(plan.frame_times, dtype=torch.float32)
            guide_frames = (plan.source_stop-plan.source_start)//plan.source_frame_rows
            gap = (t[:, None]-t[None, :guide_frames]).abs()
            penalty = (strength*((gap-window).clamp(min=0)/falloff)**2).clamp(max=cap)
            self.tables = [(gap <= probe.ON_TIME).float().to(q.device), penalty.to(q.device)]
        values, done = measure(q, k, plan, *self.tables, mass_log), None
        if q.is_cuda:
            host = torch.empty(4, pin_memory=True)
            host.copy_(values, non_blocking=True)
            done = torch.cuda.Event()
            done.record()
            values = host
        self.waiting.append((block, values, done))
        self.collect()

    def collect(self, everything=False):
        while self.waiting:
            block, values, done = self.waiting[0]
            if done is not None and not done.query():
                if not everything:
                    break
                done.synchronize()
            self.waiting.pop(0)
            self.ready.append([block]+[round(float(x), 3) for x in values])
        now = self.clock()
        if self.ready and (everything or now-self.sent >= SEND_EVERY):
            self.report(dict(self.base, state='running', blocks=self.ready))
            self.ready, self.sent = [], now

    def finish(self):
        self.collect(everything=True)
        self.report(dict(self.base, state='end', blocks=[]))


def register():
    """The switch on the node tells the server when to measure."""
    try:
        from aiohttp import web
        from server import PromptServer
        routes = PromptServer.instance.routes
    except Exception:
        return

    @routes.post(ROUTE)
    async def switch(request):
        data = await request.json()
        watch(data.get('node'), data.get('on') is True)
        return web.json_response({'on': data.get('on') is True})


register()
