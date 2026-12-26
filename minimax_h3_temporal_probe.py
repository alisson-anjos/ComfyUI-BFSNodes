"""Live view of where the output looks in the motion video, with and without TARA.

A small sample (a few rows per output frame, 8 heads, 3 blocks) of the same Q/K the model uses. It only reads them:
the video does not change.
"""
import math
import torch

BLOCKS = (12, 25, 38)
HEADS, ROWS = 8, 4
ON_TIME = 0.25  # seconds from the matching moment that still count as on time


@torch.no_grad()
def sample(q, k, plan, strength, window, falloff, cap, mass_log=0.0):
    """[output frames, guide frames] attention without and with TARA, and the share given to the guide [2]."""
    heads = torch.linspace(0, q.shape[1]-1, min(HEADS, q.shape[1])).long().unique().to(q.device)
    offsets = ((torch.arange(ROWS, device=q.device)+.5)/ROWS*plan.target_frame_rows).long()
    rows = (plan.target_start+torch.arange(plan.frames, device=q.device)[:, None]*plan.target_frame_rows+offsets).flatten()
    scores = q[0, heads][:, rows].float() @ k[0, heads].float().transpose(1, 2)*q.shape[-1]**-.5
    motion = scores[..., plan.source_start:plan.source_stop]
    log_all, log_motion = scores.logsumexp(-1), motion.logsumexp(-1)
    guide_frames = motion.shape[-1]//plan.source_frame_rows
    t = torch.tensor(plan.frame_times, device=q.device, dtype=torch.float32)
    delta = ((t[:, None]-t[None, :guide_frames]).abs()-window).clamp(min=0)/falloff
    penalty = (strength*delta*delta).clamp(max=cap).repeat_interleave(ROWS, 0).repeat_interleave(plan.source_frame_rows, 1)
    def per_frame(x):
        p = x.softmax(-1).unflatten(-1, (guide_frames, plan.source_frame_rows)).sum(-1).mean(0)
        return p.unflatten(0, (plan.frames, ROWS)).mean(1)
    share = (log_motion-log_all).exp()
    kept = share*math.exp(mass_log)
    return per_frame(motion), per_frame(motion-penalty), torch.stack([share.mean(), (kept/(1-share+kept)).mean()])


class Probe:
    """Collects the sampled blocks of one model evaluation."""
    def __init__(self):
        self.parts = []

    def add(self, *args, **kw):
        self.parts.append(sample(*args, **kw))

    def report(self, times):
        """Small lists for the panel, or None. One GPU read per evaluation."""
        if not self.parts:
            return None
        native, tara, share = (torch.stack(x).mean(0).cpu() for x in zip(*self.parts))
        self.parts = []
        t = torch.tensor(times)
        near = ((t[:, None]-t[None, :native.shape[1]]).abs() <= ON_TIME).float()
        return dict(native=native.argmax(1).tolist(), tara=tara.argmax(1).tolist(),
                    on_time=[round(float((p*near).sum(1).mean()), 3) for p in (native, tara)],
                    share=[round(float(x), 3) for x in share])


def thumbnails(frames, count=10, height=40):
    """Small JPEG data URLs of the guide, evenly spaced."""
    import base64, io
    from PIL import Image
    urls = []
    for i in range(count):
        frame = frames[min(len(frames)-1, int((i+.5)*len(frames)/count))]
        image = Image.fromarray((frame[..., :3].float().clamp(0, 1)*255).byte().cpu().numpy())
        image = image.resize((max(1, round(image.width*height*2/image.height)), height*2))
        buffer = io.BytesIO()
        image.save(buffer, 'JPEG', quality=70)
        urls.append('data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode())
    return urls
