"""Hide the appearance of the subject being replaced in the motion video, keep its motion.

With `redistribute (any LoRA)` the output reads the matching reference frame; on close-ups that also hands over the
reference person, and without an editing LoRA the base model may copy them. Blurring the subject's face (or body) in
the frames that go into Reference to Video removes what can be copied, while body motion, camera and cuts still give
the timing.
"""
import torch
import torch.nn.functional as F


def _gauss(x, sigma):
    # x [N, C, H, W]; separable Gaussian blur with reflect padding
    if sigma <= 0:
        return x
    r = max(1, int(3 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t.square() / (2 * sigma * sigma)); k = k / k.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='reflect'), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode='reflect'), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def anonymize(images, mask, blur=48.0, feather=8.0, grow=0, chunk=16):
    """images [N, H, W, 3] in [0, 1], mask [M, h, w] (M = 1 or >= N). Returns blurred-in-mask frames."""
    n, h, w, _ = images.shape
    m = mask.float()
    if m.dim() == 2:
        m = m[None]
    if m.shape[0] < n:
        m = torch.cat([m, m[-1:].expand(n - m.shape[0], -1, -1)])
    out = []
    for s in range(0, n, chunk):
        x = images[s:s + chunk].permute(0, 3, 1, 2).float()
        mm = F.interpolate(m[s:s + chunk, None].to(x.device), size=(h, w), mode='bilinear', align_corners=False)
        if grow > 0:
            mm = F.max_pool2d(mm, 2 * grow + 1, stride=1, padding=grow)
        mm = _gauss(mm.clamp(0, 1), feather).clamp(0, 1)
        y = x * (1 - mm) + _gauss(x, blur) * mm
        out.append(y.permute(0, 2, 3, 1).to(images.dtype))
    return torch.cat(out)


class BFSH3TARAReferenceAnonymize:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'images': ('IMAGE', {'tooltip': 'Frames of the motion video, before they go into Reference to Video.'}),
            'mask': ('MASK', {'tooltip': 'Face (or body) of the subject being replaced, per frame (face detector, SAM...). A single mask applies to all frames.'}),
            'blur': ('FLOAT', {'default': 48.0, 'min': 0.0, 'max': 128.0, 'step': 1.0, 'tooltip': 'Gaussian sigma in pixels inside the mask. Strong enough that the face cannot be recognised.'}),
            'feather': ('FLOAT', {'default': 8.0, 'min': 0.0, 'max': 64.0, 'step': 1.0, 'tooltip': 'Soft mask edge (Gaussian sigma in pixels).'}),
            'grow': ('INT', {'default': 0, 'min': 0, 'max': 128, 'tooltip': 'Dilate the mask by this many pixels first.'})}}

    RETURN_TYPES = ('IMAGE',)
    RETURN_NAMES = ('images',)
    FUNCTION = 'run'
    CATEGORY = 'BFS/MiniMax H3'
    DESCRIPTION = ('Blurs the subject being replaced in the motion video so the output takes its timing (motion, camera, '
                   'cuts) from <Video N> without copying the person. Use with TARA redistribute when editing without an '
                   'editing LoRA, or whenever the result copies the reference person.')

    def run(self, images, mask, blur=48.0, feather=8.0, grow=0):
        return (anonymize(images, mask, blur, feather, grow),)


NODE_CLASS_MAPPINGS = {'BFSH3TARAReferenceAnonymize': BFSH3TARAReferenceAnonymize}
NODE_DISPLAY_NAME_MAPPINGS = {'BFSH3TARAReferenceAnonymize': 'BFS H3 TARA Reference Anonymize'}
