import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3, bias=False),
            nn.InstanceNorm2d(ch, affine=True), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3, bias=False),
            nn.InstanceNorm2d(ch, affine=True))

    def forward(self, x):
        return x + self.net(x)


class PixelShuffleUp(nn.Module):
    def __init__(self, ic, oc):
        super().__init__()
        self.conv = nn.Conv2d(ic, oc * 4, 3, padding=1, bias=False)
        self.ps = nn.PixelShuffle(2)
        self.norm = nn.InstanceNorm2d(oc, affine=True)

    def forward(self, x):
        return F.relu(self.norm(self.ps(self.conv(x))), inplace=True)


class FLAICNet(nn.Module):
    """Encoder / residual bottleneck / decoder generator with additive skips.

    This is the SkipResTranslation network of the paper. in_ch=8 is the
    full model (raw NIR, enhanced NIR and the three Haar detail bands of
    each); other values are used by the input ablations.
    """

    def __init__(self, in_ch=8, out_ch=3, base=64, n_blocks=12):
        super().__init__()
        b = base
        self.stem = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(in_ch, b, 7, bias=False),
                                  nn.InstanceNorm2d(b, affine=True), nn.ReLU(True))
        self.down1 = nn.Sequential(nn.Conv2d(b, b * 2, 3, padding=1, bias=False), nn.AvgPool2d(2),
                                   nn.InstanceNorm2d(b * 2, affine=True), nn.ReLU(True))
        self.down2 = nn.Sequential(nn.Conv2d(b * 2, b * 4, 3, padding=1, bias=False), nn.AvgPool2d(2),
                                   nn.InstanceNorm2d(b * 4, affine=True), nn.ReLU(True))
        self.bottleneck = nn.Sequential(*[ResBlock(b * 4) for _ in range(n_blocks)])
        self.up1 = PixelShuffleUp(b * 4, b * 2)
        self.up2 = PixelShuffleUp(b * 2, b)
        self.skip1_proj = nn.Conv2d(b * 2, b * 2, 1, bias=False)
        self.skip0_proj = nn.Conv2d(b, b, 1, bias=False)
        self.head = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(b, b, 3, bias=False),
            nn.InstanceNorm2d(b, affine=True), nn.ReLU(True),
            nn.ReflectionPad2d(3), nn.Conv2d(b, out_ch, 7), nn.Tanh())

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.down1(s0)
        x = self.down2(s1)
        x = self.bottleneck(x)
        x = self.up1(x) + self.skip1_proj(s1)
        x = self.up2(x) + self.skip0_proj(s0)
        return self.head(x)


class EMA:
    def __init__(self, model, decay=0.993):
        self.shadow = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s, m in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(m.data * (1. - self.decay))


def load_flaicnet(ckpt_path, device, weights='auto'):
    """Load a trained model and return (model, checkpoint dict).

    Checkpoints hold the raw ('G') and/or the EMA ('ema') weights. All
    reported numbers use the EMA weights; 'auto' takes 'ema' when present
    (models trained with --no_ema only have 'G')."""
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    if weights == 'auto':
        weights = 'ema' if 'ema' in ckpt else 'G'
    if weights not in ckpt:
        raise KeyError(f'{ckpt_path} has no {weights!r} weights (keys: {list(ckpt)})')
    state = ckpt[weights]
    model = FLAICNet(in_ch=state['stem.1.weight'].shape[1])
    model.load_state_dict(state)
    return model.to(device).eval(), ckpt
