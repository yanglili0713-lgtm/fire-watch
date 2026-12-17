"""Optional P3 residual paths. No edits to Ultralytics or global module registries."""
import torch
from torch import nn
from ultralytics.models.yolo.detect import DetectionTrainer


class Detail(nn.Module):
    """Pass the four local phases of P2 contrast to P3 without adding a new head."""
    def __init__(self, c):
        super().__init__()
        self.smooth = nn.AvgPool2d(3, 1, 1, count_include_pad=False)
        self.fold = nn.PixelUnshuffle(2)
        self.mix = nn.Sequential(
            nn.Conv2d(4*c, c, 1, groups=c, bias=False),
            nn.BatchNorm2d(c), nn.SiLU(),
            nn.Conv2d(c, c, 1, bias=False))
        nn.init.zeros_(self.mix[-1].weight)

    def forward(self, p2):
        return self.mix(self.fold(p2 - self.smooth(p2)))


class Context(nn.Module):
    """Learn horizontal and vertical context corrections to the P3 representation."""
    def __init__(self, c):
        super().__init__()
        self.horizontal = nn.Conv2d(c,c,(1,9),padding=(0,4),groups=c,bias=False)
        self.vertical = nn.Conv2d(c,c,(9,1),padding=(4,0),groups=c,bias=False)
        self.mix = nn.Sequential(nn.BatchNorm2d(c), nn.SiLU(), nn.Conv2d(c,c,1,bias=False))
        nn.init.zeros_(self.mix[-1].weight)

    def forward(self, x):
        return self.mix(self.horizontal(x) + self.vertical(x))


class P3Fusion(nn.Module):
    def __init__(self, original, mode):
        super().__init__()
        self.original = original
        self.mode = mode
        self.i, self.f = 16, ([-1,2] if mode!="B" else -1)
        self.type = "P3Fusion_" + mode
        # Keep independent initializations identical in AB and the individual ablations.
        # Restore the caller's RNG so creating the branches cannot perturb sampling.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            self.detail = Detail(64) if "A" in mode else None
            torch.random.default_generator.manual_seed(43)
            self.context = Context(64) if "B" in mode else None
        self.np = sum(p.numel() for p in self.parameters())

    def forward(self, inputs):
        if self.detail is None:
            x = self.original(inputs)
            return x + self.context(x)
        previous, p2 = inputs
        x = self.original(previous)
        y = x + self.detail(p2)
        return y if self.context is None else y + self.context(x)


def attach(net, mode):
    m = net.model
    if mode not in ("A","B","AB") or len(m)!=24 or m[23].f!=[16,19,22] or m[16].f!=-1:
        raise ValueError("Expected an unmodified YOLO11n P3/P4/P5 graph")
    if any(type(m[i]).__name__!="C3k2" or m[i].cv2.conv.out_channels!=64 for i in (2,16)):
        raise ValueError("Unexpected P2 or P3 channels")
    if "A" in mode:
        net.save = sorted(set(net.save) | {2})
    m[16] = P3Fusion(m[16],mode)
    return net


class VariantTrainer(DetectionTrainer):
    def __init__(self, *, variant_mode, **kwargs):
        self.variant_mode = variant_mode
        super().__init__(**kwargs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        # First load all baseline tensors using the original indices and names.
        if self.resume:
            if not isinstance(weights.model[16],P3Fusion) or weights.model[16].mode!=self.variant_mode:
                raise ValueError("Checkpoint architecture mismatch")
            fresh = super().get_model(cfg=cfg,weights=None,verbose=verbose)
            net = attach(fresh,self.variant_mode)
            net.load_state_dict(weights.float().state_dict(),strict=True)
        else:
            if weights is None or len(weights.names)!=80:
                raise ValueError("Expected the locked 80-class pretrained weights")
            net = attach(super().get_model(cfg=cfg,weights=weights,verbose=verbose),self.variant_mode)
        print("Active P3 variant",self.variant_mode,"parameters",sum(p.numel() for p in net.parameters()),flush=True)
        return net
