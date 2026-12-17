"""Isolated YOLO11n-AB-G implementation. All base modules keep their state keys."""
import csv
import torch
from torch import nn
from ultralytics.models.yolo.detect import DetectionTrainer
from .p3 import attach


class GatedP3(nn.Module):
    def __init__(self, ab):
        super().__init__()
        self.original, self.detail, self.context = ab.original, ab.detail, ab.context
        self.i, self.f = ab.i, ab.f
        self.type, self.mode = "GatedP3", "AB-G"
        # Construct on CPU just like P3Fusion. Do not advance the training RNG.
        with torch.random.fork_rng(devices=[]):
            self.gate = nn.Conv2d(128, 1, 1, bias=True)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        self.np = sum(p.numel() for p in self.parameters())

    def forward(self, inputs):
        previous, p2 = inputs
        x = self.original(previous)
        d = self.detail(p2)
        b = self.context(x)
        g = 2.0 * torch.sigmoid(self.gate(torch.cat([x, d], dim=1)))
        return x + g * d + b


def add_gate(net):
    ab = net.model[16]
    if getattr(ab, "mode", None) != "AB":
        raise ValueError("Expected a newly built AB graph")
    net.model[16] = GatedP3(ab)
    return net


class ABGTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        if self.resume:
            if not isinstance(weights.model[16], GatedP3):
                raise ValueError("Only AB-G can be resumed")
        elif weights is None or len(weights.names) != 80 or hasattr(weights.model[16], "mode"):
            raise ValueError("Fresh experiments require the original COCO checkpoint")
        net = super().get_model(cfg, None if self.resume else weights, verbose)
        net = add_gate(attach(net, "AB"))
        if self.resume:
            net.load_state_dict(weights.float().state_dict(), strict=True)
        print("YOLO11n-AB-G parameters", sum(p.numel() for p in net.parameters()), flush=True)
        return net

    def validate(self):
        # Observe existing EMA validation passes only. Never serialize hooks.
        batches = []
        def observe(module, inputs, logits):
            delta = 2 * logits.detach().float().sigmoid() - 1
            batches.append(torch.stack((delta.sum(), delta.square().sum(),
                                        (delta.abs() <= .05).float().sum(),
                                        (delta.abs() >= .95).float().sum(),
                                        delta.new_tensor(delta.numel()))))
        hook = self.ema.ema.model[16].gate.register_forward_hook(observe)
        try:
            result = super().validate()
        finally:
            hook.remove()
        if batches:
            s, ss, near, sat, n = torch.stack(batches).double().sum(0).tolist()
            with (self.save_dir/"gate_history.csv").open("a", newline="") as out:
                writer = csv.writer(out)
                if not out.tell():
                    writer.writerow(["epoch","cells","mean","std","within_0.05_of_one","saturated"])
                writer.writerow([self.epoch+1,int(n),1+s/n,max(0,ss/n-(s/n)**2)**.5,near/n,sat/n])
        return result
