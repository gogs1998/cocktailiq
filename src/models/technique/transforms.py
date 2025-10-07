import torch
import torch.nn as nn

class TechniqueTransform(nn.Module):
    def __init__(self, d=128, scale_low=0.85, scale_high=1.15):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(),
            nn.Linear(d, d)
        )
        # physics-like clamp parameters
        self.scale_low = scale_low
        self.scale_high = scale_high

    def forward(self, z):
        out = self.mlp(z)
        # softly clamp magnitude to simulate dilution/aeration bounds
        mag = torch.norm(out, dim=-1, keepdim=True) + 1e-8
        clamped = torch.clamp(mag, self.scale_low, self.scale_high)
        out = out * (clamped / mag)
        return out

def apply_transform(z, technique: str, modules: dict):
    mod = modules.get(technique)
    if mod is None:
        return z
    # Accept numpy arrays too
    if not isinstance(z, torch.Tensor):
        tz = torch.tensor(z, dtype=torch.float32)
        out = mod(tz)
        return out.detach().cpu().numpy()
    return mod(z)


def default_technique_modules(d: int = 128) -> dict:
    """Factory for default technique transforms with approximate dilution ranges.

    shake: 20–25% dilution → scale ~0.8–0.85
    stir: 12–18% dilution → scale ~0.85–0.9
    build: carbonation/volatility net effect minor → ~0.9–1.05
    blend: higher dilution → ~0.75–0.85
    """
    return {
        "shake": TechniqueTransform(d=d, scale_low=0.80, scale_high=0.90),
        "stir": TechniqueTransform(d=d, scale_low=0.85, scale_high=0.92),
        "build": TechniqueTransform(d=d, scale_low=0.90, scale_high=1.05),
        "blend": TechniqueTransform(d=d, scale_low=0.75, scale_high=0.88),
    }
