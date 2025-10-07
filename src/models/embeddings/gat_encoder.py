import torch
import torch.nn as nn
import torch.nn.functional as F

class IngredientEncoder(nn.Module):
    def __init__(self, d_latent=128, d_heads=16):
        super().__init__()
        self.latent = nn.Linear(d_latent, d_latent)
        self.sensory = nn.Sequential(
            nn.Linear(d_latent, 64),
            nn.ReLU(),
            nn.Linear(64, 8)  # sweet, sour, bitter, salty, umami, astringent, heat, aroma_intensity
        )

    def forward(self, x, chem_prior: torch.Tensor | None = None, lambda_chem: float = 0.0):
        z = self.latent(x)
        h = self.sensory(z)
        loss_prior = None
        if chem_prior is not None and lambda_chem > 0.0:
            # Encourage cosine similarity to match chemistry overlap
            cos = F.cosine_similarity(z.unsqueeze(1), z.unsqueeze(0), dim=-1)  # [N,N]
            loss_prior = F.mse_loss(cos, chem_prior)
        return z, h, loss_prior
