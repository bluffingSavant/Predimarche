import torch
from torch import nn
class FiLMLayer(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int = 32):
        super().__init__()

        # Encodeurs continus
        self.nb_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.dt_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Catégoriel
        self.side_emb = nn.Embedding(2, hidden_dim)

        self.film_net = nn.Sequential(
            nn.Linear(3 * hidden_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2 * d_model),
        )

        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, nb_treatment, delta_t, side):
        # format (B, 1)
        nb = nb_treatment.unsqueeze(-1).float()
        dt = delta_t.unsqueeze(-1).float()

        # 🔑 Normalisation (très important)
        nb = nb / 50.0
        dt = dt / 100.0
        e_nb = self.nb_mlp(nb)
        e_dt = self.dt_mlp(dt)
        e_side = self.side_emb(side.long())
        cond = torch.cat([e_nb, e_dt, e_side], dim=-1)

        gamma, beta = self.film_net(cond).chunk(2, dim=-1)
        if x.dim() == 3:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)

        gate = torch.sigmoid(gamma)
        return self.norm(x * (1 + gamma * gate) + beta)