import torch
from torch import nn
class AttentionPooling(nn.Module):
    """
    Pooling par attention : le modèle apprend quels cycles sont informatifs.
    Version "query apprise" — plus expressive qu'un simple score scalaire.
    """
    def __init__(self, d_model, n_heads=4):
        super().__init__()
        # Une query globale apprise qui "interroge" tous les cycles
        self.query = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.query, std=0.02)

        # Multi-head cross-attention : query fixe, keys/values = cycles encodés
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            batch_first=True,
            dropout=0.1
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, padding_mask):
        """
        x            : (B, N, d_model) — cycles encodés
        padding_mask : (B, N)          — True = cycle absent (padding)
        retourne     : (B, d_model)
        """
        B = x.shape[0]
        q = self.query.expand(B, -1, -1)  # (B, 1, d_model)

        # La query apprend à extraire ce qui est important parmi les N cycles valides
        # key_padding_mask ignore les cycles paddés
        pooled, attn_weights = self.cross_attn(
            query=q,
            key=x,
            value=x,
            key_padding_mask=padding_mask  # (B, N) True = ignorer
        )
        # pooled : (B, 1, d_model)
        return self.norm(pooled.squeeze(1))  # (B, d_model)
    
class RegressorHead(nn.Module):
    def __init__(self, d_model=128, nhead=4, dropout=0.2, tabular=True):
        super().__init__()
        self.tabular = tabular
        
        self.pooling = AttentionPooling(d_model, n_heads=nhead)
        # Cross-attention (OK, légère)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead,
            dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(d_model)

        
        # Head OK
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.out_norm = nn.LayerNorm(d_model)
        self.mu_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )
        self.head_dropout = nn.Dropout(dropout)

    def forward(self, encoded_cycles, cycle_mask, tab_embedding, tab_mask, ignore_tabular=False):
        B, N, _ = encoded_cycles.shape

        # ── Cross-attention : cycles enrichis par le tabulaire ────────────
        if self.tabular and not ignore_tabular and tab_embedding is not None:
            tab = tab_embedding #.unsqueeze(1)               # (B, 1, d_model)
            cycles_enriched, _ = self.cross_attn(
                query            = encoded_cycles,         # (B, N, d_model)
                key              = tab,                    # (B, 1, d_model)
                value            = tab,
                key_padding_mask = tab_mask
            )
            encoded_cycles = self.cross_norm(
                encoded_cycles + cycles_enriched           # résiduel
            )

        cycles_pooled = self.pooling(encoded_cycles, ~cycle_mask)
        
        combined = cycles_pooled
        
        cls_out = self.head_dropout(self.out_norm(combined))

        return self.mu_head(cls_out), _


class SimpleRegressorHead(nn.Module):
    """
    Simplified regression head with attention pooling:
    - Attention pool encoded cycles (learned focus on relevant cycles)
    - Concatenate with tabular embedding
    - Simple MLP for regression (predicts delta GPS)
    """
    def __init__(self, d_model=128, dropout=0.2, tabular=True):
        super().__init__()
        self.tabular = tabular
        
        # Attention pooling to focus on cycles contributing to extreme changes
        self.attention_pool = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        
        # Combined feature dimension
        combined_dim = d_model * 2 if tabular else d_model
        
        self.net = nn.Sequential(
            nn.Linear(combined_dim, d_model * 2),  # Wider
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),  # Extra layer
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )
    
    def forward(self, encoded_cycles, cycle_mask, tab_embedding, ignore_tabular=False):
        """
        Args:
            encoded_cycles: (B, N, d_model) - encoded kinematics cycles
            cycle_mask: (B, N) - True for valid cycles
            tab_embedding: (B, d_model) - tabular features
        Returns:
            pred: (B, 1) - predicted delta GPS
        """
        B, N, d_model = encoded_cycles.shape
        
        # Attention scores over cycles
        attn_scores = self.attention_pool(encoded_cycles).squeeze(-1)  # (B, N)
        attn_scores = attn_scores.masked_fill(~cycle_mask, -1e9)  # Mask invalid cycles
        attn_weights = torch.softmax(attn_scores, dim=1)  # (B, N)
        
        # Weighted pooling
        pooled_kin = (encoded_cycles * attn_weights.unsqueeze(-1)).sum(dim=1)  # (B, d_model)
        
        if self.tabular and not ignore_tabular and tab_embedding is not None:
            # Concatenate kinematics and tabular
            combined = torch.cat([pooled_kin, tab_embedding], dim=1)  # (B, 2*d_model)
        else:
            combined = pooled_kin  # (B, d_model)
        
        return self.net(combined), None
    