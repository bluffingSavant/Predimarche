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

    def forward(self, x, padding_mask, return_attn_weights=False):
        """
        x            : (B, N, d_model) — cycles encodés
        padding_mask : (B, N)          — True = cycle absent (padding)
        return_attn_weights: if True, also return cycle attention weights
        retourne     : (B, d_model) or ((B, d_model), (B, N))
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
        # pooled : (B, 1, d_model), attn_weights: (B, 1, N)
        pooled_out = self.norm(pooled.squeeze(1))
        if return_attn_weights:
            return pooled_out, attn_weights.squeeze(1)  # (B, N)
        return pooled_out


class ClassifierHead(nn.Module):
    def __init__(self, d_model=128, nhead=2, dropout=0.2, tabular=True):
        super().__init__()
        self.pooling = AttentionPooling(d_model, n_heads=nhead)
        self.tabular = tabular
        
        # Cross-attention OK
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead,
            dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(d_model)
        
        # Simpler classification head instead of transformer fusion
        self.out_norm = nn.LayerNorm(d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )
        self.head_dropout = nn.Dropout(dropout)
    
    def forward(self, encoded_cycles, cycle_mask, tab_embedding, tab_mask, return_gate=False, ignore_tabular=False):
        # Cross-attention : cycles enrichis par tab
        if self.tabular and not ignore_tabular and tab_embedding is not None:
            tab = tab_embedding
            cycles_enriched, _ = self.cross_attn(
                query=encoded_cycles, key=tab, value=tab, key_padding_mask=tab_mask
            )
            encoded_cycles = self.cross_norm(encoded_cycles + cycles_enriched)
        
        # Pooling des cycles enrichis
        cycles_pooled = self.pooling(encoded_cycles, ~cycle_mask)
        
        cls_out = self.head_dropout(self.out_norm(cycles_pooled))
        out =  self.net(cls_out)
        if return_gate:
                    gate_info = {
                        "gate": torch.zeros((encoded_cycles.shape[0], encoded_cycles.shape[-1])),                          # (B, d_model)
                        "cycles_pooled": torch.zeros((encoded_cycles.shape[0], encoded_cycles.shape[-1])),        # (B, d_model)
                        "tab_proj": torch.zeros((encoded_cycles.shape[0], encoded_cycles.shape[-1])),                  # (B, d_model)
                        "cycle_attn_weights": None,  # (B, N)
                    }
                    return out, gate_info
        return out

class KinematicsOnlyHead(nn.Module):
    """Tête temporaire pour le pretraining, jetée après."""
    def __init__(self, d_model=128, dropout=0.2):
        super().__init__()
        self.attention_pool = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )

    def forward(self, encoded_cycles, cycle_mask, ignore_tabular=False):
        attn_scores = self.attention_pool(encoded_cycles).squeeze(-1)
        attn_scores = attn_scores.masked_fill(~cycle_mask, -1e9)
        attn_weights = torch.softmax(attn_scores, dim=1)
        pooled = (encoded_cycles * attn_weights.unsqueeze(-1)).sum(dim=1)
        return self.net(pooled)
    
class SimpleClassifierHead(nn.Module):
    """
    Simplified classification head:
    - Mean pool encoded cycles (masked)
    - Concatenate with raw normalized tabular features (or an already-encoded tabular tensor)
    - Simple MLP for classification
    - For binary classification (num_classes=2): outputs 1 logit
    - For multiclass (num_classes>2): outputs num_classes logits
    """
    def __init__(self, d_model=128, num_classes=3, dropout=0.2, tabular=True):
        super().__init__()
        
        self.pooling = AttentionPooling(d_model, n_heads=4)
        self.tabular = tabular
        self.num_classes = num_classes
        self.tab_proj = None
        self.tab_proj_out_dim = d_model
        combined_dim = d_model * 2 if tabular else d_model
        self.attention_pool = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        self.net = nn.Sequential(
            nn.Linear(combined_dim, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )

    def _prepare_tabular(self, tab_embedding, tab_mask=None):
        if tab_embedding is None:
            return None
        if isinstance(tab_embedding, tuple):
            tab_embedding, _ = tab_embedding
        if tab_embedding.ndim == 1:
            tab_embedding = tab_embedding.unsqueeze(0)

        if tab_embedding.ndim == 2:
            tab_vec = tab_embedding.float()

            # Construire le masque manquant si pas fourni
            if tab_mask is None:
                missing_mask = (tab_vec == -999.0).float()
            else:
                missing_mask = tab_mask.float()  # (B, F), 1 = manquant

            # Neutraliser les sentinels (0 = moyenne après z-score)
            tab_vec_clean = tab_vec.masked_fill(missing_mask.bool(), 0.0)

            # Concaténer valeur nettoyée + flag de présence
            tab_vec_augmented = torch.cat([tab_vec_clean, missing_mask], dim=-1)

            in_features = tab_vec_augmented.shape[-1]
            if self.tab_proj is None or self.tab_proj.in_features != in_features:
                self.tab_proj = nn.Linear(in_features, self.tab_proj_out_dim)
                self.tab_proj.to(tab_vec.device)
            return self.tab_proj(tab_vec_augmented)

        if tab_embedding.ndim >= 3:
            # cas déjà encodé (tokens), le masque est normalement géré en amont
            # dans le TabularEncoder via key_padding_mask
            tab_vec = tab_embedding.mean(dim=1).float()
            in_features = tab_vec.shape[-1]
            if self.tab_proj is None or self.tab_proj.in_features != in_features:
                self.tab_proj = nn.Linear(in_features, self.tab_proj_out_dim)
                self.tab_proj.to(tab_vec.device)
            return self.tab_proj(tab_vec)

        return tab_embedding

    def forward(self, encoded_cycles, cycle_mask, tab_embedding, tab_mask, return_gate=False, ignore_tabular=False):
        """
        Args:
            encoded_cycles: (B, N, d_model) - encoded kinematics cycles
            cycle_mask: (B, N) - True for valid cycles
            tab_embedding: (B, F) raw normalized tabular features or (B, F, d_model) encoded tabular tokens
        Returns:
            logits: (B, num_classes)
        """
        
        #attn_scores = self.attention_pool(encoded_cycles).squeeze(-1)
        #attn_scores = attn_scores.masked_fill(~cycle_mask, -1e9)
        #attn_weights = torch.softmax(attn_scores, dim=1)
        #pooled_kin = (encoded_cycles * attn_weights.unsqueeze(-1)).sum(dim=1)
        pooled_kin = self.pooling(encoded_cycles, ~cycle_mask, return_attn_weights=False)
        if self.tabular and not ignore_tabular:
            tab_vec = self._prepare_tabular(tab_embedding, tab_mask)
            if tab_vec is None:
                combined = pooled_kin
            else:
                combined = torch.cat([pooled_kin, tab_vec], dim=1)
        else:
            combined = pooled_kin
        out = self.net(combined)
        if return_gate:
            gate_info = {
                "gate": torch.zeros((encoded_cycles.shape[0], encoded_cycles.shape[-1])),                          # (B, d_model)
                "cycles_pooled": torch.zeros((encoded_cycles.shape[0], encoded_cycles.shape[-1])),        # (B, d_model)
                "tab_proj": torch.zeros((encoded_cycles.shape[0], encoded_cycles.shape[-1])),                  # (B, d_model)
                "cycle_attn_weights": None,  # (B, N)
            }
            return out, gate_info
        return out
    

class GatedFusion(nn.Module):
    def __init__(self, d_model=128, nhead=4, dropout=0.2,
                 tabular=True):
        super().__init__()
        self.tabular = tabular
        self.pooling = AttentionPooling(d_model, n_heads=nhead)
        self.tab_proj = None
        self.tab_proj_out_dim = d_model
        # Gate appris : σ(W [cycles ; tab]) ∈ (0,1)^d_model
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )

        self.out_norm     = nn.LayerNorm(d_model) #+ tab_size
        self.head_dropout = nn.Dropout(dropout)
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model), #+ tab_size
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, encoded_cycles, cycle_mask, tab_embedding, tab_mask, return_gate=False, ignore_tabular=False):
        pooling_out = self.pooling(encoded_cycles, ~cycle_mask, return_attn_weights=return_gate)
        if return_gate:
            cycles_pooled, cycle_attn_weights = pooling_out
        else:
            cycles_pooled = pooling_out
            cycle_attn_weights = None

        if isinstance(tab_embedding, tuple):
            tab_embedding, _ = tab_embedding

        if self.tabular and not ignore_tabular and tab_embedding is not None:
            if tab_embedding.ndim == 2:
                tab_vec = tab_embedding.float()
                in_features = tab_vec.shape[-1]
                if self.tab_proj is None or self.tab_proj.in_features != in_features:
                    self.tab_proj = nn.Linear(in_features, self.tab_proj_out_dim)
                    self.tab_proj.to(tab_vec.device)
                tab_vec = self.tab_proj(tab_vec)
            elif tab_embedding.ndim > 2:
                tab_vec = tab_embedding[:, 0, :] if tab_embedding.size(1) > 0 else tab_embedding.mean(dim=1)
                in_features = tab_vec.shape[-1]
                if self.tab_proj is None or self.tab_proj.in_features != in_features:
                    self.tab_proj = nn.Linear(in_features, self.tab_proj_out_dim)
                    self.tab_proj.to(tab_vec.device)
                tab_vec = self.tab_proj(tab_vec.float())
            else:
                tab_vec = tab_embedding

            gate = self.gate(torch.cat([cycles_pooled, tab_vec], dim=-1))
            combined = cycles_pooled + gate * tab_vec
        else:
            tab_vec = None
            gate = None
            combined = cycles_pooled

        cls_out = self.head_dropout(self.out_norm(combined))
        out = self.net(cls_out)
        if return_gate:
            gate_info = {
                "gate": gate.detach() if gate is not None else torch.zeros_like(cycles_pooled.detach()),                          # (B, d_model)
                "cycles_pooled": cycles_pooled.detach(),        # (B, d_model)
                "tab_proj": tab_vec.detach() if tab_vec is not None else torch.zeros((encoded_cycles.shape[0], encoded_cycles.shape[-1])),                  # (B, d_model)
                "cycle_attn_weights": cycle_attn_weights.detach() if cycle_attn_weights is not None else None,  # (B, N)
            }
            return out, gate_info
        return out