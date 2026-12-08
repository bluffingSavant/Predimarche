import torch
from torch import nn

class TabularEncoder(nn.Module):
    def __init__(self, tab_dim=125, d_tab=64, d_model=128, nhead=4,
                 num_layers=2, dropout=0.2, mask_prob=0.15, augment=False, mode="repeat"):
        super().__init__()
        self.tab_dim = tab_dim
        self.mask_prob = mask_prob
        self.type_ids = None #define type_ids in pipeline # liste de X entiers (0, 1, 2, 3, 4 ou 5)
        self.augment = augment

        self.feature_proj = nn.Linear(1, d_tab)
        self.feature_type_emb = None #nn.Embedding(6, d_tab) if type_ids is not None else None

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_tab))
        self.missing_token = nn.Parameter(torch.zeros(1, 1, d_tab))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.missing_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_tab, nhead=nhead, dim_feedforward=4*d_tab,  # 4x au lieu de 2x
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(d_tab)
        self.out_proj = nn.Linear(d_tab, d_model)
        self.mode = mode
        assert mode in ["repeat", "unique"], "mode doit être 'repeat' ou 'unique' but mode is {}".format(mode)

    def forward(self, tabular):
        B, D = tabular.shape
        missing = (tabular == -999.0)
        if self.training and self.augment and self.mask_prob > 0:
            random_mask = torch.rand_like(tabular) < self.mask_prob
            augment_mask = random_mask & ~missing
        else:
            augment_mask = torch.zeros_like(missing)

        full_mask = missing | augment_mask

        # Projection + token manquant appris
        x = self.feature_proj(tabular.masked_fill(full_mask, 0.0).unsqueeze(-1))
        missing_emb = self.missing_token.expand(B, self.tab_dim, -1)
        x = torch.where(full_mask.unsqueeze(-1), missing_emb, x)

        # Embeddings type
        if self.feature_type_emb is not None:
            types = torch.tensor(self.type_ids, device=tabular.device)
            x = x + self.feature_type_emb(types).unsqueeze(0)

        # CLS + side token + features → le side peut attendre sur toutes les features
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)

        cls_mask         = torch.zeros(B, 1, dtype=torch.bool, device=tabular.device)
        key_padding_mask = torch.cat([cls_mask, full_mask], dim=1)

        x = self.transformer(x, src_key_padding_mask=key_padding_mask)

        if self.mode == "unique":
            tokens = x[:, 1:]  # enlever CLS → (B, D, d_tab)
            tokens = self.out_proj(tokens)  # (B, D, d_model)
        else:  # repeat
            cls_out = self.out_norm(x[:, 0])
            cls_out = self.out_proj(cls_out.unsqueeze(1))
            tokens = cls_out.repeat(1,D,1)
        return tokens, missing #, cls_out

class TabularMLPMeanBaseline(nn.Module):
    def __init__(self, tab_dim=94, d_model=128, d_tab=64):
        super().__init__()
        self.input_layer = nn.Linear(tab_dim, d_tab)
        self.input_relu = nn.ReLU()
        self.net = nn.Sequential(
            nn.Linear(d_tab, d_tab),
            nn.ReLU(),
            nn.Linear(d_tab, d_model)
        )

    def forward(self, tabular):
        B, D = tabular.shape
        missing = (tabular == -999.0)
        x = tabular.masked_fill(missing, 0.0)
        x = self.input_relu(self.input_layer(x))
        tokens = self.net(x).unsqueeze(1)
        tab_tokens = tokens.repeat(1,D,1)
        return tab_tokens, missing

class TabularBaseline(nn.Module):
    def __init__(self, tab_dim=94, d_tab=64, d_model=128):
        super().__init__()

        self.feature_proj = nn.Linear(1, d_tab)
        self.feature_emb = nn.Embedding(tab_dim, d_tab)

        self.missing_token = nn.Parameter(torch.zeros(1, 1, d_tab))
        nn.init.trunc_normal_(self.missing_token, std=0.02)

        self.out_proj = nn.Linear(d_tab, d_model)

    def forward(self, tabular):
        B, D = tabular.shape
        missing = (tabular == -999.0)

        x = self.feature_proj(tabular.masked_fill(missing, 0.0).unsqueeze(-1))

        missing_emb = self.missing_token.expand(B, D, -1)
        x = torch.where(missing.unsqueeze(-1), missing_emb, x)

        # ajout embedding feature
        positions = torch.arange(D, device=tabular.device)
        x = x + self.feature_emb(positions).unsqueeze(0)

        mask = ~missing
        x_sum = (x * mask.unsqueeze(-1)).sum(dim=1)
        x_mean = x_sum / mask.sum(dim=1, keepdim=True).clamp(min=1)
        tokens = self.out_proj(x_mean).unsqueeze(1)
        tab_tokens = tokens.repeat(1,D,1)
        return tab_tokens, missing