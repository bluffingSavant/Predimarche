import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
# ---------------- Models ----------------
class GPSNet(nn.Module):
    def __init__(self, hidden, side_dim = 4, use_side=True):
        super().__init__()
        input_dim = 9*101
        if use_side:
            self.side_embedding = nn.Embedding(2, side_dim)
        else:
            side_dim = 0
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden//2),
            nn.ReLU(),        
        )
        self.fc_out = nn.Linear(hidden//2 + side_dim, 1)


    def forward(self, x, side=None):
        x = x.view(x.size(0), -1)
        x = self.net(x)
        if side is not None:
            side = side.long()
            side_emb = self.side_embedding(side)
            x = torch.cat([x, side_emb], dim=-1)
        return self.fc_out(x).squeeze(-1)
    
class GPSNetCNN(nn.Module):
    def __init__(self, h1, h2, h3, k1, k2, k3, side_dim = 4, use_side=True):
        super().__init__()
        if use_side:
            self.side_embedding = nn.Embedding(2, side_dim)
        else:
            side_dim = 0
        self.conv1 = nn.Conv1d(9, h1, kernel_size=k1, padding=k1//2-1)
        self.bn1 = nn.BatchNorm1d(h1)
        self.conv2 = nn.Conv1d(h1, h2, kernel_size=k2, padding=k2//2-1)
        self.bn2 = nn.BatchNorm1d(h2)
        self.conv3 = nn.Conv1d(h2, h3, kernel_size=k3, padding=k3//2-1)
        self.bn3 = nn.BatchNorm1d(h3)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(h3, h2)
        self.fc2 = nn.Linear(h2+side_dim, 1)
        self.use_side = use_side


    def forward(self, x, side=None):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.global_pool(x).squeeze(-1)
        seq_repr = F.relu(self.fc1(x))
        if self.use_side:
            side = side.long()
            side_emb = self.side_embedding(side)
            seq_repr = torch.cat([seq_repr, side_emb], dim=-1)
        x = self.fc2(seq_repr)
        return x.squeeze(-1)

class LSTMRegressor(nn.Module):
    def __init__(self, hidden_dim, out_dim, num_layers, bidirectional=True, side_dim = 4, use_side=True, C=9):
        super().__init__()
        self.lstm = nn.LSTM(input_size=C, hidden_size=hidden_dim,
                            num_layers=num_layers, batch_first=True,
                            bidirectional=bidirectional)
        if use_side:
            self.side_embedding = nn.Embedding(2, side_dim)        
        else:
            side_dim = 0
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * (2 if bidirectional else 1) + side_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim//2),
            nn.ReLU(),
            nn.Linear(out_dim//2, 1)
        )

    def forward(self, x, side=None):
        x = x.transpose(1, 2)
        output, _ = self.lstm(x)
        seq_repr = output.mean(dim=1)
        if side is not None:
            side = side.long()
            side_emb = self.side_embedding(side)
            seq_repr = torch.cat([seq_repr, side_emb], dim=-1)
        out = self.fc(seq_repr)
        return out.squeeze(-1)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
        self.alpha = nn.Parameter(torch.tensor(1.0))  # <-- learned scale

    def forward(self, x):
        seq_len = x.size(1)
        return x + self.alpha * self.pe[:, :seq_len]

class TransformerRegressor(nn.Module):
    def __init__(self, d_model, nhead, num_layers, dim_feedforward, dropout=0.1, side_dim = 4, use_side=True):
        super().__init__()
        self.input_proj = nn.Linear(9, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        if use_side:
            self.side_embedding = nn.Embedding(2, side_dim)
        else:
            side_dim = 0
        self.fc = nn.Sequential(
            nn.Linear(d_model+side_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )


    def forward(self, x, side=None):
        x = x.transpose(1, 2)
        x = self.input_proj(x)
        x = self.pos_enc(x)
        x = self.transformer(x)
        x = self.norm(x)
        x = x.mean(dim=1)
        if side is not None:
            side = side.long()
            side_emb = self.side_embedding(side)
            x = torch.cat([x, side_emb], dim=-1)
        out = self.fc(x)
        return out.squeeze(-1)

# ---------------- Utility ----------------

class Wrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, sides):
        out = self.model(x=x, side=sides)
        return out.unsqueeze(1) if out.ndim == 1 else out

# Add this near the top of compute_everything.py, after the imports
import torch.nn as nn

class WrapperWithSides(nn.Module):
    def __init__(self, model, sides):
        super().__init__()
        self.model = model
        # Store the whole tensor ONCE
        self.sides_tensor = torch.tensor(
            [{"L": 0, "R": 1}[s] for s in sides],
            dtype=torch.long
        )

    def forward(self, x):
        B = x.shape[0]
        # slice directly without regenerating tensors
        side_idx = self.sides_tensor[:B].to(x.device)
        out = self.model(x, side_idx)
        return out.unsqueeze(1) if out.ndim == 1 else out

class Seq2SeqCycles(nn.Module):
    def __init__(self, hidden_dim=128, num_layers=1, dropout=0.3):
        super().__init__()
        C = 9
        T = 101
        input_dim = T * C
        self.encoder = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.decoder = nn.LSTM(hidden_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, T * C)
        self.dropout = nn.Dropout(dropout)
        self.T, self.C = T, C

    def forward(self, before, pre_mask, post_mask):
        """
        before: (B, N, C, T)
        mask:   (B, N)
        M_target: int, nombre de cycles à prédire pour ce batch
        """
        B, N, C, T = before.shape
        x = before.view(B, N, T * C)

        lengths = pre_mask.sum(dim=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        _, (h_n, c_n) = self.encoder(packed)

        # h_n[-1] est le dernier état (B, hidden_dim)
        h0 = h_n[-1].unsqueeze(1)  # (B, 1, hidden_dim)

        # On répète pour M_target étapes
        M_target = max(post_mask.sum(dim=1))
        """
        decoder_input = h0  # état initial
        outputs = []
        hidden = (h_n, c_n)
        for t in range(M_target):
            out, hidden = self.decoder(decoder_input, hidden)
            pred = self.fc(out)  # (B, 1, T*C)
            outputs.append(pred)
            # Auto-régressif : le prochain input est la sortie actuelle
            decoder_input = self.dropout(pred)  
        out = torch.cat(outputs, dim=1).view(B, M_target, C, T)
        """
        h0 = h0.repeat(1, M_target, 1)  # (B, M_target, hidden_dim)
        out, _ = self.decoder(h0, (h_n, c_n))  # (B, M_target, hidden_dim)
        out = self.fc(out)                     # (B, M_target, T*C)
        out = out.view(B, M_target, self.C, self.T)
        return out

class VariationalSeq2Seq(nn.Module):
    def __init__(self, hidden_dim=128, num_layers=1, dropout=0.3, latent_dim=32):
        super().__init__()
        self.C = 9
        self.T = 101
        input_dim = self.C * self.T
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # Encodeur LSTM
        self.encoder = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        
        # Projeter vers mu et logvar pour l'échantillonnage latent
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Décodeur (prend latent + code patient pour générer un cycle)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, before, pre_mask, post_mask, M_target=None):
        """
        before: (B, N, C, T)
        pre_mask: (B, N)
        post_mask: (B, N)
        """
        B, N, C, T = before.shape
        x = before.view(B, N, C*T)

        # Encoder
        lengths = pre_mask.sum(dim=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.encoder(packed)  # (num_layers,B,H)
        h = h_n[-1]  # (B,H)

        # Distribution latente
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z_patient = mu + eps * std  # (B,latent_dim)

        # Nombre de cycles à générer
        if M_target is None:
            M_target = int(post_mask.sum(dim=1).max().item())

        # Tirer un z différent pour chaque cycle
        z_noise = torch.randn(B, M_target, self.latent_dim, device=before.device)
        z_patient = z_patient.unsqueeze(1).repeat(1, M_target, 1)

        # Concat patient + bruit
        z = torch.cat([z_patient, z_noise], dim=-1)

        # Décodeur parallèle
        out = self.decoder(z)  # (B,M,input_dim)
        out = out.view(B, M_target, C, T)

        return out, mu, logvar

