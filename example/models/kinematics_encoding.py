import torch
import torch.nn as nn
import warnings
warnings.filterwarnings("ignore", message=".*nested tensors.*")

class CycleAttentionPooling(nn.Module):

    def __init__(self, d_model):
        super().__init__()

        self.attn = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

    def forward(self, x, mask):
        """
        x : (B,N,d_model)
        mask : (B,N)
        """
        scores = self.attn(x).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        pooled = (x * weights.unsqueeze(-1)).sum(dim=1)
        return pooled
        
class DataEncoder(nn.Module):
    """Encodeur de signaux uniquement — préentraîné"""
    def __init__(self, C=9, d_model=256, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        T = 101
        input_dim = C * T
        dropout = float(dropout)
        self.patch_encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),##
            nn.Linear(512, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
         )
        
        encoder_layer = nn.TransformerEncoderLayer(
                                    d_model=d_model,
                                    nhead=nhead,
                                    dim_feedforward=d_model * 4,
                                    dropout=dropout,
                                    activation="gelu",
                                    batch_first=True,
                                    norm_first=True
                                )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        #decoder_layer = nn.TransformerEncoderLayer(
        #    d_model=d_model, nhead=nhead,
        #    dim_feedforward=d_model * 2, batch_first=True)
        #self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)
        self.proj = nn.Sequential(
                                    nn.Linear(d_model, d_model),
                                    nn.GELU(),
                                    nn.Linear(d_model, 128)
                                )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, C * T))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.output_dropout = nn.Dropout(dropout)

    
    def encode(self, x, bool_mask):
        B, N, C, T = x.shape
        x  = x.reshape(B, N, C * T).float()
        h  = self.patch_encoder(x)        # (B, N, d_model)
        encoded = self.encoder(h, src_key_padding_mask=bool_mask)
        return encoded

    def forward_pretrain(self, x, pt_mask, mask):
        B, N, C, T = x.shape
        x_flat = x.reshape(B, N, C * T).float()
        x_masked = torch.where(pt_mask.unsqueeze(-1), self.mask_token, x_flat)
        h = self.patch_encoder(x_masked)
        encoded = self.encoder(h, src_key_padding_mask=~mask)
        encoded = self.output_dropout(encoded)
        #decoded = self.pt_decoder(encoded).reshape(B, N, C, T)
        decoded = self.proj(self.decoder(encoded, src_key_padding_mask=~mask)).reshape(B,N,C,T)
        return decoded

    def pretrain_loss(self, reconstructed, original, pt_mask, mask):
        final_mask = pt_mask & mask
        mask_expanded = final_mask.unsqueeze(-1).unsqueeze(-1).expand_as(original)
        return ((reconstructed - original) ** 2)[mask_expanded].mean()
    
class DataEncoderCNN(nn.Module):
    """Encodeur avec CNN 1D pour capturer patterns temporels"""
    def __init__(self, C=9, T=101, d_model=256, nhead=4, num_layers=2, dropout=0.1, k1=5, k2=9, k3=3):
        super().__init__()
        self.C = C
        self.T = T
        dropout = float(dropout)
        
        # CNN 1D : extrait features temporelles hiérarchiques
        self.cnn = nn.Sequential(
            nn.Conv1d(C, 64, kernel_size=k1, padding=(k1-1)//2),
            nn.ReLU(),
            nn.BatchNorm1d(64),

            nn.Conv1d(64, 128, kernel_size=k2, padding=(k2-1)//2),
            nn.ReLU(),
            nn.BatchNorm1d(128),

            nn.Conv1d(128, 128, kernel_size=k3, padding=(k3-1)//2),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1)  # 12 → 1
        )
        
        # Projection vers d_model
        self.cnn_proj = nn.Sequential(
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Transformer encoder (inchangé)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_dropout = nn.Dropout(dropout)
    
    def encode(self, x, bool_mask):
        """
        Args:
            x: (B, N, C, T) - N cycles de C canaux sur T timesteps
            bool_mask: (B, N) - masque de padding
        Returns:
            encoded: (B, N, d_model)
        """
        B, N, C, T = x.shape
        
        # Reshape pour CNN: (B*N, C, T)
        x_reshaped = x.reshape(B * N, C, T).float()
        
        # CNN 1D: (B*N, C, T) → (B*N, 128, 1)
        cnn_features = self.cnn(x_reshaped)  # (B*N, 128, 1)
        cnn_features = cnn_features.squeeze(-1)  # (B*N, 128)
        
        # Projection: (B*N, 128) → (B*N, d_model)
        h = self.cnn_proj(cnn_features)
        
        # Reshape back: (B*N, d_model) → (B, N, d_model)
        h = h.view(B, N, -1)
        h = h.masked_fill(bool_mask.unsqueeze(-1), 0.0)
        # Transformer encoder
        encoded = self.encoder(h, src_key_padding_mask=bool_mask)
        encoded = encoded.masked_fill(bool_mask.unsqueeze(-1), 0.0)
        
        return encoded
    
class DataEncoderLSTM(nn.Module):
    def __init__(self, C=9, T=101, d_model=128, nhead=4, num_layers=2, bidirectional=True, dropout=0.1):
        super().__init__()
        self.C = C
        self.T = T
        dropout = float(dropout)
        self.bidirectional = bidirectional
        lstm_input_dim = d_model // 2 if bidirectional else d_model
        # LSTM processes temporal dimension (C channels, T timesteps)
        self.lstm = nn.LSTM(
            input_size=C,
            hidden_size=lstm_input_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        # Projection after LSTM output
        self.lstm_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Temporal attention pooling: learns which timesteps matter
        self.temporal_attention = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        # Transformer for cycle-to-cycle reasoning
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def encode(self, x, bool_mask, return_attention=False):
        """
        Args:
            x: (B, N, C, T) - N cycles of C channels over T timesteps
            bool_mask: (B, N) - cycle-level padding mask
            return_attention: if True, also return per-timestep attention weights
        Returns:
            encoded: (B, N, d_model)
            optional attn_weights: (B, N, T)
        """
        B, N, C, T = x.shape

        # Reshape to (B*N, T, C) for LSTM temporal processing
        x_flat = x.permute(0, 1, 3, 2).reshape(B * N, T, C).float()

        # LSTM: (B*N, T, C) -> (B*N, T, d_model)
        lstm_out, _ = self.lstm(x_flat)
        lstm_out = self.lstm_proj(lstm_out)          # normaliser d'abord
        attn_scores = self.temporal_attention(lstm_out).squeeze(-1)  # (B*N, T)
        attn_weights = torch.softmax(attn_scores, dim=1)  # (B*N, T)
        # Weighted sum across timesteps
        h = (lstm_out * attn_weights.unsqueeze(-1)).sum(dim=1)  # (B*N, d_model)

        # Reshape back to cycle-level: (B, N, d_model)
        h = h.view(B, N, -1)
        h = h.masked_fill(bool_mask.unsqueeze(-1), 0.0)
        # Transformer for cycle-to-cycle reasoning
        encoded = self.encoder(h, src_key_padding_mask=bool_mask)  # (B, N, d_model)
        encoded = encoded.masked_fill(bool_mask.unsqueeze(-1), 0.0)

        if return_attention:
            return encoded, attn_weights.view(B, N, T)
        return encoded
    



class LSTMBaseline(nn.Module):
    def __init__(self, C=9, T=101, d_model=256, num_layers=2, dropout=0.1):
        super().__init__()
        self.C = C
        self.T = T

        self.lstm = nn.LSTM(
            input_size=C,
            hidden_size=d_model // 2,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        self.lstm_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Temporal attention pooling: learns which timesteps matter
        self.temporal_attention = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        self.norm = nn.LayerNorm(d_model)

    def encode(self, x, bool_mask):
        """
        x: (B, N, C, T)
        bool_mask: (B, N)
        """
        B, N, C, T = x.shape

        # (B*N, T, C)
        x_flat = x.permute(0, 1, 3, 2).reshape(B * N, T, C).float()

        # LSTM
        lstm_out, _ = self.lstm(x_flat)
        lstm_out = self.lstm_proj(lstm_out)

        attn_scores = self.temporal_attention(lstm_out).squeeze(-1)  # (B*N, T)
        attn_weights = torch.softmax(attn_scores, dim=1)  # (B*N, T)
        
        # Weighted sum across timesteps
        h = (lstm_out * attn_weights.unsqueeze(-1)).sum(dim=1)  # (B*N, d_model)
        h = h.view(B, N, -1)

        h = h.masked_fill(bool_mask.unsqueeze(-1), 0.0)

        return h
    

class CNNBaseline(nn.Module):
    def __init__(self, C=9, T=101, d_model=256, dropout=0.1, k1=7,k2=9,k3=3):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(C, d_model//2, kernel_size=k1, padding=(k1-1)//2),
            nn.ReLU(),
            nn.BatchNorm1d(d_model//2),

            nn.Conv1d(d_model//2, d_model, kernel_size=k2, padding=(k2-1)//2),
            nn.ReLU(),
            nn.BatchNorm1d(d_model),

            nn.Conv1d(d_model, d_model, kernel_size=k3, padding=(k3-1)//2),
            nn.ReLU(),
        )

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)

    def encode(self, x, bool_mask):
        """
        x: (B, N, C, T)
        bool_mask: (B, N)
        """
        B, N, C, T = x.shape

        # (B*N, C, T)
        x_flat = x.reshape(B * N, C, T).float()

        h = self.conv(x_flat)           # (B*N, d_model, T)
        h = self.pool(h).squeeze(-1)    # (B*N, d_model)
        h = self.dropout(h)

        h = h.view(B, N, -1)
        h = h.masked_fill(bool_mask.unsqueeze(-1), 0.0)

        return h