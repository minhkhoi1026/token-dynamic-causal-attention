import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossLayerTransformer(nn.Module):
    def __init__(self, hidden_size, nb_heads, inner_hidden_size, dropout, num_layers=1):
        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=nb_heads,
            dim_feedforward=inner_hidden_size,
            dropout=dropout,
            batch_first=True,   # default: [seq_len, batch, hidden_size]
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, h_pre, h):
        # x  (4, 256, 128) -> (4, 1, 256, 128)
        # p  (4, int, 256, 128)
        # -> (4, 2, 256, 128)
        # (4, 2, 256, 128) -> (4, 256, 2, 128)
        # (4, 256, 2, 128) -> (4*256, 2, 128)
        # (4*256, 2, 128) -> self.encoder -> (4*256, 2, 128)
        # (4*256, 2, 128) -> (4, 256, 2, 128)
        # (4, 256, 2, 128) -> (4, 2, 256, 128)

        """
        h: [B, N, H]            # input sequence
        p_h_pre: [B, L, N, H]         # rnn tokens
        """

        B, N, H = h.shape

        # [B, N, H] -> [B, 1, N, H]
        h = h.unsqueeze(1)

        # concatenate routing tokens with x -> [B, L+1, N, H]
        p_h = torch.cat([h_pre, h], dim=1)

        # [B, L+1, N, H] -> [B, N, L+1, H]
        p_h = p_h.transpose(1, 2)

        # [B, N, L+1, H] -> [B*N, L+1, H]
        p_h = p_h.reshape(B * N, p_h.size(2), H)

        # encoder expects [batch, seq, hidden] (batch_first=True)
        p_h_out = self.encoder(p_h)  # [B*N, L+1, H]

        # [B*N, L+1, H] -> [B, N, L+1, H]
        p_h_out = p_h_out.view(B, N, p_h_out.size(1), H)

        # [B, N, L+1, H] -> [B, L+1, N, H]
        p_h_out = p_h_out.transpose(1, 2)

        # split outputs
        x_out = p_h_out[:, -1, :, :]  # [B, N, H] (updated x)
        # p_out = px_out[:, :-1, :, :]  # [B, L, N, H] (updated routing tokens)

        return p_h_out, x_out
