import torch
import torch.nn as nn


class CARZeroAlignment(nn.Module):
    """
    Cross-Attention Alignment module — 'alignment_engine' in the Lightning skeleton.

    Ground-truth architecture reverse-engineered from 'CARZero.fusion_module.*' keys
    in the official pretrained checkpoint:

        decoder            : TransformerDecoder, num_layers=4
                               d_model=768, nhead=<config>, dim_feedforward=1024
                               norm=LayerNorm(768)   [creates decoder.norm.*]
        decoder_norm       : standalone LayerNorm(768)  [creates decoder_norm.*]
        mlp_head           : 10-item Sequential
                               idx 0: Linear(768  -> 1024)
                               idx 1: GELU
                               idx 2: Dropout
                               idx 3: Linear(1024 -> 512)
                               idx 4: GELU
                               idx 5: Dropout
                               idx 6: Linear(512  -> 256)
                               idx 7: GELU
                               idx 8: Dropout
                               idx 9: Linear(256  -> 1)
        logit_scale        : scalar Parameter  [key: fusion_module.logit_scale]

    Forward contract:
        inputs  : img_global [B, D], img_local [B, L, D],
                  text_global [B, D], text_local [B, M, D]
        returns : sim_t2i [T, I], sim_i2t [I, T]   (full similarity matrices)
    """

    def __init__(self, embed_dim: int = 768, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()

        # ------------------------------------------------------------------ #
        # TransformerDecoder with its own final norm (creates decoder.norm.*) #
        # ------------------------------------------------------------------ #
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=1024,   # confirmed from linear1 shape [1024, 768]
            dropout=dropout,
            activation="relu",      # default; no activation key in checkpoint
            batch_first=True,
        )
        decoder_final_norm = nn.LayerNorm(embed_dim)          # → decoder.norm.*
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=4,
            norm=decoder_final_norm,
        )

        # Standalone post-decoder norm (→ decoder_norm.weight / .bias) -------- #
        self.decoder_norm = nn.LayerNorm(embed_dim)

        # MLP head: indices 0,3,6,9 are Linear; 1,4,7 GELU; 2,5,8 Dropout ---- #
        self.mlp_head = nn.Sequential(
            nn.Linear(embed_dim, 1024),   # idx 0
            nn.GELU(),                    # idx 1
            nn.Dropout(dropout),          # idx 2
            nn.Linear(1024, 512),         # idx 3
            nn.GELU(),                    # idx 4
            nn.Dropout(dropout),          # idx 5
            nn.Linear(512, 256),          # idx 6
            nn.GELU(),                    # idx 7
            nn.Dropout(dropout),          # idx 8
            nn.Linear(256, 1),            # idx 9
        )

        # logit_scale lives inside fusion_module (→ alignment_engine.logit_scale)
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.log(torch.tensor(1.0 / 0.07)))

    # ------------------------------------------------------------------ #
    # SimR forward — mathematically faithful to §3.2 of the CVPR paper   #
    # ------------------------------------------------------------------ #
    def forward(
        self,
        img_global: torch.Tensor,   # [B, D]
        img_local: torch.Tensor,    # [B, L, D]
        text_global: torch.Tensor,  # [B, D]
        text_local: torch.Tensor,   # [B, M, D]
    ):
        B = img_global.size(0)

        # ---- text-to-image (t2i): text global as Q, image local as K/V ---- #
        # Expand text queries across all images: [T, I, D]
        # Each text query attends to every image's local patches.
        text_q = text_global.unsqueeze(1).expand(-1, B, -1)   # [T, I, D]
        text_q = text_q.reshape(B * B, 1, -1)                  # [T*I, 1, D]
        img_kv = img_local.unsqueeze(0).expand(B, -1, -1, -1)  # [T, I, L, D]
        img_kv = img_kv.reshape(B * B, img_local.size(1), -1)  # [T*I, L, D]

        sr_t2i = self.decoder(tgt=text_q, memory=img_kv)        # [T*I, 1, D]
        sr_t2i = self.decoder_norm(sr_t2i.squeeze(1))           # [T*I, D]
        sim_t2i = self.mlp_head(sr_t2i).view(B, B)             # [T, I]

        # ---- image-to-text (i2t): image global as Q, text local as K/V ---- #
        img_q = img_global.unsqueeze(1).expand(-1, B, -1)       # [I, T, D]
        img_q = img_q.reshape(B * B, 1, -1)                     # [I*T, 1, D]
        txt_kv = text_local.unsqueeze(0).expand(B, -1, -1, -1)  # [I, T, M, D]
        txt_kv = txt_kv.reshape(B * B, text_local.size(1), -1)  # [I*T, M, D]

        sr_i2t = self.decoder(tgt=img_q, memory=txt_kv)         # [I*T, 1, D]
        sr_i2t = self.decoder_norm(sr_i2t.squeeze(1))           # [I*T, D]
        sim_i2t = self.mlp_head(sr_i2t).view(B, B)             # [I, T]

        return sim_t2i, sim_i2t
