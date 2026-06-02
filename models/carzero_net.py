import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from models.encoders import VisionEncoder, TextEncoder
from models.cross_attention import CARZeroAlignment


class CARZeroLightningModel(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters()
        self.config = config
        self.lr = config['training']['learning_rate']

        self.vision_encoder = VisionEncoder()

        self.text_encoder = TextEncoder(
            model_name=config['model']['text_encoder']
        )

        self.alignment_engine = CARZeroAlignment(
            embed_dim=config['model']['feature_dim'],
            num_heads=config['model']['num_attention_heads'],
            dropout=config['model']['dropout_rate'],
        )
        # NOTE: logit_scale now lives inside alignment_engine (matching the
        # official checkpoint key: CARZero.fusion_module.logit_scale).
        # Do NOT define a separate self.logit_scale here.

    def training_step(self, batch, batch_idx):
        images, tokens = batch

        # Phase 1: Feature Extraction
        img_local, img_global = self.vision_encoder(images)
        text_local, text_global = self.text_encoder(tokens, device=self.device)

        # Phase 2: Cross-Attention Alignment → SimR → similarity matrices [B,B]
        sim_t2i, sim_i2t = self.alignment_engine(
            img_global=img_global,
            img_local=img_local,
            text_global=text_global,
            text_local=text_local,
        )

        # Phase 3: InfoNCE Loss (Eq. 7 & 8 from paper)
        logit_scale = self.alignment_engine.logit_scale.exp()
        logits_t2i = sim_t2i * logit_scale  # [T, I]
        logits_i2t = sim_i2t * logit_scale  # [I, T]

        labels = torch.arange(logits_t2i.size(0), device=self.device)

        loss_t2i = F.cross_entropy(logits_t2i, labels)
        loss_i2t = F.cross_entropy(logits_i2t, labels)

        total_loss = loss_t2i + loss_i2t

        self.log("train_loss", total_loss, prog_bar=True, sync_dist=True)
        return total_loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=0.01)
        return optimizer