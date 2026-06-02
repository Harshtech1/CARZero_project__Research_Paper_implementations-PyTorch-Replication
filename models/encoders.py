import torch
import torch.nn as nn
import timm
from transformers import AutoModel

class VisionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        print("👁️ Initializing timm ViT-Base-16 Image Encoder...")
        # num_classes=0 perfectly strips the classification head for contrastive learning
        self.model = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=0)

    def forward(self, images):
        # forward_features extracts the exact raw sequence needed for CARZero
        x = self.model.forward_features(images)
        global_features = x[:, 0]
        local_features = x[:, 1:]
        return local_features, global_features

class TextEncoder(nn.Module):
    def __init__(self, model_name="Laihaoran/BioClinicalMPBERT"):
        super().__init__()
        print(f"📚 Initializing {model_name} Text Encoder...")
        self.bert = AutoModel.from_pretrained(model_name)

    def forward(self, tokens, device):
        input_ids = tokens["input_ids"].to(device)
        attention_mask = tokens["attention_mask"].to(device)
        
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        local_features = outputs.last_hidden_state  
        global_features = outputs.pooler_output    
         
        return local_features, global_features
