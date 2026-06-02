"""
zero_shot_eval.py — CARZero zero-shot classification inference.

FIX 1 (KEPT)  — Bypass Lightning .ckpt; instantiate from config so ViT weights
                actually load into the timm backbone instead of being silently
                dropped due to torchvision/timm key mismatch.
FIX 2 (REVERTED) — Keep ImageNet normalization. The timm ViT was pretrained with
                   ImageNet stats; the CARZero checkpoint inherits that default.
FIX 3 (FIXED) — Prompt ensemble uses AVERAGING only (no subtraction). Subtracting
                the negative prompt inverted scores for some diseases.
FIX 4 (KEPT)  — Improved ground truth extraction in compute_metrics.py.
"""

import yaml
import torch
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision import transforms
from models.carzero_net import CARZeroLightningModel
from data.openi_dataset import OpenIDataset
from transformers import AutoTokenizer


def remap_state_dict(raw_sd: dict) -> dict:
    """Map official CARZero checkpoint keys → Lightning model attribute names."""
    new_sd = {}
    for k, v in raw_sd.items():
       if k.startswith("CARZero.fusion_module."):
            new_k = k.replace("CARZero.fusion_module.", "alignment_engine.", 1)
        elif k.startswith("CARZero.img_encoder.model."):
            new_k = k.replace("CARZero.img_encoder.model.", "vision_encoder.model.", 1)
        elif k.startswith("CARZero.text_encoder.model."):
            new_k = k.replace("CARZero.text_encoder.model.", "text_encoder.bert.", 1)
        else:
            continue  # drop non-model keys
        new_sd[new_k] = v
    return new_sd


def run_evaluation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")

    # ── FIX 1: Fresh model from config — official ViT weights load correctly ─
    with open("configs/carzero_config.yaml") as f:
        config = yaml.safe_load(f)
    model = CARZeroLightningModel(config)
    print("✅ Fresh model skeleton instantiated (timm ViT).")

    # Load official pretrained weights
    checkpoint = torch.load(
        "pretrain_model/carzero_pretrained.pth",
        map_location="cpu",
        weights_only=False,
    )
    raw_sd = checkpoint.get("state_dict", checkpoint)
    mapped_sd = remap_state_dict(raw_sd)
    missing, unexpected = model.load_state_dict(mapped_sd, strict=False)

    if missing:
        print(f"⚠️  Missing keys ({len(missing)}): {missing[:5]}...")
    if unexpected:
        print(f"⚠️  Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")
    if not missing and not unexpected:
        print("✅ State dict loaded with ZERO mismatches.")

    model.to(device).eval()

    # ── Image transform: ImageNet normalization (timm ViT default) ───────────
    # The official timm ViT uses ImageNet stats. The CARZero checkpoint inherits
    # this. Confirmed: switching to [0.5,0.5,0.5] HURTS performance.
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    dataset = OpenIDataset(
        csv_file="data/carzero_cleaned_reports.csv",
        image_dir="data/images/images_normalized/",
        transform=eval_transform,
    )
    dataloader = DataLoader(dataset, batch_size=1, num_workers=2, pin_memory=True)
    tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-v1.1")

    DISEASES = ["cardiomegaly", "pleural effusion", "pneumonia", "pneumothorax"]

    # ── FIX 3: Prompt ensemble — AVERAGE only, no subtraction ────────────────
    # Subtracting the negative prompt ("No {disease}") inverted scores for
    # cardiomegaly and pneumonia, pushing AUROC below 0.5. Instead, we average
    # multiple positive-evidence phrasings for a more robust semantic alignment.
    TEMPLATES = [
        "There is {disease}.",
        "The patient has {disease}.",
        "Findings suggest {disease}.",
        "There is a finding of {disease} in the chest radiograph.",
    ]

    # ── Pre-encode all text prompts once ─────────────────────────────────────
    print(f"\n🔤 Pre-encoding {len(DISEASES) * len(TEMPLATES)} prompt embeddings...")
    text_cache = {}
    with torch.no_grad():
        for disease in DISEASES:
            for i, tmpl in enumerate(TEMPLATES):
                tokens = tokenizer(
                    tmpl.format(disease=disease),
                    return_tensors="pt",
                    max_length=97, truncation=True, padding="max_length",
                ).to(device)
                _, tg = model.text_encoder(tokens, device=device)
                text_cache[(disease, i)] = tg  # [1, D]

    print(f"✅ {len(text_cache)} prompt embeddings cached.")
    print(f"📊 Evaluating {len(DISEASES)} pathologies × {len(dataset)} images\n")

    # ── Zero-shot inference ──────────────────────────────────────────────────
    predictions = []
    with torch.no_grad():
        for images, _ in tqdm(dataloader, desc="Zero-shot inference"):
            images = images.to(device)
            img_local, img_global = model.vision_encoder(images)
            scores = {}

            for disease in DISEASES:
                # Average SimR score across all positive templates
                total = 0.0
                for i in range(len(TEMPLATES)):
                    tg = text_cache[(disease, i)]
                    sr = model.alignment_engine.decoder(
                        tgt=tg.unsqueeze(1), memory=img_local,
                    )
                    sr = model.alignment_engine.decoder_norm(sr.squeeze(1))
                    sim = model.alignment_engine.mlp_head(sr)
                    total += sim.item()

                scores[disease] = total / len(TEMPLATES)

            predictions.append(scores)

    pd.DataFrame(predictions).to_csv("zero_shot_results.csv", index=False)
    print("\n🏆 Inference complete — results saved to zero_shot_results.csv")


if __name__ == "__main__":
    run_evaluation()
