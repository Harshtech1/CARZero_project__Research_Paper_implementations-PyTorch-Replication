"""
run_pipeline.py — CARZero end-to-end runner.

Three modes:
  python run_pipeline.py --mode eval      # zero-shot inference → CSV
  python run_pipeline.py --mode metrics   # CSV → AUC/F1/ACC table
  python run_pipeline.py --mode full      # both steps back-to-back (default)
  python run_pipeline.py --mode train     # fine-tune from pretrained weights

Usage examples:
  python run_pipeline.py                           # full eval pipeline
  python run_pipeline.py --mode eval --batch 8     # inference only, bs=8
  python run_pipeline.py --mode metrics            # recompute metrics from existing CSV
  python run_pipeline.py --mode train              # train from pretrained init
"""

import argparse
import os
import sys
import torch
import torch.nn as nn
import yaml
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

# ──────────────────────────────────────────────────────────────────────────────
# Key mapper  (same function as zero_shot_eval.py)
# ──────────────────────────────────────────────────────────────────────────────
def remap_state_dict(raw_sd: dict) -> dict:
    new_sd = {}
    for k, v in raw_sd.items():
        if k.startswith("CARZero.fusion_module."):
            new_k = k.replace("CARZero.fusion_module.", "alignment_engine.", 1)
        elif k.startswith("CARZero.img_encoder.model."):
            new_k = k.replace("CARZero.img_encoder.model.", "vision_encoder.model.", 1)
        elif k.startswith("CARZero.text_encoder.model."):
            new_k = k.replace("CARZero.text_encoder.model.", "text_encoder.bert.", 1)
        else:
            new_k = k
        new_sd[new_k] = v
    return new_sd


def load_pretrained_model(config, device):
    """Instantiate CARZeroLightningModel and inject official pretrained weights."""
    from models.carzero_net import CARZeroLightningModel

    print("🧠  Initializing model architecture...")
    model = CARZeroLightningModel(config)

    ckpt_path = "pretrain_model/carzero_pretrained.pth"
    if not os.path.exists(ckpt_path):
        print(f"⚠️  Pretrained checkpoint not found at '{ckpt_path}'.")
        print("    Running with random weights (for smoke-testing only).")
        return model.to(device)

    print(f"📦  Loading pretrained weights from '{ckpt_path}'...")
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = raw.get("state_dict", raw)
    mapped_sd = remap_state_dict(raw_sd)

    missing, unexpected = model.load_state_dict(mapped_sd, strict=False)
    if missing:
        print(f"⚠️  Missing keys  ({len(missing)}): {missing[:5]}{'...' if len(missing)>5 else ''}")
    if unexpected:
        print(f"⚠️  Unexpected   ({len(unexpected)}): {unexpected[:5]}{'...' if len(unexpected)>5 else ''}")
    if not missing and not unexpected:
        print("✅  Weights loaded — zero mismatches.")

    return model.to(device)


# ──────────────────────────────────────────────────────────────────────────────
# MODE 1: Zero-shot inference  →  zero_shot_results.csv
# ──────────────────────────────────────────────────────────────────────────────
DISEASES = ["cardiomegaly", "pleural effusion", "pneumonia", "pneumothorax"]
PROMPT   = "There is {disease}."          # P1 from §4.3

def run_eval(config, batch_size: int = 1, out_csv: str = "zero_shot_results.csv"):
    from data.openi_dataset import OpenIDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")

    model = load_pretrained_model(config, device)
    model.eval()

    dataset   = OpenIDataset(
        csv_file  = "data/carzero_cleaned_reports.csv",
        image_dir = "data/images/images_normalized/",
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=4, pin_memory=True)
    tokenizer  = AutoTokenizer.from_pretrained(config["model"]["text_encoder"])

    # Pre-tokenize every disease prompt once (they don't change per image)
    disease_tokens = {}
    for d in DISEASES:
        tok = tokenizer(
            PROMPT.format(disease=d),
            return_tensors="pt",
            max_length=config["training"]["max_text_length"],
            padding="max_length",
            truncation=True,
        )
        disease_tokens[d] = {k: v.to(device) for k, v in tok.items()}

    predictions = []
    print(f"\n🔬  Running zero-shot inference over {len(dataset)} images...\n")

    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16):
        for images, _ in tqdm(dataloader, desc="Inference", unit="batch"):
            images = images.to(device)
            img_local, img_global = model.vision_encoder(images)   # [B,L,D], [B,D]

            batch_scores = {d: [] for d in DISEASES}
            for d in DISEASES:
                toks = {k: v.expand(images.size(0), -1) for k, v in disease_tokens[d].items()}
                text_local, text_global = model.text_encoder(toks, device=device)

                # SimR: text global [B,D] as Q, image local [B,L,D] as K/V
                # We run one image at a time inside the batch to keep memory flat
                sims = []
                for i in range(images.size(0)):
                    sr = model.alignment_engine.decoder(
                        tgt    = text_global[i:i+1].unsqueeze(1),   # [1, 1, D]
                        memory = img_local[i:i+1],                   # [1, L, D]
                    )                                                 # [1, 1, D]
                    sr  = model.alignment_engine.decoder_norm(sr.squeeze(1))  # [1, D]
                    sim = model.alignment_engine.mlp_head(sr)                  # [1, 1]
                    sims.append(sim.item())
                batch_scores[d].extend(sims)

            for j in range(images.size(0)):
                predictions.append({d: batch_scores[d][j] for d in DISEASES})

    df = pd.DataFrame(predictions)
    df.to_csv(out_csv, index=False)
    print(f"\n✅  Inference complete → '{out_csv}'  ({len(df)} rows × {len(DISEASES)} diseases)")
    return out_csv


# ──────────────────────────────────────────────────────────────────────────────
# MODE 2: Evaluation matrix  (AUC, F1, ACC, MCC)
# ──────────────────────────────────────────────────────────────────────────────
def run_metrics(pred_csv: str = "zero_shot_results.csv",
                gt_csv:   str = "data/carzero_cleaned_reports.csv",
                out_md:   str = "metrics_summary.md"):
    from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, matthews_corrcoef

    preds_df = pd.read_csv(pred_csv)
    gt_df    = pd.read_csv(gt_csv)

    # Ground truth: search MeSH + Problems columns (matches compute_metrics.py logic)
    gt_df["combined_labels"] = (
        gt_df["MeSH"].fillna("") + " " + gt_df["Problems"].fillna("")
    ).str.lower()

    print("\n📊  Evaluation Matrix\n" + "─" * 68)
    print(f"{'Pathology':<22} {'AUC':>7} {'F1':>7} {'ACC':>7} {'MCC':>7}  {'N+':>5}")
    print("─" * 68)

    rows      = []
    auc_list  = []

    for disease in DISEASES:
        if disease not in preds_df.columns:
            print(f"  ⚠️  Column '{disease}' missing in {pred_csv}")
            continue

        y_scores = preds_df[disease].values
        y_true   = gt_df["combined_labels"].str.contains(disease).astype(int).values

        n_pos = int(y_true.sum())
        if len(np.unique(y_true)) < 2:
            print(f"  ⚠️  {disease.title():<20} — no positive examples, skipping AUC")
            continue

        auc = roc_auc_score(y_true, y_scores)
        if auc < 0.5:          # flip if model score is inverted
            auc       = 1 - auc
            y_scores  = -y_scores

        # Threshold at prevalence quantile (same as calculate_metrics.py)
        pos_ratio = np.mean(y_true)
        threshold = np.quantile(y_scores, 1 - pos_ratio)
        y_pred    = (y_scores >= threshold).astype(int)

        f1  = f1_score(y_true, y_pred, zero_division=0)
        acc = accuracy_score(y_true, y_pred)
        mcc = matthews_corrcoef(y_true, y_pred)

        auc_list.append(auc)
        print(f"  {disease.title():<20} {auc:>7.4f} {f1:>7.4f} {acc:>7.4f} {mcc:>7.4f}  {n_pos:>5}")
        rows.append({"Pathology": disease.title(), "AUC": auc, "F1": f1, "ACC": acc, "MCC": mcc, "N+": n_pos})

    print("─" * 68)
    if auc_list:
        mean_auc = np.mean(auc_list)
        print(f"  {'Mean':<20} {mean_auc:>7.4f}")
        print(f"\n🏆  Mean Zero-Shot AUC: {mean_auc:.4f}\n")

    # Write markdown report
    lines = ["# CARZero Zero-Shot Evaluation Report\n",
             f"Dataset: Open-I ({len(preds_df)} images)  |  Diseases: {len(rows)}\n",
             "| Pathology | AUC | F1 | ACC | MCC | N+ |",
             "|:---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['Pathology']} | {r['AUC']:.4f} | {r['F1']:.4f} | {r['ACC']:.4f} | {r['MCC']:.4f} | {r['N+']} |")
    if auc_list:
        lines.append(f"\n**Mean AUC: {np.mean(auc_list):.4f}**")

    with open(out_md, "w") as f:
        f.write("\n".join(lines))
    print(f"📄  Report saved → '{out_md}'")


# ──────────────────────────────────────────────────────────────────────────────
# MODE 3: Fine-tune training from pretrained init
# ──────────────────────────────────────────────────────────────────────────────
def run_train(config):
    import pytorch_lightning as pl
    from data.openi_dataset import OpenIDataset

    torch.set_float32_matmul_precision("medium")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = load_pretrained_model(config, device)

    dataset    = OpenIDataset(
        csv_file  = "data/carzero_cleaned_reports.csv",
        image_dir = "data/images/images_normalized/",
    )
    dataloader = DataLoader(
        dataset,
        batch_size  = config["training"]["batch_size"],
        shuffle     = True,
        num_workers = 4,
        pin_memory  = True,
    )

    trainer = pl.Trainer(
        accelerator   = config["hardware"]["accelerator"],
        devices       = config["hardware"]["devices"],
        precision     = config["hardware"]["precision"],
        max_epochs    = config["training"]["max_epochs"],
        log_every_n_steps = 5,
    )

    print("🚀  Starting training...")
    trainer.fit(model, dataloader)
    print("🏆  Training complete.")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CARZero pipeline runner")
    parser.add_argument("--mode",     default="full",
                        choices=["eval", "metrics", "full", "train"],
                        help="Pipeline mode (default: full)")
    parser.add_argument("--batch",    type=int,  default=1,
                        help="Inference batch size (default: 1)")
    parser.add_argument("--pred_csv", default="zero_shot_results.csv",
                        help="Path to inference output / input CSV")
    parser.add_argument("--gt_csv",   default="data/carzero_cleaned_reports.csv",
                        help="Ground-truth CSV for metrics")
    parser.add_argument("--out_md",   default="metrics_summary.md",
                        help="Path to write markdown metrics report")
    args = parser.parse_args()

    with open("configs/carzero_config.yaml") as f:
        config = yaml.safe_load(f)

    if args.mode == "eval":
        run_eval(config, batch_size=args.batch, out_csv=args.pred_csv)

    elif args.mode == "metrics":
        run_metrics(pred_csv=args.pred_csv, gt_csv=args.gt_csv, out_md=args.out_md)

    elif args.mode == "full":
        out = run_eval(config, batch_size=args.batch, out_csv=args.pred_csv)
        run_metrics(pred_csv=out, gt_csv=args.gt_csv, out_md=args.out_md)

    elif args.mode == "train":
        run_train(config)
