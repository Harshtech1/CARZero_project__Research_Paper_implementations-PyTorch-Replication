"""
generate_visualizations.py — Publication-quality plots for CARZero evaluation.
Generates: ROC curves, confusion matrices, score distributions, architecture
diagram, and performance comparison chart.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, f1_score
import seaborn as sns

OUT_DIR = "visualizations"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 12,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.dpi': 150, 'savefig.bbox': 'tight',
})
COLORS = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0']

DISEASE_SYNONYMS = {
    "cardiomegaly": ["cardiomegaly", "cardiac enlargement", "enlarged heart",
                     "cardiomegaly/borderline"],
    "pleural effusion": ["pleural effusion", "effusion", "pleural fluid"],
    "pneumonia": ["pneumonia", "pneumonitis", "consolidation",
                  "pneumonia/bacterial", "pneumonia/viral"],
    "pneumothorax": ["pneumothorax"],
}
DISEASES = ["cardiomegaly", "pleural effusion", "pneumonia", "pneumothorax"]

def has_disease(text, disease):
    t = str(text).lower()
    return int(any(s in t for s in DISEASE_SYNONYMS[disease]))

def load_data():
    preds = pd.read_csv("zero_shot_results.csv")
    gt = pd.read_csv("data/carzero_cleaned_reports.csv")
    labels = {}
    for d in DISEASES:
        labels[d] = gt["Problems"].apply(lambda x: has_disease(x, d)).values
    return preds, labels


# ═══════════════════════════════════════════════════════════════════════════
# PLOT 1: ROC Curves (all diseases on one figure)
# ═══════════════════════════════════════════════════════════════════════════
def plot_roc_curves(preds, labels):
    fig, ax = plt.subplots(figsize=(8, 7))
    for i, d in enumerate(DISEASES):
        fpr, tpr, _ = roc_curve(labels[d], preds[d].values)
        auc = roc_auc_score(labels[d], preds[d].values)
        ax.plot(fpr, tpr, color=COLORS[i], lw=2.5,
                label=f'{d.title()} (AUROC = {auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.4, label='Random (0.5)')
    ax.set_xlabel('False Positive Rate', fontsize=13)
    ax.set_ylabel('True Positive Rate', fontsize=13)
    ax.set_title('CARZero Zero-Shot ROC Curves — Open-I Dataset', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11, framealpha=0.9)
    ax.set_xlim([-0.01, 1.01]); ax.set_ylim([-0.01, 1.01])
    ax.grid(True, alpha=0.2)
    fig.savefig(f"{OUT_DIR}/01_roc_curves.png"); plt.close(fig)
    print("✅ 01_roc_curves.png")


# ═══════════════════════════════════════════════════════════════════════════
# PLOT 2: Confusion Matrices (2x2 grid)
# ═══════════════════════════════════════════════════════════════════════════
def plot_confusion_matrices(preds, labels):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for i, (d, ax) in enumerate(zip(DISEASES, axes.flat)):
        y_true = labels[d]
        y_scores = preds[d].values
        # Best threshold via Youden's J
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        j = tpr - fpr
        best_t = thresholds[np.argmax(j)]
        y_pred = (y_scores >= best_t).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Negative', 'Positive'],
                    yticklabels=['Negative', 'Positive'],
                    annot_kws={'size': 14})
        f1 = f1_score(y_true, y_pred, zero_division=0)
        ax.set_title(f'{d.title()}\n(F1={f1:.3f}, thresh={best_t:.2f})',
                     fontsize=12, fontweight='bold')
        ax.set_ylabel('True Label'); ax.set_xlabel('Predicted Label')
    fig.suptitle('Confusion Matrices at Optimal Threshold (Youden\'s J)',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/02_confusion_matrices.png"); plt.close(fig)
    print("✅ 02_confusion_matrices.png")


# ═══════════════════════════════════════════════════════════════════════════
# PLOT 3: Score Distributions (positive vs negative)
# ═══════════════════════════════════════════════════════════════════════════
def plot_score_distributions(preds, labels):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for i, (d, ax) in enumerate(zip(DISEASES, axes.flat)):
        y_true = labels[d]
        scores = preds[d].values
        neg_scores = scores[y_true == 0]
        pos_scores = scores[y_true == 1]
        ax.hist(neg_scores, bins=50, alpha=0.6, color='#90CAF9', label=f'Negative (n={len(neg_scores)})', density=True)
        ax.hist(pos_scores, bins=50, alpha=0.7, color='#EF5350', label=f'Positive (n={len(pos_scores)})', density=True)
        ax.set_title(f'{d.title()}', fontsize=13, fontweight='bold')
        ax.set_xlabel('Similarity Score'); ax.set_ylabel('Density')
        ax.legend(fontsize=10); ax.grid(True, alpha=0.15)
    fig.suptitle('Score Distribution: Positive vs Negative Cases', fontsize=14, fontweight='bold')
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/03_score_distributions.png"); plt.close(fig)
    print("✅ 03_score_distributions.png")


# ═══════════════════════════════════════════════════════════════════════════
# PLOT 4: Performance Comparison (Ours vs Paper)
# ═══════════════════════════════════════════════════════════════════════════
def plot_performance_comparison(preds, labels):
    paper_auroc = [0.8730, 0.8560, 0.7210, 0.8920]
    our_auroc = [roc_auc_score(labels[d], preds[d].values) for d in DISEASES]
    x = np.arange(len(DISEASES))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - w/2, our_auroc, w, label='Our Implementation', color='#42A5F5', edgecolor='white')
    bars2 = ax.bar(x + w/2, paper_auroc, w, label='Paper (Reported)', color='#66BB6A', edgecolor='white')
    for bar, val in zip(bars1, our_auroc):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008, f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    for bar, val in zip(bars2, paper_auroc):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008, f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([d.title() for d in DISEASES], fontsize=11)
    ax.set_ylabel('AUROC', fontsize=13); ax.set_ylim(0, 1.05)
    ax.set_title('Zero-Shot AUROC: Our Implementation vs. Paper', fontsize=14, fontweight='bold')
    ax.legend(fontsize=12); ax.grid(True, axis='y', alpha=0.2)
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/04_performance_comparison.png"); plt.close(fig)
    print("✅ 04_performance_comparison.png")


# ═══════════════════════════════════════════════════════════════════════════
# PLOT 5: Architecture Diagram (Forward & Backward Path)
# ═══════════════════════════════════════════════════════════════════════════
def plot_architecture():
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 16); ax.set_ylim(0, 10)
    ax.axis('off')
    ax.set_title('CARZero Architecture — Forward & Backward Path', fontsize=16, fontweight='bold', pad=20)

    def draw_box(ax, x, y, w, h, text, color, fontsize=9):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                             facecolor=color, edgecolor='#333', lw=1.5, alpha=0.85)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                fontsize=fontsize, fontweight='bold', wrap=True)

    def draw_arrow(ax, x1, y1, x2, y2, color='#333', style='->', lw=1.5):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle=style, color=color, lw=lw))

    # ── Input Layer ──
    draw_box(ax, 0.5, 7.5, 2.5, 1.2, 'Chest X-Ray\n(224×224×3)', '#BBDEFB')
    draw_box(ax, 0.5, 1.5, 2.5, 1.2, 'Clinical Text\n"There is {d}."', '#C8E6C9')

    # ── Encoders ──
    draw_box(ax, 4, 7.5, 3, 1.2, 'Vision Encoder\n(ViT-B/16, timm)', '#90CAF9')
    draw_box(ax, 4, 1.5, 3, 1.2, 'Text Encoder\n(BioBERT)', '#A5D6A7')

    # ── Features ──
    draw_box(ax, 8, 8.2, 2.2, 0.6, 'img_global\n[B, 768]', '#E3F2FD', fontsize=8)
    draw_box(ax, 8, 7.2, 2.2, 0.6, 'img_local\n[B, 196, 768]', '#E3F2FD', fontsize=8)
    draw_box(ax, 8, 2.2, 2.2, 0.6, 'txt_global\n[B, 768]', '#E8F5E9', fontsize=8)
    draw_box(ax, 8, 1.2, 2.2, 0.6, 'txt_local\n[B, M, 768]', '#E8F5E9', fontsize=8)

    # ── SimR Module ──
    draw_box(ax, 11, 4, 3.5, 3.5, '', '#FFF3E0')
    ax.text(12.75, 7.2, 'SimR Alignment Engine', ha='center', fontsize=11, fontweight='bold', color='#E65100')
    draw_box(ax, 11.3, 5.8, 2.9, 0.8, 'TransformerDecoder\n(4 layers, 8 heads)', '#FFE0B2', fontsize=8)
    draw_box(ax, 11.3, 4.7, 2.9, 0.7, 'decoder_norm\n(LayerNorm)', '#FFE0B2', fontsize=8)
    draw_box(ax, 11.3, 4.0, 2.9, 0.5, 'MLP Head → logit', '#FFE0B2', fontsize=8)

    # ── Output ──
    draw_box(ax, 12, 1.5, 2.5, 1.2, 'Similarity\nScore', '#FFCDD2')

    # ── Forward arrows (blue) ──
    draw_arrow(ax, 3, 8.1, 4, 8.1, '#1565C0')
    draw_arrow(ax, 3, 2.1, 4, 2.1, '#2E7D32')
    draw_arrow(ax, 7, 8.1, 8, 8.5, '#1565C0')
    draw_arrow(ax, 7, 7.8, 8, 7.5, '#1565C0')
    draw_arrow(ax, 7, 2.4, 8, 2.5, '#2E7D32')
    draw_arrow(ax, 7, 1.8, 8, 1.5, '#2E7D32')
    # text_global → decoder (Q)
    draw_arrow(ax, 10.2, 2.5, 11.3, 5.8, '#2E7D32')
    # img_local → decoder (K/V)
    draw_arrow(ax, 10.2, 7.5, 11.3, 6.6, '#1565C0')
    # decoder → norm → mlp → output
    draw_arrow(ax, 12.75, 4.0, 13.25, 2.7, '#E65100')

    # ── Backward path (red dashed) ──
    ax.annotate('', xy=(4, 7.7), xytext=(11, 4.5),
                arrowprops=dict(arrowstyle='->', color='#C62828', lw=1.5, linestyle='dashed'))
    ax.annotate('', xy=(4, 1.7), xytext=(11, 4.2),
                arrowprops=dict(arrowstyle='->', color='#C62828', lw=1.5, linestyle='dashed'))

    # ── Legend ──
    fwd = mpatches.Patch(color='#1565C0', label='Forward Path')
    bwd = mpatches.Patch(color='#C62828', label='Backward Path (Gradients)')
    loss = mpatches.Patch(color='#E65100', label='SimR Alignment')
    ax.legend(handles=[fwd, bwd, loss], loc='lower left', fontsize=11, framealpha=0.9)

    # ── Loss annotation ──
    ax.text(13.25, 0.8, 'InfoNCE Loss\nL = L_t2i + L_i2t', ha='center',
            fontsize=10, fontstyle='italic', color='#C62828',
            bbox=dict(boxstyle='round', facecolor='#FFEBEE', alpha=0.8))

    fig.savefig(f"{OUT_DIR}/05_architecture_diagram.png"); plt.close(fig)
    print("✅ 05_architecture_diagram.png")


# ═══════════════════════════════════════════════════════════════════════════
# PLOT 6: Metrics Summary Table
# ═══════════════════════════════════════════════════════════════════════════
def plot_metrics_table(preds, labels):
    paper = [0.8730, 0.8560, 0.7210, 0.8920]
    rows = []
    for i, d in enumerate(DISEASES):
        y_true = labels[d]
        y_scores = preds[d].values
        auc = roc_auc_score(y_true, y_scores)
        fpr, tpr, thresh = roc_curve(y_true, y_scores)
        best_t = thresh[np.argmax(tpr - fpr)]
        y_pred = (y_scores >= best_t).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        n_pos = int(y_true.sum())
        rows.append([d.title(), f'{auc:.4f}', f'{paper[i]:.4f}',
                     f'{auc - paper[i]:+.4f}', f'{f1:.4f}',
                     f'{n_pos}', f'{len(y_true)}'])

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.axis('off')
    cols = ['Pathology', 'Our AUROC', 'Paper AUROC', 'Gap', 'F1-Score', 'Positives', 'Total']
    table = ax.table(cellText=rows, colLabels=cols, loc='center', cellLoc='center')
    table.auto_set_font_size(False); table.set_fontsize(11)
    table.scale(1, 1.8)
    # Style header
    for j in range(len(cols)):
        table[0, j].set_facecolor('#1565C0')
        table[0, j].set_text_props(color='white', fontweight='bold')
    # Alternate row colors
    for i in range(len(rows)):
        color = '#E3F2FD' if i % 2 == 0 else 'white'
        for j in range(len(cols)):
            table[i+1, j].set_facecolor(color)
    fig.suptitle('CARZero Zero-Shot Classification — Full Metrics Summary',
                 fontsize=14, fontweight='bold', y=0.95)
    fig.savefig(f"{OUT_DIR}/06_metrics_summary.png"); plt.close(fig)
    print("✅ 06_metrics_summary.png")


# ═══════════════════════════════════════════════════════════════════════════
# PLOT 7: Per-Disease AUROC Radar Chart
# ═══════════════════════════════════════════════════════════════════════════
def plot_radar(preds, labels):
    our = [roc_auc_score(labels[d], preds[d].values) for d in DISEASES]
    paper = [0.8730, 0.8560, 0.7210, 0.8920]
    cats = [d.title() for d in DISEASES]
    N = len(cats)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    our += our[:1]; paper += paper[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.plot(angles, our, 'o-', lw=2.5, color='#2196F3', label='Ours')
    ax.fill(angles, our, alpha=0.15, color='#2196F3')
    ax.plot(angles, paper, 's-', lw=2.5, color='#4CAF50', label='Paper')
    ax.fill(angles, paper, alpha=0.15, color='#4CAF50')
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(cats, fontsize=11)
    ax.set_ylim(0, 1); ax.set_title('AUROC Radar — Ours vs Paper', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='lower right', fontsize=12)
    fig.savefig(f"{OUT_DIR}/07_radar_chart.png"); plt.close(fig)
    print("✅ 07_radar_chart.png")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("🎨 Generating CARZero Visualization Suite...\n")
    preds, labels = load_data()

    plot_roc_curves(preds, labels)
    plot_confusion_matrices(preds, labels)
    plot_score_distributions(preds, labels)
    plot_performance_comparison(preds, labels)
    plot_architecture()
    plot_metrics_table(preds, labels)
    plot_radar(preds, labels)

    print(f"\n🏆 All 7 visualizations saved to '{OUT_DIR}/'")
