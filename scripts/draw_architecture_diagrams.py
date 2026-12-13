"""Phase 8 (High-Legibility 8-10pt Printed Scale): Draw crisp, unclipped Figure 1 and Figure 2."""
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image
import numpy as np

ARCHIVE_ROOT = Path(r"D:\College\Research paper (Y-)\CASTING\ml model\archive\casting_data\casting_data")
FIG_DIR = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12\figures")


def draw_box(ax, x, y, w, h, text, fc="#eef4fb", ec="#1f4e79", lw=1.4,
             title_fs=11.8, body_fs=11.3, fontweight="normal", title=None, title_fc=None, linespacing=1.24):
    box = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.012",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(box)
    if title:
        th = min(0.056, h * 0.24)
        tbox = patches.FancyBboxPatch(
            (x, y + h - th), w, th, boxstyle="round,pad=0.005,rounding_size=0.012",
            facecolor=title_fc or ec, edgecolor=ec, linewidth=lw, zorder=3
        )
        ax.add_patch(tbox)
        ax.text(x + w / 2, y + h - th / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color="white", zorder=4)
        if text:
            ax.text(x + w / 2, y + (h - th) / 2, text, ha="center", va="center",
                    fontsize=body_fs, fontweight=fontweight, color="#1a202c", zorder=4, linespacing=linespacing)
    else:
        if text:
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                    fontsize=body_fs, fontweight=fontweight, color="#1a202c", zorder=4, linespacing=linespacing)


def draw_arrow(ax, x1, y1, x2, y2, color="#2d3748", lw=1.6):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color=color, lw=lw),
        zorder=5,
    )


def build_fig1(sample_def_img: Path, out_path: Path):
    # Canvas width 9.2 in inserted at 6.27 in -> 0.68x scale (11.8pt -> ~8.0pt printed, 13.5pt -> ~9.2pt)
    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(0.5, 0.972, "End-to-End Evaluation Framework & CNN–ViT Fusion Pipeline",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#1a202c")

    # Top tier (y = 0.465 .. 0.925)
    draw_box(ax, 0.010, 0.475, 0.165, 0.445, "", fc="#f8fafc", ec="#334155",
             title="1. Input Image", title_fc="#334155", title_fs=11.8)
    im = Image.open(sample_def_img).convert("RGB")
    im_box = OffsetImage(np.asarray(im), zoom=0.22)
    ab = AnnotationBbox(im_box, (0.0925, 0.72), frameon=True, bboxprops=dict(edgecolor="#64748b", lw=0.9))
    ax.add_artist(ab)
    ax.text(0.0925, 0.548, "300×300 JPEG\nPump Impeller\n(3-ch RGB)", ha="center", va="center",
            fontsize=11.4, color="#1e293b", linespacing=1.18)

    draw_box(ax, 0.198, 0.475, 0.212, 0.445,
             "Resize 224×224\nImageNet Norm\n\nTrain Augmentations:\nRot ±15°, HFlip 0.5,\nJitter 0.2, Blur k=3,\nRandomErase 0.1\n\nProtocols O, F, G",
             fc="#edf2f7", ec="#2b6cb0", title="2. Preprocessing", title_fc="#2b6cb0",
             title_fs=11.8, body_fs=11.4, linespacing=1.16)

    draw_box(ax, 0.433, 0.465, 0.344, 0.455,
             "ResNet-50 (conv1–layer3)\n→ 14×14×1024 (8.54M params)\n\n"
             "1×1 Bottleneck (1024→512)\n→ 196 Tokens (524.8k params)\n\n"
             "+ Learned PosEmb (1×196×512)\n(100,352 params, updated)\n\n"
             "4L ViT (8h, d=512; 12.61M)\nPool → MLP (512→256→2)",
             fc="#ebf8ff", ec="#1a365d", title="3. CNN–ViT Fusion (21.91M)", title_fc="#1a365d",
             title_fs=11.8, body_fs=11.4, linespacing=1.16)

    draw_box(ax, 0.800, 0.475, 0.190, 0.445,
             "Softmax Logits\n\nClass 1: Defective\nClass 0: OK\n\nFP32 | AdamW 1e-4\nCosine T_max=15\nPatience 5 (Val)",
             fc="#f0fff4", ec="#276749", title="4. Classification", title_fc="#276749",
             title_fs=11.8, body_fs=11.4, linespacing=1.18)

    # Bottom tier (y = 0.020 .. 0.380)
    draw_box(ax, 0.010, 0.020, 0.505, 0.360,
             "• Classical: SVM-HOG (γ='scale') & RF-HOG\n"
             "• CNNs: Custom 3L CNN, ResNet-18, VGG-16,\n  and EfficientNet-B0\n"
             "• Matched & ViT: ResNet-50 (L4/Full) | DeiT-S\n"
             "• Ablation: (A) L3+GAP → (B) +1×1 Proj →\n  (C) Full CNN–ViT + Learned PosEmb",
             fc="#fffaf0", ec="#9c4221", title="5. Controlled Suite (12 Models)", title_fc="#9c4221",
             title_fs=11.8, body_fs=11.3, linespacing=1.22)

    draw_box(ax, 0.535, 0.020, 0.220, 0.360,
             "Unsigned |∂ŷ/∂x|\nmax across RGB\n\nStratified (4 TP,\n4 TN, all FP/FN),\nall-715 class avg,\nAdebayo check",
             fc="#fff5f5", ec="#9b2c2c", title="6. Gradient Saliency", title_fc="#9b2c2c",
             title_fs=11.6, body_fs=11.4, linespacing=1.18)

    draw_box(ax, 0.775, 0.020, 0.215, 0.360,
             "5 Seeds (42–46)\nMean ± SD & t-CI\nExact McNemar\n\nRTX 3050 Latency\nRobustness & ECE\nHSS-IAD Dataset",
             fc="#faf5ff", ec="#553c9a", title="7. Statistical Audit", title_fc="#553c9a",
             title_fs=11.6, body_fs=11.4, linespacing=1.18)

    draw_arrow(ax, 0.178, 0.695, 0.195, 0.695)
    draw_arrow(ax, 0.413, 0.695, 0.430, 0.695)
    draw_arrow(ax, 0.780, 0.695, 0.797, 0.695)
    draw_arrow(ax, 0.360, 0.388, 0.500, 0.457)
    draw_arrow(ax, 0.855, 0.467, 0.690, 0.388)
    draw_arrow(ax, 0.910, 0.467, 0.890, 0.388)

    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_fig2(sample_def_img: Path, out_path: Path):
    # Clean 2-column multi-tier layout with strictly short lines (<34 chars in half-width boxes) so zero text touches borders
    fig, ax = plt.subplots(figsize=(8.8, 7.8))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(0.5, 0.976, "Detailed Architecture of the Corrected CNN–Vision Transformer Fusion Model",
            ha="center", va="center", fontsize=13.2, fontweight="bold", color="#1a202c")

    # Row 1 (y = 0.715 .. 0.945): Input + Stage 1 CNN Backbone
    draw_box(ax, 0.012, 0.715, 0.230, 0.230, "", fc="#f8fafc", ec="#334155",
             title="Input Tensor", title_fc="#334155", title_fs=11.6)
    im = Image.open(sample_def_img).convert("RGB")
    ab = AnnotationBbox(OffsetImage(np.asarray(im), zoom=0.20), (0.127, 0.828), frameon=True)
    ax.add_artist(ab)
    ax.text(0.127, 0.738, "224×224×3 RGB", ha="center", va="center",
            fontsize=11.2, color="#1e293b")

    draw_box(ax, 0.270, 0.715, 0.718, 0.230,
             "ImageNet-1K End-to-End (conv1 → layer3; 8,543,296 params)\n"
             "• conv1 + pool → 56×56×64   |   layer1 (3 blks) → 56×56×256\n"
             "• layer2 (4 blks) → 28×28×512   |   layer3 (6 blks) → 14×14×1024",
             fc="#ebf8ff", ec="#1a365d", title="Stage 1: ResNet-50 CNN Backbone", title_fc="#1a365d",
             title_fs=11.6, body_fs=11.2, linespacing=1.28)

    # Row 2 (y = 0.450 .. 0.670): Stage 2 + Stage 3 (wide 4.18 in boxes; <= 34 chars/line)
    draw_box(ax, 0.012, 0.450, 0.474, 0.220,
             "1×1 Conv: 1024→512 (524,800 params)\n"
             "Flatten → 196×512 spatial tokens\n"
             "+ Learned PosEmb (1, 196, 512)\n"
             "N(0, 0.02²); 100,352 in __init__",
             fc="#e6fffa", ec="#234e52", title="Stage 2: 1×1 Proj & PosEmb", title_fc="#234e52",
             title_fs=11.6, body_fs=11.2, linespacing=1.24)

    draw_box(ax, 0.514, 0.450, 0.474, 0.220,
             "4 × TransformerEncoderLayer\n"
             "MHSA (8 heads, d_model = 512)\n"
             "Add&Norm + FFN (512→2048→512)\n"
             "Output: 196×512 (12.61M params)",
             fc="#faf5ff", ec="#553c9a", title="Stage 3: 4-Layer ViT Encoder", title_fc="#553c9a",
             title_fs=11.6, body_fs=11.2, linespacing=1.24)

    # Row 3 (y = 0.205 .. 0.405): Stage 4 + Parameter Audit (<= 34 chars/line)
    draw_box(ax, 0.012, 0.205, 0.474, 0.200,
             "Mean Pool: 196×512 → 512-d vector\n"
             "MLP: 512→256 (ReLU, Drop 0.3)→2\n"
             "Head: 131,842 | Softmax (OK/Def)",
             fc="#f0fff4", ec="#276749", title="Stage 4: Pooling & Classifier", title_fc="#276749",
             title_fs=11.6, body_fs=11.2, linespacing=1.24)

    draw_box(ax, 0.514, 0.205, 0.474, 0.200,
             "Total = Trainable = Updated:\n"
             "21,909,826 params (184 tensors)\n"
             "CNN 8.54M | 1×1 0.52M | PE 0.10M\n"
             "4L ViT 12.61M | MLP Head 0.13M",
             fc="#fffaf0", ec="#9c4221", title="Verified Parameter Audit", title_fc="#9c4221",
             title_fs=11.6, body_fs=11.0, linespacing=1.18)

    # Row 4 (y = 0.015 .. 0.165): Training Config Banner
    draw_box(ax, 0.012, 0.015, 0.976, 0.150,
             "PyTorch 2.11.0 (CUDA 12.8), RTX 3050 (4 GB), FP32 | AdamW lr=1e-4, wd=1e-5\n"
             "Cosine T_max=15, Patience 5 | Batch 32 (16×2 accum) | 5 Seeds | Prot. O, F, G, HSS-IAD",
             fc="#f8fafc", ec="#475569", title="Optimization & Evaluation Setup", title_fc="#475569",
             title_fs=11.6, body_fs=11.0, linespacing=1.24)

    # Orthogonal clean flow arrows
    draw_arrow(ax, 0.246, 0.830, 0.266, 0.830)  # Input -> Stage 1
    ax.annotate(
        "", xy=(0.248, 0.675), xytext=(0.625, 0.711),
        arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color="#2d3748", lw=1.6,
                        connectionstyle="angle,angleA=-90,angleB=0,rad=6"),
        zorder=5,
    )
    draw_arrow(ax, 0.490, 0.560, 0.510, 0.560)  # Stage 2 -> Stage 3
    ax.annotate(
        "", xy=(0.248, 0.410), xytext=(0.750, 0.446),
        arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color="#2d3748", lw=1.6,
                        connectionstyle="angle,angleA=-90,angleB=0,rad=6"),
        zorder=5,
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    sample_def = sorted((ARCHIVE_ROOT / "test" / "def_front").glob("*.jpeg"))[0]
    build_fig1(sample_def, FIG_DIR / "fig1_system_overview.png")
    build_fig2(sample_def, FIG_DIR / "fig2_cnn_vit_architecture.png")
    print("Saved crisp unclipped 8-10pt fig1_system_overview.png and fig2_cnn_vit_architecture.png")


if __name__ == "__main__":
    main()
