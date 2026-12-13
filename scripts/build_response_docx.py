"""Phase 11: Populate Response_to_the_comments.docx -> final/Response_to_Reviewers_v12.docx using single-source results and PDF page numbers."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

REV_DIR = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12")
IN_RESP = REV_DIR / "inputs" / "Response_to_the_comments.docx"
OUT_RESP = REV_DIR / "final" / "Response_to_Reviewers_v12.docx"
RESULTS_DIR = REV_DIR / "results"


def _p_str(pages: list) -> str:
    if not pages:
        return "p. ?"
    if len(pages) == 1:
        return f"p. {pages[0]}"
    return f"pp. {pages[0]}–{pages[-1]}"


def set_cell_text(cell, text: str, font_pt: int = 10, bold: bool = False) -> None:
    tc = cell._tc
    ps = list(tc.findall(qn("w:p")))
    first_p = ps[0] if ps else OxmlElement("w:p")
    for extra in ps[1:]:
        tc.remove(extra)
    if not ps:
        tc.append(first_p)

    # Preserve pPr or set clean spacing
    ppr = first_p.find(qn("w:pPr"))
    base_rpr = None
    for ch in list(first_p):
        if ch.tag != qn("w:pPr"):
            rpr = ch.find(qn("w:rPr"))
            if rpr is not None and base_rpr is None:
                base_rpr = copy.deepcopy(rpr)
            first_p.remove(ch)

    paras = text.split("\n")
    for idx, para_txt in enumerate(paras):
        p_el = first_p if idx == 0 else OxmlElement("w:p")
        if idx > 0:
            if ppr is not None:
                p_el.append(copy.deepcopy(ppr))
            tc.append(p_el)
        r = OxmlElement("w:r")
        rpr = copy.deepcopy(base_rpr) if base_rpr is not None else OxmlElement("w:rPr")
        for old_hl in rpr.findall(qn("w:highlight")):
            rpr.remove(old_hl)
        for tag in ("w:sz", "w:szCs"):
            el = rpr.find(qn(tag))
            if el is None:
                el = OxmlElement(tag)
                rpr.append(el)
            el.set(qn("w:val"), str(font_pt * 2))
        if bold and rpr.find(qn("w:b")) is None:
            rpr.append(OxmlElement("w:b"))
        elif not bold:
            for b in rpr.findall(qn("w:b")):
                rpr.remove(b)
        r.append(rpr)
        t = OxmlElement("w:t")
        if para_txt.startswith(" ") or para_txt.endswith(" "):
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t.text = para_txt
        r.append(t)
        p_el.append(r)


def main() -> None:
    pages = json.loads((RESULTS_DIR / "pdf_page_locations.json").read_text(encoding="utf-8"))["hl"]
    summary_rows = list(csv.DictReader((RESULTS_DIR / "summary_metrics.csv").open(encoding="utf-8")))
    mcnemar_rows = list(csv.DictReader((RESULTS_DIR / "mcnemar_summary.csv").open(encoding="utf-8")))
    raw_lat = json.loads((RESULTS_DIR / "latency_protocol_o.json").read_text(encoding="utf-8"))
    calib = json.loads((RESULTS_DIR / "calibration_summary.json").read_text(encoding="utf-8"))
    robust = json.loads((RESULTS_DIR / "robustness_summary.json").read_text(encoding="utf-8"))
    legacy = json.loads((RESULTS_DIR / "legacy_audit_summary.json").read_text(encoding="utf-8"))
    sal = json.loads((RESULTS_DIR / "saliency_summary.json").read_text(encoding="utf-8"))
    clust = json.loads((RESULTS_DIR / "phase1_clustering_report.json").read_text(encoding="utf-8"))
    hss_a = json.loads((RESULTS_DIR / "phase5_hss_iad_audit.json").read_text(encoding="utf-8"))
    svm_j = json.loads((RESULTS_DIR / "runs" / "protocol_o" / "svm_hog_seed42.json").read_text(encoding="utf-8"))
    rf_j = json.loads((RESULTS_DIR / "runs" / "protocol_o" / "rf_hog_seed42.json").read_text(encoding="utf-8"))

    by_pm = {(r["protocol"], r["model"]): r for r in summary_rows}
    mc_pm = {(r["protocol"], r["model1"], r["model2"]): r for r in mcnemar_rows}

    def fm(proto, m, col="accuracy"):
        r = by_pm[(proto, m)]
        return f"{float(r[f'{col}_mean']):.2f} ± {float(r[f'{col}_sd']):.2f}%"

    def pg(key):
        return _p_str(pages.get(key, []))

    doc = Document(IN_RESP)

    # Fix RP04 salutation paragraph: update title, highlight color ('yellow'), and express gratitude
    rp4 = doc.paragraphs[4]
    new_rp4 = (
        "Thank you very much for your editorial handling and for the thorough, constructive reviewer comments concerning our "
        "manuscript entitled \u2018Casting Defect Classification with a CNN\u2013Vision Transformer Fusion Model: Performance "
        "Benchmarking and Gradient-Based Saliency Analysis\u2019. Every comment was directly addressed by completing new "
        "leakage-controlled multi-seed experiments, ablation and external-dataset validations, implementation fixes, and "
        "reproducibility packaging rather than superficial wording changes. All inserted and modified text, updated table "
        "cells, replaced figure captions, modified equation parameters, and new references in the revised manuscript are "
        "highlighted in yellow (with a full itemised deletion list provided in Change_Log.md and summarized in the closing "
        "Change Map below)."
    )
    for r in list(rp4._element.findall(qn("w:r"))):
        base_rpr = copy.deepcopy(r.find(qn("w:rPr")))
        rp4._element.remove(r)
    run_el = OxmlElement("w:r")
    if base_rpr is not None:
        run_el.append(base_rpr)
    t_el = OxmlElement("w:t")
    t_el.text = new_rp4
    run_el.append(t_el)
    rp4._element.append(run_el)

    # ------------------- TABLE 0: REVIEWER 1 & REVIEWER 3 -------------------
    t0 = doc.tables[0]

    # Row 2: Reviewer 1 Comment 1 (Novelty)
    set_cell_text(
        t0.rows[2].cells[1],
        (
            "[Tag: Editorial Reframing Grounded in New Experiments]\n"
            "We fully agree with Reviewer 1 and explicitly do not claim architectural novelty, as combining CNN backbones with "
            "Transformer encoders is well established in computer vision ([19, 20, 28]). Instead, based on the newly completed "
            "experiments, we reframe the manuscript around five verifiable empirical and methodological contributions:\n"
            "1. Auditing exact SHA-256 and visual near-duplicate leakage across all 7,348 Dabhi images (revealing 111/715 = 15.52% "
            "test–train overlap across 108 proxy clusters) and defining three clean evaluation protocols (Protocols O, F, and G) "
            "plus external cross-dataset validation on HSS-IAD (Casting_class1–3 [45], n = 2,183).\n"
            "2. Isolating what the Transformer actually contributes via a matched-backbone ablation chain (ResNet-50 conv1–layer3 + "
            "GAP Ablation A vs. +1×1 projection Ablation B vs. CNN–ViT Fusion with verified-updated positional embedding), matched-scope "
            "ResNet-50 (conv1–layer4), and parameter-matched standalone DeiT-Small across five seeds (42–46).\n"
            "3. Reporting honestly that Transformer fusion yields zero accuracy gain over Ablation A (99.61 ± 0.18% vs. "
            "99.78 ± 0.23% on Protocol O; Holm-adjusted exact McNemar p = 1.00), showing that backbone fine-tuning depth explains "
            "the earlier difference over L4-only ResNet-50.\n"
            "4. Demonstrating where architectures actually diverge: severe Gaussian noise robustness (σ = 0.10: DeiT-Small 98.80% "
            "vs. CNN–ViT 40.14%), cluster-grouped Protocol G separation between pretrained backbones (99.91%–99.96%) and from-scratch "
            "Custom CNN (98.91%, p_Holm < 0.05 in 4/5 seeds), and resilience against majority-class collapse under 4.35% defect "
            "prevalence on HSS-IAD (ResNet-50 Matched F1 88.39%, CNN–ViT F1 84.56% vs. 0% F1 for Ablation B, Custom CNN, and HOG models).\n"
            "5. Releasing complete scripts, configs, split CSVs, per-image predictions, parameter audits, and SHA-256 checkpoint manifests on GitHub:\n"
            "   https://github.com/yashkumarkhairnar-byte/casting-defect-cnn-vit-benchmark\n"
            f"Location: Abstract ({pg('Abstract:')}), Section 1.2 ({pg('1.2 Research Gaps')}), Section 4.9 ({pg('4.9 Leakage Audit')}), "
            f"Section 5 ({pg('5. Conclusion')}) (highlighted in yellow)."
        ),
    )

    # Row 5: Reviewer 3 Comment 1 (Contaminated validation, retraining, manifests, independence)
    set_cell_text(
        t0.rows[5].cells[1],
        (
            "[Tag: New Experiment + Code Fix + Manifest Release]\n"
            "Thank you for emphasizing that post-hoc count division cannot undo validation contamination during early stopping "
            "and checkpoint selection. We rebuilt the entire data pipeline from scratch and retrained all 12 models across five seeds:\n"
            "1. Deduplicated Indexing & Mutually Exclusive Splits: Replaced case-insensitive double-globs with a single "
            "os.path.normcase(os.path.realpath(path)) enumeration with hard assertions verifying 6,633 unique train-folder images "
            "(3,758 defective / 2,875 acceptable) and 715 unique test-folder images (453 defective / 262 acceptable), zero duplicate paths.\n"
            "2. Near-Duplicate / Augmented-Variant Audit & Three Protocols: Using exact SHA-256 and dihedral ImageNet ResNet-50 "
            "GAP cosine similarity (cos8 >= 0.996, calibrated on contact sheets), we grouped all 7,348 images into 6,666 physical-part "
            "proxy clusters (0 mixed-label clusters) and identified 111/715 (15.52%) test images sharing a cluster with training images. "
            "We release CSV manifests (splits/*.csv) and zero-overlap unit tests for:\n"
            "   - Protocol O (Official): cluster-grouped stratified train/val split of train folder (5,637 train [3,194 def / 2,443 ok], "
            "996 val [564 def / 432 ok]) evaluated on official test (715 [453 def / 262 ok]).\n"
            "   - Protocol F (Filtered Clean Test): Protocol O evaluated strictly on the 604 clean test images (413 def / 191 ok) vs. 111 near-duplicates.\n"
            "   - Protocol G (Cluster-Grouped Re-Split): pooled 7,348 images split 70/15/15 by proxy cluster (5,142 train / 1,103 val / "
            "1,103 test; zero path/SHA-256/cluster leakage across subsets).\n"
            "3. Independent Second Dataset (HSS-IAD): Added external Casting_class1–3 castings [45] (n = 2,183 at 1024×1024 px; "
            "0 SHA-256 overlap with Dabhi, max ResNet-50 cross-dataset cosine 0.8516), evaluated zero-shot (n = 160: 69 defective, 91 "
            "acceptable) and supervised (1,309 train at 23.7:1 / 437 val / 437 test at 22.0:1 = 4.35% defective).\n"
            f"Location: Section 2.3 ({pg('2.3 Data Partitioning')}), Section 4.9 ({pg('4.9 Leakage Audit')}), Table 3 ({pg('Table 3.')}), "
            f"Table 11 ({pg('Table 11.')}), Table 12 ({pg('Table 12.')}), Table 13 ({pg('Table 13.')}), Figures 13 & 16 ({pg('Figure 13.')}, {pg('Figure 16.')}) (highlighted in yellow)."
        ),
    )

    # Row 7: Reviewer 3 Comment 2 (Regenerate legacy predictions, verify p=0.25, CI assumptions, multi-seed stats)
    set_cell_text(
        t0.rows[7].cells[1],
        (
            "[Tag: Legacy Audit Verification + New Multi-Seed Experiments]\n"
            "1. Verification of Saved Legacy Checkpoints on 715 Unique Images: Running fresh inference on all six original checkpoints "
            "(results/legacy_audit_summary.json) confirmed an exact 100% match with the previously corrected counts across every model "
            "(CNN–ViT TP=452, TN=262, FP=0, FN=1; ResNet-50 TP=451, TN=260, FP=2, FN=2), verifying b=3, c=0, exact binomial p=0.25.\n"
            "2. Regenerated Per-Image Predictions for All Newly Retrained Models: Every newly trained model, protocol, and seed saves "
            "predictions/<protocol>/<model>/seed<k>.csv containing image_id, path, group_id, true_label, pred_label, prob_acceptable, "
            "and prob_defective. One single-source script (analysis/stats.py) builds all confusion matrices (Table 7, Figure 10) and "
            "paired exact McNemar statistics directly from those CSVs.\n"
            "3. Five-Seed Statistics & Explicit CI Assumptions: Across seeds 42–46, we report sample Mean ± SD (ddof=1) and two-sided "
            "Student t 95% CIs (df=4), stating explicitly that the t-CI assumes independent training seeds over a fixed data partition, "
            "approximate normality of run-to-run variation, carries low power at n=5 (t_crit=2.776), and does not measure split variability "
            "(addressed by Protocol G); Wilson [34] and Clopper–Pearson bounds cover single-seed binomial proportions. Paired exact "
            "McNemar p-values are computed strictly per seed (never pooled across seeds) with Holm–Bonferroni [49] adjustment across "
            "our 7-pair exploratory family.\n"
            f"Location: Section 3.10 ({pg('3.10 Model Evaluation')}), Section 4.3 ({pg('4.3 Uncertainty and Statistical')}), Section 4.5 ({pg('4.5 Error Analysis')}), "
            f"Tables 3, 4, 7, 13 ({pg('Table 3.')}, {pg('Table 4.')}, {pg('Table 7.')}, {pg('Table 13.')}), Figure 10 ({pg('Figure 10.')}), Section 4.9 ({pg('4.9 Leakage Audit')}) (highlighted in yellow)."
        ),
    )

    # Row 9: Reviewer 3 Comment 3 (Saliency alignment, selection rule, acceptable panel, no localization claims)
    set_cell_text(
        t0.rows[9].cells[1],
        (
            "[Tag: New Experiment (Regenerated Figures & Sanity Check) + Editorial Alignment]\n"
            "1. Removal of All Unsupported Attribution Terminology: Every instance of the SHAP acronym in the manuscript body, "
            "Abstract, captions, and figure banners was removed (retaining only factual contrast in Introduction/Methods to Shapley "
            "perturbation attribution [29]); maps are described uniformly as exploratory unsigned vanilla input-gradient saliency [30].\n"
            "2. Fixed-Seed Stratified Example Selection & Balanced Class Averages: Figures 11 and 12 were completely regenerated on "
            "retrained CNN–ViT (Protocol O, Seed 42). Figure 11 displays a stratified fixed-seed (seed=42) sample of 4 TP, 4 TN, plus all "
            f"misclassified test cases ({sal['n_fp']} FP, {sal['n_fn']} FN; eliminating both placeholder missing-example panels). Figure 12 pools "
            f"gradients across ALL {sal['n_test_total']} unique test images split by predicted class (n={sal['n_pred_defective']} Defective, "
            f"n={sal['n_pred_acceptable']} Acceptable) alongside 4 random Defective and 4 random Acceptable samples. The obsolete "
            "paragraph discussing an empty acceptable-class panel was deleted.\n"
            "3. Parameter-Randomization Sanity Check & Scope Limits: Added a seeded (seed=998/999) Adebayo et al. [37] cascading randomization check over "
            f"50 stratified test images: head-only randomization retains moderate structure (Spearman r={sal['adebayo_sanity_check_n50']['head_randomized_spearman_mean']:.3f} "
            f"± {sal['adebayo_sanity_check_n50']['head_randomized_spearman_sd']:.3f}, SSIM={sal['adebayo_sanity_check_n50']['head_randomized_ssim_mean']:.3f}), "
            f"whereas full-network randomization drops correlation to near zero (Spearman r={sal['adebayo_sanity_check_n50']['full_randomized_spearman_mean']:.3f} "
            f"± {sal['adebayo_sanity_check_n50']['full_randomized_spearman_sd']:.3f}, SSIM={sal['adebayo_sanity_check_n50']['full_randomized_ssim_mean']:.3f}). "
            "(Note: an explicit torch.manual_seed(998) before head-layer reset_parameters() now makes head-only randomization bit-reproducible upon re-execution.) "
            "Because ground-truth defect masks are absent, we explicitly refrain from localization or metallurgical claims.\n"
            f"Location: Section 3.11 ({pg('3.11 Explainability')}), Section 4.6 ({pg('4.6 Qualitative Saliency')}), Figures 11–12 ({pg('Figure 11.')}–{pg('Figure 12.')}), Section 4.10 ({pg('4.10 Limitations')})."
        ),
    )

    # Row 11: Reviewer 3 Comment 4 (Controlled ablation, matched scope, multi-seed Custom CNN & DeiT)
    set_cell_text(
        t0.rows[11].cells[1],
        (
            "[Tag: New Multi-Seed Controlled Ablation & Robustness Experiments]\n"
            "We implemented and ran the complete controlled comparison matrix over five random seeds (42–46) on matched manifests "
            "(effective batch 32, identical AdamW/cosine settings, cluster-grouped validation early stopping):\n"
            "1. Controlled Ablation Chain (identical conv1–layer3 fine-tuning): Ablation A (L3+GAP+MLP, 8.81M params) achieves "
            f"{fm('protocol_o','ablation_a')} (O), {fm('protocol_f','ablation_a')} (F), and {fm('protocol_g','ablation_a')} (G). Adding 1×1 compression "
            f"(Ablation B, 9.20M params) yields {fm('protocol_o','ablation_b')} (O) and {fm('protocol_g','ablation_b')} (G). Adding the 4-layer Transformer + "
            f"updated positional embedding (CNN–ViT Fusion, 21.91M params) yields {fm('protocol_o','cnn_vit')} (O) and {fm('protocol_g','cnn_vit')} (G). "
            "Although Ablation B and CNN–ViT Fusion tie on pooled Protocol O counts (14 FN, 0 FP), per-image predictions differ on Seeds 44–46 "
            "(2, 3, and 3 discordant images; symmetric mean b=c=0.8, max|Δp|=0.8518) and diverge on HSS-IAD. We also disclose explicitly in Sections 3.8 "
            "and 4.10 that CNN–ViT (16×2 micro-batches in model.train() mode) updates BatchNorm stats over size 16 vs. 32 for Ablations A/B. "
            "Paired exact McNemar differences among Ablation A, Ablation B, CNN–ViT Fusion, ResNet-50 (Matched) "
            f"({fm('protocol_o','resnet50_matched')} O), and standalone DeiT-Small ({fm('protocol_o','deit_small')} O) show no statistically detectable "
            "difference (Holm p >= 0.875 on O; p = 1.00 on G; Tables 4 and 13).\n"
            f"2. Custom CNN Full Checks: Evaluated identically across all 5 seeds on O ({fm('protocol_o','custom_cnn')}), F ({fm('protocol_f','custom_cnn')}), "
            f"G ({fm('protocol_g','custom_cnn')}, where CNN–ViT leads by +1.03 pp, p_Holm < 0.05 in 4/5 seeds), 13 test-time perturbations "
            f"(Gaussian noise defined in [0, 1] pixel units before normalization; B=0.7 darkening: {robust['custom_cnn']['brightness_0.7']['mean']:.2f}%), calibration (ECE {calib['custom_cnn']['ece_mean']:.4f}), "
            "and HSS-IAD supervised training (collapsing to 0% defect F1).\n"
            "3. Honest Transformer Conclusions: On saturated Dabhi pump impellers, self-attention adds compute without accuracy gain "
            "(backbone fine-tuning depth aligns with the gap over L4-only ResNet-50). Beyond Dabhi clean accuracy, DeiT-Small "
            f"preserves {robust['deit_small']['gauss_noise_0.10']['mean']:.2f}% under σ=0.10 noise vs. {robust['cnn_vit']['gauss_noise_0.10']['mean']:.2f}% "
            f"for CNN–ViT, while exploratory supervised HSS-IAD runs (checkpointed on unweighted val accuracy) see both ResNet-50 Matched "
            f"(88.39% F1) and CNN–ViT Fusion ({fm('hss_iad_supervised','cnn_vit')} acc, {fm('hss_iad_supervised','cnn_vit','f1')} F1) avoid majority-class collapse.\n"
            f"Location: Section 3.9 ({pg('3.9 CNN')}), Section 4.1–4.3 ({pg('4.1 Performance')}–{pg('4.3 Uncertainty and Statistical')}), Section 4.9 ({pg('4.9 Leakage Audit')}), "
            f"Tables 1–4, 10–13 ({pg('Table 13.')}), Figures 4, 14–16."
        ),
    )

    # Row 13: Reviewer 3 Comment 5 (Implementation reconciliation, parameter audit, figures, release, experiment vs editorial map)
    set_cell_text(
        t0.rows[13].cells[1],
        (
            "[Tag: Code Fix + Programmatic Audit + Redrawn Figures + Reproducibility Package]\n"
            "1. Positional Embedding Fix & Trainable vs. Updated Audit: Registered pos_embed = nn.Parameter(torch.randn(1, 196, 512)*0.02) "
            "inside __init__ prior to optimizer instantiation and verified programmatically on every run that all requires_grad "
            "tensors equal optimizer param-group IDs and actually update vs. initial weights (Table 10: CNN–ViT 21,909,826 total = "
            "21,909,826 trainable = 21,909,826 updated across 184 tensors; pos_embed max|Δw| confirmed > 0).\n"
            f"2. Programmatically Redrawn Figures 1, 2 & Updated Figure 10: Figures 1 ({pg('Figure 1.')}) and 2 ({pg('Figure 2.')}) were regenerated from scratch "
            "in Matplotlib showing 196 tokens (14×14×512), audited module parameter counts, 16×2 gradient accumulation for 4 GB VRAM parity, "
            f"and no obsolete 7×7 token-grid or SHAP labels. Figure 10 ({pg('Figure 10.')}) was regenerated with unique Seed-42 counts (n=715) and "
            "5-seed pooled sums (n=3,575) with corrected caption. We also note why CNN–ViT latency changed from the preliminary 33.05 ms to "
            f"11.82 ms end-to-end ({float(raw_lat['cnn_vit']['forward_only']['median_ms']):.2f} ms GPU forward): the revised timing replaces unsynchronized ad-hoc inference with 60 GPU warmup passes, "
            "explicit torch.cuda.synchronize(), and batch-1 FP32 measurement over all 715 × 3 repeats (Section 3.8).\n"
            "3. Complete Reproducibility Package: Publicly released on GitHub:\n"
            "   https://github.com/yashkumarkhairnar-byte/casting-defect-cnn-vit-benchmark\n"
            f"(documented on {pg('Data and code availability')}), containing all Python scripts, YAML configs, requirements.txt, split CSVs, per-image "
            "predictions, parameter audits, reproduce_tables.py verified from clean execution, all nine Protocol O Seed-42 checkpoints under 100 MiB "
            "published directly under checkpoints/protocol_o/ (ResNet-50 Matched, Ablation A, Ablation B, CNN–ViT Fusion, DeiT-Small, ResNet-18, "
            "ResNet-50 L4-only, EfficientNet-B0, RF-HOG), and checkpoints/SHA256SUMS.txt indexing all 128 checkpoint files (11.46 GiB; oversized "
            ">100 MiB binaries VGG-16, Custom CNN, SVM-HOG and remaining seeds available upon request).\n"
            "4. Distinction Between New Experiments and Editorial Changes: Identified in every response item and consolidated in the "
            "closing Change Map table at the end of this Response Letter."
        ),
    )

    # ------------------- TABLE 1: REVIEWER 2 -------------------
    t1 = doc.tables[1]

    # Row 2: Main Reviewer 2 Report (DOIs + re-run summary + ALL 14 Minor Details R2.C.1..14)
    set_cell_text(
        t1.rows[2].cells[1],
        (
            "[Tag: New Literature Integration + Complete Pipeline Correction + All 14 Minor Fixes]\n"
            "We sincerely thank Reviewer 2 for their generous assessment of our statistical transparency and for their clear, actionable "
            "guidance. Every concern—all suggested citations, full pipeline fixes/re-runs, and all 14 minor corrections—has been "
            "completed as follows:\n\n"
            "A. Four Suggested References in Introduction:\n"
            "1. 10.30492/ijcce.2025.2051834.6993 — Moshayedi et al. (2025), IJCCE 44(6):1724–1756: verified and added in Section 1 "
            f"({pg('surface cracks, porosity')}) and Bibliography ({pg('Moshayedi, A. J., Nowzari')}) as [42], accurately summarizing industrial pipe surface/structural defect challenges (cracks, voids/porosity).\n"
            "2. 10.4108/airo.v1i1.2709 — Xu et al. (2022), EAI Endorsed Trans. AI Robotics 1(1):e13: verified and added in Section 1 "
            f"({pg('robotic visual inspection')}) and Bibliography ({pg('Moshayedi, A. J., Nowzari')}) as [43], accurately situating deep-learning object detection in robotic visual inspection.\n"
            "3. 10.64820/aepjrr.22.1.9.122025 — Khan, Rahman, & Moshayedi (2025), J. Robotics Research 2(2):1–9: verified and added in "
            f"Section 1 ({pg('comparing SA, LKA, and CBAM')}) and Bibliography ({pg('Moshayedi, A. J., Nowzari')}) as [44], accurately citing attention-augmented YOLOv11 (SA/LKA/CBAM) multi-class surface defect detection.\n"
            "4. 10.47852/AIAbonview62027236 — Khan & Zhang (2026), Artificial Intelligence and Applications: after resolving the DOI and "
            "reviewing its paper details ('Lightweight AI for Cultural Pattern Recognition: Safeguarding South Asian Regional Embroidery "
            f"Heritage', MobileNetV2 on 5,200 embroidery images achieving 97.3%, verified against the published article), we added it accurately in Section 1.1 ({pg('regional embroidery images')}) and "
            f"Bibliography ({pg('Khan, A. S., & Zhang, J.')}) as [50] right beside lightweight MobileNetV2 casting inspection [48], noting its external textile domain honestly.\n\n"
            "B. Core Experimental Pipeline Fixes [New Experiments]:\n"
            "All enumeration bugs, cluster-grouped validation splits (Protocols O/F/G + HSS-IAD), positional embedding registration, "
            "programmatic parameter audits, 5-seed retraining across 12 models, per-image predictions, and regenerated Figures 1–16 & Tables 1–13 "
            "are detailed in Responses 1–6 below.\n\n"
            "C. Resolution of All 14 Minor Comments [Editorial Corrections + Regenerated Outputs]:\n"
            f"(1) SVM γ parameter: Reconciled OMML/text in Section 3.1 ({pg('3.1 Support Vector Machine')}) from automatic variance mode to γ='scale' to match code & Sec 3.1 Eq.(1) discussion.\n"
            f"(2) Template remnant: Deleted the Word placeholder SDT content control at Section 3.7 ({pg('3.7 VGG-16')}) and unwrapped inline citation SDTs.\n"
            f"(3) Stray 'E': Deleted stray 'E' paragraph before Figure 10 ({pg('Figure 10.')}).\n"
            f"(4) Stray ']': Deleted stray ']' after 'for completeness.' in Section 3.10 ({pg('3.10 Model Evaluation')}).\n"
            f"(5) Spelling fix: Corrected GPU vendor spelling to 'NVIDIA' in Section 2.2 ({pg('2.2 System Architecture Overview')}).\n"
            f"(6) Table 1 ordering: Rebuilt and sorted Table 1 ({pg('Table 1.')}) & Table 2 ({pg('Table 2.')}) strictly descending by 5-seed mean accuracy (ties broken by F1, ROC-AUC, model name).\n"
            f"(7) Figure 11: Regenerated ({pg('Figure 11.')}) with stratified random 4 TP + 4 TN + all 2 FN (0 FP); eliminated both placeholder panels.\n"
            f"(8) Figure 12: Regenerated ({pg('Figure 12.')}) using ALL 715 test predictions (451 Defective, 264 Acceptable) + balanced random examples; removed empty-panel text.\n"
            f"(9) Table 9 & Sec 4.8 linking: Added [46] Sundaram & Zeid (2023), [47] Gupta et al. (2023), and [48] Sambandam et al. (2023) plus [8] Diep (2025); verified metrics against source abstracts/PDFs (including Explainability='None' for [46], correcting the earlier Grad-CAM misattribution) ({pg('Table 9.')}).\n"
            f"(10) Table 5 replacement: Replaced uninformative 15–60 s conveyor table with measured GPU forward & end-to-end latencies plus CPU HOG+extraction timings evaluated against illustrative 20 parts/s (50 ms) and 50 parts/s (20 ms) budgets ({pg('Table 5.')}); preliminary unsynchronized 33.05 ms timing is explained as superseded by 60-warmup synchronized batch=1 profiling (11.82 ms E2E, {float(raw_lat['cnn_vit']['forward_only']['median_ms']):.2f} ms forward).\n"
            f"(11) Table 8 condensation: Shortened Table 8 ({pg('Table 8.')}) to 5 concise rows and corrected Consumer's Risk (n=453 Wilson 95% upper bounds 1.39%–1.86% > 1.0% -> 'Not demonstrated').\n"
            f"(12) 21.9M trainable vs. updated: Fixed pos_embed prior to optimizer build and audited every tensor in Table 10 ({pg('Table 10.')}; 21,909,826 total = trainable = updated).\n"
            f"(13) Reference [21]: Cited Ambhore et al. (2025) truthfully in Section 1.1 ({pg('hardened-steel')}) as a broader manufacturing-ML example alongside casting property/continuous-casting studies [23–24], keeping [1–41] unrenumbered.\n"
            f"(14) Abstract cleanup: Removed all revision history (enumeration bug, peer review) from the Abstract ({pg('Abstract:')}) and trimmed to ~260 words, relocating a neutral data-integrity note to Methods Section 2.3 ({pg('2.3 Data Partitioning')})."
        ),
    )

    # Row 4: R2 Comment 1 (Re-run all models after fixes + regenerated predictions)
    set_cell_text(
        t1.rows[4].cells[1],
        (
            "[Tag: New Experiments + Code Fixes]\n"
            "Done across all 12 models and all five seeds (42–46). After fixing double-enumeration using deduplicated path indexing "
            "(6,633 train folder; 715 test folder) and registering pos_embed inside __init__ before optimizer construction, every model "
            "was retrained from scratch on cluster-grouped validation splits. Per-image predictions (predictions/<protocol>/<model>/seed<k>.csv) "
            "were saved for every run, from which Tables 1–4, 7, 10–13 and Figures 3–10, 13–16 were programmatically generated. "
            "In addition, evaluating the saved old checkpoints on the 715 unique images confirmed exact agreement with all previously "
            "reported counts (CNN–ViT 99.86%, 1 FN; ResNet-50 99.44%, 2 FP + 2 FN; exact McNemar b=3, c=0, p=0.25). Under the "
            f"repaired 5-seed Protocol O pipeline, ResNet-50 (Matched) ({fm('protocol_o','resnet50_matched')}) and Ablation A ({fm('protocol_o','ablation_a')}) "
            f"lead numerically, while CNN–ViT Fusion achieves {fm('protocol_o','cnn_vit')} (0 FP, 2.8 ± 1.3 mean FN).\n"
            f"Location: Section 2.2 ({pg('2.2 System Architecture Overview')}), Section 2.3 ({pg('2.3 Data Partitioning')}), Section 4.1–4.5 "
            f"({pg('4.1 Performance')}–{pg('4.5 Error Analysis')}), Figure 10 ({pg('Figure 10.')}) (highlighted in yellow)."
        ),
    )

    # Row 6: R2 Comment 2 (Five seeds Mean +/- SD)
    set_cell_text(
        t1.rows[6].cells[1],
        (
            "[Tag: New Five-Seed Experiments]\n"
            "Every deep classifier and Random Forest was trained across five seeds (42, 43, 44, 45, 46; SVM-HOG is deterministic) across "
            "Protocols O, F, G, and HSS-IAD. On Protocol O (n=715, Table 1–3, Figure 4): ResNet-50 (Matched) = 99.78 ± 0.16%, Ablation A "
            "= 99.78 ± 0.23%, DeiT-Small = 99.66 ± 0.08%, Ablation B = 99.61 ± 0.18%, CNN–ViT Fusion = 99.61 ± 0.18%, ResNet-18 = "
            "99.58 ± 0.20%, ResNet-50 (L4 only) = 99.52 ± 0.23%, Custom CNN = 99.36 ± 0.32%, SVM-HOG = 99.16%, VGG-16 = 99.08 ± 0.27%, "
            "EfficientNet-B0 = 97.34 ± 0.26%, RF-HOG = 96.70 ± 0.51%. Multi-seed repetition reveals that the single-seed 100.00% Custom CNN "
            "result reported previously was seed variability (mean 99.36 ± 0.32% across 5 seeds), and confirms that all top pretrained "
            "architectures overlap cleanly on Protocol O (Holm p >= 0.875, Table 4).\n"
            f"Location: Section 3.8 ({pg('3.8 Training Protocol')}), Section 3.10 ({pg('3.10 Model Evaluation')}), Section 4.1–4.3, "
            f"Tables 1–4, 7, 11–12, Figures 3–5, 14–16 (highlighted in yellow)."
        ),
    )

    # Row 8: R2 Comment 3 (ResNet-50 truncated at layer3 without Transformer)
    set_cell_text(
        t1.rows[8].cells[1],
        (
            "[Tag: New Controlled Ablation Experiments]\n"
            "This ablation directly resolves the question. Under identical conv1–layer3 fine-tuning, splits, and optimizer settings across "
            "five seeds, ResNet-50 truncated at layer3 with GAP + MLP head (Ablation A; 8,806,210 parameters, 33.80 MiB, 9.12 ms E2E) "
            f"achieves {fm('protocol_o','ablation_a')} accuracy on Protocol O (100.00% precision and specificity, 0 FP, 1.6 ± 1.7 mean FN), "
            f"{fm('protocol_f','ablation_a')} on Protocol F clean test images, and {fm('protocol_g','ablation_a')} on grouped Protocol G. Adding "
            f"the 1×1 bottleneck projection (Ablation B; 9.20M params) gives {fm('protocol_o','ablation_b')} (O) and {fm('protocol_g','ablation_b')} (G), "
            f"while full CNN–ViT Fusion (21.91M params, 83.80 MiB, 11.82 ms E2E) gives {fm('protocol_o','cnn_vit')} (O) and {fm('protocol_g','cnn_vit')} (G; "
            "CNN–ViT vs. Ablation A: -0.168 pp on O, median exact p = 0.50, Holm p = 1.00). Thus, on Dabhi impellers, fine-tuning "
            "conv1–layer3 drives the accuracy rather than the Transformer encoder.\n"
            f"Location: Section 3.9 ({pg('3.9 CNN')}), Section 4.1 ({pg('4.1 Performance')}), Section 4.3 ({pg('4.3 Uncertainty and Statistical')}), "
            f"Section 4.9 ({pg('4.9 Leakage Audit')}), Tables 1–4, 10–11, Figure 14 ({pg('Figure 14.')}) (highlighted in yellow)."
        ),
    )

    # Row 10: R2 Comment 4 (Standalone ViT/DeiT under same protocol)
    set_cell_text(
        t1.rows[10].cells[1],
        (
            "[Tag: New Experiment (Standalone DeiT-Small Baseline)]\n"
            "We trained ImageNet-1K pretrained DeiT-Small (deit_small_patch16_224 [19]; 21,666,434 parameters, 82.71 MiB, closely matched "
            "in capacity to CNN–ViT Fusion's 21.91M) across all 5 seeds under the identical training schedule (effective batch 32). "
            f"DeiT-Small achieves {fm('protocol_o','deit_small')} accuracy on Protocol O (F1 {fm('protocol_o','deit_small','f1')}, 9.85 ms E2E GPU), "
            f"{fm('protocol_f','deit_small')} on Protocol F, and {fm('protocol_g','deit_small')} on Protocol G (no statistically detectable difference "
            "from CNN–ViT Fusion: -0.056 pp on O, Holm p = 1.00; Table 13). Crucially, perturbation testing revealed that DeiT-Small far exceeds both "
            f"CNN–ViT Fusion and ResNet-50 under severe additive Gaussian noise (σ=0.10: DeiT-Small {robust['deit_small']['gauss_noise_0.10']['mean']:.2f} "
            f"± {robust['deit_small']['gauss_noise_0.10']['sd']:.2f}% vs. CNN–ViT {robust['cnn_vit']['gauss_noise_0.10']['mean']:.2f}% and ResNet-50 "
            f"Matched {robust['resnet50_matched']['gauss_noise_0.10']['mean']:.2f}%), while attaining {fm('hss_iad_supervised','deit_small')} accuracy "
            f"({fm('hss_iad_supervised','deit_small','f1')} F1) on supervised HSS-IAD.\n"
            f"Location: Section 3 ({pg('3. Machine Learning Models')}), Section 3.9 ({pg('3.9 CNN')}), Section 4.1–4.3, Section 4.9 "
            f"({pg('4.9 Leakage Audit')}), Tables 1–4, 10–13 ({pg('Table 13.')}), Figures 4, 14–16 (highlighted in yellow)."
        ),
    )

    # Row 12: R2 Comment 5 (Check/reduce augmented variants across train and test)
    set_cell_text(
        t1.rows[12].cells[1],
        (
            "[Tag: New Leakage Audit & Cross-Protocol Grouped Experiments]\n"
            "We implemented a multi-signal duplicate audit across all 7,348 Dabhi images combining exact SHA-256 checksums, dihedral "
            "perceptual/difference hashes, and ImageNet ResNet-50 GAP dihedral cosine similarity (cos8). Calibrated by visual contact-sheet "
            "inspection, cos8 >= 0.996 captures all 64 exact acceptable-class test–train SHA-256 duplicates plus 47 transformed near-duplicates "
            f"(111/715 = {clust['test_with_train_neighbor_pct']:.2f}% of official test images across 108 proxy clusters; 6,666 clusters total, "
            "0 mixed-label clusters). Using these proxy clusters, we added two new evaluation protocols alongside Protocol O:\n"
            "- Protocol F (Filtered Clean Test, n=604): all ResNet-family models, Ablations A/B, and CNN–ViT Fusion achieved 100.00 ± 0.00% on the 111 overlapping items "
            "(DeiT-Small 99.82%, VGG-16 99.64%, EfficientNet-B0 99.10%), concentrating pretrained errors in the 604 non-duplicate test images "
            "(ResNet-50 Matched & Ablation A 99.74%, DeiT-Small 99.64%, CNN–ViT 99.54%).\n"
            "- Protocol G (70/15/15 Cluster-Grouped Re-Split, n=1,103 test): no proxy cluster crosses train/val/test; ImageNet-pretrained ResNet, DeiT, "
            f"and fusion models score 99.91%–99.96%, whereas Custom CNN drops from {fm('protocol_o','custom_cnn')} to {fm('protocol_g','custom_cnn')} (CNN–ViT +1.03 pp, "
            "p_Holm < 0.05 in 4/5 seeds; Table 13). We explicitly state as a limitation that without physical part IDs, clusters are visual similarity proxies.\n"
            f"Location: Section 2.3 ({pg('2.3 Data Partitioning')}), Section 4.3 ({pg('4.3 Uncertainty and Statistical')}), Section 4.9 "
            f"({pg('4.9 Leakage Audit')}), Section 4.10 ({pg('4.10 Limitations')}), Tables 3 & 11, Figure 13 ({pg('Figure 13.')}) (highlighted in yellow)."
        ),
    )

    # Row 14: R2 Comment 6 (Second less saturated casting-defect dataset)
    set_cell_text(
        t1.rows[14].cells[1],
        (
            "[Tag: New Second-Dataset Validation (HSS-IAD)]\n"
            "First, we verified that the local 512×512 casting folder (1,300 images: 781 defective, 519 acceptable) is a resized subset of Dabhi "
            "rather than an independent dataset (ImageNet ResNet-50 nearest-neighbor cosine vs. Dabhi 300×300: mean=0.9619, median=0.9685, "
            "min=0.9076; all 1,300/1,300 >= 0.90; documented in Section 2.3). We therefore acquired and validated a genuinely independent external "
            "casting-defect benchmark: Casting_class1–3 from the HSS-IAD dataset [45] (n = 2,183 high-resolution 1024×1024 images; 0 SHA-256 "
            "overlap with Dabhi; max ResNet-50 cross-dataset cosine similarity 0.8516). We evaluated two protocols across five seeds:\n"
            "1. Zero-Shot Cross-Domain Transfer Across All 10 Deep Models (160-image probe: 69 defective, 91 acceptable; 56.88% majority class): "
            "all Dabhi-trained deep models collapse without adaptation (53.12%–58.25% accuracy; AUC 0.517–0.623; Table 12).\n"
            "2. Exploratory Native Supervised Fine-Tuning (1,309 train [1,256 acceptable / 53 defective = 23.7:1]; 437 val & 437 test "
            "[418 acceptable / 19 defective = 22.0:1, or 4.35% defect prevalence]): because checkpoints were selected on unweighted validation "
            "accuracy (where majority prediction scores 95.65%), these imbalanced runs are flagged exploratory. Under standard cross-entropy, "
            "classical SVM-HOG and RF-HOG, from-scratch Custom CNN, and Ablation B (5/5 seeds) collapse to majority-class prediction "
            "(95.65% accuracy, 0.00% recall, 0.00% F1), and Ablation A converges in only 3/5 seeds (49.28 ± 45.21% F1). Conversely, ResNet-50 "
            f"(Matched) ({fm('hss_iad_supervised','resnet50_matched')} acc, F1 {fm('hss_iad_supervised','resnet50_matched','f1')}, "
            f"AUC 0.9983), CNN–ViT Fusion ({fm('hss_iad_supervised','cnn_vit')} acc, Recall {fm('hss_iad_supervised','cnn_vit','recall')}, F1 "
            f"{fm('hss_iad_supervised','cnn_vit','f1')}, AUC 0.9977; exceeding Ablation B and Custom CNN by +2.75 pp, p_Holm < 0.05 in 2/5 seeds; Table 13), "
            f"and DeiT-Small ({fm('hss_iad_supervised','deit_small')} acc, F1 {fm('hss_iad_supervised','deit_small','f1')}) converge across all 5 seeds.\n"
            f"Location: Section 2.3 ({pg('2.3 Data Partitioning')}), Section 4.9 ({pg('4.9 Leakage Audit')}), Section 4.10 ({pg('4.10 Limitations')}), "
            f"Table 12 ({pg('Table 12.')}), Table 13 ({pg('Table 13.')}), Figure 16 ({pg('Figure 16.')}) (highlighted in yellow)."
        ),
    )

    # ---------------- CLOSING SUMMARY TABLE: NEW EXPERIMENTS vs EDITORIAL CORRECTIONS ----------------
    h = doc.add_paragraph()
    hppr = h._element.get_or_add_pPr()
    hppr.append(OxmlElement("w:keepNext"))
    hr = h.add_run("Summary Change Map: New Experiments vs. Editorial Corrections (R3.5 & All Tracker Items)")
    hr.bold = True

    map_rows = [
        ["Item / Tracker ID", "Classification", "What Was Done", "Revised Manuscript Location"],
        ["R3.1 / R2.5 Leakage & Splits", "New Experiment", "Deduplicated indexing; SHA-256 + cos8>=0.996 proxy clustering (6,666 clusters; 111/715 overlap); Protocols O, F, G manifests & unit tests", f"Sec 2.3 ({pg('2.3 Data Partitioning')}), Sec 4.9 ({pg('4.9 Leakage Audit')}), Table 3 ({pg('Table 3.')}), Table 11 ({pg('Table 11.')}), Fig 13 ({pg('Figure 13.')})"],
        ["R2.B / R2.1 / R2.2 Multi-Seed Retraining", "New Experiment + Code Fix", "Fixed pos_embed init before optimizer + cluster-grouped val; retrained all 12 models x 5 seeds (42–46) with per-image CSVs", f"Sec 2.2, 3.8–3.10, 4.1–4.5, Tables 1–4, 7, Figs 3–7, 10"],
        ["R3.2 Legacy Audit & Stats", "Legacy Verification + New Analysis", "Verified old checkpoints on 715 unique images (b=3, c=0, p=0.25); Student t-CI (df=4) assumptions & Holm-adjusted per-seed exact McNemar across O, G & HSS-IAD (incl. Note to Table 13)", f"Sec 3.10 ({pg('3.10 Model Evaluation')}), Sec 4.3 ({pg('4.3 Uncertainty and Statistical')}), Sec 4.9, Tables 4 & 13 ({pg('Table 4.')}, {pg('Table 13.')})"],
        ["R3.4 / R2.3–R2.4 Ablations & DeiT", "New Experiment", "Evaluated ResNet-50 (Matched), Ablation A (L3+GAP), Ablation B (L3+1x1), CNN–ViT Fusion, DeiT-Small & Custom CNN across O, F, G & [0,1] perturbations", f"Sec 3.9, 4.9, Tables 10–13, Figs 14–15 ({pg('Figure 14.')}–{pg('Figure 15.')})"],
        ["R2.6 External Dataset (HSS-IAD)", "New Experiment", "Verified 512×512 Dabhi subset (cos=0.9619); 10-model zero-shot (n=160) & exploratory supervised (n=437, 4.35% def) on HSS-IAD Casting_class1–3 [45]", f"Sec 2.3, 4.9, 4.10, Tables 12–13 ({pg('Table 12.')}–{pg('Table 13.')}), Fig 16 ({pg('Figure 16.')})"],
        ["Latency & calibration", "New Experiment", "Measured batch=1 FP32 RTX 3050 GPU fwd/E2E (60 warmup, cuda.synchronize, 715x3), CPU HOG E2E + pickled sizes, ECE/Brier/reject-option", f"Sec 3.8, 4.4–4.5, 4.9, Tables 2, 5, 6, 8, Figs 8–9"],
        ["R3.3 / R2.C.7–8 Saliency & Adebayo", "New Experiment + Editorial Fix", "Removed SHAP acronym; stratified random Fig 11 (4 TP, 4 TN, 2 FN); all-715 Fig 12; seeded Adebayo n=50 randomization check; removed empty-panel text", f"Sec 3.11 ({pg('3.11 Explainability')}), Sec 4.6 ({pg('4.6 Qualitative Saliency')}), Figs 11–12 ({pg('Figure 11.')}–{pg('Figure 12.')})"],
        ["R3.5 Audit, Figs 1–2, 10 & Release", "Code Verification + Redraw + Package", "Audited 21,909,826 updated params (incl. pos_embed); redrew Figs 1–2, 10; published code/configs/splits/CSVs/SHA256SUMS + 9 Protocol O Seed-42 weights on GitHub", f"Sec 2.2, 3.9, 4.9, Table 10 ({pg('Table 10.')}), Figs 1, 2, 10, Data Availability ({pg('Data and code availability')})"],
        ["R1.1 Novelty Reframing", "Editorial Reframing", "Disclaimed architectural novelty; anchored contributions in empirical leakage audit, controlled ablation, multi-seed stats & HSS-IAD", f"Abstract ({pg('Abstract:')}), Sec 1.2 ({pg('1.2 Research Gaps')}), Sec 5 ({pg('5. Conclusion')})"],
        ["R2.A Suggested DOIs & R2.C.13 Ref [21]", "Editorial + Verification", "Verified and cited [42–44] in Intro, [50] (embroidery MobileNetV2 97.3%, 5,200 imgs) & [21] (manufacturing ML) in Sec 1.1; appended [42–50]", f"Sec 1 ({pg('surface cracks, porosity')}–{pg('comparing SA, LKA, and CBAM')}), Sec 1.1 ({pg('regional embroidery images')}, {pg('hardened-steel')}), References [42–50] ({pg('Moshayedi, A. J., Nowzari')}, {pg('Khan, A. S., & Zhang, J.')})"],
        ["R2.C.1–6, 9–12, 14 Minor Fixes", "Editorial + Table Rebuild", "Fixed γ=scale, SDT removal, stray E/], NVIDIA typo, Table 1 sort, Table 5/8 updates (FN CI not demonstrated), verified [8, 46–48], ~260-word Abstract", f"Abstract, Sec 2.2–2.3, 3.1, 3.7, 3.10, 4.1, 4.4–4.8"],
    ]
    tbl_cm = doc.add_table(rows=len(map_rows), cols=4)
    tbl_cm.style = "Table Grid"
    for ri, rvals in enumerate(map_rows):
        trPr = tbl_cm.rows[ri]._tr.get_or_add_trPr()
        if trPr.find(qn("w:cantSplit")) is None:
            trPr.append(OxmlElement("w:cantSplit"))
        if ri == 0 and trPr.find(qn("w:tblHeader")) is None:
            trPr.append(OxmlElement("w:tblHeader"))
        for ci, val in enumerate(rvals):
            set_cell_text(tbl_cm.rows[ri].cells[ci], val, font_pt=9, bold=(ri == 0))
            if ri == 0:
                for cp in tbl_cm.rows[ri].cells[ci]._tc.findall(qn("w:p")):
                    cppr = cp.get_or_add_pPr()
                    if cppr.find(qn("w:keepNext")) is None:
                        cppr.append(OxmlElement("w:keepNext"))

    closing = doc.add_paragraph()
    closing.paragraph_format.space_before = Pt(6)
    closing.paragraph_format.space_after = Pt(0)
    cr = closing.add_run(
        "We thank the Editor and all three Reviewers once again for their detailed, constructive critiques, which substantially "
        "strengthened the experimental rigor, statistical transparency, and reproducibility of this manuscript.\n"
        "Sincerely, Dr. Nitin Ambhore (Corresponding Author), on behalf of all co-authors."
    )
    cr.font.name = "Times New Roman"
    cr.font.size = Pt(10)

    OUT_RESP.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_RESP)
    print(f"Saved {OUT_RESP}!")


if __name__ == "__main__":
    main()
