"""Slice Protocol O test predictions into Protocol F (n=604 clean) and leaked-neighbor (n=111) subsets."""
import csv
import json
from pathlib import Path
import pandas as pd

REV_DIR = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12")
SPLIT_F = REV_DIR / "splits" / "protocol_f.csv"
PRED_O = REV_DIR / "predictions" / "protocol_o"
PRED_F = REV_DIR / "predictions" / "protocol_f"
PRED_LEAK = REV_DIR / "predictions" / "protocol_f_leaked"
OUT_JSON = REV_DIR / "results" / "neighbor_leakage_breakdown.json"


def main():
    with open(SPLIT_F, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    clean_ids = {r["image_id"] for r in rows if r["subset"] == "test"}
    leak_ids = {r["image_id"] for r in rows if r["subset"] == "excluded_near_dup"}
    assert len(clean_ids) == 604 and len(leak_ids) == 111
    assert not (clean_ids & leak_ids)

    if not PRED_O.exists():
        print("No protocol_o predictions yet.")
        return

    summary = []
    for model_dir in sorted(PRED_O.iterdir()):
        if not model_dir.is_dir():
            continue
        mname = model_dir.name
        clean_accs, leak_accs, clean_errs, leak_errs = [], [], [], []
        for seed_csv in sorted(model_dir.glob("seed*.csv")):
            df = pd.read_csv(seed_csv)
            assert len(df) == 715
            df_clean = df[df["image_id"].isin(clean_ids)].copy()
            df_leak = df[df["image_id"].isin(leak_ids)].copy()
            assert len(df_clean) == 604 and len(df_leak) == 111

            out_f = PRED_F / mname / seed_csv.name
            out_l = PRED_LEAK / mname / seed_csv.name
            out_f.parent.mkdir(parents=True, exist_ok=True)
            out_l.parent.mkdir(parents=True, exist_ok=True)
            df_clean.to_csv(out_f, index=False)
            df_leak.to_csv(out_l, index=False)

            ca = 100.0 * float((df_clean["true_label"] == df_clean["pred_label"]).mean())
            la = 100.0 * float((df_leak["true_label"] == df_leak["pred_label"]).mean())
            ce = int((df_clean["true_label"] != df_clean["pred_label"]).sum())
            le = int((df_leak["true_label"] != df_leak["pred_label"]).sum())
            clean_accs.append(ca)
            leak_accs.append(la)
            clean_errs.append(ce)
            leak_errs.append(le)

        import numpy as np
        summary.append({
            "model": mname,
            "n_seeds": len(clean_accs),
            "with_neighbor_n": 111,
            "with_neighbor_acc_mean": round(float(np.mean(leak_accs)), 4),
            "with_neighbor_acc_sd": round(float(np.std(leak_accs, ddof=1)) if len(leak_accs) > 1 else 0.0, 4),
            "with_neighbor_errors_mean": round(float(np.mean(leak_errs)), 2),
            "without_neighbor_n": 604,
            "without_neighbor_acc_mean": round(float(np.mean(clean_accs)), 4),
            "without_neighbor_acc_sd": round(float(np.std(clean_accs, ddof=1)) if len(clean_accs) > 1 else 0.0, 4),
            "without_neighbor_errors_mean": round(float(np.mean(clean_errs)), 2),
        })

    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
