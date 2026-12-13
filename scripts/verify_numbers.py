"""Phase 12 QA Gate: Verify text/tables/response numbers, forbidden leftovers, citations, cross-refs, and highlighting."""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from docx import Document

REV_DIR = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12")
W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def extract_all_text(docx_path: Path):
    doc = Document(docx_path)
    para_texts = []
    for i, p in enumerate(doc.paragraphs):
        w_t = p.text
        m_t = " ".join(
            "".join(x.text or "" for x in om.findall(f".//{M_NS}t"))
            for om in p._element.findall(f".//{M_NS}oMath")
        )
        para_texts.append((i, p.style.name if p.style else "", f"{w_t} {m_t}".strip()))
    tbl_texts = []
    for ti, tbl in enumerate(doc.tables):
        rows = [[c.text.strip() for c in r.cells] for r in tbl.rows]
        tbl_texts.append((ti + 1, rows))
    return doc, para_texts, tbl_texts


def check_forbidden(para_texts, tbl_texts, allow_shap_note: bool = False):
    forbidden_patterns = [
        (r"\b49\s+tokens?\b", "49 tokens"),
        (r"\bNVDIA\b", "NVDIA typo"),
        (r"Click or tap here to enter text", "Template remnant"),
        (r"Example Not Found", "Example Not Found"),
        (r"γ\s*=\s*auto|gamma\s*=\s*auto", "gamma=auto"),
        (r"for completeness\.\]", "stray ] after Eq.(2)"),
        (r"\bdoubled\b", "doubled counts reference"),
        (r"\bhalved\b|\bhalv", "halved counts reference"),
        (r"\bsingle run\b|\bsingle-run\b", "single-run obsolete phrasing"),
    ]
    if not allow_shap_note:
        forbidden_patterns.append((r"\bSHAP\b", "SHAP acronym"))

    issues = []
    for idx, _, txt in para_texts:
        for pat, label in forbidden_patterns:
            if re.search(pat, txt, flags=re.IGNORECASE):
                issues.append(f"Para {idx} matched forbidden [{label}]: {txt[:120]}")
        if txt.strip() == "E":
            issues.append(f"Para {idx} is stray 'E'")

    for tidx, rows in tbl_texts:
        for ri, row in enumerate(rows):
            for ci, cell in enumerate(row):
                for pat, label in forbidden_patterns:
                    if re.search(pat, cell, flags=re.IGNORECASE):
                        issues.append(f"Table {tidx} ({ri},{ci}) matched forbidden [{label}]: {cell[:120]}")
    return issues


def check_citations_and_refs(doc: Document):
    ref_idx = None
    for i, p in enumerate(doc.paragraphs):
        if p.text.strip().lower() == "references":
            ref_idx = i
            break
    if ref_idx is None:
        return ["Missing References heading"]

    ref_paras = [p for p in doc.paragraphs[ref_idx + 1:] if p.text.strip()]
    n_refs = len(ref_paras)
    body_text = "\n".join(p.text for p in doc.paragraphs[:ref_idx]) + "\n" + "\n".join(
        c.text for tbl in doc.tables for r in tbl.rows for c in r.cells
    )

    cited = Counter()
    for m in re.finditer(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]", body_text):
        inner = m.group(1)
        if inner.strip() in {"0, 1", "0,1"}:
            continue
        for part in re.split(r"\s*,\s*", inner):
            if "-" in part or "–" in part:
                a, b = [int(x.strip()) for x in re.split(r"[-–]", part)]
                for k in range(a, b + 1):
                    cited[k] += 1
            elif part.strip().isdigit():
                cited[int(part.strip())] += 1

    issues = []
    uncited = [k for k in range(1, n_refs + 1) if cited[k] == 0]
    out_of_range = [k for k in cited if k < 1 or k > n_refs]
    if uncited:
        issues.append(f"Uncited references in [1..{n_refs}]: {uncited}")
    if out_of_range:
        issues.append(f"Out-of-range citation indices (max {n_refs}): {sorted(out_of_range)}")
    return issues, n_refs, dict(sorted(cited.items()))


def check_caption_sequence(doc: Document):
    fig_caps = []
    tbl_caps = []
    for i, p in enumerate(doc.paragraphs):
        t = p.text.strip()
        mf = re.match(r"^Figure\s+(\d+)\.", t)
        mt = re.match(r"^Table\s+(\d+)\.", t)
        if mf:
            fig_caps.append(int(mf.group(1)))
        if mt:
            tbl_caps.append(int(mt.group(1)))

    issues = []
    if fig_caps != list(range(1, len(fig_caps) + 1)):
        issues.append(f"Non-sequential Figure captions: {fig_caps}")
    if tbl_caps != list(range(1, len(tbl_caps) + 1)):
        issues.append(f"Non-sequential Table captions: {tbl_caps}")

    body_text = "\n".join(p.text for p in doc.paragraphs)
    for m in re.finditer(r"\bFigures?\s+(\d+)", body_text):
        num = int(m.group(1))
        if fig_caps and num > max(fig_caps):
            issues.append(f"Dangling reference to Figure {num} (max={max(fig_caps)})")
    for m in re.finditer(r"\bTables?\s+(\d+)", body_text):
        num = int(m.group(1))
        if tbl_caps and num > max(tbl_caps):
            issues.append(f"Dangling reference to Table {num} (max={max(tbl_caps)})")
    return issues, fig_caps, tbl_caps


def check_highlights(clean_path: Path, hl_path: Path):
    doc_c = Document(clean_path)
    doc_h = Document(hl_path)
    hl_in_clean = len(doc_c._element.findall(f".//{W_NS}highlight"))
    hl_in_hl = len(doc_h._element.findall(f".//{W_NS}highlight"))
    non_yellow = [
        el.get(f"{W_NS}val")
        for el in doc_h._element.findall(f".//{W_NS}highlight")
        if el.get(f"{W_NS}val") != "yellow"
    ]
    issues = []
    if hl_in_clean != 0:
        issues.append(f"Clean docx still has {hl_in_clean} highlights!")
    if hl_in_hl == 0:
        issues.append("Highlighted docx has 0 highlights!")
    if non_yellow:
        issues.append(f"Highlighted docx has non-yellow highlights: {set(non_yellow)}")
    return issues, hl_in_clean, hl_in_hl


def check_table_numbers_against_json(tbl_texts, paper_tables_json: Path):
    if not paper_tables_json.exists():
        return [f"Missing {paper_tables_json}"]
    spec = json.loads(paper_tables_json.read_text(encoding="utf-8"))
    issues = []
    for key, exp_rows in spec.get("tables_exact", {}).items():
        t_idx = int(key.split("_")[1])
        matching = [rows for ti, rows in tbl_texts if ti == t_idx]
        if not matching:
            issues.append(f"Table {t_idx} missing in docx")
            continue
        actual_rows = matching[0]
        if len(actual_rows) != len(exp_rows):
            issues.append(f"Table {t_idx} row count mismatch: docx={len(actual_rows)} vs json={len(exp_rows)}")
            continue
        for ri, (ar, er) in enumerate(zip(actual_rows, exp_rows)):
            ar_n = [re.sub(r"\s+", " ", c.strip()) for c in ar]
            er_n = [re.sub(r"\s+", " ", str(c).strip()) for c in er]
            if ar_n != er_n:
                issues.append(f"Table {t_idx} row {ri} mismatch:\n  docx={ar_n}\n  json={er_n}")
    return issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--highlighted", required=True)
    ap.add_argument("--response", required=True)
    ap.add_argument("--paper-tables", default=str(REV_DIR / "results" / "paper_tables.json"))
    args = ap.parse_args()

    all_issues = []
    for tag, path, allow_shap in [
        ("CLEAN", Path(args.clean), False),
        ("HIGHLIGHTED", Path(args.highlighted), False),
        ("RESPONSE", Path(args.response), True),
    ]:
        doc, paras, tbls = extract_all_text(path)
        if tag == "RESPONSE":
            filtered_tbls = []
            for ti, rows in tbls:
                kept = [r for r in rows if not (len(r) >= 2 and r[0].strip().startswith("Comment"))]
                filtered_tbls.append((ti, kept))
            forb = check_forbidden(paras, filtered_tbls, allow_shap_note=allow_shap)
        else:
            forb = check_forbidden(paras, tbls, allow_shap_note=allow_shap)
        all_issues.extend([f"[{tag}] {x}" for x in forb])
        if tag in {"CLEAN", "HIGHLIGHTED"}:
            res = check_citations_and_refs(doc)
            if isinstance(res, list):
                all_issues.extend([f"[{tag}] {x}" for x in res])
            else:
                ci, n_refs, _ = res
                all_issues.extend([f"[{tag}] {x}" for x in ci])
            si, figs, dtbls = check_caption_sequence(doc)
            all_issues.extend([f"[{tag}] {x}" for x in si])
            ti = check_table_numbers_against_json(tbls, Path(args.paper_tables))
            all_issues.extend([f"[{tag}] {x}" for x in ti])

    hi, h_c, h_h = check_highlights(Path(args.clean), Path(args.highlighted))
    all_issues.extend(hi)

    report = {
        "highlights_clean": h_c,
        "highlights_highlighted": h_h,
        "issue_count": len(all_issues),
        "issues": all_issues,
    }
    print(json.dumps(report, indent=2))
    if all_issues:
        sys.exit(1)


if __name__ == "__main__":
    main()
