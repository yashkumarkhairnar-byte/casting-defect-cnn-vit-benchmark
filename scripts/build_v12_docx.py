"""Phase 9: Build Manuscript_v12_highlighted.docx, Manuscript_v12_clean.docx, and Change_Log.md from single-source results."""
from __future__ import annotations

import copy
import csv
import difflib
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from docx import Document
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt
from PIL import Image

REV_DIR = Path(r"D:\College\Research paper (Y-)\CASTING\revision_v12")
INPUT_DOCX = REV_DIR / "inputs" / "Manuscript_v11.docx"
FINAL_DIR = REV_DIR / "final"
RESULTS_DIR = REV_DIR / "results"
FIG_DIR = REV_DIR / "figures"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


# ---------------------------------------------------------------------------
# Data loading (Single Source of Truth)
# ---------------------------------------------------------------------------
def load_all_results() -> dict:
    summary_rows = list(csv.DictReader((RESULTS_DIR / "summary_metrics.csv").open(encoding="utf-8")))
    mcnemar_rows = list(csv.DictReader((RESULTS_DIR / "mcnemar_summary.csv").open(encoding="utf-8")))
    paper_tables = json.loads((RESULTS_DIR / "paper_tables.json").read_text(encoding="utf-8"))
    raw_latency = json.loads((RESULTS_DIR / "latency_protocol_o.json").read_text(encoding="utf-8"))
    latency = {}
    for m, lv in raw_latency.items():
        latency[m] = {
            "forward_median_ms": lv["forward_only"]["median_ms"],
            "forward_iqr_ms": lv["forward_only"]["iqr_ms"],
            "end_to_end_median_ms": lv["end_to_end"]["median_ms"],
            "end_to_end_iqr_ms": lv["end_to_end"]["iqr_ms"],
        }
    for cm in ("svm_hog", "rf_hog"):
        cj = json.loads((RESULTS_DIR / "runs" / "protocol_o" / f"{cm}_seed42.json").read_text(encoding="utf-8"))
        latency[cm] = {
            "end_to_end_median_ms": cj["latency_cpu"]["median_ms"],
            "end_to_end_iqr_ms": cj["latency_cpu"]["iqr_ms"],
        }
    calib = json.loads((RESULTS_DIR / "calibration_summary.json").read_text(encoding="utf-8"))
    robust = json.loads((RESULTS_DIR / "robustness_summary.json").read_text(encoding="utf-8"))
    leakage = json.loads((RESULTS_DIR / "neighbor_leakage_breakdown.json").read_text(encoding="utf-8"))
    legacy = json.loads((RESULTS_DIR / "legacy_audit_summary.json").read_text(encoding="utf-8"))
    saliency = json.loads((RESULTS_DIR / "saliency_summary.json").read_text(encoding="utf-8"))
    clust = json.loads((RESULTS_DIR / "phase1_clustering_report.json").read_text(encoding="utf-8"))
    inv = json.loads((RESULTS_DIR / "phase1_inventory_summary.json").read_text(encoding="utf-8"))
    hss_audit = json.loads((RESULTS_DIR / "phase5_hss_iad_audit.json").read_text(encoding="utf-8"))

    by_pm: Dict[Tuple[str, str], dict] = {}
    for r in summary_rows:
        by_pm[(r["protocol"], r["model"])] = r
    mc_pm: Dict[Tuple[str, str, str], dict] = {}
    for r in mcnemar_rows:
        mc_pm[(r["protocol"], r["model1"], r["model2"])] = r
    leak_m = {x["model"]: x for x in leakage}

    param_audits = {}
    for p in sorted(RESULTS_DIR.glob("param_audit_protocol_o_*_seed42.json")):
        jd = json.loads(p.read_text(encoding="utf-8"))
        param_audits[jd["model"]] = jd

    return {
        "by_pm": by_pm,
        "mc_pm": mc_pm,
        "tables": paper_tables["tables_exact"],
        "latency": latency,
        "calib": calib,
        "robust": robust,
        "leak_m": leak_m,
        "legacy": legacy,
        "saliency": saliency,
        "clust": clust,
        "inv": inv,
        "hss_audit": hss_audit,
        "param_audits": param_audits,
    }


# ---------------------------------------------------------------------------
# XML Helpers
# ---------------------------------------------------------------------------
def strip_all_highlights(doc: Document) -> int:
    count = 0
    for hl in doc._element.findall(f".//{{{W_NS}}}highlight"):
        parent = hl.getparent()
        if parent is not None:
            parent.remove(hl)
            count += 1
    return count


def unwrap_or_clean_sdts(doc: Document, deletions: List[str]) -> None:
    """Remove empty template-remnant SDTs and unwrap inline citation SDTs."""
    for sdt in list(doc._element.body.findall(f".//{{{W_NS}}}sdt")):
        txt = "".join(t.text or "" for t in sdt.findall(f".//{{{W_NS}}}t")).strip()
        parent = sdt.getparent()
        if parent is None:
            continue
        idx = list(parent).index(sdt)
        if "Click or tap here to enter text" in txt:
            deletions.append(f"Removed template placeholder SDT: '{txt}'")
            parent.remove(sdt)
        else:
            content = sdt.find(f"{{{W_NS}}}sdtContent")
            if content is not None:
                for offset, child in enumerate(list(content)):
                    parent.insert(idx + offset, child)
            parent.remove(sdt)


def make_rpr(base_rpr: Optional[OxmlElement], highlight: bool, bold: Optional[bool] = None,
             size_half_pt: Optional[int] = 24, italic: Optional[bool] = None) -> OxmlElement:
    rpr = copy.deepcopy(base_rpr) if base_rpr is not None else OxmlElement("w:rPr")
    for old_hl in rpr.findall(qn("w:highlight")):
        rpr.remove(old_hl)
    if bold is True:
        if rpr.find(qn("w:b")) is None:
            rpr.append(OxmlElement("w:b"))
        if rpr.find(qn("w:bCs")) is None:
            rpr.append(OxmlElement("w:bCs"))
    elif bold is False:
        for btag in ("w:b", "w:bCs"):
            for b in rpr.findall(qn(btag)):
                rpr.remove(b)
    if italic is True and rpr.find(qn("w:i")) is None:
        rpr.append(OxmlElement("w:i"))
    if size_half_pt is not None:
        for tag in ("w:sz", "w:szCs"):
            el = rpr.find(qn(tag))
            if el is None:
                el = OxmlElement(tag)
                rpr.append(el)
            el.set(qn("w:val"), str(size_half_pt))
    if highlight:
        hl = OxmlElement("w:highlight")
        hl.set(qn("w:val"), "yellow")
        rpr.append(hl)
    return rpr


def make_run(text: str, base_rpr: Optional[OxmlElement], highlight: bool,
             bold: Optional[bool] = None, size_half_pt: Optional[int] = 24,
             italic: Optional[bool] = None) -> OxmlElement:
    r = OxmlElement("w:r")
    r.append(make_rpr(base_rpr, highlight=highlight, bold=bold, size_half_pt=size_half_pt, italic=italic))
    t = OxmlElement("w:t")
    if text.startswith(" ") or text.endswith(" ") or "  " in text:
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    r.append(t)
    return r


def _strip_bold(rpr: Optional[OxmlElement]) -> Optional[OxmlElement]:
    if rpr is None:
        return None
    out = copy.deepcopy(rpr)
    for btag in ("w:b", "w:bCs"):
        for b in out.findall(qn(btag)):
            out.remove(b)
    return out


def get_base_rpr(p_el: OxmlElement, preserve_bold_if_heading: bool = True) -> Optional[OxmlElement]:
    txt = "".join(t.text or "" for t in p_el.findall(f".//{{{W_NS}}}t")).strip()
    is_short_heading = preserve_bold_if_heading and len(txt) < 120 and not txt.endswith(".")
    # Prefer a non-bold run unless this is clearly a short heading
    fallback = None
    for ch in p_el:
        if ch.tag == qn("w:r") and ch.find(qn("w:drawing")) is None:
            rpr = ch.find(qn("w:rPr"))
            if rpr is not None:
                if fallback is None:
                    fallback = copy.deepcopy(rpr)
                if rpr.find(qn("w:b")) is None:
                    return copy.deepcopy(rpr)
    if fallback is not None:
        return fallback if is_short_heading else _strip_bold(fallback)
    ppr = p_el.find(qn("w:pPr"))
    if ppr is not None and ppr.find(qn("w:rPr")) is not None:
        rpr = copy.deepcopy(ppr.find(qn("w:rPr")))
        return rpr if is_short_heading else _strip_bold(rpr)
    return None


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\S+|\s+", text)


def _merge_runs(spans: List[Tuple[str, bool]]) -> List[Tuple[str, bool]]:
    if not spans:
        return []
    merged: List[Tuple[str, bool]] = []
    for txt, hl in spans:
        if not txt:
            continue
        if merged and merged[-1][1] == hl:
            merged[-1] = (merged[-1][0] + txt, hl)
        else:
            merged.append((txt, hl))
    return merged


def diff_spans(old_text: str, new_text: str) -> Tuple[List[Tuple[str, bool]], List[str]]:
    """Return word-level (span_text, is_changed_or_inserted) tuples plus deleted chunks."""
    if old_text == new_text:
        return [(new_text, False)], []
    if not old_text.strip():
        return [(new_text, True)], []

    old_tok = _tokenize(old_text)
    new_tok = _tokenize(new_text)
    sm = difflib.SequenceMatcher(None, old_tok, new_tok, autojunk=False)
    spans: List[Tuple[str, bool]] = []
    deleted_chunks: List[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            spans.append(("".join(new_tok[j1:j2]), False))
        elif tag == "insert":
            spans.append(("".join(new_tok[j1:j2]), True))
        elif tag == "replace":
            spans.append(("".join(new_tok[j1:j2]), True))
            d = "".join(old_tok[i1:i2]).strip()
            if d:
                deleted_chunks.append(d)
        elif tag == "delete":
            d = "".join(old_tok[i1:i2]).strip()
            if d:
                deleted_chunks.append(d)
    # Trim pure-whitespace highlights at span edges if adjacent to unhighlighted text
    return _merge_runs(spans), deleted_chunks


def replace_paragraph_with_diff(p, new_text: str, section_tag: str, changelog: List[dict],
                                force_full_highlight: bool = False,
                                bold_prefix: Optional[str] = None) -> None:
    p_el = p._element
    old_text = p.text
    if not force_full_highlight and old_text == new_text and bold_prefix is None:
        return

    base_rpr = get_base_rpr(p_el, preserve_bold_if_heading=(bold_prefix is None))
    if force_full_highlight:
        spans = [(new_text, True)]
        deleted = [old_text.strip()] if old_text.strip() else []
    else:
        spans, deleted = diff_spans(old_text, new_text)

    # Split spans at exact end of bold_prefix so only the lead-in phrase is bold
    bold_end = len(bold_prefix) if (bold_prefix and new_text.startswith(bold_prefix)) else 0
    for ch in list(p_el):
        if ch.tag != qn("w:pPr") and ch.find(qn("w:drawing")) is None:
            p_el.remove(ch)

    cursor = 0
    for txt, hl in spans:
        end_c = cursor + len(txt)
        if bold_end > cursor and bold_end < end_c:
            cut = bold_end - cursor
            p_el.append(make_run(txt[:cut], base_rpr, highlight=hl, bold=True))
            p_el.append(make_run(txt[cut:], base_rpr, highlight=hl, bold=False))
        elif end_c <= bold_end:
            p_el.append(make_run(txt, base_rpr, highlight=hl, bold=True))
        else:
            b_flag = False if bold_end > 0 else None
            p_el.append(make_run(txt, base_rpr, highlight=hl, bold=b_flag))
        cursor = end_c

    changelog.append({
        "section": section_tag,
        "old_preview": old_text[:180],
        "new_preview": new_text[:180],
        "deleted": deleted,
    })


def replace_paragraph_preserve_omml(
    p,
    new_segments: List[Tuple[str, object]],  # ("text", new_str) or ("omml_idx", idx_in_para, new_omml_text_or_None)
    section_tag: str,
    changelog: List[dict],
) -> None:
    """Edit a paragraph containing inline <m:oMath> while keeping OMML structure and highlighting changed parts."""
    p_el = p._element
    base_rpr = get_base_rpr(p_el)
    old_ommls = [ch for ch in list(p_el) if ch.tag == f"{{{M_NS}}}oMath"]

    # Extract old text segments between oMath elements
    old_text_chunks: List[str] = []
    cur: List[str] = []
    for ch in p_el:
        if ch.tag == qn("w:r"):
            cur.append("".join(t.text or "" for t in ch.findall(f".//{{{W_NS}}}t")))
        elif ch.tag == f"{{{M_NS}}}oMath":
            old_text_chunks.append("".join(cur))
            cur = []
    old_text_chunks.append("".join(cur))

    old_full_txt = p.text
    for ch in list(p_el):
        if ch.tag != qn("w:pPr"):
            p_el.remove(ch)

    txt_cursor = 0
    deleted_all: List[str] = []
    new_full_parts: List[str] = []
    for seg in new_segments:
        if seg[0] == "text":
            new_s = seg[1]
            new_full_parts.append(new_s)
            old_s = old_text_chunks[txt_cursor] if txt_cursor < len(old_text_chunks) else ""
            txt_cursor += 1
            spans, deleted = diff_spans(old_s, new_s)
            deleted_all.extend(deleted)
            for s_txt, hl in spans:
                p_el.append(make_run(s_txt, base_rpr, highlight=hl))
        elif seg[0] == "omml":
            _, o_idx, replace_pair = seg
            om = copy.deepcopy(old_ommls[o_idx])
            if replace_pair is not None:
                old_tok, new_tok = replace_pair
                for mr in om.findall(f".//{{{M_NS}}}r"):
                    mt = mr.find(f"{{{M_NS}}}t")
                    if mt is not None and mt.text and old_tok in mt.text:
                        mt.text = mt.text.replace(old_tok, new_tok)
                        wrpr = mr.find(f"{{{W_NS}}}rPr")
                        if wrpr is None:
                            wrpr = OxmlElement("w:rPr")
                            mr.insert(0, wrpr)
                        if wrpr.find(f"{{{W_NS}}}highlight") is None:
                            hl = OxmlElement("w:highlight")
                            hl.set(qn("w:val"), "yellow")
                            wrpr.append(hl)
                        deleted_all.append(f"OMML:{old_tok}->{new_tok}")
            p_el.append(om)

    changelog.append({
        "section": section_tag,
        "old_preview": old_full_txt[:180],
        "new_preview": "".join(new_full_parts)[:180],
        "deleted": deleted_all,
    })


def clear_image_para_indents_and_center(p) -> None:
    ppr = p._element.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr")
        p._element.insert(0, ppr)
    for old_ind in ppr.findall(qn("w:ind")):
        ppr.remove(old_ind)
    ind = OxmlElement("w:ind")
    ind.set(qn("w:left"), "0")
    ind.set(qn("w:right"), "0")
    ind.set(qn("w:firstLine"), "0")
    ppr.append(ind)
    for old_jc in ppr.findall(qn("w:jc")):
        ppr.remove(old_jc)
    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), "center")
    ppr.append(jc)


def replace_image_in_paragraph(doc: Document, p, img_path: Path, target_width_in: float = 6.1) -> None:
    """Replace the image binary in p's drawing blip and scale extent proportionally."""
    clear_image_para_indents_and_center(p)
    target_width_in = min(target_width_in, 6.27)
    blips = p._element.findall(f".//{{{A_NS}}}blip")
    if not blips:
        raise RuntimeError(f"No blip found in paragraph: {p.text[:50]}")
    r_id = blips[0].get(f"{{{R_NS}}}embed")
    part = doc.part.related_parts[r_id]
    part._blob = img_path.read_bytes()

    with Image.open(img_path) as im:
        w_px, h_px = im.size
    cx = int(target_width_in * 914400)
    cy = int(cx * (h_px / w_px))
    max_h_emu = int(8.2 * 914400)
    if cy > max_h_emu:
        cy = max_h_emu
        cx = int(cy * (w_px / h_px))
    for sr in p._element.findall(f".//{{{A_NS}}}srcRect"):
        sr.attrib.clear()
    for ext in p._element.findall(f".//{{{WP_NS}}}extent"):
        ext.set("cx", str(cx))
        ext.set("cy", str(cy))
    for ext in p._element.findall(f".//{{{A_NS}}}ext"):
        # Resize only graphic spPr extents that hold picture dimensions (> 100k EMU)
        cur_cx = int(ext.get("cx", "0") or 0)
        if cur_cx > 100000:
            ext.set("cx", str(cx))
            ext.set("cy", str(cy))


def set_compact_table_margins(tbl_el: OxmlElement, lr_dxa: int = 35, tb_dxa: int = 22) -> None:
    tblPr = tbl_el.find(qn("w:tblPr"))
    if tblPr is None:
        tblPr = OxmlElement("w:tblPr")
        tbl_el.insert(0, tblPr)
    for old_m in tblPr.findall(qn("w:tblCellMar")):
        tblPr.remove(old_m)
    mar = OxmlElement("w:tblCellMar")
    for side, val in [("top", tb_dxa), ("bottom", tb_dxa), ("left", lr_dxa), ("right", lr_dxa)]:
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:w"), "0")
    tblW.set(qn("w:type"), "auto")


def _set_row_keep_props(tr_el: OxmlElement, is_header: bool) -> None:
    trPr = tr_el.find(qn("w:trPr"))
    if trPr is None:
        trPr = OxmlElement("w:trPr")
        tr_el.insert(0, trPr)
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))
    if is_header and trPr.find(qn("w:tblHeader")) is None:
        trPr.append(OxmlElement("w:tblHeader"))


def _compact_cell_ppr(p_el: OxmlElement) -> None:
    ppr = p_el.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr")
        p_el.insert(0, ppr)
    for old_jc in ppr.findall(qn("w:jc")):
        ppr.remove(old_jc)
    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), "left")
    ppr.append(jc)
    sp = ppr.find(qn("w:spacing"))
    if sp is None:
        sp = OxmlElement("w:spacing")
        ppr.append(sp)
    sp.set(qn("w:before"), "0")
    sp.set(qn("w:after"), "0")


def rebuild_existing_table(tbl, exact_rows: List[List[str]], total_width_in: float = 6.27,
                           font_pt: int = 12, col_weights: Optional[List[float]] = None,
                           lr_dxa: int = 32, tb_dxa: int = 20) -> List[str]:
    """Rewrite an existing python-docx Table with exact_rows and cell-level yellow highlight on changes."""
    # Snapshot old normalized cells per row/col
    old_rows = [[re.sub(r"\s+", " ", c.text.strip()) for c in r.cells] for r in tbl.rows]
    template_row = copy.deepcopy(tbl.rows[1]._tr if len(tbl.rows) > 1 else tbl.rows[0]._tr)
    header_row_xml = copy.deepcopy(tbl.rows[0]._tr)

    # Clear all rows
    tbl_el = tbl._element
    set_compact_table_margins(tbl_el, lr_dxa=lr_dxa, tb_dxa=tb_dxa)
    for tr in list(tbl_el.findall(qn("w:tr"))):
        tbl_el.remove(tr)

    ncols = len(exact_rows[0])
    if col_weights is None:
        col_weights = []
        for ci in range(ncols):
            max_len = max(len(str(r[ci])) for r in exact_rows)
            col_weights.append(max(6, min(36, max_len)))
    tot_w = sum(col_weights)
    col_twips = [int(round(total_width_in * 1440 * w / tot_w)) for w in col_weights]

    tbl_grid = tbl_el.find(qn("w:tblGrid"))
    if tbl_grid is not None:
        for gc in list(tbl_grid):
            tbl_grid.remove(gc)
        for w_tw in col_twips:
            gc = OxmlElement("w:gridCol")
            gc.set(qn("w:w"), str(w_tw))
            tbl_grid.append(gc)

    half_pt = font_pt * 2
    changes = []
    for ri, row_vals in enumerate(exact_rows):
        base_tr = copy.deepcopy(header_row_xml if ri == 0 else template_row)
        _set_row_keep_props(base_tr, is_header=(ri == 0))
        tcs = list(base_tr.findall(qn("w:tc")))
        while len(tcs) < ncols:
            base_tr.append(copy.deepcopy(tcs[-1]))
            tcs = list(base_tr.findall(qn("w:tc")))
        while len(tcs) > ncols:
            base_tr.remove(tcs[-1])
            tcs = list(base_tr.findall(qn("w:tc")))

        for ci, val in enumerate(row_vals):
            tc = tcs[ci]
            tcPr = tc.find(qn("w:tcPr"))
            if tcPr is None:
                tcPr = OxmlElement("w:tcPr")
                tc.insert(0, tcPr)
            tcW = tcPr.find(qn("w:tcW"))
            if tcW is None:
                tcW = OxmlElement("w:tcW")
                tcPr.insert(0, tcW)
            tcW.set(qn("w:w"), str(col_twips[ci]))
            tcW.set(qn("w:type"), "dxa")

            new_val = str(val).strip()
            old_val = old_rows[ri][ci] if (ri < len(old_rows) and ci < len(old_rows[ri])) else None
            changed = (old_val != re.sub(r"\s+", " ", new_val))
            if changed:
                changes.append(f"r{ri}c{ci}: '{old_val}' -> '{new_val}'")

            # Rewrite paragraph inside tc
            ps = list(tc.findall(qn("w:p")))
            p_el = ps[0] if ps else OxmlElement("w:p")
            for extra_p in ps[1:]:
                tc.remove(extra_p)
            if not ps:
                tc.append(p_el)
            base_rpr = get_base_rpr(p_el)
            for ch in list(p_el):
                if ch.tag != qn("w:pPr"):
                    p_el.remove(ch)
            _compact_cell_ppr(p_el)
            p_el.append(make_run(
                new_val,
                base_rpr,
                highlight=changed,
                bold=(ri == 0),
                size_half_pt=half_pt,
            ))
        tbl_el.append(base_tr)
    return changes


def make_styled_paragraph(text: str, style_id: Optional[str] = None, bold: bool = False,
                          highlight: bool = True, align: Optional[str] = None,
                          space_before: int = 80, space_after: int = 80,
                          size_half_pt: int = 24, bold_prefix: Optional[str] = None) -> OxmlElement:
    p = OxmlElement("w:p")
    pPr = OxmlElement("w:pPr")
    if style_id:
        pst = OxmlElement("w:pStyle")
        pst.set(qn("w:val"), style_id)
        pPr.append(pst)
    sp = OxmlElement("w:spacing")
    sp.set(qn("w:before"), str(space_before))
    sp.set(qn("w:after"), str(space_after))
    sp.set(qn("w:line"), "276")
    sp.set(qn("w:lineRule"), "auto")
    pPr.append(sp)
    if align:
        jc = OxmlElement("w:jc")
        jc.set(qn("w:val"), align)
        pPr.append(jc)
    p.append(pPr)
    if bold_prefix and text.startswith(bold_prefix):
        p.append(make_run(bold_prefix, None, highlight=highlight, bold=True, size_half_pt=size_half_pt))
        rest = text[len(bold_prefix):]
        if rest:
            p.append(make_run(rest, None, highlight=highlight, bold=False, size_half_pt=size_half_pt))
    else:
        p.append(make_run(text, None, highlight=highlight, bold=bold, size_half_pt=size_half_pt))
    return p


def insert_new_table_after(anchor_el: OxmlElement, exact_rows: List[List[str]],
                           template_tbl: OxmlElement, total_width_in: float = 6.27,
                           font_pt: int = 12, col_weights: Optional[List[float]] = None,
                           lr_dxa: int = 32, tb_dxa: int = 20) -> OxmlElement:
    new_tbl = copy.deepcopy(template_tbl)
    rebuild_existing_table_el(new_tbl, exact_rows, total_width_in=total_width_in, font_pt=font_pt,
                              col_weights=col_weights, lr_dxa=lr_dxa, tb_dxa=tb_dxa)
    anchor_el.addnext(new_tbl)
    return new_tbl


def rebuild_existing_table_el(tbl_el: OxmlElement, exact_rows: List[List[str]],
                              total_width_in: float = 6.27, font_pt: int = 12,
                              col_weights: Optional[List[float]] = None,
                              lr_dxa: int = 32, tb_dxa: int = 20) -> None:
    set_compact_table_margins(tbl_el, lr_dxa=lr_dxa, tb_dxa=tb_dxa)
    trs = list(tbl_el.findall(qn("w:tr")))
    header_tr = copy.deepcopy(trs[0])
    body_tr = copy.deepcopy(trs[1] if len(trs) > 1 else trs[0])
    for tr in trs:
        tbl_el.remove(tr)

    ncols = len(exact_rows[0])
    if col_weights is None:
        col_weights = [max(6, min(36, max(len(str(r[ci])) for r in exact_rows))) for ci in range(ncols)]
    tot_w = sum(col_weights)
    col_twips = [int(round(total_width_in * 1440 * w / tot_w)) for w in col_weights]

    tbl_grid = tbl_el.find(qn("w:tblGrid"))
    if tbl_grid is not None:
        for gc in list(tbl_grid):
            tbl_grid.remove(gc)
        for w_tw in col_twips:
            gc = OxmlElement("w:gridCol")
            gc.set(qn("w:w"), str(w_tw))
            tbl_grid.append(gc)

    half_pt = font_pt * 2
    for ri, row_vals in enumerate(exact_rows):
        tr = copy.deepcopy(header_tr if ri == 0 else body_tr)
        _set_row_keep_props(tr, is_header=(ri == 0))
        tcs = list(tr.findall(qn("w:tc")))
        while len(tcs) < ncols:
            tr.append(copy.deepcopy(tcs[-1]))
            tcs = list(tr.findall(qn("w:tc")))
        while len(tcs) > ncols:
            tr.remove(tcs[-1])
            tcs = list(tr.findall(qn("w:tc")))

        for ci, val in enumerate(row_vals):
            tc = tcs[ci]
            tcPr = tc.find(qn("w:tcPr"))
            if tcPr is None:
                tcPr = OxmlElement("w:tcPr")
                tc.insert(0, tcPr)
            tcW = tcPr.find(qn("w:tcW"))
            if tcW is None:
                tcW = OxmlElement("w:tcW")
                tcPr.insert(0, tcW)
            tcW.set(qn("w:w"), str(col_twips[ci]))
            tcW.set(qn("w:type"), "dxa")

            ps = list(tc.findall(qn("w:p")))
            p_el = ps[0] if ps else OxmlElement("w:p")
            for extra in ps[1:]:
                tc.remove(extra)
            if not ps:
                tc.append(p_el)
            base_rpr = get_base_rpr(p_el)
            for ch in list(p_el):
                if ch.tag != qn("w:pPr"):
                    p_el.remove(ch)
            _compact_cell_ppr(p_el)
            p_el.append(make_run(str(val).strip(), base_rpr, highlight=True, bold=(ri == 0), size_half_pt=half_pt))
        tbl_el.append(tr)


def insert_new_figure_after(doc: Document, anchor_el: OxmlElement, img_path: Path,
                            caption_text: str, width_in: float = 6.1) -> OxmlElement:
    """Create a centered paragraph with an embedded image followed by a yellow-highlighted caption paragraph."""
    p_img = doc.add_paragraph()
    p_img_el = p_img._element
    # Move p_img_el right after anchor_el
    p_img_el.getparent().remove(p_img_el)
    anchor_el.addnext(p_img_el)
    clear_image_para_indents_and_center(p_img)
    width_in = min(width_in, 6.27)
    run = p_img.add_run()
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    h_in = width_in * (h_px / w_px)
    if h_in > 7.8:
        h_in = 7.8
        width_in = h_in * (w_px / h_px)
    run.add_picture(str(img_path), width=Inches(width_in), height=Inches(h_in))

    p_cap = make_styled_paragraph(caption_text, bold=False, highlight=True, align="center", space_before=60, space_after=140, size_half_pt=24)
    p_img_el.addnext(p_cap)
    return p_cap


def split_p113_caption(doc: Document, p113_el: OxmlElement, p114_el: OxmlElement,
                       caption_text: str, changelog: List[dict]) -> None:
    """Keep drawing in P113 clean (no stray caption text) and put Figure 3 caption in P114."""
    old_cap = "".join(t.text or "" for t in p113_el.findall(f".//{{{W_NS}}}t")).strip()
    for r in list(p113_el.findall(qn("w:r"))):
        if r.find(qn("w:drawing")) is None:
            p113_el.remove(r)
    # Put Figure 3 caption into P114 (previously '\n')
    base_rpr = get_base_rpr(p113_el)
    for ch in list(p114_el):
        if ch.tag != qn("w:pPr"):
            p114_el.remove(ch)
    spans, deleted = diff_spans(old_cap, caption_text)
    for txt, hl in spans:
        p114_el.append(make_run(txt, base_rpr, highlight=hl))
    changelog.append({
        "section": "Section 4.1 / Figure 3 Caption",
        "old_preview": old_cap,
        "new_preview": caption_text,
        "deleted": deleted,
    })


def append_references(doc: Document, ref_template_p, new_refs: List[str], changelog: List[dict]) -> None:
    anchor = ref_template_p._element
    base_ppr = copy.deepcopy(anchor.find(qn("w:pPr")))
    base_rpr = get_base_rpr(anchor)
    for i, ref_txt in enumerate(new_refs, start=42):
        new_p = OxmlElement("w:p")
        if base_ppr is not None:
            new_p.append(copy.deepcopy(base_ppr))
        new_p.append(make_run(ref_txt, base_rpr, highlight=True))
        anchor.addnext(new_p)
        anchor = new_p
        changelog.append({
            "section": f"References [{i}] (Added)",
            "old_preview": "<none>",
            "new_preview": ref_txt[:180],
            "deleted": [],
        })


# ---------------------------------------------------------------------------
# Main Document Revision Assembler
# ---------------------------------------------------------------------------
def build_v12() -> None:
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    d = load_all_results()
    doc = Document(INPUT_DOCX)

    changelog: List[dict] = []
    deletions: List[str] = []

    n_old_hl = strip_all_highlights(doc)
    unwrap_or_clean_sdts(doc, deletions)
    print(f"Stripped {n_old_hl} legacy v11 highlights; cleaned SDTs ({len(deletions)} template SDTs removed).")

    ps = doc.paragraphs
    by_pm = d["by_pm"]
    mc_pm = d["mc_pm"]
    lat = d["latency"]
    cal = d["calib"]
    rob = d["robust"]
    leak_m = d["leak_m"]
    leg = d["legacy"]
    sal = d["saliency"]
    clust = d["clust"]
    hss_a = d["hss_audit"]
    pa = d["param_audits"]

    # Helper to format Protocol O metric M+-SD
    def fm(proto, model, col="accuracy", mult=1.0, dec=2):
        r = by_pm[(proto, model)]
        m = float(r[f"{col}_mean"]) * mult
        sd = float(r[f"{col}_sd"]) * mult
        return f"{m:.{dec}f} ± {sd:.{dec}f}" if float(r["n_seeds"]) > 1 else f"{m:.{dec}f}"

    def fmean(proto, model, col="accuracy", mult=1.0, dec=2):
        r = by_pm[(proto, model)]
        return f"{float(r[f'{col}_mean']) * mult:.{dec}f}"

    def ftci(proto, model):
        r = by_pm[(proto, model)]
        return f"{float(r['accuracy_tci_low']):.2f}–{float(r['accuracy_tci_high']):.2f}%"

    def wilson_upper_pct(k: float, n: int, z: float = 1.959963984540054) -> float:
        p = k / n
        denom = 1.0 + z * z / n
        center = (p + z * z / (2.0 * n)) / denom
        half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
        return 100.0 * min(1.0, center + half)

    # ---------------- ABSTRACT (P006..P008, ~248 words) ----------------
    replace_paragraph_with_diff(
        ps[6],
        (
            "Automated casting inspection requires reliable defect detection alongside controlled data splits and compute-aware "
            "selection. We benchmark a CNN–Vision Transformer (CNN–ViT) classifier on the 7,348-image Dabhi pump-impeller dataset "
            "across three protocols—Protocol O (official 715-image test set; group-stratified 5,637/996 train/validation split), "
            "Protocol F (604 non-duplicate test images), and Protocol G (70/15/15 cluster-grouped 5,142/1,103/1,103 split)—plus "
            "external HSS-IAD casting data (1,309/437/437; 4.35% defective). CNN–ViT (ResNet-50 conv1–layer3, 1×1 projection, "
            "verified-updated positional embedding, four-layer Transformer, MLP; 21.91M parameters) is compared over five seeds "
            "against Matched ResNet-50, two ablations, standalone DeiT-Small, and seven additional baselines."
        ),
        "Abstract (P006)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[7],
        (
            f"On Protocol O (n = 715), Matched ResNet-50 ({fm('protocol_o','resnet50_matched')}%, 95% t-CI "
            f"{ftci('protocol_o','resnet50_matched')}) and Transformer-free Ablation A ({fm('protocol_o','ablation_a')}%, 8.81M "
            f"parameters, {lat['ablation_a']['end_to_end_median_ms']:.2f} ms end-to-end) match or exceed CNN–ViT "
            f"({fm('protocol_o','cnn_vit')}%, F1 {fm('protocol_o','cnn_vit','f1')}%, "
            f"{lat['cnn_vit']['end_to_end_median_ms']:.2f} ms) and DeiT-Small ({fm('protocol_o','deit_small')}%), with no "
            f"Holm-adjusted exact McNemar difference significant (all p >= "
            f"{float(mc_pm[('protocol_o','cnn_vit','resnet50_matched')]['min_p_holm']):.3f}; CNN–ViT vs. Ablation A: "
            f"{float(mc_pm[('protocol_o','cnn_vit','ablation_a')]['mean_acc_diff_pp']):+.3f} pp). Near-duplicates affect 111/715 "
            f"(15.52%) official test images. On grouped Protocol G (n = 1,103), ImageNet-pretrained ResNet, DeiT, and fusion "
            f"models reach 99.91%–99.96%; CNN–ViT outperforms Custom CNN ({fm('protocol_g','custom_cnn')}%) in 4/5 seeds "
            f"(Holm p < 0.05). Under σ = 0.10 Gaussian noise, DeiT-Small retains {rob['deit_small']['gauss_noise_0.10']['mean']:.2f}% "
            f"accuracy versus {rob['cnn_vit']['gauss_noise_0.10']['mean']:.2f}% for CNN–ViT. On HSS-IAD, zero-shot transfer collapses "
            f"(53.12%–58.25%), whereas supervised ResNet-50 Matched ({fm('hss_iad_supervised','resnet50_matched')}%, F1 "
            f"{fm('hss_iad_supervised','resnet50_matched','f1')}%) and CNN–ViT ({fm('hss_iad_supervised','cnn_vit')}%, F1 "
            f"{fm('hss_iad_supervised','cnn_vit','f1')}%) outperform collapsed baselines (0% recall)."
        ),
        "Abstract (P007)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[8],
        (
            "Exploratory vanilla input-gradient saliency maps that passed parameter-randomization sanity checks provide "
            "qualitative visualizations without defect masks. Backbone fine-tuning depth drives clean impeller accuracy, "
            "while noise and class imbalance separate architectures."
        ),
        "Abstract (P008)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[10],
        (
            "Keywords: Classification of casting defects; convolutional neural network; vision transformer; near-duplicate "
            "leakage audit; ablation analysis; gradient-based saliency; quality inspection in manufacturing."
        ),
        "Keywords (P010)",
        changelog,
        bold_prefix="Keywords:",
    )

    # ---------------- SECTION 1 INTRODUCTION (P015..P029) ----------------
    replace_paragraph_with_diff(
        ps[15],
        (
            "In recent years, the development of deep learning methods for visual defect detection has gained popularity in many "
            "industries [8, 42]. Convolutional Neural Networks (CNNs) are adept at learning features across hierarchical spatial "
            "scales and produce high classification accuracy on casting-defect benchmarks [9]. Recent reviews also highlight "
            "persistent visual challenges across metallic and industrial surface inspection, including surface cracks, porosity, "
            "blowholes, variable contrast, and sensor degradation [42]. Researchers have applied custom CNNs, transfer learning "
            "(ResNet, VGG, EfficientNet), and specialized hierarchical architectures (HiDraNet), reporting accuracies between "
            "94% and 99.8% [8, 10–11]. However, critical methodological limitations hinder reliable manufacturing deployment. "
            "First, black-box defect classifiers offer little visibility into pixel-level sensitivity [12–13]. Second, hybrid "
            "architectures are rarely evaluated alongside component-level ablations isolating whether each added module is "
            "actually needed. Third, small accuracy differences near 99% are frequently reported over unreplicated training runs "
            "without group-aware duplicate auditing, multi-seed variance estimation, exact paired testing (McNemar's test [32, 33]), "
            "or multiplicity control [49]. Fourth, real-time latency claims often omit data-loading/preprocessing overhead, CPU "
            "feature-extraction cost, and non-clean perturbation robustness."
        ),
        "Section 1 Introduction (P015)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[17],
        (
            "ViTs exhibit different inductive biases than ConvNets by tokenizing images into non-overlapping patches and capturing "
            "long-range spatial relationships via self-attention [28]. While data-efficient strategies [19] and convolutional "
            "tokenization [20] allow Vision Transformers and hybrid CNN–Transformer models to train effectively on moderate-sized "
            "engineering datasets, visual industrial benchmarks span both image-level classification and multi-class bounding-box "
            "object detection frameworks (e.g., robotic visual inspection surveys [43] and attention-augmented YOLOv11 detectors "
            "comparing SA, LKA, and CBAM modules on pipeline surface defects [44]). Within binary casting-defect classification, "
            "however, hybrid CNN–Transformer designs have seldom been subjected to leakage-controlled, parameter-audited, "
            "ablation-controlled comparisons against fine-tuned CNNs and standalone Vision Transformers under identical training "
            "protocols."
        ),
        "Section 1 Introduction (P017)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[18],
        (
            "The need for explainability is growing as a prerequisite for deploying artificial intelligence in high-stakes "
            "manufacturing and quality-assurance settings [22]. Engineers need to know not only whether a classifier is accurate, "
            "but also whether its decisions rely on image regions plausibly connected to surface defects rather than background "
            "artefacts. Post-hoc attribution methods differ substantially: game-theoretic Shapley additive attribution [29] assigns "
            "contributions relative to background reference distributions, whereas vanilla input-gradient saliency [30] and "
            "Grad-CAM [31] visualize sensitivity with respect to input pixels or intermediate activation maps. Because sanity-check "
            "studies show saliency outputs can be insensitive to trained parameters [37], gradient maps in this work are treated "
            "strictly as exploratory qualitative visualizations verified with randomization checks rather than claims of Shapley "
            "attribution or physical defect localization."
        ),
        "Section 1 Introduction (P018)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[20],
        (
            "Image-based casting-defect inspection is now dominated by deep learning. CNN-based inspection methods [9], transfer "
            "learning from ImageNet-pretrained networks [10, 14, 46–48], and dedicated hierarchical architectures such as HiDraNet "
            "[8] have been applied to casting images. Lightweight MobileNetV2 variants have likewise proved effective across both "
            "four-class impeller inspection (98.17% [48]) and external textile pattern-recognition benchmarks (97.3% across 5,200 "
            "regional embroidery images [50]). Related studies compare CNN families for casting classification [12, 13], extend "
            "machine vision to die-cast and investment castings [11, 16], relate defect formation to microstructure [15], and "
            "evaluate external heterogeneous anomaly benchmarks such as HSS-IAD [45]. Broader manufacturing applications include "
            "predicting mechanical properties of large castings [23], analyzing continuous casting defects [24], and evaluating "
            "machining performance in hardened-steel turning using machine learning [21]. On the Dabhi pump-impeller benchmark "
            "[26], several prior studies already report accuracies above 98% (Section 4.8, Table 9), making outcomes sensitive "
            "to duplicate leakage and evaluation protocol."
        ),
        "Section 1.1 Related Work (P020)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[21],
        (
            "Vision Transformers model images as sequences of spatial patches using self-attention [28], with data-efficient "
            "training [19] and token-fusion schemes [20] improving sample efficiency. Although hybrid CNN–Transformer models are "
            "attractive in principle, prior casting-defect evaluations have largely lacked (i) near-duplicate and physical-part "
            "group leakage controls, (ii) controlled ablations isolating the Transformer encoder from backbone fine-tuning depth, "
            "and (iii) multi-seed variance, calibration, perturbation, and cross-dataset verification."
        ),
        "Section 1.1 Related Work (P021)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[22],
        (
            "Explainable AI has been surveyed across predictive maintenance [22], medical imaging [17], and general neural "
            "interpretability [18], commonly employing gradient-based saliency [30], Grad-CAM [31], and Shapley-value attribution "
            "[29]. However, parameter-randomization sanity checks show visual saliency cannot prove causal model reasoning without "
            "annotation validation [37]. At accuracies exceeding 99%, only a handful of test samples separate competing classifiers, "
            "necessitating Wilson/Clopper–Pearson intervals [34], multi-seed t-intervals, exact two-sided McNemar tests [32, 33], "
            "and Holm step-down multiplicity adjustment [49] to separate random seed variation from reproducible differences [33]."
        ),
        "Section 1.1 Related Work (P022)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[24],
        (
            "In summary, existing casting-inspection benchmarks leave four methodological gaps: (1) missing near-duplicate and "
            "group-aware split controls capable of quantifying the effect of augmented variants across train and test "
            "sets; (2) missing component ablations and parameter-matched Transformer baselines needed to determine whether "
            "self-attention adds value beyond convolutional fine-tuning; (3) incomplete multi-seed statistical testing, "
            "probability calibration, perturbation robustness, and cross-dataset validation; and (4) unmeasured end-to-end CPU/GPU "
            "inference latencies. We explicitly do not claim architectural novelty, as combining convolutional backbones with "
            "Transformer encoders is established in computer vision [19, 20, 28]. Instead, our contributions are empirical and "
            "methodological: (i) auditing near-duplicate leakage across all 7,348 Dabhi images and establishing three "
            "near-duplicate-audited protocols (O, F, and G) alongside the external HSS-IAD benchmark [45]; (ii) conducting a "
            "matched-backbone ablation chain (backbone-only Ablation A vs +1×1 projection Ablation B vs full CNN–ViT Fusion with "
            "verified-updated positional embedding) plus parameter-matched standalone DeiT-Small across five seeds; (iii) providing "
            "multi-seed statistical, perturbation-robustness, and calibration analyses demonstrating where self-attention confers "
            "noise tolerance (standalone DeiT-Small retaining 98.80% at σ = 0.10 Gaussian noise vs. 40.14%–51.07% for CNNs) versus "
            "where full-backbone ResNet fine-tuning matches or exceeds fusion (Dabhi Protocols O/F/G and exploratory supervised "
            "HSS-IAD runs where ResNet-50 Matched leads in F1 at 88.39%); (iv) quantifying end-to-end RTX 3050 GPU and CPU HOG "
            "latencies; and (v) releasing complete reproducible scripts, manifests, per-image predictions, and parameter audits."
        ),
        "Section 1.2 Research Gaps & Contributions (P024)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[25],
        (
            "Research objectives and questions. The practical motivation is to equip small and medium-sized foundries with "
            "transparent benchmarks balancing accuracy, robustness, and compute cost. Our five objectives are: (O1) auditing "
            "data duplicates and evaluating 12 classifiers across Protocols O and F, an 8-model core suite on cluster-grouped "
            "Protocol G and supervised HSS-IAD, and all 10 deep models zero-shot on HSS-IAD over five seeds (42–46); "
            "(O2) isolating Transformer contribution via matched-scope ResNet-50, Ablation A, Ablation B, CNN–ViT Fusion, and "
            "DeiT-Small under programmatic parameter auditing; (O3) quantifying statistical uncertainty using 5-seed t-intervals, "
            "Wilson/Clopper–Pearson bounds, and Holm-adjusted exact McNemar tests; (O4) measuring GPU forward/end-to-end and CPU "
            "HOG inference latencies alongside perturbation robustness and selective-prediction calibration; and (O5) documenting "
            "exploratory input-gradient saliency maps with parameter-randomization sanity checks. Accordingly, we investigate: "
            "(RQ1) Does CNN–ViT Fusion outperform matched CNN and standalone ViT baselines under near-duplicate-audited multi-seed "
            "evaluation and external class imbalance? (RQ2) What computational, calibration, and noise-robustness trade-offs "
            "accompany fusion versus simpler CNN or ViT models? (RQ3) What do sanity-checked vanilla gradient saliency maps reveal "
            "when evaluated across balanced outcomes and full-class test averages?"
        ),
        "Section 1.2 Research Objectives & Questions (P025)",
        changelog,
        bold_prefix="Research objectives and questions.",
    )
    replace_paragraph_with_diff(
        ps[26],
        "All three questions are answered directly through empirical experiments in Section 4.",
        "Section 1.2 RQ bridge (P026)",
        changelog,
    )
    replace_paragraph_with_diff(ps[27], "", "Section 1.2 Deleted old RQ2 line (P027)", changelog)
    replace_paragraph_with_diff(ps[28], "", "Section 1.2 Deleted old RQ3 line (P028)", changelog)
    replace_paragraph_with_diff(
        ps[29],
        (
            "The remainder of this paper is organized as follows. Section 2 details the datasets, near-duplicate proxy clustering, "
            "leakage-controlled Protocols O, F, and G, external HSS-IAD data, and the corrected fusion architecture. Section 3 "
            "presents all 12 benchmark and ablation models, programmatic parameter audits, training configuration, statistical tests, "
            "latency/robustness/calibration protocols, and gradient-saliency sanity checks. Section 4 presents the multi-seed "
            "experimental results (4.1–4.8), consolidated leakage/ablation/robustness/external analyses (4.9), and limitations "
            "(4.10). Section 5 summarizes conclusions and future directions."
        ),
        "Section 1.2 Paper Organization (P029)",
        changelog,
    )

    # ---------------- SECTION 2 DATASET & ARCHITECTURE (P033..P046) ----------------
    replace_paragraph_with_diff(
        ps[33],
        (
            "The primary benchmark is the publicly available Kaggle Casting Product Image Dataset [26], comprising 7,348 images "
            "(300 × 300 pixels, monochrome-toned castings stored as 3-channel RGB JPEGs, pixel intensities 0–255) of submersible "
            "pump impellers cast by Pilot Technocast (Gujarat, India) under controlled overhead lighting using a Canon EOS 1300D "
            "under a Creative Commons CC BY-NC-ND 4.0 license. Because the dataset distributor applied offline augmentations before "
            "release without part identifiers, Section 2.3 and Section 4.9 explicitly audit exact and near-duplicate visual similarity "
            "to control cross-split leakage (see also Limitations, Section 4.10)."
        ),
        "Section 2.1 Dataset (P033)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[36],
        (
            "The evaluated hybrid CNN–Vision Transformer (CNN–ViT Fusion) couples a truncated ImageNet-1K pretrained ResNet-50 "
            "backbone with a four-layer Transformer encoder: (1) CNN Feature Extraction extracts a 14 × 14 × 1,024 feature map "
            "from conv1 through layer3 (conv4_x; 8,543,296 parameters) for 224 × 224 RGB-triplicate inputs; (2) Token Projection "
            "and Learned Positional Encoding apply a 1×1 Conv2d bottleneck (1,024 → 512 channels, 524,800 parameters), flatten to "
            "196 spatial tokens of dimension 512, and register a learnable parameter tensor pos_embed of shape (1, 196, 512) "
            "initialized from N(0, 0.02²) (100,352 parameters) explicitly in __init__ prior to optimizer initialization, ensuring "
            "that all 21,909,826 parameters across 184 tensors are trainable and actively updated during optimization (verified "
            "programmatically in Section 4.9, Table 10); (3) Vision Transformer Encoder applies four TransformerEncoderLayer "
            "blocks (8 heads, d_model = 512, FFN = 2,048, GELU, dropout = 0.1; 12,609,536 parameters) [39]; and (4) Classification "
            "Head performs mean pooling across the 196 output tokens followed by Linear(512 → 256)–ReLU–Dropout(0.3)–Linear(256 → 2) "
            "(131,842 parameters) and softmax normalization. Figure 1 illustrates the complete end-to-end evaluation pipeline."
        ),
        "Section 2.2 System Architecture (P036)",
        changelog,
    )
    replace_image_in_paragraph(doc, ps[37], FIG_DIR / "fig1_system_overview.png", target_width_in=6.4)
    replace_paragraph_with_diff(
        ps[38],
        (
            "Figure 1. End-to-end near-duplicate-audited evaluation framework and CNN–ViT Fusion architecture detailing Protocols O, F, "
            "and G, the 12-model controlled suite (including matched ResNet-50, Ablation A/B, and DeiT-Small), 5-seed statistical "
            "testing, robustness/latency profiling, external HSS-IAD evaluation, and sanity-checked gradient saliency."
        ),
        "Figure 1 Caption (P038)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[40],
        (
            "All deep models were implemented in PyTorch 2.11.0 [41] (CUDA 12.8; timm 1.0.32 for DeiT-Small) and trained on a "
            "single NVIDIA GeForce RTX 3050 Laptop GPU with 4 GB VRAM under pure FP32 precision without mixed-precision training. "
            "To fit the 4 GB VRAM budget while keeping an identical effective batch size of 32 across all architectures, CNN–ViT "
            "Fusion and VGG-16 used micro-batch size 16 with 2 gradient accumulation steps, whereas all other deep models used "
            "batch size 32 directly (Table 10). ImageNet-1K pretrained weights [40] initialized transfer backbones, while newly "
            "added projections, Transformer layers, and MLP heads were initialized randomly per seed."
        ),
        "Section 2.2 Environment & Hardware (P040)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[43],
        (
            "Data-integrity audit, deduplicated indexing, and auxiliary folder verification. To prevent duplicate file enumeration "
            "under case-insensitive Windows extensions (*.jpeg and *.JPEG), all models are trained and evaluated using a single "
            "canonical index keyed by os.path.normcase(os.path.realpath(path)) with hard assertions verifying exactly 6,633 unique "
            "training-folder images (3,758 defective, 2,875 acceptable) and 715 unique test-folder images (453 defective, 262 "
            "acceptable), with zero duplicate paths. Auditing the auxiliary casting_512x512 folder packaged in the same Kaggle "
            "archive (1,300 images: 781 defective, 519 acceptable) against the 7,348-image Dabhi 300×300 set yields ImageNet "
            "ResNet-50 nearest-neighbor cosine similarity of mean = 0.9619 (median = 0.9685, minimum = 0.9076; all 1,300/1,300 "
            "images >= 0.90), confirming it is a resized subset of the same pump-impeller collection rather than an independent "
            "dataset. In addition, deterministic inference on saved archival baseline checkpoints over the 715 unique test images "
            "provides an exact legacy verification record (CNN–ViT TP=452, FN=1, FP=0, TN=262; ResNet-50 FP=2, FN=2; McNemar b=3, "
            "c=0, exact p=0.25; Section 4.9)."
        ),
        "Section 2.3 Data Integrity (P043)",
        changelog,
        bold_prefix="Data-integrity audit, deduplicated indexing, and auxiliary folder verification.",
    )
    replace_paragraph_with_diff(
        ps[44],
        (
            f"Near-duplicate clustering and leakage quantification. Because filenames alone do not capture pre-release augmentations "
            f"(only 144 test filenames match same-class training stems), we audited visual overlap across all 7,348 images using "
            f"exact SHA-256 checksums, dihedral perceptual/difference hashes, and ImageNet-1K ResNet-50 global-average-pooled (GAP) "
            f"cosine similarity evaluated across all eight dihedral flips/rotations (cos8). Calibrated by visual inspection of "
            f"nearest-neighbor contact sheets across similarity bands, the threshold cos8 >= 0.996 captures both all {d['inv']['exact_sha256_test_files_matching_train']} "
            f"exact test–train SHA-256 duplicates (all acceptable class) and {clust['test_with_train_neighbor'] - d['inv']['exact_sha256_test_files_matching_train']} "
            f"additional rotated/flipped/augmented test–train near-duplicates, forming {clust['num_clusters']:,} physical-part "
            f"proxy clusters (6,159 singletons, 497 size 2–5, 10 size 6–9, max cluster size 9, zero mixed-label clusters) with "
            f"{clust['cross_train_test_clusters']} clusters spanning both folders ({clust['test_with_train_neighbor']}/715 = "
            f"{clust['test_with_train_neighbor_pct']:.2f}% of official test images: 40 defective, 71 acceptable). Because part IDs "
            f"are absent, connected components serve strictly as a visual similarity proxy rather than proven physical-part identity."
        ),
        "Section 2.3 Near-Duplicate Audit (P044)",
        changelog,
        bold_prefix="Near-duplicate clustering and leakage quantification.",
    )
    replace_paragraph_with_diff(
        ps[45],
        (
            "Three evaluation protocols (saved as CSV manifests) govern all experiments. Protocol O (Official): partitions the "
            "6,633 training-folder images via stratified group-aware splitting (no proxy cluster shared between train and val) "
            "into 5,637 training (3,194 defective, 2,443 acceptable) and 996 validation (564 defective, 432 acceptable) images, "
            "evaluated on the official 715 test images (453 defective, 262 acceptable). Protocol F (Filtered): evaluates Protocol O "
            "models specifically on the 604 non-duplicate test images (413 defective, 191 acceptable) versus the 111 near-duplicate "
            "test items. Protocol G (Grouped): pools all 7,348 images and applies stratified 70/15/15 cluster-grouped splitting, "
            "yielding 5,142 training (2,947 defective, 2,195 acceptable), 1,103 validation (632 defective, 471 acceptable), and "
            "1,103 test (632 defective, 471 acceptable) images with programmatic assertions verifying zero path, SHA-256, or cluster "
            "overlap across subsets. Additionally, the external HSS-IAD casting dataset [45] (Casting_class1–3: 2,183 images at "
            "1024×1024 px, zero SHA-256 overlap with Dabhi, max cross-dataset ResNet-50 cosine similarity 0.8516) provides both "
            "a 160-image zero-shot probe (69 defective, 91 acceptable) and a 60/20/20 stratified supervised split (1,309 train: "
            "1,256 acceptable / 53 defective = 23.7:1; 437 val and 437 test: 418 acceptable / 19 defective = 22.0:1, or 4.35% defect prevalence)."
        ),
        "Section 2.3 Protocols O, F, G & HSS-IAD (P045)",
        changelog,
        bold_prefix="Three evaluation protocols (saved as CSV manifests) govern all experiments.",
    )
    replace_paragraph_with_diff(
        ps[46],
        (
            "Preprocessing and augmentation. Deep models resize images to 224 × 224 pixels, repeat channels as RGB triplicate, "
            "and normalize using ImageNet mean and standard deviation. During training only, random rotation (±15°), horizontal "
            "flip (p = 0.5), brightness/contrast jitter (0.2), Gaussian blur (3×3 kernel), and random erasing (p = 0.1) are "
            "applied; validation and test sets remain unaugmented. Classical HOG classifiers operate on 128 × 128 grayscale arrays."
        ),
        "Section 2.3 Preprocessing (P046)",
        changelog,
        bold_prefix="Preprocessing and augmentation.",
    )

    # ---------------- SECTION 3 MODELS & FRAMEWORK (P049..P105) ----------------
    replace_paragraph_with_diff(
        ps[49],
        (
            "To avoid confounded comparisons, 12 models are evaluated under unified dataset manifests and optimization settings: "
            "two HOG-based classical classifiers (SVM-HOG and RF-HOG fitted strictly on the 5,637 Protocol O / 5,142 Protocol G "
            "training images), a shallow from-scratch Custom 3-Layer CNN, four standard ImageNet-1K CNN baselines (ResNet-18, "
            "VGG-16, EfficientNet-B0, and last-stage ResNet-50 L4-only), a full-backbone ResNet-50 (Matched) baseline fine-tuned "
            "from conv1 to layer4, two intermediate ablations matching CNN–ViT's backbone adaptation scope without self-attention "
            "(Ablation A: layer3+GAP+MLP; Ablation B: layer3+1×1 projection+GAP+MLP), a parameter-matched standalone DeiT-Small "
            "Vision Transformer [19] fully fine-tuned under the same protocol, and the CNN–ViT Fusion model."
        ),
        "Section 3 Overview (P049)",
        changelog,
    )
    replace_paragraph_preserve_omml(
        ps[52],
        [
            ("text",
             "Support Vector Machine (SVM) learns a maximum-margin separating hyperplane using a radial basis function (RBF) "
             "kernel on handcrafted Histogram of Oriented Gradients (HOG) features [38] extracted from 128 × 128 grayscale images "
             "(9 orientation bins, 8 × 8-pixel cells, 2 × 2-cell blocks) and standardized using training-split statistics "
             "(5,637 images under Protocol O). Consistent with the Python implementation, the hyperparameters are "),
            ("omml", 0, None),
            ("text", " and RBF kernel coefficient "),
            ("omml", 1, ("auto", "scale")),
            ("text", ". The SVM decision function is defined in Eq. (1):"),
        ],
        "Section 3.1 SVM (P052 + OMML gamma=scale)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[63],
        (
            "ResNet-50 is a 50-layer residual network utilizing bottleneck blocks and skip connections [25] (23,512,130 total "
            "parameters, ~90.00 MiB saved checkpoint). Because fine-tuning scope strongly influences transfer-learning capacity on "
            "domain-specific textures [8], we evaluate two distinct configurations: (i) ResNet-50 (L4 only), matching the original "
            "baseline configuration with conv1–layer3 frozen and layer4 + linear head (2,048 → 2) trainable (14,968,834 trainable "
            "and updated parameters); and (ii) ResNet-50 (Matched), fine-tuning all layers (conv1 through layer4 + linear head; "
            "23,512,130 trainable and updated parameters) so its adaptation budget matches or exceeds CNN–ViT Fusion."
        ),
        "Section 3.4 ResNet-50 (L4-only vs Matched) (P063)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[75],
        (
            "All deep neural models share an identical training schedule: AdamW optimizer [36] (lr = 1×10⁻⁴, weight decay = 1×10⁻⁵, "
            "β = (0.9, 0.999)), cross-entropy loss, cosine annealing over T_max = 15 epochs, early stopping with patience 5 "
            "monitored strictly on validation accuracy (unweighted validation accuracy on Dabhi and HSS-IAD), no mixed precision, and "
            "effective batch size 32 (32×1 directly, or 16×2 gradient accumulation for CNN–ViT Fusion and VGG-16 on the 4 GB VRAM GPU; "
            "model.train() remained active on each 16-image micro-batch, updating BatchNorm running statistics at size 16 vs. 32). "
            "Every deep model and Random Forest classifier was trained across five seeds (42, 43, 44, 45, 46) with Python, NumPy, "
            "PyTorch, CUDA, and DataLoader generators seeded; cuDNN deterministic flags were enabled, while acknowledging residual "
            "non-determinism in GPU atomic operations. SVM-HOG (deterministic QP solver with seed-42 Platt scaling) was evaluated once per protocol."
        ),
        "Section 3.8 Training Protocol & Seeds (P075)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[76],
        (
            "Programmatic parameter audit and matched ablations. For every run, an automated hook asserts exact identity between "
            "parameters with requires_grad=True and optimizer parameter-group IDs, and compares saved best-checkpoint and final-epoch "
            "tensors against initial weights to log both declared trainable and genuinely updated parameter counts (results/param_audit_*.json; "
            "summarized in Table 10, Section 4.9). This resolves both the prior unequal-tuning confound (adding ResNet-50 Matched and "
            "full fine-tuned DeiT-Small) and provides controlled ablation links (Ablation A, Ablation B, CNN–ViT Fusion)."
        ),
        "Section 3.8 Parameter Audit (P076)",
        changelog,
        bold_prefix="Programmatic parameter audit and matched ablations.",
    )
    replace_paragraph_with_diff(
        ps[77],
        (
            "Latency, robustness, calibration, and external evaluation protocols. Single-image inference latency (batch size 1, FP32) "
            "was measured on the RTX 3050 GPU using 60 warmup passes and torch.cuda.synchronize() across all 715 test images × 3 "
            "repeats, reporting both forward-only median (IQR) and full end-to-end median (IQR, including disk load, resize, and "
            "normalization). Classical SVM-HOG and RF-HOG latency and pickled .joblib footprints (200.41 MiB and 14.00 MiB) were "
            "measured end-to-end on CPU including 128 × 128 HOG feature extraction. Robustness was evaluated over all 5 seeds on "
            "13 synthetic test-time corruptions: additive Gaussian noise (σ ∈ {0.02, 0.05, 0.10} in [0, 1] pixel-intensity units "
            "applied prior to ImageNet channel normalization and clamped to [0, 1]), Gaussian blur (k ∈ {3, 5}), brightness "
            "×0.7/1.3, contrast ×0.7/1.3, rotation ±15°, and JPEG quality q ∈ {50, 20}. Probability calibration was quantified using 15-bin Expected "
            "Calibration Error (ECE), Brier score, negative log-likelihood (NLL), and validation-selected reject-option thresholds "
            "targeting 90%–99% coverage."
        ),
        "Section 3.8 Latency, Robustness & Calibration Methods (P077)",
        changelog,
        bold_prefix="Latency, robustness, calibration, and external evaluation protocols.",
    )
    replace_paragraph_with_diff(
        ps[80],
        (
            "To isolate exactly what each architectural component contributes beyond fine-tuned ResNet-50 features, Section 3.9 "
            "defines an explicit ablation chain plus a parameter-matched Transformer baseline alongside CNN–ViT Fusion: "
            "(1) Ablation A (ResNet-50 L3+GAP+MLP; 8,806,210 parameters, 33.80 MiB) truncates ResNet-50 after layer3 (conv1–layer3 "
            "fine-tuned identically), applies global average pooling, and classifies directly via Linear(1,024 → 256)–ReLU–Dropout(0.3)–Linear(256 → 2); "
            "(2) Ablation B (+1×1 Projection; 9,199,938 parameters, 35.30 MiB) inserts the 1×1 Conv2d bottleneck (1,024 → 512) "
            "prior to GAP and the 512 → 256 → 2 MLP without any Transformer or positional embedding; "
            "(3) CNN–ViT Fusion (21,909,826 total, trainable, and updated parameters, 83.80 MiB) adds the learned positional embedding "
            "(100,352 parameters registered in __init__) and four-layer Transformer encoder (12,609,536 parameters) before token mean "
            "pooling; and (4) Standalone DeiT-Small (deit_small_patch16_224 [19]; 21,666,434 parameters, 82.71 MiB, all ImageNet-1K "
            "weights fine-tuned) establishes a non-convolutional ViT reference closely matched in parameter count to CNN–ViT Fusion."
        ),
        "Section 3.9 Ablation Chain & DeiT-Small (P080)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[81],
        (
            "Because Ablation A, Ablation B, and CNN–ViT Fusion share identical backbone depth (conv1–layer3), learning rate schedule, "
            "and data manifests across all five seeds, any performance difference between Ablation A and Ablation B quantifies the "
            "effect of 1×1 channel compression, whereas any difference between Ablation B and CNN–ViT Fusion directly isolates the "
            "marginal contribution of positional-encoded multi-head self-attention."
        ),
        "Section 3.9 Controlled Ablation Attribution (P081)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[82],
        (
            "Parameter accounting for CNN–ViT Fusion is confirmed programmatically as 8,543,296 (ResNet-50 conv1–layer3) + 524,800 "
            "(1×1 Conv2d) + 100,352 (learned pos_embed) + 12,609,536 (4-layer Transformer) + 131,842 (MLP head) = 21,909,826 total, "
            "trainable, and updated parameters across 184 parameter tensors. Relative inference costs are reported in Section 4.4 and "
            "complete per-layer parameter audits in Section 4.9 (Table 10). Figure 2 illustrates the corrected CNN–ViT architecture."
        ),
        "Section 3.9 Verified Parameter Breakdown (P082)",
        changelog,
    )
    replace_image_in_paragraph(doc, ps[84], FIG_DIR / "fig2_cnn_vit_architecture.png", target_width_in=6.4)
    replace_paragraph_with_diff(
        ps[85],
        (
            "Figure 2. Architecture of the CNN–Vision Transformer Fusion model: 224×224×3 input processed by fine-tuned "
            "ResNet-50 (conv1–layer3; 8,543,296 parameters) into a 14×14×1,024 tensor, 1×1 bottleneck projection (1,024→512; 524,800 "
            "parameters) producing 196 tokens × 512 dimensions, verified-updated learned positional embedding (100,352 parameters), "
            "4-layer Transformer encoder (8 heads, d=512, FFN=2,048; 12,609,536 parameters), mean pooling, and 512→256→2 MLP head "
            "(131,842 parameters), totaling 21,909,826 trainable and updated parameters."
        ),
        "Figure 2 Caption (P085)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[88],
        (
            "All 12 models are evaluated using five complementary metrics computed from per-image predictions on the held-out test "
            "sets (n = 715 Protocol O; n = 604 Protocol F; n = 1,103 Protocol G; n = 437 HSS-IAD supervised) alongside "
            "specificity [8]:"
        ),
        "Section 3.10 Metrics (P088)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[94],
        (
            "Uncertainty and paired inference are quantified rigorously across runs and protocols. Within individual runs (e.g., "
            "Seed 42 and deterministic SVM-HOG), 95% Wilson score intervals [34] (and Clopper–Pearson exact bounds when accuracy = 100%) "
            "characterize binomial test-set sampling uncertainty. Across the five random seeds, metrics are summarized as Mean ± SD "
            "(sample standard deviation, ddof = 1) with two-sided Student t 95% confidence intervals (df = 4). Note explicit statistical "
            "assumptions: the t-interval assumes independent random seeds on a fixed data split with approximate normality of run-to-run "
            "variation and carries modest statistical power at n = 5 (critical t = 2.776), while not capturing split variance "
            "(addressed separately by Protocol G). For paired classifier comparison, the asymptotic continuity-corrected McNemar "
            "statistic is Eq. (2),"
        ),
        "Section 3.10 Multi-seed CI & Paired Uncertainty (P094)",
        changelog,
    )
    replace_paragraph_preserve_omml(
        ps[97],
        [
            ("text", "where "),
            ("omml", 0, None),
            ("text", " = number of test images correctly classified by Model 1 (e.g., CNN–ViT) and misclassified by Model 2, and "),
            ("omml", 1, None),
            ("text",
             " = images misclassified by Model 1 and correctly classified by Model 2. Because discordant counts in near-ceiling "
             "regimes are well below 25, the two-sided exact binomial McNemar test in Eq. (3) [33] serves as our primary paired test, "
             "while the continuity-corrected χ² statistic is retained for reference."),
        ],
        "Section 3.10 Eq (2) Definitions & Remove Stray ']' (P097)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[101],
        (
            "Exact McNemar p-values are computed strictly per seed without pooling repeated-seed predictions as independent samples. "
            "Seven paired comparisons defined for this exploratory analysis (CNN–ViT vs. Ablation A, CNN–ViT vs. Ablation B, "
            "Ablation B vs. Ablation A, CNN–ViT vs. ResNet-50 Matched, CNN–ViT vs. ResNet-50 L4-only, CNN–ViT vs. DeiT-Small, "
            "and CNN–ViT vs. Custom CNN) are adjusted via the Holm–Bonferroni step-down procedure [49] alongside mean paired accuracy "
            "differences (percentage points) and 5-seed t-CIs. As established by Dietterich [33], non-significant p-values in "
            "small discordant sets do not prove statistical equivalence."
        ),
        "Section 3.10 Holm Multiplicity & Exploratory Family (P101)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[104],
        (
            "Beyond accuracy, quality engineers require qualitative verification that network predictions respond to surface features "
            "rather than background border artefacts [13, 15]. Additive Shapley-value attribution [29] uses perturbation background "
            "expectations, whereas vanilla input-gradient saliency [30] computes input-space logit sensitivity. Neither establishes "
            "causal defect mechanisms without ground-truth segmentation masks, and saliency visualizations can fail parameter sensitivity "
            "checks [37]."
        ),
        "Section 3.11 Saliency Scope (P104)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[105],
        (
            f"We therefore compute exploratory unsigned vanilla input-gradient saliency maps [30] strictly for CNN–ViT Fusion "
            f"(Protocol O, Seed 42): taking max_c |∂logit_ŷ / ∂x_c| over RGB channels, normalizing per image to [0, 1], and "
            f"overlaying with jet colormap (α = 0.5). Example selection is fixed-seed stratified random sampling (rng seed 42: "
            f"4 TP, 4 TN, plus all misclassified cases: {sal['n_fp']} FP and {sal['n_fn']} FN; Figure 11), and class-averaged "
            f"maps pool across all {sal['n_test_total']} unique test images (n = {sal['n_pred_defective']} predicted defective, "
            f"n = {sal['n_pred_acceptable']} predicted acceptable; Figure 12). Shapley-value background perturbation attributions [29] "
            f"and Transformer attention rollouts were not computed, and pixel-level localization cannot be quantified because Dabhi "
            f"[26] lacks defect bounding boxes. Instead, we execute an Adebayo et al. [37] cascading parameter-randomization sanity "
            f"check across 50 stratified test images (25 defective, 25 acceptable)."
        ),
        "Section 3.11 Stratified Saliency & Adebayo Check (P105)",
        changelog,
    )

    # ---------------- SECTION 4 RESULTS & DISCUSSION (P109..P217) ----------------
    replace_paragraph_with_diff(
        ps[109],
        (
            "This section presents multi-seed (seeds 42–46) evaluation results for all 12 models across Protocol O (n = 715), "
            "Protocol F (n = 604 clean), Protocol G (n = 1,103 grouped), and external HSS-IAD [45] (n = 160 zero-shot and n = 437 "
            "supervised), followed by Holm-adjusted paired tests, measured GPU/CPU latency, error/calibration profiles, sanity-checked "
            "saliency, literature comparison, consolidated leakage/ablation/robustness analyses (Section 4.9), and Limitations "
            "(Section 4.10)."
        ),
        "Section 4 Intro (P109)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[110],
        (
            "All models were trained and benchmarked under identical manifests and hardware (NVIDIA GeForce RTX 3050 Laptop GPU, "
            "4 GB VRAM, FP32) with micro-batch 16×2 gradient accumulation applied to CNN–ViT Fusion and VGG-16 to maintain an "
            "effective batch size of 32. Because ResNet-50 (Matched) and DeiT-Small adapt their entire networks whereas ResNet-18, "
            "ResNet-50 (L4 only), EfficientNet-B0, and VGG-16 match their original frozen-backbone scopes, explicit parameter audits "
            "and controlled ablations (Section 4.9) are reported alongside aggregate benchmarks."
        ),
        "Section 4 Parity Note (P110)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[112],
        (
            f"Five-seed test accuracies on Protocol O (n = 715) across all 12 models are shown in Figure 4 and summarized for the "
            f"eight top-ranked deep-learning architectures in Table 1 (sorted descending by 5-seed mean accuracy, breaking ties by "
            f"higher F1, higher ROC-AUC, and model name; VGG-16 and EfficientNet-B0 appear in Table 2). Across the five random seeds, "
            f"ResNet-50 (Matched) ({fm('protocol_o','resnet50_matched')}%, F1 {fm('protocol_o','resnet50_matched','f1')}%) and "
            f"Ablation A without any Transformer encoder ({fm('protocol_o','ablation_a')}%, 100.00% precision and specificity, "
            f"0 FP across all seeds) achieve the highest mean accuracy, followed closely by standalone DeiT-Small "
            f"({fm('protocol_o','deit_small')}%, SD 0.08%), Ablation B ({fm('protocol_o','ablation_b')}%), and CNN–ViT Fusion "
            f"({fm('protocol_o','cnn_vit')}%, F1 {fm('protocol_o','cnn_vit','f1')}%). Figure 3 shows smooth convergence on "
            f"cluster-grouped validation splits across five key architectures, with pretrained models reaching near-ceiling "
            f"validation accuracy within 2–6 epochs and Custom CNN converging more gradually from random initialization."
        ),
        "Section 4.1 Performance Overview (P112)",
        changelog,
    )
    replace_image_in_paragraph(doc, ps[113], FIG_DIR / "fig3_training_curves.png", target_width_in=6.4)
    split_p113_caption(
        doc,
        ps[113]._element,
        ps[114]._element,
        (
            "Figure 3. Training and cluster-grouped validation convergence curves (5-seed Mean ± SD) on Protocol O for "
            "ResNet-50 (Matched), Ablation A (L3+GAP), CNN–ViT Fusion, DeiT-Small, and Custom 3-Layer CNN."
        ),
        changelog,
    )
    replace_paragraph_with_diff(
        ps[115],
        (
            "Table 1 ranks the eight top-performing deep classifiers across classification metrics, while Table 2 summarizes all 12 "
            "evaluated models (including SVM-HOG, RF-HOG, Ablation A/B, ResNet-50 L4-only, VGG-16, and EfficientNet-B0) together "
            "with measured latency, programmatic trainable/updated parameter counts, and checkpoint sizes. Across five seeds, "
            "from-scratch Custom CNN averages 99.36 ± 0.32%, trailing the ImageNet-pretrained ResNet and Transformer models."
        ),
        "Section 4.1 Table 1/2 Bridge (P115)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[117],
        (
            "Table 1. Protocol O Test Performance Summary Across the Eight Top-Ranked Deep Learning Models (n = 715 Unique Test Images; "
            "5-Seed Mean ± SD, Sorted by Accuracy Descending)"
        ),
        "Table 1 Caption (P117)",
        changelog,
    )
    t1_changes = rebuild_existing_table(doc.tables[0], d["tables"]["table_1"], total_width_in=6.27, font_pt=12)
    changelog.append({"section": "Table 1 Cells", "old_preview": "v11 Table 1", "new_preview": "v12 Table 1 (5-seed Protocol O sorted)", "deleted": t1_changes[:8]})

    replace_paragraph_with_diff(
        ps[119],
        (
            f"CNN–ViT Fusion achieved {fm('protocol_o','cnn_vit','precision')}% precision (zero false positives across all 1,310 "
            f"acceptable test evaluations pooled over five seeds) and {fm('protocol_o','cnn_vit','recall')}% recall "
            f"(2.8 ± 1.3 mean false negatives per 453 defective images), yielding F1 = {fm('protocol_o','cnn_vit','f1')}% and "
            f"ROC-AUC = {fm('protocol_o','cnn_vit','roc_auc',dec=4)}. Notably, Ablation A—which uses the identical conv1–layer3 "
            f"backbone with global average pooling and zero Transformer layers—also achieved 100.00% precision with slightly higher "
            f"recall ({fm('protocol_o','ablation_a','recall')}%, 1.6 ± 1.7 mean FN) at under half the parameters and 23% lower "
            f"end-to-end latency."
        ),
        "Section 4.1 CNN-ViT vs Ablation A (P119)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[120],
        (
            f"ResNet-50 (Matched) achieved {fm('protocol_o','resnet50_matched')}% accuracy (mean 0.2 FP, 1.4 FN per seed; recall "
            f"{fm('protocol_o','resnet50_matched','recall')}%), outperforming the partially frozen ResNet-50 (L4 only) baseline "
            f"({fm('protocol_o','resnet50_last')}%, mean 0.2 FP, 3.2 FN). This pattern is consistent with deeper backbone "
            f"fine-tuning (conv1–layer3) rather than Transformer fusion accounting for the accuracy gap over L4-only ResNet-50."
        ),
        "Section 4.1 Matched vs L4-only ResNet-50 (P120)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[121],
        (
            f"Among lower-cost CNNs, ResNet-18 reached {fm('protocol_o','resnet18')}% accuracy and VGG-16 reached "
            f"{fm('protocol_o','vgg16')}% (frozen convolutional extractor), whereas EfficientNet-B0 (only 0.41M trainable "
            f"parameters in features.8 + head) reached {fm('protocol_o','efficientnet_b0')}%. Classical SVM-HOG attained "
            f"{fmean('protocol_o','svm_hog')}% on clean training features (6 errors on 715 test images), outperforming VGG-16 "
            f"({fm('protocol_o','vgg16')}%), EfficientNet-B0, and RF-HOG ({fm('protocol_o','rf_hog')}%), showing that clean "
            f"overhead pump-impeller castings remain strongly separable from global edge-orientation histograms."
        ),
        "Section 4.1 Remaining Baselines (P121)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[124],
        "All 12 evaluated models (two classical HOG classifiers, Custom CNN, four transfer-learning CNNs, ResNet-50 Matched, Ablation A, Ablation B, DeiT-Small, and CNN–ViT Fusion) are compared jointly in Table 2 and Figures 4–7.",
        "Section 4.2 Bridge (P124)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[126],
        (
            "Table 2. Complete Model Comparison on Protocol O Including Accuracy, Precision, Recall, F1, Measured Latency "
            "(RTX 3050 GPU Forward / End-to-End; *CPU incl. HOG), Audited Parameter Counts (Trainable / Updated), and Storage Footprint"
        ),
        "Table 2 Caption (P126)",
        changelog,
    )
    t2_changes = rebuild_existing_table(
        doc.tables[1], d["tables"]["table_2"], total_width_in=10.5, font_pt=12,
        col_weights=[1.25, 1.15, 0.95, 0.95, 0.95, 0.95, 1.65, 1.90, 0.75], lr_dxa=28, tb_dxa=14
    )
    changelog.append({"section": "Table 2 Cells", "old_preview": "v11 Table 2", "new_preview": "v12 Table 2 (All 12 models + audit/latency)", "deleted": t2_changes[:8]})

    replace_paragraph_with_diff(
        ps[128],
        (
            f"As Table 2 demonstrates, six top-performing models cluster within 0.20 percentage points on Protocol O "
            f"(99.58%–99.78%), spanning ResNet-50 (Matched), Ablation A, DeiT-Small, Ablation B, CNN–ViT Fusion, and ResNet-18. "
            f"However, resource efficiency varies sharply: Ablation A achieves {fm('protocol_o','ablation_a')}% in "
            f"{lat['ablation_a']['end_to_end_median_ms']:.2f} ms end-to-end ({lat['ablation_a']['forward_median_ms']:.2f} ms "
            f"forward) with 8.81M parameters (33.80 MiB), compared with {lat['cnn_vit']['end_to_end_median_ms']:.2f} ms "
            f"({lat['cnn_vit']['forward_median_ms']:.2f} ms forward) and 21.91M parameters (83.80 MiB) for CNN–ViT Fusion, or "
            f"{lat['resnet18']['end_to_end_median_ms']:.2f} ms end-to-end for ResNet-18 ({fm('protocol_o','resnet18')}%)."
        ),
        "Section 4.2 Trade-off Analysis (P128)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[129],
        (
            "Note to Table 2. Parameter counts distinguish requires_grad trainable and optimizer-verified updated parameters versus "
            "total model parameters (complete breakdown in Table 10, Section 4.9). Deep-learning latencies report GPU median "
            "(IQR) across 715 × 3 repeats (Section 3.8); classical SVM-HOG and RF-HOG latencies were measured end-to-end on CPU "
            "including HOG feature extraction (*)."
        ),
        "Section 4.2 Table 2 Note (P129)",
        changelog,
        bold_prefix="Note to Table 2.",
    )
    replace_image_in_paragraph(doc, ps[131], FIG_DIR / "fig4_model_accuracy_comparison.png", target_width_in=6.4)
    replace_paragraph_with_diff(
        ps[132],
        "Figure 4. Protocol O test accuracy (n = 715) across all 12 models showing 5-seed Mean ± SD bars overlaid with individual seed outcomes (seeds 42–46; deterministic single evaluation for SVM-HOG).",
        "Figure 4 Caption (P132)",
        changelog,
    )
    replace_image_in_paragraph(doc, ps[133], FIG_DIR / "fig5_metrics_heatmap.png", target_width_in=6.2)
    replace_paragraph_with_diff(
        ps[134],
        "Figure 5. Protocol O 5-seed mean performance heatmap across Accuracy, Precision, Recall, Specificity, F1-Score, and ROC-AUC (×100) for all 12 evaluated models.",
        "Figure 5 Caption (P134)",
        changelog,
    )
    replace_image_in_paragraph(doc, ps[136], FIG_DIR / "fig6_roc_curves.png", target_width_in=5.5)
    replace_paragraph_with_diff(
        ps[137],
        "Figure 6. Zoomed high-sensitivity ROC curves (Protocol O, Seed 42; FPR <= 0.08, TPR >= 0.90) comparing deep architectures and HOG-SVM.",
        "Figure 6 Caption (P137)",
        changelog,
    )
    replace_image_in_paragraph(doc, ps[139], FIG_DIR / "fig7_pr_curves.png", target_width_in=5.5)
    replace_paragraph_with_diff(
        ps[140],
        "Figure 7. Zoomed Precision–Recall curves (Protocol O, Seed 42; Precision >= 0.90, Recall >= 0.90) illustrating near-ceiling separability across leading pretrained networks.",
        "Figure 7 Caption (P140)",
        changelog,
    )

    # ---------------- SECTION 4.3 STATISTICS (P143..P150) ----------------
    replace_paragraph_with_diff(
        ps[143],
        (
            "In a 715-image test set above 99.5% accuracy, 0.2 percentage points represent fewer than two images. Table 3 reports "
            "mean error counts, mean FP/FN decomposition, 5-seed 95% Student t-intervals (df = 4), Seed-42 95% Wilson intervals, "
            "and Protocol F stratification separating clean test samples (n = 604) from near-duplicate test samples (n = 111). "
            "Across the top eight models, 95% t-intervals overlap broadly (ResNet-50 Matched 99.58–99.97%, Ablation A 99.49–100.00%, "
            "DeiT-Small 99.57–99.76%, CNN–ViT Fusion 99.38–99.83%, ResNet-18 99.33–99.83%), separating VGG-16 (98.74–99.42%), "
            "EfficientNet-B0 (97.02–97.67%), and RF-HOG (96.07–97.33%) clearly below the top group."
        ),
        "Section 4.3 Multi-seed CI Overview (P143)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[145],
        (
            "Table 3. Protocol O Multi-Seed Error Counts, 95% t-Confidence Intervals (df = 4), Seed-42 Wilson Intervals, and "
            "Protocol F Clean (n = 604) vs. Near-Duplicate (n = 111) Accuracy Stratification"
        ),
        "Table 3 Caption (P145)",
        changelog,
    )
    t3_changes = rebuild_existing_table(
        doc.tables[2], d["tables"]["table_3"], total_width_in=6.27, font_pt=12,
        col_weights=[1.15, 0.80, 0.72, 0.92, 1.02, 0.83, 0.83], lr_dxa=26, tb_dxa=18
    )
    changelog.append({"section": "Table 3 Cells", "old_preview": "v11 Table 3", "new_preview": "v12 Table 3 (5-seed CIs + Prot F breakdown)", "deleted": t3_changes[:8]})
    replace_paragraph_with_diff(
        ps[146],
        (
            "Note: Student t-CIs quantify seed-to-seed variability over the fixed Protocol O split (assumptions detailed in Section 3.10); "
            "Ablation A achieved 100.00% on Seed 42 (Clopper–Pearson 95% CI 99.49–100.00%)."
        ),
        "Table 3 Footnote (P146)",
        changelog,
        bold_prefix="Note:",
    )
    replace_paragraph_with_diff(
        ps[147],
        (
            "Table 4. Exploratory Per-Seed Exact Two-Sided McNemar Comparison Family (Protocol O, n = 715, 5 Seeds, "
            "Holm-Adjusted across 7 Exploratory Pairs)"
        ),
        "Table 4 Caption (P147)",
        changelog,
    )
    t4_changes = rebuild_existing_table(
        doc.tables[3], d["tables"]["table_4"], total_width_in=6.27, font_pt=12,
        col_weights=[1.25, 0.63, 1.22, 0.82, 0.67, 0.84, 0.84], lr_dxa=26, tb_dxa=18
    )
    changelog.append({"section": "Table 4 Cells", "old_preview": "v11 Table 4", "new_preview": "v12 Table 4 (7-pair exact McNemar + Holm)", "deleted": t4_changes[:8]})

    replace_paragraph_with_diff(
        ps[149],
        (
            f"Table 4 shows that across all seven exploratory Protocol O comparisons, discordant image counts remain small "
            f"(mean b + c between 1.2 and 7.4 images out of 715), yielding zero Holm-significant differences at α = 0.05 across "
            f"all five seeds (lowest Holm-adjusted p = {float(mc_pm[('protocol_o','cnn_vit','resnet50_matched')]['min_p_holm']):.3f} "
            f"for CNN–ViT vs. ResNet-50 Matched). Specifically, CNN–ViT Fusion vs. Ablation A differs by "
            f"{float(mc_pm[('protocol_o','cnn_vit','ablation_a')]['mean_acc_diff_pp']):+.3f} pp "
            f"(95% t-CI [{float(mc_pm[('protocol_o','cnn_vit','ablation_a')]['tci_acc_diff_low']):+.3f}, "
            f"{float(mc_pm[('protocol_o','cnn_vit','ablation_a')]['tci_acc_diff_high']):+.3f}] pp; mean discordances b=0.4 / c=1.6, "
            f"median exact p = 0.50, Holm p = 1.00), and CNN–ViT Fusion vs. Ablation B averages +0.000 pp (95% t-CI "
            f"[-0.123, +0.123] pp; symmetric mean b=0.8 / c=0.8 across 8 image-seed disagreements on Seeds 44–46, Holm p = 1.00). "
            f"Against standalone DeiT-Small, CNN–ViT differs by -0.056 pp (95% t-CI [-0.254, +0.142] pp, Holm p = 1.00)."
        ),
        "Section 4.3 McNemar Table 4 Interpretation (P149)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[150],
        (
            "These results indicate quantitatively that on Dabhi pump-impeller images under Protocol O, adding the 1×1 channel "
            "reduction and 4-layer Transformer encoder provides no statistically detectable accuracy improvement over fine-tuning "
            "ResNet-50 conv1–layer3 alone. Moreover, as shown in Section 4.9 (Table 13), statistical power separates models clearly "
            "when evaluated under cluster-grouped splitting (Protocol G, where CNN–ViT exceeds Custom CNN by +1.03 pp, p_Holm < 0.05 "
            "in 4/5 seeds) or on severe class imbalance (HSS-IAD)."
        ),
        "Section 4.3 Power & Multi-protocol Contrast (P150)",
        changelog,
    )

    # ---------------- SECTION 4.4 COMPUTATIONAL COST & LATENCY (P153..P167) ----------------
    replace_paragraph_with_diff(
        ps[153],
        (
            "Table 5. Measured Single-Image GPU/CPU Latencies (RTX 3050 Batch = 1, FP32, 715 Test Images × 3 Repeats; CPU HOG Incl. "
            "Feature Extraction) Evaluated Against Illustrative Throughput Requirements (Assumed Line Rates)"
        ),
        "Table 5 Caption (P153)",
        changelog,
    )
    t5_changes = rebuild_existing_table(
        doc.tables[4], d["tables"]["table_5"], total_width_in=6.27, font_pt=12,
        col_weights=[1.10, 0.75, 0.65, 0.68, 0.79, 1.15, 1.15], lr_dxa=26, tb_dxa=16
    )
    changelog.append({"section": "Table 5 Cells", "old_preview": "v11 Table 5 (conveyor lengths)", "new_preview": "v12 Table 5 (Measured throughput vs illustrative 20/50 fps)", "deleted": t5_changes[:8]})
    replace_image_in_paragraph(doc, ps[156], FIG_DIR / "fig8_latency_benchmark.png", target_width_in=6.4)
    replace_paragraph_with_diff(
        ps[157],
        (
            "Figure 8. Measured single-image forward-only and full end-to-end latency (median ± IQR across 715 test images × 3 "
            "repeats) on an NVIDIA RTX 3050 Laptop GPU (batch = 1, FP32) alongside CPU end-to-end timings (including HOG extraction) "
            "for SVM-HOG and RF-HOG."
        ),
        "Figure 8 Caption (P157)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[159],
        (
            f"Figure 8 and Table 5 separate GPU neural-network inference (with explicit CUDA synchronization after 60 warmup steps) "
            f"from full end-to-end latency (JPEG disk load + preprocessing + forward pass). Because CNN–ViT Fusion executes only "
            f"ResNet-50 stages 1–3 plus lightweight attention, its GPU forward median is {lat['cnn_vit']['forward_median_ms']:.2f} ms "
            f"(vs. {lat['resnet50_matched']['forward_median_ms']:.2f} ms for ResNet-50 Matched and "
            f"{lat['ablation_a']['forward_median_ms']:.2f} ms for Ablation A), and its full end-to-end median is "
            f"{lat['cnn_vit']['end_to_end_median_ms']:.2f} ms (throughput {1000/lat['cnn_vit']['end_to_end_median_ms']:.1f} img/s), "
            f"meeting both illustrative 20 parts/s (50 ms) and 50 parts/s (20 ms) budgets on desktop/laptop GPU. Notably, "
            f"classical CPU pipelines—previously unmeasured—require {lat['svm_hog']['end_to_end_median_ms']:.2f} ms (SVM-HOG) "
            f"and {lat['rf_hog']['end_to_end_median_ms']:.2f} ms (RF-HOG) once HOG feature extraction is included, exceeding the "
            f"illustrative 20 ms budget. All measurements remain host-GPU / host-CPU benchmarks rather than embedded target timings."
        ),
        "Section 4.4 Latency Analysis (P159)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[161],
        (
            "Table 6. Measured Model Checkpoint / Serialized Footprints (MiB), Analytical INT8 Estimates (Divided by 4; Not "
            "Empirically Quantized), Host End-to-End Latencies, and Embedded Hardware Status"
        ),
        "Table 6 Caption (P161)",
        changelog,
    )
    t6_changes = rebuild_existing_table(doc.tables[5], d["tables"]["table_6"], total_width_in=6.27, font_pt=12)
    changelog.append({"section": "Table 6 Cells", "old_preview": "v11 Table 6", "new_preview": "v12 Table 6 (all 12 measured sizes & host latencies)", "deleted": t6_changes[:8]})
    replace_paragraph_with_diff(
        ps[163],
        (
            f"Figure 9 maps Protocol O accuracy against measured file footprint (including serialized .joblib sizes for classical "
            f"models: 200.41 MiB for SVM-HOG due to stored support vectors; 14.00 MiB for RF-HOG). Among high-accuracy neural "
            f"models, Ablation A achieves joint-highest accuracy ({fm('protocol_o','ablation_a')}%) at 33.80 MiB (vs. 83.80 MiB "
            f"for CNN–ViT Fusion, 82.71 MiB for DeiT-Small, 90.00 MiB for ResNet-50, and 512.21 MiB for VGG-16), confirming that "
            f"larger footprint confers no accuracy advantage on this benchmark. Actual embedded edge execution (e.g., Jetson Orin/Nano) "
            f"and INT8 post-training quantization remain untested empirically (Section 4.10)."
        ),
        "Section 4.4 Footprint Analysis (P163)",
        changelog,
    )
    replace_image_in_paragraph(doc, ps[166], FIG_DIR / "fig9_accuracy_vs_size.png", target_width_in=6.27)
    replace_paragraph_with_diff(
        ps[167],
        (
            "Figure 9. Protocol O 5-seed mean accuracy versus measured storage footprint (MiB, log scale) across all 12 evaluated "
            "models, including serialized .joblib sizes for SVM-HOG and RF-HOG."
        ),
        "Figure 9 Caption (P167)",
        changelog,
    )

    # ---------------- SECTION 4.5 ERROR ANALYSIS (P170..P179) ----------------
    replace_paragraph_with_diff(
        ps[170],
        (
            "Table 7. Protocol O Five-Seed Pooled Confusion Counts (n = 3,575 Evaluations) and Seed-42 Counts (n = 715) Across "
            "All Ten Deep Learning Models, with False Alarm and Missed Defect Rates"
        ),
        "Table 7 Caption (P170)",
        changelog,
    )
    t7_changes = rebuild_existing_table(
        doc.tables[6], d["tables"]["table_7"], total_width_in=6.27, font_pt=12,
        col_weights=[1.25, 1.85, 1.65, 0.76, 0.76], lr_dxa=28, tb_dxa=20
    )
    changelog.append({"section": "Table 7 Cells", "old_preview": "v11 Table 7 (CNN-ViT 2x2 CM)", "new_preview": "v12 Table 7 (All 10 deep models 5-seed + Seed-42)", "deleted": t7_changes[:8]})
    replace_paragraph_with_diff(
        ps[172],
        (
            f"Table 7 reveals clear operational error asymmetry across five seeds. Both Ablation A (0 FP, 8 FN across 3,575 total "
            f"evaluations; false alarm rate 0.00%, miss rate 0.35%) and CNN–ViT Fusion (0 FP, 14 FN; false alarm rate 0.00%, miss "
            f"rate 0.62%) eliminate false rejections on all 1,310 acceptable casting evaluations while differing by only 6 missed "
            f"defective instances over 5 seeds (1.2 mean misses per 715-image test). ResNet-50 (Matched) achieves the lowest total "
            f"miss rate (0.31%, 7 FN and 1 FP over 5 seeds), whereas Custom CNN exhibits 12 FP and 11 FN, and EfficientNet-B0 "
            f"misses 79 defective castings (3.49% miss rate)."
        ),
        "Section 4.5 Multi-seed Error Asymmetry (P172)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[173],
        (
            f"Inspecting CNN–ViT Fusion Seed 42 (TP = 451, TN = 262, FP = 0, FN = 2; Figure 10), both missed defects "
            f"(cast_def_0_150.jpeg and cast_def_0_1591.jpeg; predicted acceptable with 92.4% and 93.0% confidence) are displayed "
            f"explicitly in Figure 11 alongside stratified random correct examples. Because only two false negatives occur on Seed 42, "
            f"root-cause metallurgical claims regarding subtle vs. mislabeled defects remain speculative without domain-expert "
            f"review."
        ),
        "Section 4.5 Seed-42 Error Cases (P173)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[174],
        (
            "A larger multi-foundry test collection containing graded defect severities is required to analyze subtle defect modes "
            "reliably and remains an important direction for future work."
        ),
        "Section 4.5 Future Error Audit (P174)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[175],
        (
            f"From a quality-control perspective, validation-calibrated selective prediction (abstaining on low-confidence borderline "
            f"castings for human re-inspection) yields zero errors among accepted test samples when targeting 95% coverage: "
            f"setting the confidence threshold on Protocol O validation attains {cal['cnn_vit']['selective']['0.95']['acc_mean']:.2f}% "
            f"accepted accuracy (0.0 FP, 0.0 FN) with {100.0 - cal['cnn_vit']['selective']['0.95']['cov_mean']:.2f}% of samples "
            f"routed to manual review for CNN–ViT Fusion ({cal['cnn_vit']['selective']['0.95']['cov_mean']:.2f}% mean coverage), "
            f"and {100.0 - cal['resnet50_matched']['selective']['0.95']['cov_mean']:.2f}%–{100.0 - cal['deit_small']['selective']['0.95']['cov_mean']:.2f}% "
            f"routed for ResNet-50 (Matched) and DeiT-Small (Section 4.9)."
        ),
        "Section 4.5 Reject-Option Calibration (P175)",
        changelog,
    )
    # Delete stray 'E' paragraph (P177)
    replace_paragraph_with_diff(ps[177], "", "Section 4.5 Deleted stray 'E' (P177)", changelog)

    replace_image_in_paragraph(doc, ps[178], FIG_DIR / "fig10_confusion_matrices.png", target_width_in=6.4)
    replace_paragraph_with_diff(
        ps[179],
        (
            "Figure 10. Protocol O confusion matrices on unique test images (n = 715 for Seed 42 and 5-seed pooled sum n = 3,575) "
            "for ResNet-50 (Matched), Ablation A, CNN–ViT Fusion, DeiT-Small, Custom 3-Layer CNN, and ResNet-50 (L4 only)."
        ),
        "Figure 10 Caption (P179)",
        changelog,
    )

    # ---------------- SECTION 4.6 QUALITATIVE SALIENCY (P181..P192) ----------------
    replace_image_in_paragraph(doc, ps[181], FIG_DIR / "fig11_saliency_examples.png", target_width_in=6.4)
    replace_paragraph_with_diff(
        ps[182],
        (
            "Figure 11. Exploratory vanilla input-gradient saliency maps (CNN–ViT Fusion, Protocol O, Seed 42) selected via fixed-seed "
            "stratified random sampling: four correctly classified defective parts (TP), four correctly classified acceptable parts "
            "(TN), and all misclassified cases (0 FP, 2 FN total: cast_def_0_150.jpeg and cast_def_0_1591.jpeg). Saliency represents "
            "unsigned input-gradient magnitude with respect to the predicted class."
        ),
        "Figure 11 Caption (P182)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[185],
        (
            f"Figures 11 and 12 display exploratory vanilla input-gradient saliency maps for CNN–ViT Fusion (Seed 42). Across both "
            f"correctly classified defective and acceptable castings (Figure 11), high-gradient hotspots appear sparsely across the "
            f"machined impeller annulus, outer flange, and surrounding background without tight single-spot defect isolation. "
            f"Averaging gradient magnitude across all 715 test images separately by predicted class (Figure 12, top row: "
            f"n = {sal['n_pred_defective']} predicted defective and n = {sal['n_pred_acceptable']} predicted acceptable) shows broadly "
            f"comparable concentric annular sensitivity rings centered on the circular casting geometry, with slightly elevated "
            f"central/outer-ring intensity for predicted defective castings relative to the peripheral ring seen for acceptable "
            f"castings. In the Adebayo et al. [37] randomization sanity check (50 stratified test images), randomizing only the "
            f"classification head preserves moderate map structure (Spearman r = {sal['adebayo_sanity_check_n50']['head_randomized_spearman_mean']:.3f} "
            f"± {sal['adebayo_sanity_check_n50']['head_randomized_spearman_sd']:.3f}, SSIM = {sal['adebayo_sanity_check_n50']['head_randomized_ssim_mean']:.3f}), "
            f"whereas full-network randomization collapses correlation toward zero (Spearman r = {sal['adebayo_sanity_check_n50']['full_randomized_spearman_mean']:.3f} "
            f"± {sal['adebayo_sanity_check_n50']['full_randomized_spearman_sd']:.3f}, SSIM = {sal['adebayo_sanity_check_n50']['full_randomized_ssim_mean']:.3f}). "
            f"While full-network sensitivity confirms the maps depend on learned weights rather than fixed edge detectors, because "
            f"no pixel-level defect annotations exist, these visualizations remain qualitative and cannot substantiate causal defect "
            f"localization or physical reasoning."
        ),
        "Section 4.6 Saliency Analysis (P185)",
        changelog,
    )
    # Delete obsolete empty-panel paragraph P186
    replace_paragraph_with_diff(ps[186], "", "Section 4.6 Deleted obsolete empty acceptable-panel discussion (P186)", changelog)
    replace_image_in_paragraph(doc, ps[189], FIG_DIR / "fig12_saliency_class_avg.png", target_width_in=6.3)
    replace_paragraph_with_diff(
        ps[190],
        (
            f"Figure 12. Class-averaged unsigned input-gradient saliency maps across all {sal['n_test_total']} test images of "
            f"CNN–ViT Fusion (Protocol O, Seed 42): mean saliency for predicted defective (n = {sal['n_pred_defective']}, top left) "
            f"and predicted acceptable (n = {sal['n_pred_acceptable']}, top right), paired with four randomly sampled defective and "
            f"four acceptable test images."
        ),
        "Figure 12 Caption (P190)",
        changelog,
    )
    # Delete P192 ("No SHAP attributions...") cleanly to keep zero SHAP leftovers
    replace_paragraph_with_diff(ps[192], "", "Section 4.6 Deleted SHAP disclaimer sentence (P192)", changelog)

    # ---------------- SECTION 4.7 DEPLOYMENT & SECTION 4.8 PRIOR WORK (P195..P209) ----------------
    replace_paragraph_with_diff(
        ps[195],
        (
            "Table 8. Condensed Measured Protocol O Operational Metrics Against Illustrative Offline Quality-Control Targets "
            "(Assumed Benchmarks; Embedded and Shop-Floor Hardware Not Tested)"
        ),
        "Table 8 Caption (P195)",
        changelog,
    )
    t8_changes = rebuild_existing_table(doc.tables[7], d["tables"]["table_8"], total_width_in=6.27, font_pt=12)
    changelog.append({"section": "Table 8 Cells", "old_preview": "v11 Table 8 (long speculative targets)", "new_preview": "v12 Table 8 (condensed 5-row empirical vs targets)", "deleted": t8_changes[:8]})
    res_fn_up = wilson_upper_pct(float(by_pm[("protocol_o", "resnet50_matched")]["FN_mean"]), 453)
    vit_fn_up = wilson_upper_pct(float(by_pm[("protocol_o", "cnn_vit")]["FN_mean"]), 453)
    replace_paragraph_with_diff(
        ps[197],
        (
            f"Table 8 condenses measured Protocol O operational performance against illustrative quality targets. On RTX 3050 FP32 "
            f"GPU hardware, CNN–ViT Fusion ({lat['cnn_vit']['end_to_end_median_ms']:.2f} ms end-to-end, ~84.6 img/s), ResNet-50 "
            f"Matched ({lat['resnet50_matched']['end_to_end_median_ms']:.2f} ms, ~89.8 img/s), and Ablation A "
            f"({lat['ablation_a']['end_to_end_median_ms']:.2f} ms, ~109.6 img/s) satisfy illustrative sub-50 ms budgets with "
            f"0.00%–0.08% false alarm rates and 0.31%–0.62% miss rates; however, because 95% Wilson upper bounds on missed defect "
            f"rates span {res_fn_up:.2f}%–{vit_fn_up:.2f}% at n = 453 defective test images (above 1.0%), meeting the illustrative "
            f"< 1.0% consumer-risk target is not statistically demonstrated at this sample size. All measurements remain "
            f"host-GPU offline benchmarks rather than factory-floor qualification."
        ),
        "Section 4.7 Deployment Summary (P197)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[198],
        (
            "From a memory-footprint standpoint, Ablation A (33.80 MiB FP32; ~8.45 MiB theoretical INT8) requires under half the "
            "storage of CNN–ViT Fusion (83.80 MiB) or ResNet-50 Matched (90.00 MiB) without accuracy loss on pump impellers. "
            "Empirical embedded latency and INT8 quantization accuracy remain unmeasured (Section 4.10)."
        ),
        "Section 4.7 Storage & Edge Note (P198)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[199],
        (
            "Practically, selection depends on foundry operating constraints: on moderately balanced overhead imagery, Ablation A or "
            "ResNet-50 (Matched) maximizes accuracy per millisecond and megabyte; under noisy acquisition, standalone DeiT-Small "
            "offers the highest Gaussian-noise tolerance, whereas under extreme class imbalance on HSS-IAD, both ResNet-50 "
            "(Matched) and CNN–ViT Fusion avoid majority-class collapse (Section 4.9)."
        ),
        "Section 4.7 Practical Guidance (P199)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[202],
        (
            "Prior studies report high accuracy on the Dabhi casting-product dataset [26], including HiDraNet by Diep [8] "
            "(99.82% mean accuracy, 99.83% precision, 99.78% recall), Smart Quality Inspection CNN by Sundaram and Zeid [46] "
            "(99.86% accuracy, 99.62% precision, 100.00% recall, without explainability), ResNet-50 Ensemble by Gupta et al. [47] "
            "(98.18% accuracy, 99.89% precision on the 512 × 512 subset), and four-class MobileNetV2 inspection by Sambandam et al. "
            "[48] (98.17% accuracy). Cross-study numbers (Table 9) remain descriptive context rather than strict head-to-head "
            "rankings due to split, augmentation, and duplicate-handling differences."
        ),
        "Section 4.8 Literature Context (P202)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[203],
        (
            "Under our controlled five-seed Protocol O evaluation, matched fine-tuned ResNet-50 (99.78 ± 0.16%) and Ablation A "
            "(99.78 ± 0.23%) align numerically with leading published Dabhi results [8, 46] while establishing lower computational "
            "latency than VGG-16 or HOG baselines and explicitly exposing the 15.52% test–train near-duplicate fraction that "
            "uncontrolled random splits may inflate."
        ),
        "Section 4.8 Controlled Literature Positioning (P203)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[204],
        "Table 9 summarizes published results verified directly against the cited references alongside our three principal configurations.",
        "Section 4.8 Table 9 Bridge (P204)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[206],
        (
            "Table 9. Verified Literature Comparison on Casting-Impeller Benchmarks Alongside Key Models From This Study "
            "(Published Metrics Verified Against Source Texts [8, 46–48]; Protocols Differ Across Studies)"
        ),
        "Table 9 Caption (P206)",
        changelog,
    )
    t9_changes = rebuild_existing_table(doc.tables[8], d["tables"]["table_9"], total_width_in=6.27, font_pt=12)
    changelog.append({"section": "Table 9 Cells", "old_preview": "v11 Table 9 (unlinked metrics)", "new_preview": "v12 Table 9 (verified [8, 46-48] + Matched/AblA/Fusion)", "deleted": t9_changes[:8]})
    replace_paragraph_with_diff(
        ps[208],
        (
            "Two key conclusions follow from Table 9. First, accuracy comparable to prior high-scoring Dabhi reports is attainable "
            "across seeds without complex attention modules once standard residual backbones are adequately fine-tuned (Ablation A and "
            "ResNet-50 Matched). Second, high clean Dabhi accuracy alone does not ensure robustness to acquisition noise or extreme "
            "imbalance—phenomena quantified explicitly in Section 4.9."
        ),
        "Section 4.8 Key Takeaways (P208)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[209],
        (
            "Even within Table 9, differences in subset resolution (300×300 vs. 512×512 [47]), class formulation (binary vs. "
            "4-class [48]), and duplicate filtering explain more variance across studies than architecture choice alone."
        ),
        "Section 4.8 Protocol Caveat (P209)",
        changelog,
    )

    # ---------------- INSERT SECTION 4.9 (before P211, which becomes 4.10 Limitations) ----------------
    # Anchor right after P209 (so it precedes old 4.9 Limitations at P211)
    anchor_49 = ps[209]._element
    new_elems: List[OxmlElement] = []

    def add_para_to_49(text, style_id=None, bold=False, align="both", sb=80, sa=80, sz=24, bold_prefix=None):
        nonlocal anchor_49
        p_el = make_styled_paragraph(text, style_id=style_id, bold=bold, highlight=True, align=align, space_before=sb, space_after=sa, size_half_pt=sz, bold_prefix=bold_prefix)
        anchor_49.addnext(p_el)
        anchor_49 = p_el
        return p_el

    add_para_to_49(
        "4.9 Leakage Audit, Controlled Ablation, Perturbation Robustness, Calibration, and External Generalization",
        style_id="Normal", bold=True, align="left", sb=160, sa=80, sz=24
    )
    add_para_to_49(
        f"Legacy Checkpoint Audit. Before examining the newly trained models, inference was executed on the six original saved "
        f"checkpoints over the 715 deduplicated test images (results/legacy_audit_summary.json). Every confusion count and metric "
        f"matched the previously corrected counts identically across all six models (CNN–ViT TP=452, TN=262, FP=0, FN=1, "
        f"99.86%; ResNet-50 TP=451, TN=260, FP=2, FN=2, 99.44%; paired exact McNemar b=3, c=0, p=0.25), confirming that the "
        f"legacy enumeration bug strictly duplicated deterministic predictions without altering underlying per-image behavior.",
        bold_prefix="Legacy Checkpoint Audit.",
    )
    add_para_to_49(
        f"Near-Duplicate Audit and Cross-Protocol Evaluation (O, F, and G). Figure 13 shows the nearest-neighbor ResNet-50 cos8 "
        f"similarity distributions across train–train and test–train pairs together with model accuracy stratified by overlap. "
        f"Exact SHA-256 checksums plus cos8 >= 0.996 link {clust['test_with_train_neighbor']}/715 ({clust['test_with_train_neighbor_pct']:.2f}%) "
        f"test images to training-folder items across 108 proxy clusters. On those 111 overlapping test images, all ResNet-family "
        f"models, Ablations A/B, and CNN–ViT Fusion achieve 100.00 ± 0.00% across five seeds (DeiT-Small: "
        f"{leak_m['deit_small']['with_neighbor_acc_mean']:.2f}%, VGG-16: {leak_m['vgg16']['with_neighbor_acc_mean']:.2f}%, "
        f"EfficientNet-B0: {leak_m['efficientnet_b0']['with_neighbor_acc_mean']:.2f}%; Table 3), concentrating pretrained errors in "
        f"the 604 non-duplicate Protocol F samples; however, because overlap affects only 15.52% of test images, clean versus full "
        f"Protocol O accuracy differs by just 0.03–0.32 percentage points from unrounded 5-seed means (0.02–0.32 pp from rounded "
        f"Table 3 means; Custom CNN scores +0.15 pp unrounded / +0.14 pp rounded higher on the clean subset). Under full 70/15/15 cluster-grouped splitting (Protocol G, n = 1,103; Tables 11 and 13), "
        f"ImageNet-pretrained ResNet, DeiT, and fusion networks maintain 99.91%–99.96% accuracy (0.4–1.0 mean errors), whereas "
        f"non-pretrained Custom 3-Layer CNN drops from {fm('protocol_o','custom_cnn')}% (O) to {fm('protocol_g','custom_cnn')}% "
        f"(G, 12.0 ± 4.5 errors), giving CNN–ViT Fusion a statistically significant +1.03 pp advantage over Custom CNN "
        f"(95% t-CI [+0.57, +1.50] pp; Holm p < 0.05 in 4/5 seeds; median Holm p = 0.0117). Classical RF-HOG similarly declines "
        f"from 96.70% (O) to {fm('protocol_g','rf_hog')}% (G).",
        bold_prefix="Near-Duplicate Audit and Cross-Protocol Evaluation (O, F, and G).",
    )
    anchor_49 = insert_new_figure_after(
        doc, anchor_49, FIG_DIR / "fig13_near_dup_leakage.png",
        (
            "Figure 13. Near-duplicate similarity audit: (top) train–train vs. test–train max dihedral ResNet-50 cosine similarity "
            "highlighting exact/augmented overlap above cos8 = 0.996 (111/715 test images = 15.52%); (bottom) Protocol O test "
            "accuracy decomposed into near-duplicate items (n = 111) versus clean Protocol F items (n = 604)."
        ),
        width_in=6.27,
    )
    add_para_to_49(
        f"Programmatic Parameter Audit and Controlled Ablation Chain. Table 10 documents exact adaptation scopes, gradient "
        f"accumulation factors, and programmatic parameter audits verifying zero discrepancy between requires_grad parameters and "
        f"actually updated checkpoint tensors across all ten deep models (CNN–ViT Fusion: all 21,909,826 parameters including "
        f"100,352 pos_embed weights confirmed updated). Tracing the matched ablation progression across Protocols O, F, and G "
        f"(Table 11 and Figure 14) shows that ResNet-50 conv1–layer3 + GAP + MLP (Ablation A, 8.81M params) attains 99.78% (O), "
        f"99.74% (F), and 99.96% (G); adding 1×1 channel compression (Ablation B, 9.20M params) yields 99.61% (O), 99.54% (F), "
        f"and 99.96% (G); and appending the 4-layer Transformer + positional embedding (CNN–ViT Fusion, 21.91M params) yields "
        f"99.61% (O), 99.54% (F), and 99.95% (G), matching standalone DeiT-Small (99.66% O / 99.91% G) and ResNet-50 Matched "
        f"(99.78% O / 99.95% G). Despite Ablation B and CNN–ViT Fusion sharing identical Protocol O pooled counts (14 FN, 0 FP "
        f"over 5 seeds), audit of per-image prediction CSVs confirms distinct decision behavior: Seeds 44, 45, and 46 disagree "
        f"on 2, 3, and 3 test images, respectively (symmetric mean b = c = 0.8, max |Δp| = 0.8518), and diverge sharply on "
        f"HSS-IAD. On Dabhi pump impellers, therefore, fine-tuning depth (conv1–layer3 vs. layer4-only) accounts for the accuracy "
        f"gain, whereas the Transformer encoder adds compute without improving classification.",
        bold_prefix="Programmatic Parameter Audit and Controlled Ablation Chain.",
    )
    t10_cap_p = add_para_to_49(
        "Table 10. Programmatic Fine-Tuning Scope, Gradient Accumulation Configuration, and Verified Total / Trainable / Updated Parameter Audit (Protocol O, Seed 42)",
        align="center", sb=60, sa=60, sz=24
    )
    anchor_49 = insert_new_table_after(
        anchor_49, d["tables"]["table_10"], doc.tables[0]._element, total_width_in=10.5, font_pt=12,
        col_weights=[1.20, 3.05, 1.15, 1.35, 1.35, 1.55, 0.85], lr_dxa=28, tb_dxa=16
    )
    t10_tbl_el = anchor_49
    add_para_to_49(
        "Table 11. Cross-Protocol Ablation and Generalization Comparison Across Protocol O (n = 715), Protocol F Clean (n = 604), and Cluster-Grouped Protocol G (n = 1,103) (5-Seed Mean ± SD)",
        align="center", sb=120, sa=60, sz=24
    )
    anchor_49 = insert_new_table_after(
        anchor_49, d["tables"]["table_11"], doc.tables[0]._element, total_width_in=6.27, font_pt=12,
        col_weights=[1.25, 0.95, 0.95, 1.02, 0.95, 1.15], lr_dxa=28, tb_dxa=20
    )
    anchor_49 = insert_new_figure_after(
        doc, anchor_49, FIG_DIR / "fig14_ablation_and_protocols.png",
        (
            "Figure 14. Controlled ablation chain (Ablation A → Ablation B → CNN–ViT Fusion) alongside ResNet-50 (L4 only), "
            "ResNet-50 (Matched), standalone DeiT-Small, and Custom 3-Layer CNN across Protocols O, F, and G (5-seed Mean ± SD)."
        ),
        width_in=6.27,
    )
    add_para_to_49(
        f"Perturbation Robustness, Calibration, and Selective Prediction. Under clean accuracy parity, test-time corruptions "
        f"expose striking architectural differences (Figure 15). Under Gaussian noise σ = 0.05 and σ = 0.10, standalone "
        f"DeiT-Small exhibits exceptional resilience ({rob['deit_small']['gauss_noise_0.05']['mean']:.2f}% and "
        f"{rob['deit_small']['gauss_noise_0.10']['mean']:.2f}%), vastly outperforming CNN–ViT Fusion "
        f"({rob['cnn_vit']['gauss_noise_0.05']['mean']:.2f}% and {rob['cnn_vit']['gauss_noise_0.10']['mean']:.2f}%), ResNet-50 "
        f"Matched ({rob['resnet50_matched']['gauss_noise_0.10']['mean']:.2f}%), Ablation A "
        f"({rob['ablation_a']['gauss_noise_0.10']['mean']:.2f}%), and Custom CNN ({rob['custom_cnn']['gauss_noise_0.10']['mean']:.2f}%). "
        f"Conversely, Custom CNN shows marked sensitivity to darkening (brightness ×0.7: {rob['custom_cnn']['brightness_0.7']['mean']:.2f}% "
        f"vs. >= 97.9% for pretrained models except EfficientNet-B0 95.36%), while ResNet-18 degrades under strong JPEG "
        f"compression (q = 20: {rob['resnet18']['jpeg_q20']['mean']:.2f}% vs. >= 94.8% for DeiT-Small, Ablation A, ResNet-50 "
        f"Matched, and CNN–ViT). Meanwhile, probability calibration (Protocol O, 5 seeds) is strongest for CNN–ViT Fusion "
        f"(15-bin ECE = {cal['cnn_vit']['ece_mean']:.4f} ± {cal['cnn_vit']['ece_sd']:.4f}, Brier = {cal['cnn_vit']['brier_mean']:.4f}) "
        f"and Ablation A (ECE = {cal['ablation_a']['ece_mean']:.4f} ± {cal['ablation_a']['ece_sd']:.4f}, lowest Brier = "
        f"{cal['ablation_a']['brier_mean']:.4f}, NLL = {cal['ablation_a']['nll_mean']:.4f}), vs. {cal['custom_cnn']['ece_mean']:.4f} "
        f"for Custom CNN and {cal['efficientnet_b0']['ece_mean']:.4f} for EfficientNet-B0. With validation-selected reject-option "
        f"thresholds targeting 95% coverage, CNN–ViT Fusion ({cal['cnn_vit']['selective']['0.95']['cov_mean']:.2f}% test coverage), "
        f"Ablation A, ResNet-50 Matched, and DeiT-Small all reach 100.00% test accuracy (0 FP, 0 FN on accepted samples).",
        bold_prefix="Perturbation Robustness, Calibration, and Selective Prediction.",
    )
    anchor_49 = insert_new_figure_after(
        doc, anchor_49, FIG_DIR / "fig15_robustness_curves.png",
        (
            "Figure 15. Protocol O test-time perturbation robustness across 5 seeds (Mean ± SD) covering additive Gaussian noise "
            "(σ = 0.02–0.10), Gaussian blur and JPEG compression, and brightness, contrast, and ±15° rotation shifts."
        ),
        width_in=6.27,
    )
    add_para_to_49(
        f"External Generalization on HSS-IAD (Casting_class1–3). To move beyond single-benchmark saturation, Table 12, Table 13, "
        f"and Figure 16 evaluate both zero-shot cross-domain transfer from Dabhi-trained models (160-image HSS-IAD probe: 69 "
        f"defective, 91 acceptable; 56.88% majority class) and native supervised 5-seed training under HSS-IAD's severe class "
        f"imbalance (23.7:1 in training: 1,256 acceptable / 53 defective; 22.0:1 in validation and test: 418 acceptable / 19 "
        f"defective = 4.35% defect prevalence). Under zero-shot transfer, all ten deep models collapse near the 56.88% majority "
        f"baseline (53.12%–58.25% accuracy, ROC-AUC 0.517–0.623), confirming that single-domain Dabhi weights do not transfer "
        f"without adaptation across cameras, part geometries, and defect typologies. Under supervised HSS-IAD fine-tuning, "
        f"checkpoints were selected by unweighted validation accuracy—on which a majority-class classifier already scores "
        f"418/437 = 95.65%—rendering these imbalanced comparisons exploratory. Under this standard unweighted cross-entropy "
        f"protocol, classical SVM-HOG and RF-HOG, from-scratch Custom CNN, and bottlenecked Ablation B (5/5 seeds) collapse to "
        f"majority-class prediction (95.65% accuracy, 0.00% defect recall, 0.00% F1), while Ablation A converges in 3/5 seeds "
        f"(49.28 ± 45.21% F1). In contrast, ResNet-50 (Matched) achieves the highest overall accuracy and F1 "
        f"({fm('hss_iad_supervised','resnet50_matched')}%, F1 {fm('hss_iad_supervised','resnet50_matched','f1')}%, Recall "
        f"{fm('hss_iad_supervised','resnet50_matched','recall')}%, AUC 0.9983), CNN–ViT Fusion reaches "
        f"{fm('hss_iad_supervised','cnn_vit')}% accuracy with the highest mean defect recall "
        f"({fm('hss_iad_supervised','cnn_vit','recall')}% recall, F1 {fm('hss_iad_supervised','cnn_vit','f1')}%, AUC 0.9977; "
        f"beating Ablation B and Custom CNN by +2.75 pp, 95% t-CI [+1.68, +3.81] pp, Holm p < 0.05 in 2/5 seeds; Table 13), and "
        f"DeiT-Small reaches {fm('hss_iad_supervised','deit_small')}% (F1 {fm('hss_iad_supervised','deit_small','f1')}%, AUC 0.9890). "
        f"Because ResNet-50 (Matched) achieves higher F1 without self-attention, avoiding majority-class collapse reflects "
        f"full-backbone transfer capacity rather than a specific Transformer effect.",
        bold_prefix="External Generalization on HSS-IAD (Casting_class1–3).",
    )
    add_para_to_49(
        "Table 12. External Validation on HSS-IAD (Casting_class1–3 [45]): Zero-Shot Transfer Across All Ten Deep Models (n = 160) and Supervised Fine-Tuning Performance (n = 437, 4.35% Defect Prevalence; 5-Seed Mean ± SD)",
        align="center", sb=100, sa=60, sz=24
    )
    anchor_49 = insert_new_table_after(
        anchor_49, d["tables"]["table_12"], doc.tables[0]._element, total_width_in=6.27, font_pt=12,
        col_weights=[1.05, 0.92, 0.68, 0.92, 0.90, 0.90, 0.90], lr_dxa=26, tb_dxa=18
    )
    anchor_49 = insert_new_figure_after(
        doc, anchor_49, FIG_DIR / "fig16_hss_iad_transfer.png",
        (
            "Figure 16. External HSS-IAD benchmark validation [45]: (top) zero-shot failure near the 56.88% majority baseline "
            "(n = 160); (bottom) supervised accuracy versus defect F1-score under 4.35% defect prevalence (n = 437), showing majority-class "
            "collapse of Ablation B, Custom CNN, and HOG models relative to ResNet-50 (Matched), CNN–ViT Fusion, and DeiT-Small."
        ),
        width_in=6.4,
    )
    t13_cap_p = add_para_to_49(
        "Table 13. Exploratory Per-Seed Exact Two-Sided McNemar Tests on Cluster-Grouped Protocol G (n = 1,103) and Supervised HSS-IAD (n = 437) Across Five Seeds",
        align="center", sb=40, sa=40, sz=24
    )
    anchor_49 = insert_new_table_after(
        anchor_49, d["tables"]["table_13"], doc.tables[0]._element, total_width_in=10.5, font_pt=12,
        col_weights=[1.25, 2.25, 0.78, 1.38, 1.04, 0.85, 1.30, 1.65], lr_dxa=26, tb_dxa=8
    )
    t13_tbl_el = anchor_49
    t13_note_p = add_para_to_49(
        (
            "Note to Table 13. On Protocol G, Ablation A and Ablation B differ on 2/1,103 images in Seed 42 and Seed 43, producing "
            "mirrored discordances relative to CNN–ViT Fusion (Seed 42: b/c = 0/1 vs. 2/1; Seed 43: b/c = 2/1 vs. 0/1; Seeds 44–45: "
            "0/0; Seed 46: 0/1; all exact p = 1.0000), yielding identical 5-seed summary rows. On supervised HSS-IAD, both Ablation B "
            "and Custom 3-Layer CNN predict 0/437 defective images across all five seeds, producing identical McNemar comparisons "
            "against CNN–ViT Fusion."
        ),
        sb=40, sa=20, bold_prefix="Note to Table 13.",
    )

    # ---------------- SECTION 4.10 LIMITATIONS (old P211..P217) ----------------
    replace_paragraph_with_diff(ps[211], "4.10 Limitations", "Section 4.10 Heading (P211)", changelog)
    replace_paragraph_with_diff(
        ps[212],
        (
            "Several limitations qualify these findings. First, although external HSS-IAD castings [45] were added to "
            "complement Dabhi [26], HSS-IAD features a different camera/background distribution with only 19 test defects (4.35% "
            "prevalence) and no explicit repository license file alongside its ICME 2025 release; both datasets remain offline "
            "laboratory collections rather than live production-line image streams."
        ),
        "Section 4.10 Limitations 1 (P212)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[213],
        (
            "Second, physical-part identities are unrecorded in Dabhi [26]; our cos8 >= 0.996 connected components serve strictly "
            "as a visual similarity proxy and cannot guarantee absence of subtler multi-view variants of identical impellers across "
            "splits. Meanwhile, our evaluation uses standardized AdamW + cosine settings, unweighted validation-accuracy checkpoint "
            "selection (rendering supervised HSS-IAD results exploratory where majority prediction achieves 95.65%), and no "
            "mixed-precision acceleration; micro-batch 16 × 2 accumulation was used for CNN–ViT Fusion and VGG-16 with model.train() "
            "active, updating BatchNorm running statistics over 16-image micro-batches rather than 32-image batches as in Ablations A and B."
        ),
        "Section 4.10 Limitations 2 (P213)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[214],
        (
            "Third, five random seeds (df = 4) quantify optimization variability on fixed partitions and provide modest statistical "
            "power for rare-error differences in near-ceiling regimes, while residual CUDA kernel non-determinism cannot be "
            "completely eliminated despite deterministic flags and unified seeding."
        ),
        "Section 4.10 Limitations 3 (P214)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[215],
        (
            "Fourth, gradient-based saliency maps remain strictly exploratory input-sensitivity visualizations. Although they passed "
            "cascading network randomization checks [37], neither Dabhi nor HSS-IAD evaluations quantified spatial defect-mask IoU "
            "for localization, nor did we benchmark Shapley perturbation attributions [29] or Transformer self-attention rollouts."
        ),
        "Section 4.10 Limitations 4 (P215)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[216],
        (
            "Finally, all latency and throughput figures were recorded on an RTX 3050 laptop GPU and host CPU rather than on target "
            "embedded shop-floor edge accelerators (e.g., Jetson Orin/Nano or industrial smart cameras), and INT8 model sizes are "
            "analytical FP32/4 estimates rather than post-quantization empirical measurements."
        ),
        "Section 4.10 Limitations 5 (P216)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[217],
        (
            "Future work should examine focal/class-balanced objectives on heavily skewed industrial benchmarks, validate "
            "INT8-quantized throughput directly on edge hardware, and incorporate pixel-level defect annotations to benchmark "
            "explanation faithfulness quantitatively."
        ),
        "Section 4.10 Future Work (P217)",
        changelog,
    )

    # ---------------- SECTION 5 CONCLUSION (P220..P224) ----------------
    replace_paragraph_with_diff(
        ps[220],
        (
            "This study conducted a leakage-audited, multi-seed, ablation-controlled evaluation of CNN–Vision Transformer fusion "
            "for casting defect classification across three protocols of the Dabhi pump-impeller dataset (Protocols O, F, and G) and "
            "the external HSS-IAD casting benchmark."
        ),
        "Section 5 Conclusion Intro (P220)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[221],
        (
            f"Three substantive empirical conclusions emerge. First, on saturated overhead pump-impeller castings (Protocol O, n = 715), "
            f"with all 21,909,826 parameters (including learned positional embeddings) updated under cluster-grouped validation "
            f"splitting, CNN–ViT Fusion achieves {fm('protocol_o','cnn_vit')}% accuracy—showing no statistically detectable difference "
            f"from Matched ResNet-50 ({fm('protocol_o','resnet50_matched')}%), standalone DeiT-Small ({fm('protocol_o','deit_small')}%), "
            f"or Transformer-free Ablation A ({fm('protocol_o','ablation_a')}%, 33.80 MiB, 9.12 ms E2E; Holm p = 1.00). Thus, "
            f"ResNet-50 backbone fine-tuning depth (conv1–layer3), rather than self-attention, drives classification accuracy on "
            f"this benchmark, while 15.52% (111/715) of official test images share near-duplicates with training (with clean versus "
            f"full accuracy differing by 0.03–0.32 pp unrounded / 0.02–0.32 pp from rounded Table 3 means). Second, architectures diverge beyond clean "
            f"in-distribution testing: under σ = 0.10 Gaussian noise, pure DeiT-Small preserves "
            f"{rob['deit_small']['gauss_noise_0.10']['mean']:.2f}% accuracy versus {rob['cnn_vit']['gauss_noise_0.10']['mean']:.2f}% "
            f"for CNN–ViT Fusion; under cluster-grouped Protocol G (n = 1,103), ImageNet-pretrained ResNet, DeiT, and fusion "
            f"models reach 99.91%–99.96% while from-scratch Custom CNN falls to {fm('protocol_g','custom_cnn')}% (CNN–ViT vs. Custom "
            f"CNN Holm p < 0.05 in 4/5 seeds). Third, zero-shot Dabhi models collapse on external HSS-IAD castings (53.12%–58.25%), "
            f"whereas under exploratory supervised training at 4.35% defect prevalence, ResNet-50 Matched "
            f"({fm('hss_iad_supervised','resnet50_matched')}%, F1 {fm('hss_iad_supervised','resnet50_matched','f1')}%) and CNN–ViT "
            f"Fusion ({fm('hss_iad_supervised','cnn_vit')}%, F1 {fm('hss_iad_supervised','cnn_vit','f1')}%, Recall "
            f"{fm('hss_iad_supervised','cnn_vit','recall')}%) avoid majority-class collapse while bottlenecked Ablation B, "
            f"Custom CNN, and classical HOG models fall to zero defect recall."
        ),
        "Section 5 Conclusion Main (P221)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[222],
        (
            "Exploratory vanilla input-gradient saliency maps computed across balanced stratified samples and all 715 test predictions "
            "passed full-network randomization sanity checks [37], yet remain unvalidated against pixel-level defect annotations."
        ),
        "Section 5 Conclusion Saliency (P222)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[223],
        (
            "Key remaining qualifications include laboratory rather than production-line imagery, visual-proxy rather than provenance-logged "
            "part grouping, micro-batch 16 × 2 accumulation for two large-activation models on 4 GB VRAM, host-GPU rather than "
            "embedded edge benchmarking, and modest statistical power at n = 5 seeds."
        ),
        "Section 5 Conclusion Limitations (P223)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[224],
        (
            "Future work should evaluate class-imbalanced loss formulations on multi-foundry casting benchmarks, benchmark INT8-quantized "
            "Ablation A, ResNet-50, and DeiT-Small on industrial edge hardware, and quantify attribution localization against expert "
            "pixel defect masks."
        ),
        "Section 5 Conclusion Future Work (P224)",
        changelog,
    )

    # Authors' Contributions initials AD (P229)
    replace_paragraph_with_diff(
        ps[229],
        (
            "All authors contributed to the study conception and design. Material preparation, data collection and analysis were "
            "performed by NA, YK, AD, and SS. The first draft of the manuscript was written by NA, YK, AD and SS and all authors "
            "commented on previous versions of the manuscript. All authors read and approved the final manuscript."
        ),
        "Authors' Contributions (Initials AD fix, P229)",
        changelog,
    )

    # ---------------- DATA AVAILABILITY & SUPPLEMENTARY (P235..P238) ----------------
    replace_paragraph_with_diff(
        ps[235],
        (
            "All training, auditing, statistical, figure-generation, and table-reproduction scripts, YAML configurations, exact "
            "split manifests (Protocols O, F, G, and HSS-IAD), per-image test prediction CSVs for every model and seed, parameter "
            "audit JSONs, SHA-256 checkpoint checksums, and key Protocol O Seed-42 weights (< 100 MiB: ResNet-50 Matched, Ablation A, "
            "Ablation B, CNN–ViT Fusion, DeiT-Small, ResNet-18, ResNet-50 L4-only, EfficientNet-B0, and RF-HOG) are publicly hosted "
            "under checkpoints/protocol_o/ in the GitHub repository below:"
        ),
        "Data and Code Availability (P235)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[236],
        (
            "https://github.com/yashkumarkhairnar-byte/casting-defect-cnn-vit-benchmark — Oversized binaries (> 100 MiB Git limit: "
            "VGG-16, Custom CNN, SVM-HOG) and remaining seeds/protocols (128 total files, 11.46 GiB) are checksum-indexed in "
            "checkpoints/SHA256SUMS.txt and available from the corresponding author upon request. All manuscript tables, confusion "
            "counts, and statistical summaries regenerate directly from the archived CSV predictions via reproduce_tables.py and "
            "are audited against legacy checkpoints (legacy_audit_summary.json). The Dabhi dataset [26] is publicly available on "
            "Kaggle, and HSS-IAD [45] is hosted by its original authors."
        ),
        "Data and Code Availability URL & Note (P236)",
        changelog,
    )
    replace_paragraph_with_diff(
        ps[238],
        "Per-seed metric tables, paired per-seed McNemar logs, parameter audits, near-duplicate calibration sheets, and the legacy checkpoint audit summary are included in the reproducibility release.",
        "Supplementary Information (P238)",
        changelog,
    )

    # ---------------- APPEND NEW REFERENCES [42..49] ----------------
    new_refs = [
        "Moshayedi, A. J., Nowzari, R., Taherinezhad, M., Najafabadi, H. E., Khan, A. S., Nejad, M. G., & Ghanbari, N. (2025). Investigation and characterization of pipe defects and techniques, and challenges toward the protection of environmental protection. Iranian Journal of Chemistry and Chemical Engineering, 44(6), 1724–1756. https://doi.org/10.30492/ijcce.2025.2051834.6993",
        "Xu, G., Khan, A. S., Moshayedi, A. J., Zhang, X., & Shuxin, Y. (2022). The object detection, perspective and obstacles in robotic: A review. EAI Endorsed Transactions on AI and Robotics, 1(1), e13. https://doi.org/10.4108/airo.v1i1.2709",
        "Khan, A. S., Rahman, A., & Moshayedi, A. J. (2025). Pipeline surface defect detection using YOLOv11 with attention mechanisms: A comparative study of SA, LKA, and CBAM approaches. Journal of Robotics Research, 2(2), 1–9. https://doi.org/10.64820/aepjrr.22.1.9.122025",
        "Wang, Q., Gao, S., Hu, J., Yu, J., Tong, X., Li, Y., & Zhang, W. (2025). HSS-IAD: A heterogeneous same-sort industrial anomaly detection dataset. In Proceedings of the IEEE International Conference on Multimedia and Expo (ICME), arXiv:2504.12689.",
        "Sundaram, S., & Zeid, A. (2023). Artificial intelligence-based smart quality inspection for manufacturing. Micromachines, 14(3), 570. https://doi.org/10.3390/mi14030570",
        "Gupta, R., Anand, V., Gupta, S., & Koundal, D. (2023). Deep learning model for defect analysis in industry using casting images. Expert Systems with Applications, 232, 120758. https://doi.org/10.1016/j.eswa.2023.120758",
        "Sambandam, S. G., Purushothaman, R., Baig, R. U., Javed, S., Hoang, V. T., & Tran-Trung, K. (2023). Intelligent surface defect detection for submersible pump impeller using MobileNet V2 architecture. The International Journal of Advanced Manufacturing Technology, 124(10), 3519–3532. https://doi.org/10.1007/s00170-022-10386-x",
        "Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65–70. https://doi.org/10.2307/4615733",
        "Khan, A. S., & Zhang, J. (2026). Lightweight AI for cultural pattern recognition: Safeguarding South Asian regional embroidery heritage. Artificial Intelligence and Applications. https://doi.org/10.47852/aiabonview62027236",
    ]
    append_references(doc, ps[286], new_refs, changelog)

    # Wrap wide multi-col tables Table 2, Table 10, and Table 13 on dedicated A4 Landscape pages (0.55" margins -> 10.59" usable width)
    base_sect = doc.element.body.find(qn("w:sectPr"))
    if base_sect is not None:
        def _wrap_elem_pair_landscape(cap_el: OxmlElement, tbl_el: OxmlElement) -> None:
            p_brk_port = OxmlElement("w:p")
            ppr1 = OxmlElement("w:pPr")
            sp1 = copy.deepcopy(base_sect)
            ppr1.append(sp1)
            p_brk_port.append(ppr1)
            cap_el.addprevious(p_brk_port)

            p_brk_land = OxmlElement("w:p")
            ppr2 = OxmlElement("w:pPr")
            sp2 = copy.deepcopy(base_sect)
            pgSz = sp2.find(qn("w:pgSz"))
            if pgSz is not None:
                pgSz.set(qn("w:w"), "16838")
                pgSz.set(qn("w:h"), "11906")
                pgSz.set(qn("w:orient"), "landscape")
            pgMar = sp2.find(qn("w:pgMar"))
            if pgMar is not None:
                pgMar.set(qn("w:left"), "792")
                pgMar.set(qn("w:right"), "792")
                pgMar.set(qn("w:top"), "720")
                pgMar.set(qn("w:bottom"), "720")
            ppr2.append(sp2)
            p_brk_land.append(ppr2)
            tbl_el.addnext(p_brk_land)

        _wrap_elem_pair_landscape(ps[126]._element, doc.tables[1]._element)
        _wrap_elem_pair_landscape(t10_cap_p, t10_tbl_el)
        _wrap_elem_pair_landscape(t13_cap_p, t13_note_p)

    # Global post-pass: 12pt Times New Roman from Abstract onward (incl. ALL tables, keeping Title/Authors untouched)
    # and center-align ALL Figure X. and Table X. titles/captions
    def _force_rpr_12pt_tnr(rpr_el: OxmlElement) -> None:
        for tag_sz in ("w:sz", "w:szCs"):
            sel = rpr_el.find(qn(tag_sz))
            if sel is None:
                sel = OxmlElement(tag_sz)
                rpr_el.append(sel)
            sel.set(qn("w:val"), "24")
        rf = rpr_el.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            rpr_el.insert(0, rf)
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rf.set(qn(attr), "Times New Roman")

    def _force_runs_12pt_tnr(container: OxmlElement) -> None:
        for ppr_el in container.findall(f".//{{{W_NS}}}pPr"):
            prpr = ppr_el.find(qn("w:rPr"))
            if prpr is not None:
                _force_rpr_12pt_tnr(prpr)
        for r_el in container.findall(f".//{{{W_NS}}}r"):
            if r_el.find(qn("w:drawing")) is not None:
                continue
            rpr = r_el.find(qn("w:rPr"))
            if rpr is None:
                rpr = OxmlElement("w:rPr")
                r_el.insert(0, rpr)
            _force_rpr_12pt_tnr(rpr)
        for mr_el in container.findall(f".//{{{M_NS}}}r"):
            rpr = mr_el.find(qn("w:rPr"))
            if rpr is None:
                rpr = OxmlElement("w:rPr")
                mr_el.insert(0, rpr)
            _force_rpr_12pt_tnr(rpr)

    body_children = list(doc.element.body)
    seen_abstract = False
    for el in body_children:
        tag = el.tag.split("}")[-1]
        if tag == "p":
            txt = "".join(t.text or "" for t in el.findall(f".//{{{W_NS}}}t")).strip()
            if txt.startswith("Abstract"):
                seen_abstract = True
            if not seen_abstract:
                continue
            _force_runs_12pt_tnr(el)
            # Center align ALL Figure X. and Table X. captions, and keep figures/tables attached to their captions
            has_drawing = el.find(f".//{{{W_NS}}}drawing") is not None
            is_table_cap = bool(re.match(r"^Table\s+\d+\.", txt))
            is_fig_cap = bool(re.match(r"^Figure\s+\d+\.", txt))
            if has_drawing or is_table_cap:
                ppr = el.find(qn("w:pPr"))
                if ppr is None:
                    ppr = OxmlElement("w:pPr")
                    el.insert(0, ppr)
                if ppr.find(qn("w:keepNext")) is None:
                    ppr.append(OxmlElement("w:keepNext"))
            if is_fig_cap or is_table_cap:
                ppr = el.find(qn("w:pPr"))
                if ppr is None:
                    ppr = OxmlElement("w:pPr")
                    el.insert(0, ppr)
                for old_ind in ppr.findall(qn("w:ind")):
                    ppr.remove(old_ind)
                ind = OxmlElement("w:ind")
                ind.set(qn("w:left"), "0")
                ind.set(qn("w:right"), "0")
                ind.set(qn("w:firstLine"), "0")
                ppr.append(ind)
                for old_jc in ppr.findall(qn("w:jc")):
                    ppr.remove(old_jc)
                jc = OxmlElement("w:jc")
                jc.set(qn("w:val"), "center")
                ppr.append(jc)
        elif tag == "tbl" and seen_abstract:
            _force_runs_12pt_tnr(el)

    # Save highlighted copy
    hl_path = FINAL_DIR / "Manuscript_v12_highlighted.docx"
    doc.save(hl_path)

    # Build zero-highlight clean copy directly from doc
    doc_clean = Document(hl_path)
    removed_clean = strip_all_highlights(doc_clean)
    clean_path = FINAL_DIR / "Manuscript_v12_clean.docx"
    doc_clean.save(clean_path)

    # Write Change_Log.md
    cl_lines = [
        "# Revision v12 Change Log (`Manuscript_v11.docx` -> `Manuscript_v12`)",
        "",
        "Every inserted or modified span in `Manuscript_v12_highlighted.docx` is highlighted yellow (`w:highlight w:val=\"yellow\"`), "
        "including changed tokens inside OMML equations (`P052`), modified/new table cells (`Tables 1–12`), replaced/new figure captions (`Figures 1–16`), "
        "newly inserted Section 4.9, and appended References `[42–50]`. Original references `[1–41]` were left unrenumbered.",
        "",
        "## Explicitly Removed Elements & Template Remnants",
        "",
    ]
    for dl in deletions:
        cl_lines.append(f"- {dl}")
    cl_lines.extend([
        "- Deleted stray `'E'` paragraph (`v11 P177`) before Figure 10.",
        "- Deleted stray `']'` after `'completeness.'` in Section 3.10 (`v11 P097`).",
        "- Deleted obsolete empty acceptable-class saliency paragraph (`v11 P186`) and redundant SHAP disclaimer (`v11 P192`); removed all occurrences of `'SHAP'` and replaced with `'Shapley-value attribution [29]'` / `'vanilla input-gradient saliency [30]'`.",
        "- Replaced `'NVDIA'` typo with `'NVIDIA'` (`Section 2.2`).",
        "- Updated SVM RBF kernel coefficient in Eq. (1) prose/OMML from `'γ=auto'` to `'γ=scale'` matching code (`Section 3.1`).",
        "- Removed revision history and duplicate-enumeration story from Abstract (`R2.C.14`), relocating a concise factual data-integrity note to `Section 2.3`.",
        "- Renumbered `Section 4.9 Limitations` to `Section 4.10 Limitations` after inserting `Section 4.9` (Leakage Audit, Ablation, Robustness, Calibration & HSS-IAD).",
        "",
        "## Section-by-Section Modification & Deletion Trace",
        "",
    ])
    for item in changelog:
        cl_lines.append(f"### {item['section']}")
        if item["deleted"]:
            cl_lines.append("- **Deleted/Replaced tokens/cells:**")
            for dc in item["deleted"][:12]:
                cl_lines.append(f"  - `{dc}`")
        cl_lines.append(f"- **Summary preview:** {item['new_preview']}")
        cl_lines.append("")

    (FINAL_DIR / "Change_Log.md").write_text("\n".join(cl_lines), encoding="utf-8")
    print(f"Built {hl_path.name}, {clean_path.name} (stripped {removed_clean} highlights), and Change_Log.md!")


if __name__ == "__main__":
    build_v12()
