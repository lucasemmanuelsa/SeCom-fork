# Copyright (c) 2024 Microsoft
# Licensed under The MIT License [see LICENSE for details]

"""Generate Markdown, CSV, LaTeX tables and publication-ready Matplotlib figures
from the local Block A (Long-MT-Bench+) reproduction outputs.
"""

import argparse
import csv
import glob
import json
import os
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Official reference values from Table 3 of the SeCom paper (arXiv:2502.05589v3, ICLR 2025)
# Dataset: Long-MT-Bench+, Generator: Mistral-7B-Instruct-v0.3, Segmentor: GPT-4
PAPER_TABLE3 = {
    "full_history": {
        "label": "Full History",
        "bleu": 10.25,
        "rouge1": 29.43,
        "rouge2": 14.32,
        "rougeL": 23.37,
        "bertscore_f1": 86.77,
        "n_turns": 65.45,
        "n_tokens": 19287,
    },
    "bm25_turn_k3_denoise": {
        "label": "Turn-Level (BM25)",
        "bleu": 13.60,
        "rouge1": 33.28,
        "rouge2": 19.11,
        "rougeL": 27.32,
        "bertscore_f1": 87.52,
        "n_turns": 3.00,
        "n_tokens": 1047,
    },
    "bm25_session_k1_denoise": {
        "label": "Session-Level (BM25)",
        "bleu": 12.49,
        "rouge1": 32.39,
        "rouge2": 17.11,
        "rougeL": 25.66,
        "bertscore_f1": 87.21,
        "n_turns": 13.35,
        "n_tokens": 4118,
    },
    "bm25_segment_k1_denoise": {
        "label": "SeCom (BM25)",
        "bleu": 15.06,
        "rouge1": 35.77,
        "rouge2": 21.35,
        "rougeL": 29.50,
        "bertscore_f1": 87.89,
        "n_turns": 2.87,
        "n_tokens": 906,
    },
    "mpnet_turn_k3_denoise": {
        "label": "Turn-Level (MPNet)",
        "bleu": 12.78,
        "rouge1": 35.06,
        "rouge2": 19.61,
        "rougeL": 28.51,
        "bertscore_f1": 87.77,
        "n_turns": 3.00,
        "n_tokens": 909,
    },
    "mpnet_session_k1_denoise": {
        "label": "Session-Level (MPNet)",
        "bleu": 9.14,
        "rouge1": 28.65,
        "rouge2": 13.91,
        "rougeL": 22.52,
        "bertscore_f1": 86.51,
        "n_turns": 13.43,
        "n_tokens": 3680,
    },
    "mpnet_segment_k1_denoise": {
        "label": "SeCom (MPNet)",
        "bleu": 15.80,
        "rouge1": 36.14,
        "rouge2": 21.49,
        "rougeL": 29.94,
        "bertscore_f1": 88.07,
        "n_turns": 2.77,
        "n_tokens": 820,
    },
}

MAIN_ORDER = [
    ("zero_history", "Zero History"),
    ("full_history", "Full History"),
    ("bm25_turn_k3_denoise", "Turn-Level (BM25)"),
    ("bm25_session_k1_denoise", "Session-Level (BM25)"),
    ("bm25_segment_k1_denoise", "SeCom (BM25)"),
    ("mpnet_turn_k3_denoise", "Turn-Level (MPNet)"),
    ("mpnet_session_k1_denoise", "Session-Level (MPNet)"),
    ("mpnet_segment_k1_denoise", "SeCom (MPNet)"),
]


def setup_plot_style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def load_eval_files(eval_dir: str) -> Dict[str, dict]:
    records = {}
    for path in sorted(glob.glob(os.path.join(eval_dir, "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        key = os.path.splitext(os.path.basename(path))[0]
        records[key] = data
    return records


def save_table(headers: List[str], rows: List[List[str]], base_path: str, caption: str = ""):
    os.makedirs(os.path.dirname(base_path), exist_ok=True)

    # CSV
    with open(base_path + ".csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    # Markdown
    md_lines = []
    if caption:
        md_lines.append(f"### {caption}\n")
    md_lines.append("| " + " | ".join(headers) + " |")
    md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in rows:
        md_lines.append("| " + " | ".join(str(x) for x in r) + " |")
    md_text = "\n".join(md_lines) + "\n"
    with open(base_path + ".md", "w", encoding="utf-8") as f:
        f.write(md_text)

    # LaTeX (booktabs)
    col_fmt = "l" + "r" * (len(headers) - 1)
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption}}}" if caption else "",
        rf"\begin{{tabular}}{{{col_fmt}}}",
        r"\toprule",
        " & ".join(str(h).replace("_", r"\_").replace("#", r"\#") for h in headers) + r" \\",
        r"\midrule",
    ]
    for r in rows:
        escaped = [str(x).replace("_", r"\_").replace("%", r"\%").replace("#", r"\#") for x in r]
        tex_lines.append(" & ".join(escaped) + r" \\")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    with open(base_path + ".tex", "w", encoding="utf-8") as f:
        f.write("\n".join(line for line in tex_lines if line) + "\n")

    return md_text


def build_table1(evals: Dict[str, dict], tables_dir: str):
    headers = [
        "Method",
        "BLEU",
        "ROUGE-1",
        "ROUGE-2",
        "ROUGE-L",
        "BERTScore",
        "QA-F1",
        "Subspan EM",
        "# Turns",
        "# Tokens",
    ]
    rows = []
    for key, label in MAIN_ORDER:
        if key not in evals:
            continue
        d = evals[key]
        rows.append(
            [
                label,
                f"{d['bleu']:.2f}",
                f"{d['rouge1']:.2f}",
                f"{d['rouge2']:.2f}",
                f"{d['rougeL']:.2f}",
                f"{d['bertscore_f1']:.2f}",
                f"{d['qa_f1_score']:.2f}",
                f"{d['best_subspan_em']:.2f}",
                f"{d['n_turns']:.2f}",
                f"{d['n_tokens']:.0f}",
            ]
        )

    md1 = ""
    if rows:
        md1 = save_table(
            headers,
            rows,
            os.path.join(tables_dir, "table1_main_results"),
            caption="Tabela 1: Resultados Principais em Long-MT-Bench+ (Mistral-7B-Instruct-v0.3 4-bit Local)",
        )

    # Side-by-side comparison with Paper Table 3
    comp_headers = [
        "Method",
        "BLEU (Paper / Local)",
        "ROUGE-1 (Paper / Local)",
        "ROUGE-2 (Paper / Local)",
        "ROUGE-L (Paper / Local)",
        "BERTScore (Paper / Local)",
        "# Tokens (Paper / Local)",
    ]
    comp_rows = []
    for key, ref in PAPER_TABLE3.items():
        if key not in evals:
            continue
        loc = evals[key]
        comp_rows.append(
            [
                ref["label"],
                f"{ref['bleu']:.2f} / {loc['bleu']:.2f}",
                f"{ref['rouge1']:.2f} / {loc['rouge1']:.2f}",
                f"{ref['rouge2']:.2f} / {loc['rouge2']:.2f}",
                f"{ref['rougeL']:.2f} / {loc['rougeL']:.2f}",
                f"{ref['bertscore_f1']:.2f} / {loc['bertscore_f1']:.2f}",
                f"{ref['n_tokens']} / {loc['n_tokens']:.0f}",
            ]
        )

    md1b = ""
    if comp_rows:
        md1b = save_table(
            comp_headers,
            comp_rows,
            os.path.join(tables_dir, "table1b_paper_comparison"),
            caption="Tabela 1b: Comparação Direta — Paper (Tabela 3, GPT-4-Seg + Mistral-7B) vs. Reprodução 100% Local (Mistral-7B 4-bit)",
        )

    return md1, md1b


def build_table2(evals: Dict[str, dict], tables_dir: str):
    pairs = [
        ("SeCom (BM25)", "bm25_segment_k1_denoise", "bm25_segment_k1_nodenoise"),
        ("SeCom (MPNet)", "mpnet_segment_k1_denoise", "mpnet_segment_k1_nodenoise"),
        ("Turn-Level (BM25)", "bm25_turn_k3_denoise", "bm25_turn_k3_nodenoise"),
        ("Turn-Level (MPNet)", "mpnet_turn_k3_denoise", "mpnet_turn_k3_nodenoise"),
        ("Session-Level (BM25)", "bm25_session_k1_denoise", "bm25_session_k1_nodenoise"),
        ("Session-Level (MPNet)", "mpnet_session_k1_denoise", "mpnet_session_k1_nodenoise"),
    ]
    headers = [
        "Method",
        "Variant",
        "BLEU",
        "ROUGE-1",
        "ROUGE-2",
        "ROUGE-L",
        "BERTScore",
        "QA-F1",
    ]
    rows = []
    for label, with_k, without_k in pairs:
        if with_k not in evals or without_k not in evals:
            continue
        w = evals[with_k]
        wo = evals[without_k]
        rows.append(
            [
                label,
                "+ Denoise (r=0.75)",
                f"{w['bleu']:.2f}",
                f"{w['rouge1']:.2f}",
                f"{w['rouge2']:.2f}",
                f"{w['rougeL']:.2f}",
                f"{w['bertscore_f1']:.2f}",
                f"{w['qa_f1_score']:.2f}",
            ]
        )
        rows.append(
            [
                label,
                "- Denoise (r=1.00)",
                f"{wo['bleu']:.2f}",
                f"{wo['rouge1']:.2f}",
                f"{wo['rouge2']:.2f}",
                f"{wo['rougeL']:.2f}",
                f"{wo['bertscore_f1']:.2f}",
                f"{wo['qa_f1_score']:.2f}",
            ]
        )
        rows.append(
            [
                label,
                "Delta (+ vs -)",
                f"{w['bleu'] - wo['bleu']:+.2f}",
                f"{w['rouge1'] - wo['rouge1']:+.2f}",
                f"{w['rouge2'] - wo['rouge2']:+.2f}",
                f"{w['rougeL'] - wo['rougeL']:+.2f}",
                f"{w['bertscore_f1'] - wo['bertscore_f1']:+.2f}",
                f"{w['qa_f1_score'] - wo['qa_f1_score']:+.2f}",
            ]
        )

    if not rows:
        return ""
    return save_table(
        headers,
        rows,
        os.path.join(tables_dir, "table2_denoising_ablation"),
        caption="Tabela 2: Estudo de Ablação — Denoising por Compressão (LLMLingua-2, taxa=0.75) em Long-MT-Bench+",
    )


def build_table3_budget(evals: Dict[str, dict], tables_dir: str):
    budget_entries = [
        (k, d)
        for k, d in evals.items()
        if d.get("experiment_group") == "budget"
        or (
            d.get("use_comp_key", True)
            and d.get("granularity") in ("segment", "turn", "session")
            and d.get("retriever") in ("bm25", "mpnet")
        )
    ]
    if not budget_entries:
        return ""

    # Deduplicate by (retriever, granularity, topk)
    seen = {}
    for _, d in budget_entries:
        key = (d["retriever"], d["granularity"], int(d["topk"]))
        seen[key] = d

    # Only build if there is at least one granularity with >1 topk value
    per_pair = {}
    for (ret, gran, k) in seen:
        per_pair.setdefault((ret, gran), []).append(k)
    if not any(len(ks) > 1 for ks in per_pair.values()):
        return ""

    headers = [
        "Retriever",
        "Granularity",
        "Top-K",
        "# Turns",
        "# Tokens",
        "BLEU",
        "ROUGE-L",
        "BERTScore",
        "QA-F1",
    ]
    rows = []
    for (ret, gran, k) in sorted(seen.keys()):
        d = seen[(ret, gran, k)]
        rows.append(
            [
                ret.upper(),
                gran.capitalize(),
                str(k),
                f"{d['n_turns']:.2f}",
                f"{d['n_tokens']:.0f}",
                f"{d['bleu']:.2f}",
                f"{d['rougeL']:.2f}",
                f"{d['bertscore_f1']:.2f}",
                f"{d['qa_f1_score']:.2f}",
            ]
        )

    return save_table(
        headers,
        rows,
        os.path.join(tables_dir, "table3_context_budget"),
        caption="Tabela 3: Sensibilidade ao Orçamento de Contexto (Top-K / Tokens) por Granularidade",
    )


def build_table4_efficiency(evals: Dict[str, dict], result_dir: str, tables_dir: str):
    headers = [
        "Stage / Experiment",
        "Total Time (s)",
        "Sec / Question",
        "Peak RAM (MB)",
        "Peak VRAM (MB)",
        "Extra Info",
    ]
    rows = []

    seg_stats_files = sorted(glob.glob(os.path.join(result_dir, "*seg*_stats.json")))
    for p in seg_stats_files:
        with open(p, "r", encoding="utf-8") as f:
            s = json.load(f)
        extra = (
            f"avg_seg/sess={s.get('avg_segments_per_session')}, "
            f"parse_ok={s.get('llm_parse_success_rate')}%"
        )
        rows.append(
            [
                f"Segmentation ({os.path.basename(s.get('segment_model', 'local'))})",
                f"{s.get('total_sec', 0):.1f}",
                "-",
                f"{s.get('peak_ram_mb', 0):.0f}",
                f"{s.get('peak_vram_mb', 0):.0f}",
                extra,
            ]
        )

    comp_stats_files = sorted(glob.glob(os.path.join(result_dir, "*comp*_stats.json")))
    for p in comp_stats_files:
        with open(p, "r", encoding="utf-8") as f:
            s = json.load(f)
        seg_ratio = s.get("token_ratios", {}).get("segments", {}).get("realized_rate")
        extra = f"target={s.get('target_compress_rate')}, realized_seg={seg_ratio}"
        rows.append(
            [
                "Compression (LLMLingua-2)",
                f"{s.get('total_sec', 0):.1f}",
                "-",
                f"{s.get('peak_ram_mb', 0):.0f}",
                f"{s.get('peak_vram_mb', 0):.0f}",
                extra,
            ]
        )

    for key, label in MAIN_ORDER:
        if key not in evals:
            continue
        d = evals[key]
        gen_sec = d.get("generation_total_sec")
        spq = d.get("avg_sec_per_question")
        rows.append(
            [
                f"Generate: {label}",
                f"{gen_sec:.1f}" if gen_sec is not None else "-",
                f"{spq:.2f}" if spq is not None else "-",
                f"{d.get('gen_peak_ram_mb', 0):.0f}" if d.get("gen_peak_ram_mb") else "-",
                f"{d.get('gen_peak_vram_mb', 0):.0f}" if d.get("gen_peak_vram_mb") else "-",
                f"ctx={d['n_tokens']:.0f} tok",
            ]
        )

    if not rows:
        return ""
    return save_table(
        headers,
        rows,
        os.path.join(tables_dir, "table4_efficiency"),
        caption="Tabela 4: Análise de Custo Computacional e Consumo de Memória (NVIDIA RTX 3090 24 GB VRAM)",
    )


def save_figure(fig, base_path: str):
    os.makedirs(os.path.dirname(base_path), exist_ok=True)
    fig.savefig(base_path + ".png")
    fig.savefig(base_path + ".pdf")
    plt.close(fig)


def plot_fig1_paper_vs_local(evals: Dict[str, dict], figures_dir: str):
    common_keys = [k for k in PAPER_TABLE3 if k in evals]
    if not common_keys:
        return False

    metrics = [
        ("bleu", "BLEU"),
        ("rougeL", "ROUGE-L"),
        ("bertscore_f1", "BERTScore F1"),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 4.5))
    x = np.arange(len(common_keys))
    width = 0.36
    labels = [PAPER_TABLE3[k]["label"].replace(" (", "\n(") for k in common_keys]

    for ax, (m_key, m_title) in zip(axes, metrics):
        paper_vals = [PAPER_TABLE3[k][m_key] for k in common_keys]
        local_vals = [evals[k][m_key] for k in common_keys]
        ax.bar(x - width / 2, paper_vals, width, label="Paper (Tabela 3: GPT4-Seg)", color="#4C72B0")
        ax.bar(x + width / 2, local_vals, width, label="Local (Mistral-7B 4-bit)", color="#DD8452")
        ax.set_title(m_title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        if m_key == "bertscore_f1":
            lo = min(min(paper_vals), min(local_vals)) - 2.0
            ax.set_ylim(max(0, lo), 92)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.05))
    fig.suptitle(
        "Long-MT-Bench+: Comparação Paper (Tabela 3) vs. Reprodução 100% Local (Mistral-7B 4-bit)",
        y=1.12,
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, os.path.join(figures_dir, "fig1_paper_vs_local"))
    return True


def plot_fig2_granularity(evals: Dict[str, dict], figures_dir: str):
    present = [(k, lbl) for k, lbl in MAIN_ORDER if k in evals]
    if len(present) < 2:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    labels = [lbl for _, lbl in present]
    y_pos = np.arange(len(present))

    colors = []
    for k, _ in present:
        if "segment" in k:
            colors.append("#2A9D8F")
        elif "zero" in k or "full" in k:
            colors.append("#6C757D")
        elif "turn" in k:
            colors.append("#457B9D")
        else:
            colors.append("#E9C46A")

    for ax, (m_key, m_title) in zip(
        axes, [("rougeL", "ROUGE-L (%)"), ("bertscore_f1", "BERTScore F1 (%)")]
    ):
        vals = [evals[k][m_key] for k, _ in present]
        bars = ax.barh(y_pos, vals, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel(m_title)
        ax.set_title(f"Desempenho por Granularidade — {m_title}")
        if m_key == "bertscore_f1":
            ax.set_xlim(max(0, min(vals) - 2.5), min(100, max(vals) + 2.0))
        else:
            ax.set_xlim(0, max(vals) * 1.18)
        for bar, v in zip(bars, vals):
            ax.text(
                v + (0.15 if m_key == "bertscore_f1" else 0.4),
                bar.get_y() + bar.get_height() / 2,
                f"{v:.2f}",
                va="center",
                fontsize=8.5,
            )

    fig.tight_layout()
    save_figure(fig, os.path.join(figures_dir, "fig2_granularity_comparison"))
    return True


def plot_fig3_denoising(evals: Dict[str, dict], figures_dir: str):
    pairs = [
        ("SeCom\n(BM25)", "bm25_segment_k1_denoise", "bm25_segment_k1_nodenoise"),
        ("SeCom\n(MPNet)", "mpnet_segment_k1_denoise", "mpnet_segment_k1_nodenoise"),
        ("Turn\n(BM25)", "bm25_turn_k3_denoise", "bm25_turn_k3_nodenoise"),
        ("Turn\n(MPNet)", "mpnet_turn_k3_denoise", "mpnet_turn_k3_nodenoise"),
        ("Session\n(BM25)", "bm25_session_k1_denoise", "bm25_session_k1_nodenoise"),
        ("Session\n(MPNet)", "mpnet_session_k1_denoise", "mpnet_session_k1_nodenoise"),
    ]
    valid = [(lbl, w, wo) for lbl, w, wo in pairs if w in evals and wo in evals]
    if not valid:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(valid))
    width = 0.36
    labels = [lbl for lbl, _, _ in valid]

    for ax, (m_key, m_title) in zip(
        axes, [("rougeL", "ROUGE-L (%)"), ("bleu", "BLEU (%)")]
    ):
        with_vals = [evals[w][m_key] for _, w, _ in valid]
        without_vals = [evals[wo][m_key] for _, _, wo in valid]
        ax.bar(x - width / 2, with_vals, width, label="+ Denoise (LLMLingua-2, r=0.75)", color="#2A9D8F")
        ax.bar(x + width / 2, without_vals, width, label="- Denoise (Sem Compressão)", color="#E76F51")
        ax.set_title(f"Ablação de Denoising — {m_title}")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel(m_title)
        ax.legend()

    fig.tight_layout()
    save_figure(fig, os.path.join(figures_dir, "fig3_denoising_ablation"))
    return True


def plot_fig4_context_budget(evals: Dict[str, dict], figures_dir: str):
    # Collect points per (retriever, granularity) sorted by n_tokens
    series = {}
    for _, d in evals.items():
        if not d.get("use_comp_key", True):
            continue
        ret = d.get("retriever")
        gran = d.get("granularity")
        if ret in ("bm25", "mpnet") and gran in ("segment", "turn", "session"):
            series.setdefault((ret, gran), {})[int(d["topk"])] = d

    has_multi = any(len(v) > 1 for v in series.values())
    if not has_multi:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    style = {
        "segment": ("SeCom (Segment-Level)", "#2A9D8F", "o", "-"),
        "turn": ("Turn-Level", "#457B9D", "s", "--"),
        "session": ("Session-Level", "#E76F51", "^", "-."),
    }

    for ax, ret in zip(axes, ["bm25", "mpnet"]):
        for gran in ["segment", "turn", "session"]:
            pts = list(series.get((ret, gran), {}).values())
            if not pts:
                continue
            pts.sort(key=lambda r: r["n_tokens"])
            xs = [r["n_tokens"] for r in pts]
            ys = [r["rougeL"] for r in pts]
            lbl, color, marker, ls = style[gran]
            ax.plot(xs, ys, label=lbl, color=color, marker=marker, linestyle=ls, linewidth=2, markersize=6)
            for r in pts:
                ax.annotate(
                    f"k={r['topk']}",
                    (r["n_tokens"], r["rougeL"]),
                    textcoords="offset points",
                    xytext=(0, 6),
                    ha="center",
                    fontsize=7.5,
                )
        ax.set_title(f"Qualidade vs. Orçamento de Contexto ({ret.upper()})")
        ax.set_xlabel("Contexto Recuperado (# Tokens Médios)")
        ax.set_ylabel("ROUGE-L (%)")
        ax.legend()

    fig.tight_layout()
    save_figure(fig, os.path.join(figures_dir, "fig4_context_budget"))
    return True


def plot_fig5_quality_vs_tokens(evals: Dict[str, dict], figures_dir: str):
    present = [(k, lbl) for k, lbl in MAIN_ORDER if k in evals]
    if len(present) < 2:
        return False

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for k, lbl in present:
        d = evals[k]
        if "segment" in k:
            color, marker, size = "#2A9D8F", "*", 190
        elif "full" in k:
            color, marker, size = "#D62828", "X", 110
        elif "zero" in k:
            color, marker, size = "#6C757D", "D", 80
        elif "turn" in k:
            color, marker, size = "#457B9D", "o", 90
        else:
            color, marker, size = "#E9C46A", "^", 95

        x_val = max(1.0, d["n_tokens"])
        ax.scatter(x_val, d["rougeL"], c=color, marker=marker, s=size, edgecolors="black", linewidth=0.6, zorder=4)
        ax.annotate(
            f"{lbl}\n({d['n_tokens']:.0f} tok)",
            (x_val, d["rougeL"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )

    ax.set_xscale("symlog", linthresh=100)
    ax.set_xlabel("Tamanho Médio do Contexto Enviado ao LLM (# Tokens, escala symlog)")
    ax.set_ylabel("ROUGE-L (%)")
    ax.set_title("Trade-off Qualidade vs. Custo de Contexto em Long-MT-Bench+ (Mistral-7B 4-bit)")
    fig.tight_layout()
    save_figure(fig, os.path.join(figures_dir, "fig5_quality_vs_tokens"))
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate Block A evaluation JSONs into tables (MD/CSV/LaTeX) and figures (PNG/PDF)."
    )
    parser.add_argument("--eval_dir", default="result/mtbp/eval")
    parser.add_argument("--result_dir", default="result/mtbp")
    parser.add_argument("--output_dir", default="report_assets")
    args = parser.parse_args()

    setup_plot_style()
    evals = load_eval_files(args.eval_dir)
    if not evals:
        raise FileNotFoundError(f"No evaluation JSON files found in {args.eval_dir}")
    print(f"[report] loaded {len(evals)} evaluation files from {args.eval_dir}")

    tables_dir = os.path.join(args.output_dir, "tables")
    figures_dir = os.path.join(args.output_dir, "figures")

    md1, md1b = build_table1(evals, tables_dir)
    md2 = build_table2(evals, tables_dir)
    md3 = build_table3_budget(evals, tables_dir)
    md4 = build_table4_efficiency(evals, args.result_dir, tables_dir)

    generated_figs = []
    if plot_fig1_paper_vs_local(evals, figures_dir):
        generated_figs.append(("fig1_paper_vs_local.png", "Comparação Paper (Tabela 3) vs. Reprodução Local"))
    if plot_fig2_granularity(evals, figures_dir):
        generated_figs.append(("fig2_granularity_comparison.png", "Desempenho por Granularidade (ROUGE-L e BERTScore)"))
    if plot_fig3_denoising(evals, figures_dir):
        generated_figs.append(("fig3_denoising_ablation.png", "Ablação de Denoising (LLMLingua-2 vs. Sem Compressão)"))
    if plot_fig4_context_budget(evals, figures_dir):
        generated_figs.append(("fig4_context_budget.png", "Sensibilidade ao Orçamento de Contexto (Figura 5 do paper)"))
    if plot_fig5_quality_vs_tokens(evals, figures_dir):
        generated_figs.append(("fig5_quality_vs_tokens.png", "Trade-off Qualidade vs. # Tokens"))

    summary_lines = [
        "# Relatório de Resultados — Reprodução Local do SeCom (Bloco A: Long-MT-Bench+)\n",
        "> **Configuração:** 100% local, zero APIs comerciais, `Mistral-7B-Instruct-v0.3` quantizado em 4-bit para segmentação e geração, `LLMLingua-2` (`rate=0.75`) para denoising, e retrievers `BM25` e `MPNet`.\n",
    ]
    for block in (md1, md1b, md2, md3, md4):
        if block:
            summary_lines.append(block)

    if generated_figs:
        summary_lines.append("## Figuras Geradas\n")
        for fname, title in generated_figs:
            summary_lines.append(f"### {title}\n![{title}](figures/{fname})\n")

    summary_path = os.path.join(args.output_dir, "summary_report.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    print(f"[report] summary written to {summary_path}")
    print(f"[report] tables directory: {tables_dir}")
    print(f"[report] figures directory: {figures_dir} ({len(generated_figs)} charts)")


if __name__ == "__main__":
    main()
