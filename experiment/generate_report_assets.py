# Copyright (c) 2024 Microsoft
# Licensed under The MIT License [see LICENSE for details]

"""Generate Markdown, CSV, LaTeX tables and publication-ready paper-style figures
(ICLR/ACM visual aesthetic) from the local Block A (Long-MT-Bench+) reproduction outputs.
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

# Paper-aligned academic palette (muted ICLR / Matplotlib seaborn-muted tones)
C_BLUE = "#3B75AF"     # Paper / Turn-Level / +Denoise
C_ORANGE = "#EF8636"   # Local / Session-Level / -Denoise
C_GREEN = "#2E8B57"    # SeCom (Segment-Level)
C_RED = "#C53A32"      # Full History
C_GRAY = "#7A8288"     # Zero History
C_PURPLE = "#7B68AE"   # MPNet highlight


def setup_plot_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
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

    seen = {}
    for _, d in budget_entries:
        key = (d["retriever"], d["granularity"], int(d["topk"]))
        seen[key] = d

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
    """Paper-style grouped bar chart comparing Paper Table 3 vs Local 4-bit Reproduction."""
    common_keys = [k for k in PAPER_TABLE3 if k in evals]
    if not common_keys:
        return False

    short_labels = {
        "full_history": "Full Hist.",
        "bm25_turn_k3_denoise": "Turn (BM25)",
        "bm25_session_k1_denoise": "Sess. (BM25)",
        "bm25_segment_k1_denoise": "SeCom (BM25)",
        "mpnet_turn_k3_denoise": "Turn (MPNet)",
        "mpnet_session_k1_denoise": "Sess. (MPNet)",
        "mpnet_segment_k1_denoise": "SeCom (MPNet)",
    }

    metrics = [
        ("rougeL", "(a) ROUGE-L (%)"),
        ("bertscore_f1", "(b) BERTScore F1 (%)"),
        ("bleu", "(c) BLEU (%)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.05))
    x = np.arange(len(common_keys))
    width = 0.38
    labels = [short_labels[k] for k in common_keys]

    for ax, (m_key, m_title) in zip(axes, metrics):
        paper_vals = [PAPER_TABLE3[k][m_key] for k in common_keys]
        local_vals = [evals[k][m_key] for k in common_keys]
        b1 = ax.bar(
            x - width / 2,
            paper_vals,
            width,
            label="Artigo Original (Tabela 3: GPT-4-Seg)",
            color=C_BLUE,
            edgecolor="#222222",
            linewidth=0.45,
        )
        b2 = ax.bar(
            x + width / 2,
            local_vals,
            width,
            label="Reprodução Local (Mistral-7B 4-bit)",
            color=C_ORANGE,
            edgecolor="#222222",
            linewidth=0.45,
            hatch="//",
        )
        ax.set_title(m_title, pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=26, ha="right", fontsize=7.6)
        if m_key == "bertscore_f1":
            ax.set_ylim(85.0, 89.4)
            y_off = 0.08
        elif m_key == "rougeL":
            ax.set_ylim(18.0, 33.2)
            y_off = 0.22
        else:
            ax.set_ylim(0.0, 18.5)
            y_off = 0.25

        for bar in b1:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() * 0.42,
                h + y_off,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.0,
                color="#23486B",
                rotation=90,
            )
        for bar in b2:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() * 0.58,
                h + y_off,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.0,
                color="#9A4E15",
                rotation=90,
            )

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07), frameon=True)
    fig.tight_layout(w_pad=1.4)
    save_figure(fig, os.path.join(figures_dir, "fig1_paper_vs_local"))
    return True


def plot_fig2_granularity(evals: Dict[str, dict], figures_dir: str):
    """Paper-style dual-panel comparison across memory granularities for BM25 vs MPNet."""
    req = [
        "zero_history",
        "full_history",
        "bm25_turn_k3_denoise",
        "bm25_session_k1_denoise",
        "bm25_segment_k1_denoise",
        "mpnet_turn_k3_denoise",
        "mpnet_session_k1_denoise",
        "mpnet_segment_k1_denoise",
    ]
    if not all(k in evals for k in req):
        return False

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.75), sharey=True)
    methods = ["Turn-Level", "Session-Level", "SeCom\n(Segment)"]
    colors = [C_BLUE, C_ORANGE, C_GREEN]
    x = np.arange(len(methods))
    w = 0.34

    panels = [
        (axes[0], "bm25", "(a) Retriever BM25"),
        (axes[1], "mpnet", "(b) Retriever MPNet"),
    ]
    full_rl = evals["full_history"]["rougeL"]
    zero_rl = evals["zero_history"]["rougeL"]

    for ax, ret, title in panels:
        keys = [f"{ret}_turn_k3_denoise", f"{ret}_session_k1_denoise", f"{ret}_segment_k1_denoise"]
        rl_vals = [evals[k]["rougeL"] for k in keys]
        f1_vals = [evals[k]["qa_f1_score"] for k in keys]

        b1 = ax.bar(x - w / 2, rl_vals, w, color=colors, edgecolor="#222222", linewidth=0.5, label="ROUGE-L (%)")
        b2 = ax.bar(x + w / 2, f1_vals, w, color=colors, edgecolor="#222222", linewidth=0.5, alpha=0.55, hatch="..", label="QA-F1 (%)")

        ax.axhline(full_rl, color=C_RED, linestyle="--", linewidth=1.1, label=f"Full History ROUGE-L ({full_rl:.1f})")
        ax.axhline(zero_rl, color=C_GRAY, linestyle=":", linewidth=1.1, label=f"Zero History ROUGE-L ({zero_rl:.1f})")

        for bar, v in zip(b1, rl_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.45, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        for bar, v in zip(b2, f1_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.45, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(methods)
        ax.set_ylim(14.0, 39.5)

    axes[0].set_ylabel("Pontuação (%)")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    leg_elems = [
        Patch(facecolor="#666666", edgecolor="#222222", label="ROUGE-L (barra sólida)"),
        Patch(facecolor="#666666", edgecolor="#222222", alpha=0.55, hatch="..", label="QA-F1 (barra pontilhada)"),
        Line2D([0], [0], color=C_RED, linestyle="--", lw=1.2, label=f"Full History ROUGE-L ({full_rl:.1f}%)"),
        Line2D([0], [0], color=C_GRAY, linestyle=":", lw=1.2, label=f"Zero History ROUGE-L ({zero_rl:.1f}%)"),
    ]
    fig.legend(handles=leg_elems, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13), fontsize=8.0)
    fig.tight_layout()
    save_figure(fig, os.path.join(figures_dir, "fig2_granularity_comparison"))
    return True


def plot_fig3_denoising(evals: Dict[str, dict], figures_dir: str):
    """Paper-style ablation plot comparing +Denoise (LLMLingua-2 r=0.75) vs -Denoise (r=1.0)."""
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

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.85))
    x = np.arange(len(valid))
    width = 0.37
    labels = [lbl for lbl, _, _ in valid]

    # Left panel: ROUGE-L absolute comparison
    ax = axes[0]
    w_rl = [evals[w]["rougeL"] for _, w, _ in valid]
    wo_rl = [evals[wo]["rougeL"] for _, _, wo in valid]
    ax.bar(x - width / 2, w_rl, width, label="+ Denoise (LLMLingua-2, r=0.75)", color=C_GREEN, edgecolor="#222222", linewidth=0.45)
    ax.bar(x + width / 2, wo_rl, width, label="− Denoise (Sem Compressão, r=1.0)", color=C_ORANGE, edgecolor="#222222", linewidth=0.45, hatch="//")
    ax.set_title("(a) ROUGE-L: Com vs. Sem Denoising")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("ROUGE-L (%)")
    ax.set_ylim(21.0, 31.2)

    # Right panel: Delta (+Denoise minus -Denoise) for ROUGE-L and QA-F1
    ax2 = axes[1]
    d_rl = [evals[w]["rougeL"] - evals[wo]["rougeL"] for _, w, wo in valid]
    d_f1 = [evals[w]["qa_f1_score"] - evals[wo]["qa_f1_score"] for _, w, wo in valid]
    b1 = ax2.bar(x - width / 2, d_rl, width, label="Δ ROUGE-L (pp)", color=C_BLUE, edgecolor="#222222", linewidth=0.45)
    b2 = ax2.bar(x + width / 2, d_f1, width, label="Δ QA-F1 (pp)", color=C_PURPLE, edgecolor="#222222", linewidth=0.45, hatch="..")
    ax2.axhline(0.0, color="#222222", linewidth=0.9)
    ax2.set_title("(b) Variação (Δ = +Denoise − Sem Denoise)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.8)
    ax2.set_ylabel("Δ Pontos Percentuais (pp)")
    ax2.set_ylim(-1.68, 0.72)

    for bar in b1:
        v = bar.get_height()
        va = "bottom" if v >= 0 else "top"
        off = 0.05 if v >= 0 else -0.05
        ax2.text(bar.get_x() + bar.get_width() * 0.35, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=6.4)
    for bar in b2:
        v = bar.get_height()
        va = "bottom" if v >= 0 else "top"
        off = 0.05 if v >= 0 else -0.05
        ax2.text(bar.get_x() + bar.get_width() * 0.68, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=6.4)

    ax.legend(loc="lower right", fontsize=7.4)
    ax2.legend(loc="lower right", fontsize=7.4)
    fig.tight_layout(w_pad=1.6)
    save_figure(fig, os.path.join(figures_dir, "fig3_denoising_ablation"))
    return True


def plot_fig4_context_budget(evals: Dict[str, dict], figures_dir: str):
    series = {}
    for _, d in evals.items():
        if not d.get("use_comp_key", True):
            continue
        ret = d.get("retriever")
        gran = d.get("granularity")
        if ret in ("bm25", "mpnet") and gran in ("segment", "turn", "session"):
            series.setdefault((ret, gran), {})[int(d["topk"])] = d

    if not any(len(v) > 1 for v in series.values()):
        return False

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.0))
    style = {
        "segment": ("SeCom (Segment-Level)", C_GREEN, "o", "-"),
        "turn": ("Turn-Level", C_BLUE, "s", "--"),
        "session": ("Session-Level", C_ORANGE, "^", "-."),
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
            ax.plot(xs, ys, label=lbl, color=color, marker=marker, linestyle=ls, linewidth=1.8, markersize=5.5)
            for r in pts:
                ax.annotate(f"k={r['topk']}", (r["n_tokens"], r["rougeL"]), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7)
        ax.set_title(f"Orçamento de Contexto ({ret.upper()})")
        ax.set_xlabel("Contexto Recuperado (# Tokens Médios)")
        ax.set_ylabel("ROUGE-L (%)")
        ax.legend()

    fig.tight_layout()
    save_figure(fig, os.path.join(figures_dir, "fig4_context_budget"))
    return True


def plot_fig5_quality_vs_tokens(evals: Dict[str, dict], figures_dir: str):
    """Dual-panel Pareto efficiency plot: (a) ROUGE-L vs # Tokens, (b) ROUGE-L vs Latency (s/q)."""
    present = [(k, lbl) for k, lbl in MAIN_ORDER if k in evals]
    if len(present) < 2:
        return False

    has_latency = all(evals[k].get("avg_sec_per_question") is not None for k, _ in present)
    ncols = 2 if has_latency else 1
    fig, axes = plt.subplots(1, ncols, figsize=(9.6 if has_latency else 5.8, 3.15))
    if ncols == 1:
        axes = [axes]

    # Carefully tuned offsets (dx, dy) with zero label collisions
    tok_offsets = {
        "zero_history": (8, 2),
        "full_history": (-26, 10),
        "bm25_turn_k3_denoise": (7, -2),
        "bm25_session_k1_denoise": (-24, 9),
        "bm25_segment_k1_denoise": (-68, -11),
        "mpnet_turn_k3_denoise": (-62, 5),
        "mpnet_session_k1_denoise": (-26, -15),
        "mpnet_segment_k1_denoise": (-74, -5),
    }
    lat_offsets = {
        "zero_history": (8, 2),
        "full_history": (-36, 9),
        "bm25_turn_k3_denoise": (7, -7),
        "bm25_session_k1_denoise": (-28, 8),
        "bm25_segment_k1_denoise": (8, -3),
        "mpnet_turn_k3_denoise": (7, 4),
        "mpnet_session_k1_denoise": (-30, -14),
        "mpnet_segment_k1_denoise": (8, -1),
    }

    def style_for(k):
        if "segment" in k:
            return C_GREEN, "*", 175
        if "full" in k:
            return C_RED, "X", 95
        if "zero" in k:
            return C_GRAY, "D", 65
        if "turn" in k:
            return C_BLUE, "o", 75
        return C_ORANGE, "^", 85

    short_lbl = {
        "zero_history": "Zero Hist.",
        "full_history": "Full History",
        "bm25_turn_k3_denoise": "Turn (BM25)",
        "bm25_session_k1_denoise": "Session (BM25)",
        "bm25_segment_k1_denoise": "SeCom (BM25)",
        "mpnet_turn_k3_denoise": "Turn (MPNet)",
        "mpnet_session_k1_denoise": "Session (MPNet)",
        "mpnet_segment_k1_denoise": "SeCom (MPNet)",
    }

    ax0 = axes[0]
    for k, _ in present:
        d = evals[k]
        color, marker, size = style_for(k)
        x_val = max(1.0, d["n_tokens"])
        ax0.scatter(x_val, d["rougeL"], c=color, marker=marker, s=size, edgecolors="#222222", linewidth=0.6, zorder=4)
        dx, dy = tok_offsets.get(k, (6, 4))
        ax0.annotate(short_lbl[k], (x_val, d["rougeL"]), textcoords="offset points", xytext=(dx, dy), fontsize=7.5)
    ax0.set_xscale("symlog", linthresh=200)
    ax0.set_xlim(-10, 48000)
    ax0.set_ylim(16.0, 31.0)
    ax0.set_xlabel("Contexto Enviado ao LLM (# Tokens, escala symlog)")
    ax0.set_ylabel("ROUGE-L (%)")
    ax0.set_title("(a) Qualidade vs. Tamanho de Contexto")

    if has_latency:
        ax1 = axes[1]
        for k, _ in present:
            d = evals[k]
            color, marker, size = style_for(k)
            x_val = d["avg_sec_per_question"]
            ax1.scatter(x_val, d["rougeL"], c=color, marker=marker, s=size, edgecolors="#222222", linewidth=0.6, zorder=4)
            dx, dy = lat_offsets.get(k, (6, 4))
            ax1.annotate(short_lbl[k], (x_val, d["rougeL"]), textcoords="offset points", xytext=(dx, dy), fontsize=7.5)
        ax1.set_xlim(1.2, 15.2)
        ax1.set_ylim(16.0, 31.0)
        ax1.set_xlabel("Latência Média de Geração (s / pergunta)")
        ax1.set_ylabel("ROUGE-L (%)")
        ax1.set_title("(b) Qualidade vs. Latência (RTX 3090 4-bit)")

    fig.tight_layout(w_pad=1.6)
    save_figure(fig, os.path.join(figures_dir, "fig5_quality_vs_tokens"))
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate Block A evaluation JSONs into tables (MD/CSV/LaTeX) and paper-style figures (PNG/PDF)."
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
        generated_figs.append(("fig2_granularity_comparison.png", "Desempenho por Granularidade (BM25 vs. MPNet)"))
    if plot_fig3_denoising(evals, figures_dir):
        generated_figs.append(("fig3_denoising_ablation.png", "Ablação de Denoising (LLMLingua-2 vs. Sem Compressão)"))
    if plot_fig4_context_budget(evals, figures_dir):
        generated_figs.append(("fig4_context_budget.png", "Sensibilidade ao Orçamento de Contexto (Figura 5 do paper)"))
    if plot_fig5_quality_vs_tokens(evals, figures_dir):
        generated_figs.append(("fig5_quality_vs_tokens.png", "Fronteira de Eficiência: Qualidade vs. Tokens e Latência"))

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
