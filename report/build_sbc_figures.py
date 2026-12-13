#!/usr/bin/env python3
"""Generate clean figures matching the exact visual style of SECOM.pdf (ICLR 2025):
- Full 4-spine thin black frame around every plot
- Light solid gray background grid
- Exact paper palette: Blue (#4C72B0, circle 'o') for SeCom / Segment-Level,
  Orange (#DD8452, square 's') for Turn-Level, Green (#55A868, triangle '^') for Session-Level
- Clean serif typography and horizontal legend box above the subplots
"""

import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "report", "figures")

# Exact SECOM.pdf colors (classic seaborn muted / matplotlib tab palette used in Figs 2, 3, 5)
BLUE = "#4C72B0"     # SeCom (Segment-Level) / Paper bars
ORANGE = "#DD8452"   # Turn-Level / Secondary series
GREEN = "#55A868"    # Session-Level
RED = "#C44E52"      # Full History reference
GRAY = "#7F7F7F"     # Zero History reference


def setup_secom_pdf_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 9.0,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.8,
            "axes.edgecolor": "#222222",
            "axes.linewidth": 0.75,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 8.2,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#BBBBBB",
            "legend.framealpha": 1.0,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#D8D8D8",
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            # Full 4-spine box exactly like SECOM.pdf Figures 2, 3, and 5
            "axes.spines.top": True,
            "axes.spines.right": True,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def plot_fig1_main_comparison():
    """2-panel figure matching SECOM.pdf style:
    (a) ROUGE-L: Artigo Original (Tabela 3) vs. Reprodução Local (100% Open-Source)
    (b) BERTScore: Artigo Original (Tabela 3) vs. Reprodução Local (100% Open-Source)
    """
    methods = [
        "Full\nHistory",
        "Turn\n(BM25)",
        "Session\n(BM25)",
        "SeCom\n(BM25)",
        "Turn\n(MPNet)",
        "Session\n(MPNet)",
        "SeCom\n(MPNet)",
    ]
    paper_rl = [23.37, 27.32, 25.66, 29.50, 28.51, 22.52, 29.94]
    local_rl = [24.00, 27.63, 26.07, 26.38, 28.81, 23.49, 28.05]

    paper_bs = [86.77, 87.52, 87.21, 87.89, 87.77, 86.51, 88.07]
    local_bs = [86.93, 87.79, 87.39, 87.40, 88.18, 86.81, 87.85]

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 2.55))
    x = np.arange(len(methods))
    w = 0.36

    # Panel (a): ROUGE-L
    ax = axes[0]
    ax.bar(x - w / 2, paper_rl, w, color=BLUE, edgecolor="#222222", linewidth=0.45, label="Artigo Original (GPT-4 Seg + Mistral-7B)")
    ax.bar(x + w / 2, local_rl, w, color=ORANGE, edgecolor="#222222", linewidth=0.45, label="Nossa Reprodução (Mistral-7B 4-bit)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=7.5)
    ax.set_ylabel("ROUGE-L (%)")
    ax.set_ylim(20.0, 32.0)
    ax.set_xlabel("(a) Comparação de ROUGE-L (Artigo vs. Local)", labelpad=6, fontsize=8.8)

    # Panel (b): BERTScore
    ax2 = axes[1]
    ax2.bar(x - w / 2, paper_bs, w, color=BLUE, edgecolor="#222222", linewidth=0.45)
    ax2.bar(x + w / 2, local_bs, w, color=ORANGE, edgecolor="#222222", linewidth=0.45)
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, fontsize=7.5)
    ax2.set_ylabel("BERTScore (%)")
    ax2.set_ylim(85.5, 88.8)
    ax2.set_xlabel("(b) Comparação de BERTScore (Artigo vs. Local)", labelpad=6, fontsize=8.8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.09))
    fig.tight_layout(w_pad=1.6)
    fig.savefig(os.path.join(OUT_DIR, "fig1_paper_vs_local_sbc.pdf"))
    fig.savefig(os.path.join(OUT_DIR, "fig1_paper_vs_local_sbc.png"))
    plt.close(fig)


def plot_fig2_ablation_and_efficiency():
    """2-panel figure matching SECOM.pdf style (Figs 2, 3, 5):
    (a) Ablação da Compressão (Com 75% vs. Sem Compressão) em ROUGE-L
    (b) Qualidade (ROUGE-L) vs. Quantidade de Tokens Recuperados (estilo Fig. 5 do paper)
    """
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 2.60))

    # Panel (a): Compression ablation (exact paper colors Blue vs Orange)
    ax = axes[0]
    labels = ["SeCom\n(BM25)", "SeCom\n(MPNet)", "Turn\n(BM25)", "Turn\n(MPNet)", "Session\n(BM25)", "Session\n(MPNet)"]
    with_comp = [26.38, 28.05, 27.63, 28.81, 26.07, 23.49]
    no_comp = [27.37, 28.29, 27.81, 29.17, 26.96, 23.24]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, with_comp, w, color=BLUE, edgecolor="#222222", linewidth=0.45, label="Com Compressão (75%)")
    ax.bar(x + w / 2, no_comp, w, color=ORANGE, edgecolor="#222222", linewidth=0.45, label="Sem Compressão")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.4)
    ax.set_ylabel("ROUGE-L (%)")
    ax.set_ylim(21.5, 31.8)
    ax.legend(loc="upper right", fontsize=7.3)
    ax.set_xlabel("(a) Efeito da Compressão (LLMLingua-2) na Qualidade", labelpad=6, fontsize=8.8)

    # Panel (b): Quality vs. Context Length (matching SECOM.pdf Fig 5 markers & colors!)
    ax2 = axes[1]
    pts = [
        # (tokens, rougeL, color, marker, size, text, dx, dy)
        (920, 28.05, BLUE, "o", 48, "SeCom (MPNet)", -66, -2),
        (1158, 26.38, BLUE, "o", 48, "SeCom (BM25)", 7, -6),
        (909, 28.81, ORANGE, "s", 45, "Turn (MPNet)", 7, 3),
        (1037, 27.63, ORANGE, "s", 45, "Turn (BM25)", 7, -3),
        (4122, 26.07, GREEN, "^", 52, "Session (BM25)", -24, 7),
        (3660, 23.49, GREEN, "^", 52, "Session (MPNet)", -26, -13),
        (19288, 24.00, RED, "X", 60, "Full History\n(19.288 tok)", -30, 10),
    ]
    for tok, rl, c, m, s, txt, dx, dy in pts:
        ax2.scatter(tok, rl, color=c, marker=m, s=s, edgecolors="#222222", linewidth=0.5, zorder=4)
        ax2.annotate(txt, (tok, rl), textcoords="offset points", xytext=(dx, dy), fontsize=7.2)

    from matplotlib.lines import Line2D
    leg = [
        Line2D([0], [0], color=BLUE, marker="o", linestyle="None", markersize=5.5, label="SeCom (Segmento)"),
        Line2D([0], [0], color=ORANGE, marker="s", linestyle="None", markersize=5.2, label="Turn-Level"),
        Line2D([0], [0], color=GREEN, marker="^", linestyle="None", markersize=5.8, label="Session-Level"),
        Line2D([0], [0], color=RED, marker="X", linestyle="None", markersize=6.0, label="Full History"),
    ]
    ax2.set_xscale("log")
    ax2.set_xlim(220, 42000)
    ax2.set_ylim(21.5, 31.8)
    ax2.set_ylabel("ROUGE-L (%)")
    ax2.legend(handles=leg, loc="upper right", fontsize=7.0, ncol=1, handletextpad=0.35)
    ax2.set_xlabel("(b) Qualidade vs. Tokens no Contexto (escala log)", labelpad=6, fontsize=8.8)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(os.path.join(OUT_DIR, "fig2_ablation_efficiency_sbc.pdf"))
    fig.savefig(os.path.join(OUT_DIR, "fig2_ablation_efficiency_sbc.png"))
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    setup_secom_pdf_style()
    plot_fig1_main_comparison()
    plot_fig2_ablation_and_efficiency()
    print("Generated SECOM.pdf-style figures in", OUT_DIR)


if __name__ == "__main__":
    main()
