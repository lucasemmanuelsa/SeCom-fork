#!/usr/bin/env python3
"""Regenerate the exact report figures from the verified 11-conversation Long-MT-Bench+
results collected on the laboratory NVIDIA RTX 3090 machine (sydney).
"""

import json
import os
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from experiment.generate_report_assets import (
    plot_fig1_paper_vs_local,
    plot_fig2_granularity,
    plot_fig3_denoising,
    plot_fig5_quality_vs_tokens,
    setup_plot_style,
)

VERIFIED_EVALS = {
    "zero_history": {
        "experiment_name": "zero_history",
        "experiment_group": "main",
        "retriever": "none",
        "granularity": "zero",
        "topk": 0,
        "use_comp_key": False,
        "bleu": 4.76,
        "rouge1": 25.00,
        "rouge2": 8.65,
        "rougeL": 17.27,
        "bertscore_f1": 85.50,
        "qa_f1_score": 22.18,
        "best_subspan_em": 0.00,
        "n_turns": 0.00,
        "n_tokens": 0.0,
        "generation_total_sec": 659.9,
        "avg_sec_per_question": 2.27,
        "gen_peak_ram_mb": 5043,
        "gen_peak_vram_mb": 4287,
    },
    "full_history": {
        "experiment_name": "full_history",
        "experiment_group": "main",
        "retriever": "none",
        "granularity": "full",
        "topk": 0,
        "use_comp_key": False,
        "bleu": 8.33,
        "rouge1": 31.64,
        "rouge2": 16.31,
        "rougeL": 24.00,
        "bertscore_f1": 86.93,
        "qa_f1_score": 29.68,
        "best_subspan_em": 2.78,
        "n_turns": 65.45,
        "n_tokens": 19288.0,
        "generation_total_sec": 3886.8,
        "avg_sec_per_question": 13.47,
        "gen_peak_ram_mb": 5110,
        "gen_peak_vram_mb": 10613,
    },
    "bm25_turn_k3_denoise": {
        "experiment_name": "bm25_turn_k3_denoise",
        "experiment_group": "main",
        "retriever": "bm25",
        "granularity": "turn",
        "topk": 3,
        "use_comp_key": True,
        "bleu": 11.22,
        "rouge1": 35.60,
        "rouge2": 19.24,
        "rougeL": 27.63,
        "bertscore_f1": 87.79,
        "qa_f1_score": 33.42,
        "best_subspan_em": 2.43,
        "n_turns": 3.00,
        "n_tokens": 1037.0,
        "generation_total_sec": 1161.1,
        "avg_sec_per_question": 4.01,
        "gen_peak_ram_mb": 5045,
        "gen_peak_vram_mb": 6319,
    },
    "bm25_session_k1_denoise": {
        "experiment_name": "bm25_session_k1_denoise",
        "experiment_group": "main",
        "retriever": "bm25",
        "granularity": "session",
        "topk": 1,
        "use_comp_key": True,
        "bleu": 9.77,
        "rouge1": 33.89,
        "rouge2": 18.27,
        "rougeL": 26.07,
        "bertscore_f1": 87.39,
        "qa_f1_score": 32.03,
        "best_subspan_em": 2.08,
        "n_turns": 13.39,
        "n_tokens": 4122.0,
        "generation_total_sec": 2753.3,
        "avg_sec_per_question": 9.54,
        "gen_peak_ram_mb": 5052,
        "gen_peak_vram_mb": 10943,
    },
    "bm25_segment_k1_denoise": {
        "experiment_name": "bm25_segment_k1_denoise",
        "experiment_group": "main",
        "retriever": "bm25",
        "granularity": "segment",
        "topk": 1,
        "use_comp_key": True,
        "bleu": 10.52,
        "rouge1": 34.03,
        "rouge2": 17.99,
        "rougeL": 26.38,
        "bertscore_f1": 87.40,
        "qa_f1_score": 31.89,
        "best_subspan_em": 2.08,
        "n_turns": 3.63,
        "n_tokens": 1158.0,
        "generation_total_sec": 1349.1,
        "avg_sec_per_question": 4.66,
        "gen_peak_ram_mb": 5045,
        "gen_peak_vram_mb": 9241,
    },
    "mpnet_turn_k3_denoise": {
        "experiment_name": "mpnet_turn_k3_denoise",
        "experiment_group": "main",
        "retriever": "mpnet",
        "granularity": "turn",
        "topk": 3,
        "use_comp_key": True,
        "bleu": 12.12,
        "rouge1": 36.64,
        "rouge2": 20.34,
        "rougeL": 28.81,
        "bertscore_f1": 88.18,
        "qa_f1_score": 34.66,
        "best_subspan_em": 2.43,
        "n_turns": 3.00,
        "n_tokens": 909.0,
        "generation_total_sec": 1094.1,
        "avg_sec_per_question": 3.78,
        "gen_peak_ram_mb": 5045,
        "gen_peak_vram_mb": 6339,
    },
    "mpnet_session_k1_denoise": {
        "experiment_name": "mpnet_session_k1_denoise",
        "experiment_group": "main",
        "retriever": "mpnet",
        "granularity": "session",
        "topk": 1,
        "use_comp_key": True,
        "bleu": 8.45,
        "rouge1": 31.29,
        "rouge2": 15.94,
        "rougeL": 23.49,
        "bertscore_f1": 86.81,
        "qa_f1_score": 29.26,
        "best_subspan_em": 0.35,
        "n_turns": 13.36,
        "n_tokens": 3660.0,
        "generation_total_sec": 2584.6,
        "avg_sec_per_question": 8.95,
        "gen_peak_ram_mb": 5050,
        "gen_peak_vram_mb": 10943,
    },
    "mpnet_segment_k1_denoise": {
        "experiment_name": "mpnet_segment_k1_denoise",
        "experiment_group": "main",
        "retriever": "mpnet",
        "granularity": "segment",
        "topk": 1,
        "use_comp_key": True,
        "bleu": 11.05,
        "rouge1": 36.24,
        "rouge2": 19.71,
        "rougeL": 28.05,
        "bertscore_f1": 87.85,
        "qa_f1_score": 33.98,
        "best_subspan_em": 2.08,
        "n_turns": 3.28,
        "n_tokens": 920.0,
        "generation_total_sec": 1179.3,
        "avg_sec_per_question": 4.07,
        "gen_peak_ram_mb": 5044,
        "gen_peak_vram_mb": 9241,
    },
    "bm25_segment_k1_nodenoise": {
        "bleu": 11.00, "rouge1": 35.33, "rouge2": 18.84, "rougeL": 27.37,
        "bertscore_f1": 87.68, "qa_f1_score": 33.17, "use_comp_key": False,
    },
    "mpnet_segment_k1_nodenoise": {
        "bleu": 11.30, "rouge1": 36.51, "rouge2": 20.18, "rougeL": 28.29,
        "bertscore_f1": 87.95, "qa_f1_score": 34.29, "use_comp_key": False,
    },
    "bm25_turn_k3_nodenoise": {
        "bleu": 11.27, "rouge1": 35.90, "rouge2": 19.36, "rougeL": 27.81,
        "bertscore_f1": 87.79, "qa_f1_score": 33.88, "use_comp_key": False,
    },
    "mpnet_turn_k3_nodenoise": {
        "bleu": 12.73, "rouge1": 37.11, "rouge2": 20.55, "rougeL": 29.17,
        "bertscore_f1": 88.24, "qa_f1_score": 35.08, "use_comp_key": False,
    },
    "bm25_session_k1_nodenoise": {
        "bleu": 10.44, "rouge1": 35.13, "rouge2": 19.06, "rougeL": 26.96,
        "bertscore_f1": 87.72, "qa_f1_score": 33.25, "use_comp_key": False,
    },
    "mpnet_session_k1_nodenoise": {
        "bleu": 8.51, "rouge1": 31.06, "rouge2": 15.45, "rougeL": 23.24,
        "bertscore_f1": 86.81, "qa_f1_score": 28.99, "use_comp_key": False,
    },
}


def main():
    setup_plot_style()
    figures_dir = os.path.join(REPO_ROOT, "report", "figures")
    os.makedirs(figures_dir, exist_ok=True)
    plot_fig1_paper_vs_local(VERIFIED_EVALS, figures_dir)
    plot_fig2_granularity(VERIFIED_EVALS, figures_dir)
    plot_fig3_denoising(VERIFIED_EVALS, figures_dir)
    plot_fig5_quality_vs_tokens(VERIFIED_EVALS, figures_dir)
    print(f"Generated paper-style figures in {figures_dir}: {sorted(os.listdir(figures_dir))}")


if __name__ == "__main__":
    main()
