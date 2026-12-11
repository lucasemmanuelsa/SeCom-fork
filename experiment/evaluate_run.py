# Copyright (c) 2024 Microsoft
# Licensed under The MIT License [see LICENSE for details]

"""Standalone evaluation script that runs in a fresh Python process after chat.py.

Running BERTScore (roberta-large) in an isolated process guarantees that Mistral-7B
VRAM and CPU RAM are completely freed before evaluation starts — critical on 12 GB RAM.
"""

import argparse
import json
import os
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiment.chat import get_answer
from experiment.metrics import evaluate_match, evaluate_sim
from experiment.utils import get_resource_usage, load_data, save_json


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate generated QA predictions using local metrics (BLEU, ROUGE, BERTScore, QA-F1, Subspan EM)."
    )
    parser.add_argument("--pred_path", required=True, help="JSONL file saved by chat.py")
    parser.add_argument(
        "--retrieval_metrics_path",
        default=None,
        help="Optional retrieval metrics JSON to merge # Turns and # Tokens.",
    )
    parser.add_argument(
        "--gen_stats_path",
        default=None,
        help="Optional generation stats JSON (defaults to <pred_stem>_gen_stats.json).",
    )
    parser.add_argument(
        "--save_path",
        required=True,
        help="Destination path for unified evaluation metrics JSON.",
    )
    parser.add_argument("--experiment_name", default="", help="Human-readable label.")
    parser.add_argument("--experiment_group", default="main", help="Group: main | ablation | budget.")
    parser.add_argument("--retriever", default="", help="bm25 | mpnet | none")
    parser.add_argument("--granularity", default="", help="segment | session | turn | zero | full")
    parser.add_argument("--topk", type=int, default=0)
    parser.add_argument(
        "--use_comp_key", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--bertscore_batch_size", type=int, default=16)
    parser.add_argument(
        "--skip_bertscore",
        action="store_true",
        help="Skip BERTScore (only for quick CPU smoke tests).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    results = load_data(args.pred_path)

    pred_all = []
    answer_all = []
    n_ex_vals = []
    n_tok_vals = []
    for res in results:
        for ans in res.get("pred_answers", []):
            pred_all.append(get_answer(ans))
        for ans in res.get("answers", []):
            answer_all.append(str(ans).strip("\n").strip("Answer:").strip())
        if "retrieval_n_ex" in res:
            n_ex_vals.append(float(res["retrieval_n_ex"]))
        if "retrieval_n_token" in res:
            n_tok_vals.append(float(res["retrieval_n_token"]))

    assert len(pred_all) == len(answer_all) and len(pred_all) > 0, (
        f"Prediction/reference mismatch: {len(pred_all)} vs {len(answer_all)}"
    )

    sim_metrics = evaluate_sim(
        pred_all,
        answer_all,
        truncate_pred=False,
        bertscore_batch_size=args.bertscore_batch_size,
        skip_bertscore=args.skip_bertscore,
    )
    match_metrics = evaluate_match(pred_all, answer_all, truncate_pred=False)

    # Merge retrieval metrics (n_ex, n_token, elapsed_sec)
    n_ex = sum(n_ex_vals) / len(n_ex_vals) if n_ex_vals else 0.0
    n_token = sum(n_tok_vals) / len(n_tok_vals) if n_tok_vals else 0.0
    retrieval_meta = {}
    if args.retrieval_metrics_path and os.path.exists(args.retrieval_metrics_path):
        with open(args.retrieval_metrics_path, "r", encoding="utf-8") as f:
            retrieval_meta = json.load(f)
        n_ex = retrieval_meta.get("n_ex", n_ex)
        n_token = retrieval_meta.get("n_token", n_token)

    # Merge generation stats
    gen_stats_path = args.gen_stats_path or (
        os.path.splitext(args.pred_path)[0] + "_gen_stats.json"
    )
    gen_meta = {}
    if os.path.exists(gen_stats_path):
        with open(gen_stats_path, "r", encoding="utf-8") as f:
            gen_meta = json.load(f)

    unified = {
        "experiment_name": args.experiment_name or os.path.splitext(os.path.basename(args.pred_path))[0],
        "experiment_group": args.experiment_group,
        "retriever": args.retriever or retrieval_meta.get("retriever", ""),
        "granularity": args.granularity or retrieval_meta.get("granularity", ""),
        "topk": args.topk if args.topk > 0 else retrieval_meta.get("topk", 0),
        "use_comp_key": args.use_comp_key,
        "num_conversations": len(results),
        "num_questions": len(pred_all),
        # Paper-aligned 0-100 scale metrics
        "bleu": round(sim_metrics["bleu"] * 100.0, 2),
        "rouge1": round(sim_metrics["rouge1"] * 100.0, 2),
        "rouge2": round(sim_metrics["rouge2"] * 100.0, 2),
        "rougeL": round(sim_metrics["rougeL"] * 100.0, 2),
        "rougeLsum": round(sim_metrics["rougeLsum"] * 100.0, 2),
        "bertscore_precision": round(sim_metrics["bertscore_precision"] * 100.0, 2),
        "bertscore_recall": round(sim_metrics["bertscore_recall"] * 100.0, 2),
        "bertscore_f1": round(sim_metrics["bertscore_f1"] * 100.0, 2),
        "qa_f1_score": round(match_metrics["qa_f1_score"], 2),
        "best_subspan_em": round(match_metrics["best_subspan_em"], 2),
        # Context length stats
        "n_turns": round(n_ex, 2),
        "n_tokens": round(n_token, 1),
        # Efficiency stats
        "retrieval_sec": retrieval_meta.get("elapsed_sec"),
        "generation_sec": gen_meta.get("generation_sec"),
        "generation_total_sec": gen_meta.get("total_sec"),
        "avg_sec_per_question": gen_meta.get("avg_sec_per_question"),
        "gen_peak_ram_mb": gen_meta.get("peak_ram_mb"),
        "gen_peak_vram_mb": gen_meta.get("peak_vram_mb"),
        "eval_sec": round(time.perf_counter() - t0, 2),
        "eval_resources": get_resource_usage(),
    }

    save_json(unified, args.save_path)
    print(
        f"[evaluate] {unified['experiment_name']} -> "
        f"BLEU={unified['bleu']:.2f}, R1={unified['rouge1']:.2f}, "
        f"R2={unified['rouge2']:.2f}, RL={unified['rougeL']:.2f}, "
        f"BERTScore={unified['bertscore_f1']:.2f}, QA-F1={unified['qa_f1_score']:.2f}, "
        f"Turns={unified['n_turns']:.2f}, Tokens={unified['n_tokens']:.0f}"
    )


if __name__ == "__main__":
    main()
