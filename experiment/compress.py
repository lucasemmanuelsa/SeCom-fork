# Copyright (c) 2024 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import argparse
import os
import sys
import time
from typing import List

from tqdm import tqdm

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiment.utils import get_resource_usage, load_data, save_json, save_jsonl
from secom import SeCom


def _count_tokens(tokenizer, units):
    total = 0
    for unit in units:
        text = "\n".join(unit) if isinstance(unit, list) else unit
        total += len(tokenizer.encode(text))
    return total


def main():
    parser = argparse.ArgumentParser(description="Compress memory units with LLMLingua-2.")
    parser.add_argument("--load_path", default="result/mtbp/mistral_seg_mtbp.jsonl")
    parser.add_argument(
        "--save_path", default="result/mtbp/llmlingua2comp_r075_mtbp.jsonl"
    )
    parser.add_argument(
        "--secom_config_path", default="../secom/configs/local_mpnet.yaml"
    )
    parser.add_argument(
        "--compress_rate",
        type=float,
        default=0.75,
        help="LLMLingua-2 target compression rate (paper default: 0.75).",
    )
    parser.add_argument(
        "--granularities",
        nargs="+",
        default=["segments", "sessions", "turns"],
        help="Granularities to compress.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process only the first N conversations (0 = all).",
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    data = load_data(args.load_path)
    if args.limit > 0:
        data = data[: args.limit]
    print(
        f"[compress] number of conversations: {len(data)}, "
        f"compress_rate={args.compress_rate}"
    )

    results = []
    processed_ids = set()
    if os.path.exists(args.save_path):
        results = load_data(args.save_path)
        processed_ids = {s["conversation_id"] for s in results}

    remaining = [s for s in data if s["conversation_id"] not in processed_ids]
    stats_path = os.path.splitext(args.save_path)[0] + "_stats.json"
    if not remaining:
        print(
            f"[compress] all {len(data)} conversations already compressed at {args.save_path} "
            "(preserving existing stats)."
        )
        return

    t0 = time.perf_counter()
    # Lazy-load ONLY the LLMLingua-2 compressor (skip segmentor!)
    secom = SeCom(
        config_path=args.secom_config_path,
        load_segmentor=False,
        load_compressor=True,
    )
    model_load_sec = time.perf_counter() - t0

    t_comp = time.perf_counter()
    for idx, sample in enumerate(tqdm(remaining, desc="Compressing")):
        print(f"[compress] compressing conversation id={sample['conversation_id']}")
        if "turns" not in sample or not sample["turns"]:
            sample["turns"] = [
                [turn] for session in sample["sessions"] for turn in session
            ]
        for granularity in args.granularities:
            units = sample[granularity]
            assert (
                isinstance(units, List)
                and len(units) > 0
                and isinstance(units[0], List)
                and isinstance(units[0][0], str)
            ), f"Invalid unit structure for granularity={granularity}"
            sample[f"comp_{granularity}"] = secom.compress(
                units, compress_rate=args.compress_rate
            )
        results.append(sample)
        save_jsonl(results, args.save_path)

    comp_elapsed_sec = time.perf_counter() - t_comp

    # Compute realized compression ratios per granularity
    token_ratios = {}
    for g in args.granularities:
        orig_tok = sum(_count_tokens(secom.tokenizer, s[g]) for s in results)
        comp_tok = sum(_count_tokens(secom.tokenizer, s[f"comp_{g}"]) for s in results)
        token_ratios[g] = {
            "orig_tokens": orig_tok,
            "comp_tokens": comp_tok,
            "realized_rate": round(comp_tok / max(1, orig_tok), 4),
        }

    stage_stats = {
        "stage": "compress",
        "compress_model": secom.config.compressor.compress_model,
        "target_compress_rate": args.compress_rate,
        "num_conversations": len(results),
        "token_ratios": token_ratios,
        "model_load_sec": round(model_load_sec, 2),
        "processing_sec": round(comp_elapsed_sec, 2),
        "total_sec": round(time.perf_counter() - t0, 2),
        **get_resource_usage(),
    }
    save_json(stage_stats, stats_path)
    print(f"[compress] stats saved to {stats_path}: {stage_stats}")


if __name__ == "__main__":
    main()
