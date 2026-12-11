# Copyright (c) 2024 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import argparse
import os
import sys
import time

from tqdm import tqdm

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiment.utils import get_resource_usage, load_data, save_json, save_jsonl
from secom import SeCom


def main():
    parser = argparse.ArgumentParser(description="Segment conversations using SeCom.")
    parser.add_argument("--load_path", default="data/mtbp/mtbp.jsonl")
    parser.add_argument("--save_path", default="result/mtbp/mistral_seg_mtbp.jsonl")
    parser.add_argument(
        "--secom_config_path", default="../secom/configs/local_mpnet.yaml"
    )
    parser.add_argument(
        "--model_name_or_path",
        default=None,
        help="Optional override for segmentor model name/path.",
    )
    parser.add_argument(
        "--backend",
        default=None,
        choices=["transformers", "vllm"],
        help="Optional override for local LLM backend.",
    )
    parser.add_argument(
        "--load_in_4bit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Optional override for 4-bit quantization.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process only the first N conversations (0 = all). Useful for smoke tests.",
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    data = load_data(args.load_path)
    if args.limit > 0:
        data = data[: args.limit]
    print(f"[segment] number of conversations: {len(data)}")

    t0 = time.perf_counter()
    # Lazy-load ONLY the segmentor (skip compressor to save RAM/VRAM)
    secom = SeCom(
        config_path=args.secom_config_path,
        load_segmentor=False,
        load_compressor=False,
    )
    seg_cfg = dict(secom.config.segmentor)
    if args.model_name_or_path is not None:
        seg_cfg["segment_model"] = args.model_name_or_path
    if args.backend is not None:
        seg_cfg["llm_backend"] = args.backend
    if args.load_in_4bit is not None:
        seg_cfg["load_in_4bit"] = args.load_in_4bit
    secom.init_segmentor(**seg_cfg)
    model_load_sec = time.perf_counter() - t0

    results = []
    processed_ids = set()
    if os.path.exists(args.save_path):
        results = load_data(args.save_path)
        processed_ids = {s["conversation_id"] for s in results}

    total_sessions = 0
    llm_parsed_sessions = 0
    fallback_sessions = 0
    total_segments = 0

    t_seg = time.perf_counter()
    for idx, sample in enumerate(tqdm(data, desc="Segmenting")):
        if sample["conversation_id"] in processed_ids:
            print(f"[segment] conversation {sample['conversation_id']} already processed")
            continue
        conversation = sample["sessions"]
        print(f"[segment] segmenting {idx}-th conversation (id={sample['conversation_id']})")
        sample["segments"] = secom.segment(conversation)
        stats = secom.last_segment_stats
        total_sessions += stats["total_sessions"]
        llm_parsed_sessions += stats["llm_parsed_sessions"]
        fallback_sessions += stats["fallback_sessions"]
        total_segments += len(sample["segments"])

        results.append(sample)
        save_jsonl(results, args.save_path)

    seg_elapsed_sec = time.perf_counter() - t_seg

    # Recompute segment count across all saved conversations for accurate summary
    all_sessions = sum(len(s["sessions"]) for s in results)
    all_segments = sum(len(s.get("segments", [])) for s in results)
    all_turns = sum(sum(len(sess) for sess in s["sessions"]) for s in results)

    stage_stats = {
        "stage": "segment",
        "segment_model": seg_cfg["segment_model"],
        "llm_backend": seg_cfg.get("llm_backend", "openai"),
        "load_in_4bit": seg_cfg.get("load_in_4bit", False),
        "num_conversations": len(results),
        "total_sessions": all_sessions,
        "total_segments": all_segments,
        "avg_segments_per_session": round(all_segments / max(1, all_sessions), 2),
        "avg_turns_per_segment": round(all_turns / max(1, all_segments), 2),
        "newly_segmented_sessions": total_sessions,
        "llm_parsed_sessions": llm_parsed_sessions,
        "fallback_sessions": fallback_sessions,
        "llm_parse_success_rate": round(
            100.0 * llm_parsed_sessions / max(1, total_sessions), 2
        )
        if total_sessions > 0
        else None,
        "model_load_sec": round(model_load_sec, 2),
        "processing_sec": round(seg_elapsed_sec, 2),
        "total_sec": round(time.perf_counter() - t0, 2),
        **get_resource_usage(),
    }
    stats_path = os.path.splitext(args.save_path)[0] + "_stats.json"
    save_json(stage_stats, stats_path)
    print(f"[segment] stats saved to {stats_path}: {stage_stats}")


if __name__ == "__main__":
    main()
