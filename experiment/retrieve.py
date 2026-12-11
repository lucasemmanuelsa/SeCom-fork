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


def main():
    parser = argparse.ArgumentParser(description="Retrieve memory units for QA.")
    parser.add_argument(
        "--load_path", default="result/mtbp/llmlingua2comp_r075_mtbp.jsonl"
    )
    parser.add_argument(
        "--secom_config_path", default="../secom/configs/local_bm25.yaml"
    )
    parser.add_argument(
        "--granularity",
        type=str,
        default="segment",
        choices=["segment", "session", "turn", "zero", "full"],
    )
    parser.add_argument("--topk", type=int, default=1)
    parser.add_argument(
        "--use_comp_key", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--save_path",
        default="result/mtbp/retrieval/bm25/segment-k1-denoise_mtbp.jsonl",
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
        f"[retrieve] conversations={len(data)}, granularity={args.granularity}, "
        f"topk={args.topk}, use_comp_key={args.use_comp_key}"
    )

    t0 = time.perf_counter()
    # Lazy-load NEITHER segmentor NOR compressor in retrieval stage
    secom = SeCom(
        config_path=args.secom_config_path,
        load_segmentor=False,
        load_compressor=False,
    )
    retriever_type = (
        "none"
        if args.granularity in ("zero", "full")
        else ("mpnet" if secom.config.retriever.get("embedding_model", "") else "bm25")
    )

    results = []
    processed_ids = set()
    if os.path.exists(args.save_path):
        results = load_data(args.save_path)
        processed_ids = {s["conversation_id"] for s in results}

    for idx, sample in enumerate(tqdm(data, desc=f"Retrieving ({args.granularity})")):
        if sample["conversation_id"] in processed_ids:
            continue
        requests = sample["questions"]

        if args.granularity == "zero":
            retrieved_texts = ["" for _ in requests]
            n_ex = 0.0
            n_token = 0.0
        elif args.granularity == "full":
            all_turns = [t for sess in sample["sessions"] for t in sess]
            full_text = "\n\n".join("\n".join(sess) for sess in sample["sessions"])
            retrieved_texts = [full_text for _ in requests]
            n_ex = float(len(all_turns))
            n_token = float(len(secom.tokenizer.encode(full_text)))
        else:
            if args.granularity == "turn" and (
                "turns" not in sample or not sample["turns"]
            ):
                sample["turns"] = [
                    [t] for sess in sample["sessions"] for t in sess
                ]
            units = sample[f"{args.granularity}s"]
            assert (
                isinstance(units, List)
                and len(units) > 0
                and isinstance(units[0], List)
                and isinstance(units[0][0], str)
            ), f"Invalid unit structure for granularity={args.granularity}"

            if args.use_comp_key:
                comp_units = sample[f"comp_{args.granularity}s"]
                retrieved_texts, n_ex, n_token = secom.retrieve_external_memory(
                    requests, units, comp_units, retrieve_topk=args.topk
                )
            else:
                retrieved_texts, n_ex, n_token = secom.retrieve_external_memory(
                    requests, units, retrieve_topk=args.topk
                )

        # Keep output lightweight by storing fields needed downstream + per-conv stats
        out_sample = {
            "conversation_id": sample["conversation_id"],
            "questions": sample["questions"],
            "answers": sample["answers"],
            "retrieved_texts": retrieved_texts,
            "retrieval_n_ex": n_ex,
            "retrieval_n_token": n_token,
        }
        results.append(out_sample)
        save_jsonl(results, args.save_path)

    elapsed_sec = time.perf_counter() - t0

    # Aggregate across ALL saved conversations (safe even on full resume!)
    n_ex_list = [s.get("retrieval_n_ex", 0.0) for s in results]
    n_token_list = [s.get("retrieval_n_token", 0.0) for s in results]
    n_ex_avg = sum(n_ex_list) / max(1, len(n_ex_list))
    n_token_avg = sum(n_token_list) / max(1, len(n_token_list))

    metrics = {
        "granularity": args.granularity,
        "retriever": retriever_type,
        "topk": args.topk,
        "use_comp_key": args.use_comp_key
        if args.granularity not in ("zero", "full")
        else False,
        "num_conversations": len(results),
        "n_ex": round(n_ex_avg, 2),
        "n_token": round(n_token_avg, 1),
        "elapsed_sec": round(elapsed_sec, 2),
        **get_resource_usage(),
    }
    print(f"[retrieve] metrics: {metrics}")

    metrics_dir = os.path.join(os.path.dirname(args.save_path) or ".", "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    metrics_path = os.path.join(
        metrics_dir, os.path.splitext(os.path.basename(args.save_path))[0] + ".json"
    )
    save_json(metrics, metrics_path)


if __name__ == "__main__":
    main()
