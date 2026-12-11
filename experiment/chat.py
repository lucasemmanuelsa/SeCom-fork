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

from experiment.utils import (
    LocalLLM,
    OpenAILLM,
    get_resource_usage,
    load_data,
    save_json,
    save_jsonl,
)

MTBP_PROMPT = """You are an intelligent dialog bot. You will be shown Related Evidences supporting for User Input, and Recent Dialogs between user and you. Please read, memorize, and understand given materials, then generate one concise, coherent and helpful response.

{context}

Question: {question}"""

ZERO_HISTORY_PROMPT = """You are an intelligent dialog bot. Please generate one concise, coherent and helpful response to the following user question.

Question: {question}"""


def get_answer(ans: str) -> str:
    strip_word_list = [
        "\nDialogs:",
        "\n[bot]:",
        "\nAssistant:",
        "\nReview:",
        "\n",
        "[bot]:",
    ]
    cut_word_list = ["\n[human]:", "\nQuestion:", "\nQ:"]

    ans = str(ans)
    for strip_word in strip_word_list:
        ans = ans.strip(strip_word)
    for cut_word in cut_word_list:
        if cut_word in ans:
            ans = ans.split(cut_word)[0]
    return ans.strip()


def main():
    parser = argparse.ArgumentParser(
        description="Long-term conversation response generation (100% local quantized Mistral-7B)."
    )
    parser.add_argument(
        "--load_path",
        default="result/mtbp/retrieval/mpnet/segment-k1-denoise_mtbp.jsonl",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="unsloth/mistral-7b-instruct-v0.3-bnb-4bit",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="transformers",
        choices=["transformers", "vllm"],
    )
    parser.add_argument(
        "--load_in_4bit",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max_model_len", type=int, default=32768)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save_path",
        default="result/mtbp/generation/mpnet/segment-k1-denoise_mtbp.jsonl",
    )
    parser.add_argument(
        "--skip_eval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip inline BERTScore evaluation so it runs in a separate process.",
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
        f"[chat] conversations={len(data)}, model={args.model_name_or_path}, "
        f"backend={args.backend}, 4bit={args.load_in_4bit}, "
        f"max_model_len={args.max_model_len}, batch_size={args.batch_size}"
    )

    results = []
    processed_ids = set()
    if os.path.exists(args.save_path):
        results = load_data(args.save_path)
        processed_ids = {s["conversation_id"] for s in results}

    remaining = [s for s in data if s["conversation_id"] not in processed_ids]
    stats_path = os.path.splitext(args.save_path)[0] + "_gen_stats.json"

    t0 = time.perf_counter()
    model_load_sec = 0.0
    gen_elapsed_sec = 0.0
    newly_answered_q = 0

    if remaining:
        is_openai = os.path.dirname(args.model_name_or_path) == "openai"
        if is_openai:
            llm = OpenAILLM(os.path.basename(args.model_name_or_path))
        else:
            llm = LocalLLM(
                model_name_or_path=args.model_name_or_path,
                backend=args.backend,
                load_in_4bit=args.load_in_4bit,
                max_model_len=args.max_model_len,
                use_chat_template=True,
            )
        model_load_sec = time.perf_counter() - t0
        # Reserve space for prompt template, question, and generated tokens so the question is NEVER truncated
        max_ctx_tokens = max(512, args.max_model_len - args.max_tokens - 512)

        t_gen = time.perf_counter()
        for idx, sample in enumerate(tqdm(remaining, desc="Generating")):
            requests = sample["questions"]
            retrieved_texts = sample["retrieved_texts"]
            prompts = []
            for request, context in zip(requests, retrieved_texts):
                if context and context.strip():
                    safe_ctx = (
                        llm.truncate_text(context, max_ctx_tokens)
                        if not is_openai
                        else context
                    )
                    prompts.append(
                        MTBP_PROMPT.format(context=safe_ctx, question=request)
                    )
                else:
                    prompts.append(ZERO_HISTORY_PROMPT.format(question=request))

            if is_openai:
                pred_answers = [
                    llm(
                        p,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        seed=args.seed,
                    )
                    for p in prompts
                ]
            else:
                pred_answers = llm.generate_batch(
                    prompts,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    seed=args.seed,
                    batch_size=args.batch_size,
                    progress_desc=f"Conv {sample['conversation_id']} Qs",
                )

            newly_answered_q += len(pred_answers)
            out_sample = dict(sample)
            out_sample["pred_answers"] = pred_answers
            results.append(out_sample)
            save_jsonl(results, args.save_path)

        gen_elapsed_sec = time.perf_counter() - t_gen

        total_questions = sum(len(r.get("pred_answers", [])) for r in results)
        gen_stats = {
            "stage": "generate",
            "model_name_or_path": args.model_name_or_path,
            "backend": args.backend,
            "load_in_4bit": args.load_in_4bit,
            "max_model_len": args.max_model_len,
            "batch_size": args.batch_size,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "num_conversations": len(results),
            "total_questions": total_questions,
            "newly_answered_questions": newly_answered_q,
            "model_load_sec": round(model_load_sec, 2),
            "generation_sec": round(gen_elapsed_sec, 2),
            "avg_sec_per_question": round(
                gen_elapsed_sec / max(1, newly_answered_q), 3
            ),
            "total_sec": round(time.perf_counter() - t0, 2),
            **get_resource_usage(),
        }
        save_json(gen_stats, stats_path)
        print(f"[chat] generation stats saved to {stats_path}: {gen_stats}")
    else:
        print(
            f"[chat] all {len(data)} conversations already generated at {args.save_path} "
            "(preserving existing gen_stats)."
        )

    if not args.skip_eval:
        from experiment.metrics import evaluate_match, evaluate_sim

        pred_all = [get_answer(a) for r in results for a in r["pred_answers"]]
        answer_all = [
            str(a).strip("\n").strip("Answer:").strip()
            for r in results
            for a in r["answers"]
        ]
        metrics = evaluate_sim(pred_all, answer_all, truncate_pred=False)
        metrics.update(evaluate_match(pred_all, answer_all, truncate_pred=False))
        print(metrics)
        metrics_dir = os.path.join(os.path.dirname(args.save_path) or ".", "metrics")
        os.makedirs(metrics_dir, exist_ok=True)
        save_json(
            metrics,
            os.path.join(
                metrics_dir,
                os.path.splitext(os.path.basename(args.save_path))[0] + ".json",
            ),
        )


if __name__ == "__main__":
    main()
