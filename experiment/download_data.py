import argparse
import json
import os

from datasets import load_dataset


def main():
    parser = argparse.ArgumentParser(
        description="Download panzs19/Long-MT-Bench-Plus from Hugging Face."
    )
    parser.add_argument(
        "--save_path",
        default="data/mtbp/mtbp.jsonl",
        help="Destination path for the JSONL dataset file.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print sample conversations and questions.",
    )
    args = parser.parse_args()

    data = load_dataset("panzs19/Long-MT-Bench-Plus", split="test")

    total_sessions = 0
    total_turns = 0
    total_questions = 0
    records = []

    for sample in data:
        record = dict(sample)
        # Guarantee "turns" exists in List[List[str]] format for turn-level granularity
        if "turns" not in record or not record["turns"]:
            record["turns"] = [
                [turn] for session in record["sessions"] for turn in session
            ]
        total_sessions += len(record["sessions"])
        total_turns += sum(len(s) for s in record["sessions"])
        total_questions += len(record["questions"])
        records.append(record)

        if args.verbose:
            print(
                f"Conversation {record['conversation_id']}: "
                f"{len(record['sessions'])} sessions, "
                f"{sum(len(s) for s in record['sessions'])} turns, "
                f"{len(record['questions'])} questions"
            )

    parent = os.path.dirname(args.save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(args.save_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        f"Saved {len(records)} conversations to {args.save_path} "
        f"(sessions={total_sessions}, turns={total_turns}, questions={total_questions})."
    )


if __name__ == "__main__":
    main()
