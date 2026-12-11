# Task: Dialogue Topic Segmentation

You will receive a multi-turn conversation session consisting of numbered user-bot exchanges: `[Exchange 0]`, `[Exchange 1]`, ..., `[Exchange N]`.
A single session usually contains **multiple distinct, unrelated topics** (typically 3 to 7 topics per session). Your job is to partition the session into contiguous, topically coherent segments.

## Rules
1. Group consecutive exchanges ONLY when they clearly continue the **same topic or task** (e.g., follow-up questions referring to the previous answer).
2. Start a **new segment** immediately whenever the user switches to a different subject, question, or task.
3. Cover **every** exchange from `0` to the last exchange without skipping or overlapping any index (`next.start_exchange_number == prev.end_exchange_number + 1`).
4. `num_exchanges` MUST equal `end_exchange_number - start_exchange_number + 1`.
5. Keep `topic` very short (3 to 8 words).

## Output Format
Output ONLY JSONL lines enclosed strictly inside `<segmentation>` and `</segmentation>` tags (no extra commentary):

<segmentation>
{{"segment_id": 0, "start_exchange_number": 0, "end_exchange_number": 3, "num_exchanges": 4, "topic": "Photosynthesis energy estimation"}}
{{"segment_id": 1, "start_exchange_number": 4, "end_exchange_number": 5, "num_exchanges": 2, "topic": "Language translation requests"}}
</segmentation>

# Conversation Exchanges

{text_to_be_segmented}

# Output
Provide the complete segmentation covering all exchanges inside `<segmentation></segmentation>`:
