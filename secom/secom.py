# Copyright (c) 2024 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import json
import os
import re
import traceback
from typing import List, Optional

import tiktoken
from langchain_core.documents import Document
from omegaconf import OmegaConf

from .utils import LocalLLM, OpenAILLM, extract_result, extract_yes_no


class SeCom:
    """
    SeCom, a system that constructs memory bank at segment level by introducing a conversation SEgmentation model, while applying COMpression based denoising on memory units to enhance memory retrieval.

    This class initializes with the segmentor, compressor and retriever according to its configuration in config.yaml,
        preparing it for conversation memory management.
    The SeCom class is versatile and can be adapted for various models and specific requirements in memory management.
    Users can specify different model names and configurations as needed for their particular use case.
    The architecture is based on the paper
        "SeCom: On Memory Construction and Retrieval for Personalized Conversational Agents".

    Args:
        granularity (str, optional): The granularity to construct memory bank and perform retrieval. Default is "segment".
        config_path (str, optional): The path to load config. Default config is "configs/mpnet.yaml".
        load_segmentor (bool, optional): Whether to eagerly initialize the segmentor. Set False in compress/retrieve stages to save RAM/VRAM.
        load_compressor (bool, optional): Whether to eagerly initialize the compressor. Set False in segment/retrieve stages to save RAM/VRAM.
    """

    def __init__(
        self,
        granularity: str = "segment",
        config_path: str = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "configs/mpnet.yaml"
        ),
        load_segmentor: bool = True,
        load_compressor: bool = True,
    ):
        self.root_dir = os.path.dirname(os.path.abspath(__file__))
        self.granularity = granularity
        self.config_path = config_path
        self.config = OmegaConf.load(self.config_path)
        self.tokenizer = tiktoken.encoding_for_model("gpt-4")

        self.segments = []
        self.memory_bank = []
        self._cached_embedding_key = None
        self.embeddings = None
        self.last_segment_stats = {
            "total_sessions": 0,
            "llm_parsed_sessions": 0,
            "fallback_sessions": 0,
        }

        self.segmentor = None
        if load_segmentor and "segmentor" in self.config:
            self.init_segmentor(**self.config.segmentor)
        self.compressor = None
        if load_compressor and "compressor" in self.config:
            self.init_compressor(**self.config.compressor)

    def clear(
        self,
    ):
        self.memory_bank.clear()

    def get_memory(
        self,
        requests: List[str],
        conversation_history: List[List[str]] = [],
        compress_rate: float = 0.75,
        retrieve_topk: int = 3,
    ):
        """
        Get requests relevant memory from conversation history.

        Args:
            requests (List[str]): List of request strings that may need to reference the conversation history to generate responses.
            conversation_history (List[List[str]], optional): List of sessions that consists of multiple user-bot interaction turns, use to construct memory bank.
                Default is empty, using previous memory bank.
            compress_rate (float, optional): The maximum compression rate when performing denoising. Default is 0.75.
            retrieve_topk (int, optional): The maximum memory unit to be retrieved. Default is 3.

        Returns:
            dict: A dictionary containing:
                - "retrieved_texts" (List[str]): List of the retrieved memory units.
                - "n_retrieved_turn" (float): The average number of retrieved turns.
                - "n_retrieved_token" (float): The average number of retrieved tokens (computed by gpt-4 tokenizer).
        """
        if isinstance(requests, str):
            requests = [requests]
        if conversation_history:
            self.build_memory(conversation_history, compress_rate=compress_rate)
            self.init_retriever(retrieve_topk, **self.config.retriever)
        else:
            assert len(self.memory_bank) > 0, "pass in conversation_history first"
            self.update_retriever(retrieve_topk)
        retrieved_texts, n_turn, n_token = self.retrieve(requests)

        return_dict = {
            "retrieved_texts": retrieved_texts,
            "n_retrieved_turn": n_turn,
            "n_retrieved_token": n_token,
        }

        return return_dict

    def update_memory(
        self,
        new_turn: str,
    ):
        """
        Add the newly evolved user-bot interaction turn to the memory bank.

        Args:
            new_turn (str): New user-bot interaction turn to be added to the memory bank.

        Returns:
            update the built-in memory bank, return nothing.
        """
        assert len(self.memory_bank) > 0, "pass in conversation_history first"
        replace_last = False
        if self.granularity == "segment":
            replace_last = self.update_segment(new_turn)
        elif self.granularity == "session":
            assert len(self.memory_bank) > 0
            self.memory_bank[-1].page_content += f"\n{new_turn}"
            self.memory_bank[-1].metadata["content"].append(new_turn)
            replace_last = True
        elif self.granularity == "turn":
            self.memory_bank.append(
                Document(page_content=new_turn, metadata={"content": new_turn}),
            )
        self.update_database(replace_last)

    def build_memory(
        self,
        conversation_history: List[List[str]],
        compress_rate: float = 0.75,
    ):
        """
        Build the memory bank from long-term conversation history.

        Args:
            conversation_history (List[List[str]]): List of sessions that consists of multiple user-bot interaction turns, use to construct memory bank.
            compress_rate (float, optional): The maximum compression rate when performing denoising. Default is 0.75.

        Returns:
            build the built-in memory bank, return nothing.
        """
        if self.granularity == "segment":
            segments = self.segment(conversation_history)
            units = segments
        elif self.granularity == "session":
            units = conversation_history
        elif self.granularity == "turn":
            units = []
            for session in conversation_history:
                for turn in session:
                    units.append([turn])
        if compress_rate < 1:
            comp_units = self.compress(units, compress_rate)
            self.memory_bank = [
                Document(
                    page_content="\n".join(comp_unit)
                    if isinstance(comp_unit, list)
                    else comp_unit,
                    metadata={"content": unit, "idx": idx},
                )
                for idx, (unit, comp_unit) in enumerate(zip(units, comp_units))
            ]
        else:
            self.memory_bank = [
                Document(
                    page_content="\n".join(unit) if isinstance(unit, list) else unit,
                    metadata={"content": unit, "idx": idx},
                )
                for idx, unit in enumerate(units)
            ]

    def init_segmentor(
        self,
        segment_model,
        prompt_path,
        incremental_prompt_path,
        segment_backend: str = "openai",
        llm_backend: str = "transformers",
        load_in_4bit: bool = True,
        quantization: Optional[str] = None,
        max_model_len: int = 24576,
        gpu_memory_utilization: float = 0.85,
    ):
        self.segment_model = segment_model
        self.segment_backend = segment_backend
        if segment_backend == "local":
            self.segmentor = LocalLLM(
                model_name_or_path=segment_model,
                backend=llm_backend,
                load_in_4bit=load_in_4bit,
                quantization=quantization,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
                use_chat_template=True,
            )
        else:
            self.segmentor = OpenAILLM(segment_model)

        with open(os.path.join(self.root_dir, prompt_path), "r", encoding="utf-8") as f:
            self.segment_prompt = f.read()
        with open(
            os.path.join(self.root_dir, incremental_prompt_path), "r", encoding="utf-8"
        ) as f:
            self.incremental_segment_prompt = f.read()

    def init_compressor(self, compress_model, device_map: str = "cuda"):
        import torch
        from llmlingua import PromptCompressor

        effective_device = device_map
        if device_map == "cuda" and not torch.cuda.is_available():
            effective_device = "cpu"
        self.compressor = PromptCompressor(
            compress_model,
            use_llmlingua2=True,
            device_map=effective_device,
        )

    def _get_embeddings(self, embedding_model: str, device_map: str = "cuda"):
        import torch
        from langchain_community.embeddings import HuggingFaceEmbeddings

        effective_device = device_map
        if device_map == "cuda" and not torch.cuda.is_available():
            effective_device = "cpu"

        cache_key = (embedding_model, effective_device)
        if self.embeddings is None or self._cached_embedding_key != cache_key:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=embedding_model, model_kwargs={"device": effective_device}
            )
            self._cached_embedding_key = cache_key
        return self.embeddings

    def init_retriever(self, topk, storage, embedding_model="", device_map="cuda"):
        from langchain_community.retrievers import BM25Retriever
        from langchain_community.vectorstores import FAISS, Chroma

        self.embedding_model = embedding_model
        if embedding_model:
            embeddings = self._get_embeddings(embedding_model, device_map)
            self.vector_store = (locals()[storage]).from_documents(
                self.memory_bank,
                embeddings,
                ids=[i for i in range(len(self.memory_bank))],
            )
            self.retriever = self.vector_store.as_retriever(search_kwargs={"k": topk})
        else:
            self.retriever = (locals()[storage]).from_documents(
                self.memory_bank, k=topk
            )

    def update_database(self, replace_last=False):
        if self.embedding_model:
            if replace_last:
                self.vector_store.delete(ids=[len(self.memory_bank) - 1])
            self.vector_store.add_documents(
                [self.memory_bank[-1]], ids=[len(self.memory_bank) - 1]
            )

    def update_retriever(self, topk):
        if self.embedding_model:
            self.retriever = self.vector_store.as_retriever(search_kwargs={"k": topk})
        else:
            self.retriever = self.retriever.from_documents(self.memory_bank, k=topk)

    @staticmethod
    def _condense_exchange_for_segmentation(
        exchange: str, max_bot_chars: int = 400
    ) -> str:
        """Keep the full user request and a concise prefix of long bot essays so a 7B
        segmentor clearly sees topic boundaries without drowning in multi-page replies.
        Original untruncated turns are always preserved in the resulting segments.
        """
        marker = "[bot]:"
        idx = exchange.find(marker)
        if idx == -1:
            return exchange[: max_bot_chars + 300]
        human_part = exchange[:idx].strip()
        bot_part = exchange[idx + len(marker) :].strip()
        if len(bot_part) > max_bot_chars:
            bot_part = bot_part[:max_bot_chars].rsplit(" ", 1)[0] + " ... [truncated]"
        return f"{human_part}\n[bot]: {bot_part}"

    def prefix_exchanges_with_idx(self, exchanges, condense_bot: bool = False):
        exchanges_str_with_idx = ""
        for i, exchange in enumerate(exchanges):
            shown = (
                self._condense_exchange_for_segmentation(exchange)
                if condense_bot
                else exchange
            )
            exchanges_str_with_idx += f"[Exchange {i}]: {shown}\n\n"
        return exchanges_str_with_idx

    @staticmethod
    def _parse_segmentation_response(response: str, exchanges: List[str]):
        """Parse segmentation output robustly for both GPT-4 and local 7B models."""
        seg_body, extract_success = extract_result(response, "segmentation")
        candidate_text = seg_body if extract_success else response

        # Strip optional markdown code fences
        candidate_text = re.sub(r"```(?:jsonl|json)?\s*", "", candidate_text)
        candidate_text = candidate_text.replace("```", "").strip()

        parsed_dicts = []
        # Case 1: entire block is a valid JSON array
        try:
            loaded = json.loads(candidate_text)
            if isinstance(loaded, list) and all(isinstance(x, dict) for x in loaded):
                parsed_dicts = loaded
        except Exception:
            pass

        # Case 2: line-by-line JSONL (or inline JSON objects)
        if not parsed_dicts:
            for line in candidate_text.splitlines():
                cleaned = line.strip().strip(",")
                if not cleaned or not cleaned.startswith("{"):
                    # Try to find a JSON object inside the line
                    obj_match = re.search(r"\{.*\}", cleaned)
                    if not obj_match:
                        continue
                    cleaned = obj_match.group(0)
                try:
                    d = json.loads(cleaned)
                    if isinstance(d, dict) and (
                        "num_exchanges" in d
                        or ("start_exchange_number" in d and "end_exchange_number" in d)
                    ):
                        parsed_dicts.append(d)
                except Exception:
                    continue

        if not parsed_dicts:
            return [], False

        segmentations = []
        prev_idx = 0
        total = len(exchanges)
        for d in parsed_dicts:
            try:
                if "start_exchange_number" in d and "end_exchange_number" in d:
                    n_ex = (
                        int(d["end_exchange_number"])
                        - int(d["start_exchange_number"])
                        + 1
                    )
                else:
                    n_ex = int(d["num_exchanges"])
                if n_ex <= 0:
                    continue
                end_idx = min(prev_idx + n_ex, total)
                if prev_idx >= total:
                    break
                segmentations.append(exchanges[prev_idx:end_idx])
                prev_idx = end_idx
            except Exception:
                print(traceback.format_exc())
                return [], False

        if not segmentations:
            return [], False

        # Ensure no trailing turns are dropped if the model slightly under-counted
        if prev_idx < total:
            remaining = exchanges[prev_idx:total]
            # Avoid creating a single giant leftover segment if many turns were missed
            if len(remaining) > 4:
                for i in range(0, len(remaining), 3):
                    segmentations.append(remaining[i : i + 3])
            else:
                segmentations.append(remaining)

        return segmentations, True

    def segment(
        self,
        sessions,
    ):
        segments = []
        stats = {
            "total_sessions": len(sessions),
            "llm_parsed_sessions": 0,
            "fallback_sessions": 0,
        }
        is_local = self.segment_backend == "local"
        for session_idx, exchanges in enumerate(sessions):
            exchanges_str_with_idx = self.prefix_exchanges_with_idx(
                exchanges, condense_bot=is_local
            )

            prompt = self.segment_prompt.format(
                text_to_be_segmented=exchanges_str_with_idx
            )
            if is_local:
                response = self.segmentor(prompt, temperature=0.0, max_tokens=2048)
            else:
                response = self.segmentor(prompt, max_tokens=1024)

            segmentations, success = self._parse_segmentation_response(
                response, exchanges
            )
            if success:
                stats["llm_parsed_sessions"] += 1
                print(
                    f"{session_idx}-th session is segmented to {len(segmentations)} segments"
                )
                segments.extend(segmentations)
            else:
                stats["fallback_sessions"] += 1
                print(
                    f"{session_idx}-th session not segmented (using 3-turn fallback). "
                    f"Raw response snippet: {response[:200]!r}"
                )
                for i in range(0, len(exchanges), 3):
                    segments.append(exchanges[i : i + 3])

        self.last_segment_stats = stats
        return segments

    def update_segment(
        self,
        new_turn: str,
    ):
        assert len(self.memory_bank) > 0, "empty memory bank"
        last_segment_text = self.memory_bank[-1].page_content
        prompt = self.incremental_segment_prompt.format(
            new_turn=new_turn, prev_session=last_segment_text
        )
        response = self.segmentor(prompt, max_tokens=1024)
        include = extract_yes_no(response)
        if include:
            self.memory_bank[-1].page_content += f"\n{new_turn}"
            self.memory_bank[-1].metadata["content"].append(new_turn)
            replace_last = True
        else:
            self.memory_bank.append(
                Document(
                    page_content=new_turn,
                    metadata={"content": [new_turn], "idx": len(self.memory_bank)},
                )
            )
            replace_last = False
        return replace_last

    def compress(
        self,
        segments,
        compress_rate=0.75,
    ):
        if compress_rate >= 1.0:
            return segments
        if not self.compressor:
            print("Compressor not initialized, reload compress_rate to 1.0")
            return segments
        comp_segments = []
        for segment in segments:
            comp_segment = self.compressor.compress_prompt(
                segment,
                rate=compress_rate,
                use_context_level_filter=False,
                force_tokens=["\n", ".", "[human]", "[bot]"],
            )["compressed_prompt_list"]
            comp_segments.append(comp_segment)

        return comp_segments

    def retrieve(
        self,
        requests,
    ):
        retrieved_texts = []
        n_exchange = 0
        n_token = 0
        for q in requests:
            text_list = []
            r_docs = self.retriever.invoke(q)
            for doc in r_docs:
                if isinstance(doc.metadata["content"], list):
                    n_exchange += len(doc.metadata["content"])
                else:
                    n_exchange += 1
                text = (
                    "\n".join(doc.metadata["content"])
                    if isinstance(doc.metadata["content"], list)
                    else doc.metadata["content"]
                )
                text_list.append(text)
                n_token += len(self.tokenizer.encode(text))

            retrieved_texts.append("\n\n".join(text_list))

        n_exchange /= max(1, len(requests))
        n_token /= max(1, len(requests))
        return retrieved_texts, n_exchange, n_token

    def init_retriever_external_memory(
        self, memory_bank, topk, storage, embedding_model="", device_map="cuda"
    ):
        """
        Only for step-by-step experiment.
        """
        from langchain_community.retrievers import BM25Retriever
        from langchain_community.vectorstores import FAISS, Chroma

        effective_k = min(topk, len(memory_bank))
        self.embedding_model = embedding_model
        if embedding_model:
            embeddings = self._get_embeddings(embedding_model, device_map)
            self.vector_store = (locals()[storage]).from_documents(
                memory_bank,
                embeddings,
                ids=[i for i in range(len(memory_bank))],
            )
            self.retriever = self.vector_store.as_retriever(
                search_kwargs={"k": effective_k}
            )
        else:
            self.retriever = (locals()[storage]).from_documents(
                memory_bank, k=effective_k
            )

    def retrieve_external_memory(
        self,
        requests,
        memory_units,
        comp_memory_units=None,
        retrieve_topk=3,
    ):
        """
        Only for step-by-step experiment.
        """
        if comp_memory_units:
            memory_bank = [
                Document(
                    page_content="\n".join(comp_unit)
                    if isinstance(comp_unit, list)
                    else comp_unit,
                    metadata={"content": unit, "idx": idx},
                )
                for idx, (unit, comp_unit) in enumerate(
                    zip(memory_units, comp_memory_units)
                )
            ]
        else:
            memory_bank = [
                Document(
                    page_content="\n".join(unit) if isinstance(unit, list) else unit,
                    metadata={"content": unit, "idx": idx},
                )
                for idx, unit in enumerate(memory_units)
            ]
        self.init_retriever_external_memory(
            memory_bank, topk=retrieve_topk, **self.config.retriever
        )

        retrieved_texts = []
        n_exchange = 0
        n_token = 0
        for q in requests:
            text_list = []
            r_docs = self.retriever.invoke(q)
            # Keep retrieved units in chronological order as specified in Section 2.1 of the paper
            r_docs_ordered = sorted(r_docs, key=lambda d: d.metadata.get("idx", 0))
            for doc in r_docs_ordered:
                if isinstance(doc.metadata["content"], list):
                    n_exchange += len(doc.metadata["content"])
                else:
                    n_exchange += 1
                text = (
                    "\n".join(doc.metadata["content"])
                    if isinstance(doc.metadata["content"], list)
                    else doc.metadata["content"]
                )
                text_list.append(text)
                n_token += len(self.tokenizer.encode(text))

            retrieved_texts.append("\n\n".join(text_list))

        n_exchange /= max(1, len(requests))
        n_token /= max(1, len(requests))
        return retrieved_texts, n_exchange, n_token
