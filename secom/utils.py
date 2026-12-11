# Copyright (c) 2024 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import gc
import os
import os.path as osp
import re
from datetime import datetime
from time import sleep
from typing import List, Optional


class OpenAILLM:
    def __init__(self, model_name="gpt-4o-mini-2024-07-18"):
        from dotenv import load_dotenv
        from openai import OpenAI

        self.model_name = model_name
        load_dotenv(osp.expanduser("~/dot_env/openai.env"))

        self.client = OpenAI()
        self.client.base_url = os.getenv("OPENAI_API_BASE")
        keys = os.getenv("OPENAI_API_KEY")
        self.client.api_key = keys.split(",")[0]

    def __call__(
        self,
        prompt,
        system_prompt=None,
        temperature=0.7,
        top_p=1.0,
        max_tokens=1024,
        seed=42,
        max_num_retries=2,
        return_full=False,
    ) -> str:
        if system_prompt is not None:
            messages = [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ]
        else:
            messages = [
                {
                    "role": "user",
                    "content": prompt,
                }
            ]

        retry = 0
        while retry < max_num_retries:
            try:
                completion = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    seed=seed,
                )
                content = completion.choices[0].message.content
                if not return_full:
                    return content

                ret_dict = {
                    "prompt": prompt,
                    "system_prompt": system_prompt,
                    "model_name": self.model_name,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "response": content,
                    "response_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
                return ret_dict

            except Exception as e:
                retry += 1
                sleep(5)
                print(f"Error: {e}", flush=True)

        raise RuntimeError(
            "Calling OpenAI failed after retrying for " f"{retry} times."
        )


class LocalLLM:
    """Memory-efficient local LLM wrapper supporting 4-bit quantized Transformers and vLLM.

    Designed to run safely on a single 24 GB VRAM GPU (e.g., RTX 3090) paired with
    limited system RAM (e.g., 12 GB RAM).
    """

    def __init__(
        self,
        model_name_or_path: str = "unsloth/mistral-7b-instruct-v0.3-bnb-4bit",
        backend: str = "transformers",
        load_in_4bit: bool = True,
        quantization: Optional[str] = None,
        max_model_len: int = 32768,
        gpu_memory_utilization: float = 0.85,
        use_chat_template: bool = True,
    ):
        self.model_name_or_path = model_name_or_path
        self.backend = backend.lower()
        self.load_in_4bit = load_in_4bit
        self.max_model_len = max_model_len
        self.use_chat_template = use_chat_template

        if self.backend == "transformers":
            self._init_transformers()
        elif self.backend == "vllm":
            self._init_vllm(
                quantization=quantization,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
            )
        else:
            raise ValueError(
                f"Unsupported backend '{backend}'. Choose 'transformers' or 'vllm'."
            )

    def _init_transformers(self):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path, use_fast=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"

        # Detect whether the checkpoint already ships with a quantization_config
        # (e.g., unsloth/mistral-7b-instruct-v0.3-bnb-4bit or AWQ checkpoints).
        hf_config = AutoConfig.from_pretrained(self.model_name_or_path)
        has_prequant = getattr(hf_config, "quantization_config", None) is not None

        compute_dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16
        )

        model_kwargs = {
            "low_cpu_mem_usage": True,
            "device_map": "cuda:0" if torch.cuda.is_available() else "cpu",
            "attn_implementation": "sdpa",
        }

        if self.load_in_4bit and not has_prequant and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
        elif not has_prequant:
            model_kwargs["torch_dtype"] = compute_dtype

        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name_or_path, **model_kwargs
            )
        except Exception as e:
            # Fallback if sdpa is unsupported by a specific transformers/torch version
            if "attn_implementation" in model_kwargs:
                print(
                    f"[LocalLLM] Retrying model load without attn_implementation='sdpa': {e}",
                    flush=True,
                )
                model_kwargs.pop("attn_implementation", None)
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name_or_path, **model_kwargs
                )
            else:
                raise

        if getattr(self.model, "generation_config", None) is not None:
            self.model.generation_config.max_length = None

        self.model.eval()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _init_vllm(
        self,
        quantization: Optional[str],
        max_model_len: int,
        gpu_memory_utilization: float,
    ):
        from transformers import AutoTokenizer
        from vllm import LLM

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path, use_fast=True
        )
        vllm_kwargs = {
            "model": self.model_name_or_path,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            "enforce_eager": True,
        }
        if quantization:
            vllm_kwargs["quantization"] = quantization
        elif "awq" in self.model_name_or_path.lower():
            vllm_kwargs["quantization"] = "awq"
        elif self.load_in_4bit:
            vllm_kwargs["quantization"] = "bitsandbytes"
            vllm_kwargs["load_format"] = "bitsandbytes"

        self.model = LLM(**vllm_kwargs)

    def _format_prompt(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        if not self.use_chat_template:
            if system_prompt:
                return f"{system_prompt}\n\n{prompt}"
            return prompt

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            if system_prompt:
                # Some Mistral templates reject explicit 'system' role
                merged = f"{system_prompt}\n\n{prompt}"
                try:
                    return self.tokenizer.apply_chat_template(
                        [{"role": "user", "content": merged}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                except Exception:
                    return merged
            return prompt

    def __call__(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 1024,
        seed: int = 42,
    ) -> str:
        formatted = self._format_prompt(prompt, system_prompt=system_prompt)

        if self.backend == "vllm":
            from vllm import SamplingParams

            sampling_params = SamplingParams(
                temperature=temperature,
                top_p=top_p if temperature > 0 else 1.0,
                max_tokens=max_tokens,
                seed=seed,
            )
            outputs = self.model.generate([formatted], sampling_params, use_tqdm=False)
            return outputs[0].outputs[0].text.strip()

        import torch

        max_input_tokens = max(512, self.max_model_len - max_tokens)
        inputs = self.tokenizer(
            formatted,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_tokens,
            add_special_tokens=not self.use_chat_template,
        )
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        gen_kwargs = {
            "max_new_tokens": max_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if temperature and temperature > 0.0:
            torch.manual_seed(seed)
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        generated_ids = output_ids[0][input_len:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        del inputs, output_ids, generated_ids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return text

    def truncate_text(self, text: str, max_tokens: int) -> str:
        """Truncate a context string from the left (keeping most recent turns) if it exceeds max_tokens."""
        if not text or max_tokens <= 0:
            return text
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= max_tokens:
            return text
        return self.tokenizer.decode(ids[-max_tokens:], skip_special_tokens=True)

    def generate_batch(
        self,
        prompts: List[str],
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 512,
        seed: int = 42,
        batch_size: int = 4,
        progress_desc: Optional[str] = None,
    ) -> List[str]:
        if not prompts:
            return []

        if self.backend == "vllm":
            from vllm import SamplingParams

            formatted_list = [
                self._format_prompt(p, system_prompt=system_prompt) for p in prompts
            ]
            sampling_params = SamplingParams(
                temperature=temperature,
                top_p=top_p if temperature > 0 else 1.0,
                max_tokens=max_tokens,
                seed=seed,
            )
            outputs = self.model.generate(formatted_list, sampling_params)
            return [o.outputs[0].text.strip() for o in outputs]

        import torch
        from tqdm import tqdm

        batch_size = max(1, int(batch_size))
        formatted_list = [
            self._format_prompt(p, system_prompt=system_prompt) for p in prompts
        ]
        max_input_tokens = max(512, self.max_model_len - max_tokens)
        device = next(self.model.parameters()).device

        gen_kwargs = {
            "max_new_tokens": max_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if temperature and temperature > 0.0:
            torch.manual_seed(seed)
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        else:
            gen_kwargs["do_sample"] = False

        results: List[str] = []
        pbar = (
            tqdm(total=len(formatted_list), desc=progress_desc, leave=False)
            if progress_desc
            else None
        )
        for start in range(0, len(formatted_list), batch_size):
            chunk = formatted_list[start : start + batch_size]
            inputs = self.tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_tokens,
                add_special_tokens=not self.use_chat_template,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            input_len = inputs["input_ids"].shape[1]

            with torch.inference_mode():
                output_ids = self.model.generate(**inputs, **gen_kwargs)

            for row in output_ids:
                gen_ids = row[input_len:]
                results.append(
                    self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                )

            del inputs, output_ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if pbar is not None:
                pbar.update(len(chunk))

        if pbar is not None:
            pbar.close()
        return results


def extract_result(text, tag="tag"):
    pattern = rf"<{tag}>([\s\S]*?)<\/{tag}>"
    matches = re.findall(pattern, text)
    if len(matches) >= 1:
        # Use the last match if the model echoed the example tag from the prompt
        return matches[-1], True
    return "", False


def extract_yes_no(text):
    is_yes = False
    match = re.search(r"\b(yes|no)\b", text, re.IGNORECASE)
    if match:
        is_yes = match.group(0).lower() == "yes"
    return is_yes
