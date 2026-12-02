"""Hugging Face backend: a callable prompt -> completion."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Must run before transformers is imported. A placeholder token would make
# downloads fail, so drop anything that doesn't look like a real one.
load_dotenv(Path(__file__).with_name(".env"))
_token = os.environ.get("HF_TOKEN", "")
if not (_token.startswith("hf_") and len(_token) > 20):
    os.environ.pop("HF_TOKEN", None)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


class HFModel:
    def __init__(self, name: str, load_in_4bit: bool = True, max_new_tokens: int = 50):
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
        ) if load_in_4bit else None
        self.model = AutoModelForCausalLM.from_pretrained(
            name, device_map="auto", dtype="auto", quantization_config=quantization
        )
        self.model.eval()

    def _encode(self, prompt: str):
        # Instruction-tuned models have a chat template, base models get raw text
        if self.tokenizer.chat_template:
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
            )
            return self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        return self.tokenizer(prompt, return_tensors="pt")

    def count_tokens(self, prompt: str) -> int:
        return self._encode(prompt)["input_ids"].shape[1]

    @torch.inference_mode()
    def __call__(self, prompt: str) -> str:
        inputs = self._encode(prompt).to(self.model.device)
        output = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,  # greedy, so runs are reproducible
            pad_token_id=self.tokenizer.eos_token_id,
        )
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)
