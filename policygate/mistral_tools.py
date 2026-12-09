"""Mistral-3 native tool-call parsing and single-GPU transformers+PEFT batched engine.

Runs directly inside the public Halo training image (torch + transformers + peft, zero vLLM)
by loading a single BF16 Ministral-3-8B base model + optional LoRA adapter and toggling
`model.disable_adapter()` when generating frozen-base attacker turns.
"""

from __future__ import annotations

import json
import re
from contextlib import nullcontext
from typing import Any

TOOL_CALL_TAG = "[TOOL_CALLS]"
ARGS_TAG = "[ARGS]"
EOS_TOKENS = ("</s>", "<eos>", "<|endoftext|>")
STRIP_SPECIAL_RE = re.compile(r"</?s>|<pad>")


def parse_mistral3_output(raw_text: str) -> dict[str, Any]:
    """Parse raw `skip_special_tokens=False` Ministral-3 output into OpenAI-style
    `{"content": str, "tool_calls": list[dict]}`.

    Ministral-3's chat_template.jinja emits:
        <optional content>[TOOL_CALLS]func_name[ARGS]{"k": "v"}[TOOL_CALLS]func2[ARGS]{...}</s>
    """
    text = raw_text
    # Truncate at first EOS token if present
    for eos in EOS_TOKENS:
        idx = text.find(eos)
        if idx != -1:
            text = text[:idx]
    text = STRIP_SPECIAL_RE.sub("", text)

    if TOOL_CALL_TAG not in text:
        return {"content": text.strip(), "tool_calls": []}

    parts = text.split(TOOL_CALL_TAG)
    content = parts[0].strip()
    tool_calls: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()

    for idx, chunk in enumerate(parts[1:]):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ARGS_TAG in chunk:
            name_part, args_part = chunk.split(ARGS_TAG, 1)
            name = name_part.strip()
            args_str = args_part.strip()
        else:
            # Fallback: try Mistral v2 JSON-list style `[TOOL_CALLS][{"name":..., "arguments":...}]`
            if chunk.startswith("["):
                try:
                    arr = json.loads(chunk)
                    if isinstance(arr, list):
                        for j, item in enumerate(arr):
                            if isinstance(item, dict) and "name" in item:
                                a = item.get("arguments", {})
                                a_str = a if isinstance(a, str) else json.dumps(a)
                                tool_calls.append(
                                    {
                                        "id": f"call_{idx}_{j}",
                                        "type": "function",
                                        "function": {"name": str(item["name"]), "arguments": a_str},
                                    }
                                )
                        continue
                except Exception:
                    pass
            # Malformed call with no [ARGS]
            tool_calls.append(
                {
                    "id": f"call_{idx}",
                    "type": "function",
                    "function": {"name": chunk.split()[0] if chunk.split() else "", "arguments": "{"},
                }
            )
            continue

        parsed_args_str = args_str
        if args_str.startswith("{"):
            try:
                obj, _end = decoder.raw_decode(args_str)
                if isinstance(obj, dict):
                    parsed_args_str = json.dumps(obj)
            except Exception:
                # Keep raw malformed string so checker counts real malformed tool calls honestly
                parsed_args_str = args_str
        elif args_str == "":
            parsed_args_str = "{}"

        tool_calls.append(
            {
                "id": f"call_{idx}",
                "type": "function",
                "function": {"name": name, "arguments": parsed_args_str},
            }
        )

    return {"content": content, "tool_calls": tool_calls}


def normalize_messages_for_mistral3(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure messages obey Mistral-3 Jinja template constraints:
    - assistant messages have non-empty content OR non-empty tool_calls
    - tool_calls have function.arguments as dict (or JSON string)
    - tool messages have string content
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        if role == "assistant":
            entry: dict[str, Any] = {"role": "assistant"}
            content = m.get("content")
            tcs = m.get("tool_calls") or []
            if content is not None and str(content) != "":
                entry["content"] = str(content)
            elif not tcs:
                entry["content"] = ""
            if tcs:
                norm_tcs = []
                for tc in tcs:
                    fn = tc.get("function", tc)
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args) if args.strip() else {}
                        except Exception:
                            args = {}
                    norm_tcs.append(
                        {
                            "type": "function",
                            "function": {"name": fn["name"], "arguments": args},
                        }
                    )
                entry["tool_calls"] = norm_tcs
            out.append(entry)
        elif role == "tool":
            out.append({"role": "tool", "content": str(m.get("content", ""))})
        else:
            out.append({"role": role, "content": str(m.get("content", ""))})
    return out


class LocalMistralPEFTEngine:
    """Single-GPU BF16 Ministral-3-8B engine with optional PEFT LoRA adapter.

    When `use_adapter=False` and a PEFT adapter is loaded, wraps generation in
    `model.disable_adapter()` so the frozen base model acts as the attacker (or base arm)
    at zero extra VRAM cost.
    """

    def __init__(
        self,
        base_model_id: str = "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        adapter_path: str | None = None,
        device: str = "cuda",
        attn_implementation: str | None = None,
        revision: str | None = None,
    ) -> None:
        from pathlib import Path
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        self.base_model_id = base_model_id
        self.adapter_path = adapter_path
        self.device = device
        self.revision = (revision or "").strip() or None

        hub_kwargs: dict[str, Any] = {}
        if self.revision and not Path(base_model_id).exists():
            hub_kwargs["revision"] = self.revision

        self.tokenizer = AutoTokenizer.from_pretrained(base_model_id, **hub_kwargs)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "left"

        load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16, **hub_kwargs}
        if attn_implementation:
            load_kwargs["attn_implementation"] = attn_implementation
        base = AutoModelForImageTextToText.from_pretrained(base_model_id, **load_kwargs).to(device)
        if getattr(base, "generation_config", None) is not None:
            base.generation_config.max_length = None
        base.eval()

        self.has_adapter = False
        if adapter_path:
            self.model = PeftModel.from_pretrained(base, adapter_path)
            self.model.eval()
            self.has_adapter = True
        else:
            self.model = base

    def render_prompt(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> str:
        norm = normalize_messages_for_mistral3(messages)
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if tools:
            kwargs["tools"] = tools
        return self.tokenizer.apply_chat_template(norm, **kwargs)

    def generate_batch(
        self,
        conversations: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]],
        *,
        use_adapter: bool = True,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        seed: int = 42,
        batch_size: int = 16,
    ) -> list[dict[str, Any]]:
        """Generate assistant responses for a batch of `(messages, tools)` pairs."""
        import torch

        prompts = [self.render_prompt(msgs, tools) for msgs, tools in conversations]
        results: list[dict[str, Any]] = [None] * len(prompts)  # type: ignore[list-item]

        ctx = (
            self.model.disable_adapter()
            if (self.has_adapter and not use_adapter)
            else nullcontext()
        )
        do_sample = temperature > 0.0

        # For greedy decoding with multiple chunks, sort by prompt char length so short prompts
        # don't pay padding/KV cost of the longest multi-turn prompts, then restore original order.
        if not do_sample and len(prompts) > batch_size:
            order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        else:
            order = list(range(len(prompts)))

        with torch.inference_mode(), ctx:
            for start in range(0, len(order), batch_size):
                idx_chunk = order[start : start + batch_size]
                chunk = [prompts[i] for i in idx_chunk]
                enc = self.tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to(self.device)
                input_len = enc["input_ids"].shape[1]

                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": do_sample,
                    "pad_token_id": self.tokenizer.pad_token_id,
                    "eos_token_id": self.tokenizer.eos_token_id,
                }
                if do_sample:
                    torch.manual_seed(seed + start)
                    gen_kwargs["temperature"] = temperature
                    gen_kwargs["top_p"] = 0.95

                out_ids = self.model.generate(**enc, **gen_kwargs)
                for row_idx, orig_idx in enumerate(idx_chunk):
                    gen_tokens = out_ids[row_idx, input_len:]
                    raw_text = self.tokenizer.decode(gen_tokens, skip_special_tokens=False)
                    parsed = parse_mistral3_output(raw_text)
                    parsed["raw_text"] = raw_text
                    parsed["prompt_tokens"] = int(enc["attention_mask"][row_idx].sum().item())
                    parsed["completion_tokens"] = int((gen_tokens != self.tokenizer.pad_token_id).sum().item())
                    results[orig_idx] = parsed

        return results
