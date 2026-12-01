#!/usr/bin/env python3
"""Frozen Phase 3 prompt encoding & tokenization alignment test suite for DeepSeek V4.1 Flash 1017.

Run inside the pinned vLLM container (0 GPU) so both /models/dsv41flash/encoding/encoding.py
and vllm.tokenizers.get_tokenizer(..., tokenizer_mode='deepseek_v41') are tested against
local tokenizer.json and the 1017-main / base Jinja templates.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from jinja2 import Environment
from transformers import AutoTokenizer

sys.path.insert(0, "/models/dsv41flash/encoding")
import encoding as ref_enc  # noqa: E402
from vllm.tokenizers import get_tokenizer  # noqa: E402

MODEL_DIR = "/models/dsv41flash"
JINJA_1017 = Path("/audit/1017_08c8657f_chat_template.jinja")
JINJA_BASE = Path("/audit/base_314113f8_chat_template.jinja")
OUT_PATH = Path("/audit/encoding_test_results.json")


def render_jinja(template_path: Path, messages: list[dict], **kwargs) -> str:
    env = Environment()
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    tmpl = env.from_string(template_path.read_text(encoding="utf-8"))
    return tmpl.render(
        messages=messages,
        add_generation_prompt=True,
        bos_token="<｜begin▁of▁sentence｜>",
        eos_token="<｜end▁of▁sentence｜>",
        **kwargs,
    )


def main() -> None:
    vllm_tok = get_tokenizer(MODEL_DIR, tokenizer_mode="deepseek_v41", trust_remote_code=True)
    hf_tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)

    long_text = ("DeepSeek V4.1 sparse MLA verification segment. " * 1200).strip()
    tool_schema = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file slice",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}},
                    "required": ["path"],
                },
            },
        }
    ]

    cases = [
        {
            "id": "single_turn_thinking_default",
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "thinking_mode": "thinking",
            "vllm_kwargs": {},
            "jinja_kwargs": {},
        },
        {
            "id": "single_turn_chat_mode",
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "thinking_mode": "chat",
            "vllm_kwargs": {"enable_thinking": False},
            "jinja_kwargs": {"enable_thinking": False},
        },
        {
            "id": "multi_turn_drop_thinking",
            "messages": [
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "reasoning_content": "greeting", "content": "Hello!"},
                {"role": "user", "content": "Sum 3 and 5."},
            ],
            "thinking_mode": "thinking",
            "vllm_kwargs": {},
            "jinja_kwargs": {},
        },
        {
            "id": "reasoning_effort_max_100",
            "messages": [{"role": "user", "content": "Prove sqrt(2) is irrational."}],
            "thinking_mode": "thinking",
            "reasoning_effort": "max",
            "vllm_kwargs": {"reasoning_effort": "max"},
            "jinja_kwargs": {"reasoning_effort": "max"},
        },
        {
            "id": "tool_call_dsml",
            "messages": [
                {"role": "user", "content": "Check config.json"},
                {
                    "role": "assistant",
                    "reasoning_content": "Need to read config.",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path":"config.json","lines":10}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": '{"vocab_size": 129280}'},
            ],
            "tools": tool_schema,
            "thinking_mode": "thinking",
            "vllm_kwargs": {"tools": tool_schema},
            "jinja_kwargs": {"tools": tool_schema},
        },
        {
            "id": "long_context_16k",
            "messages": [{"role": "user", "content": long_text}],
            "thinking_mode": "thinking",
            "vllm_kwargs": {},
            "jinja_kwargs": {},
        },
        {
            "id": "agentx_gsm8k_style_chat",
            "messages": [
                {
                    "role": "user",
                    "content": "Question: Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?\nEnd your response with the answer on the last line, formatted as: #### [number]\nAnswer:",
                }
            ],
            "thinking_mode": "thinking",
            "vllm_kwargs": {},
            "jinja_kwargs": {},
        },
    ]

    results = []
    for c in cases:
        import copy

        ref_msgs = copy.deepcopy(c["messages"])
        if c.get("tools"):
            ref_msgs_with_tools = [{"role": "system", "content": "", "tools": c["tools"]}] + ref_msgs
        else:
            ref_msgs_with_tools = ref_msgs
        ref_str = ref_enc.encode_messages(
            ref_msgs_with_tools,
            thinking_mode=c["thinking_mode"],
            reasoning_effort=c.get("reasoning_effort"),
        )
        vllm_str = vllm_tok.apply_chat_template(
            copy.deepcopy(c["messages"]),
            tokenize=False,
            add_generation_prompt=True,
            **c["vllm_kwargs"],
        )
        jinja_msgs = copy.deepcopy(c["messages"])
        # Jinja chat_template requires tool_call function.arguments as a dict (OpenAI API sends JSON strings).
        for jm in jinja_msgs:
            for tc in jm.get("tool_calls") or []:
                fn = tc.get("function", {})
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"])
        jinja_1017_str = render_jinja(JINJA_1017, copy.deepcopy(jinja_msgs), **c["jinja_kwargs"])
        jinja_base_str = render_jinja(JINJA_BASE, copy.deepcopy(jinja_msgs), **c["jinja_kwargs"])

        ref_ids = hf_tok.encode(ref_str, add_special_tokens=False)
        vllm_ids = vllm_tok.apply_chat_template(
            copy.deepcopy(c["messages"]),
            tokenize=True,
            add_generation_prompt=True,
            **c["vllm_kwargs"],
        )
        j1017_ids = hf_tok.encode(jinja_1017_str, add_special_tokens=False)
        jbase_ids = hf_tok.encode(jinja_base_str, add_special_tokens=False)

        results.append({
            "id": c["id"],
            "ref_tokens": len(ref_ids),
            "vllm_tokens": len(vllm_ids),
            "jinja_1017_tokens": len(j1017_ids),
            "jinja_base_tokens": len(jbase_ids),
            "vllm_eq_ref_str": vllm_str == ref_str,
            "vllm_eq_ref_ids": vllm_ids == ref_ids,
            "vllm_eq_1017_jinja_ids": vllm_ids == j1017_ids,
            "vllm_eq_base_jinja_ids": vllm_ids == jbase_ids,
            "1017_eq_base_jinja_ids": j1017_ids == jbase_ids,
        })

    special = {
        "bos_token": vllm_tok.bos_token,
        "bos_token_id": vllm_tok.bos_token_id,
        "eos_token": vllm_tok.eos_token,
        "eos_token_id": vllm_tok.eos_token_id,
        "pad_token": vllm_tok.pad_token,
        "pad_token_id": vllm_tok.pad_token_id,
        "vocab_size": len(hf_tok),
        "hf_tok_has_chat_template": hf_tok.chat_template is not None,
    }
    payload = {"special_tokens": special, "cases": results}
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
