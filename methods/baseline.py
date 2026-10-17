"""Single-agent baseline (repro patch). Same prompt as prompts.build_agent_messages_single_agent,
scored exactly like the TextMAS judger."""
import argparse
import re
import time
from typing import Dict, List

from models import ModelWrapper
from prompts import build_agent_messages_single_agent
from utils import (
    extract_answer_with_meta,
    extract_markdown_python_block,
    get_stop_regexes,
    normalize_answer,
    run_with_timeout,
)


class BaselineMethod:
    def __init__(self, model: ModelWrapper, *, max_new_tokens: int = 2048, temperature: float = 0.6,
                 top_p: float = 0.95, generate_bs: int = 1, use_vllm: bool = False,
                 args: argparse.Namespace = None) -> None:
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.generate_bs = max(1, generate_bs)
        self.use_vllm = use_vllm
        self.args = args
        self.task = args.task
        self.method_name = "baseline"
        self.total_infer_time_sec = 0.0
        self.total_infer_batches = 0
        self.total_infer_items = 0

    def run_batch(self, items: List[Dict]) -> List[Dict]:
        infer_start = time.time()
        if len(items) > self.generate_bs:
            raise ValueError("Batch size exceeds configured generate_bs")
        wrapper = self.model
        stop_regexes = get_stop_regexes(self.task)
        batch_messages = [build_agent_messages_single_agent(item["question"], args=self.args) for item in items]
        prompts, input_ids, attention_mask, tokens_batch = wrapper.prepare_chat_batch(batch_messages, add_generation_prompt=True)
        meta = None
        if getattr(wrapper, "use_vllm", False):
            texts = wrapper.vllm_generate_text_batch(prompts, max_new_tokens=self.max_new_tokens,
                                                     temperature=self.temperature, top_p=self.top_p)
        elif stop_regexes:
            texts, _, meta = wrapper.generate_text_batch(input_ids, attention_mask, max_new_tokens=self.max_new_tokens,
                                                         temperature=self.temperature, top_p=self.top_p,
                                                         stop_regexes=stop_regexes, return_metadata=True)
        else:
            texts, _ = wrapper.generate_text_batch(input_ids, attention_mask, max_new_tokens=self.max_new_tokens,
                                                   temperature=self.temperature, top_p=self.top_p)
        infer_end = time.time()

        results: List[Dict] = []
        for idx, item in enumerate(items):
            final_text = texts[idx].strip()
            error_msg = None
            extraction_meta = {"extraction_source": None, "extracted_span": None}
            if self.task in ["mbppplus", "humanevalplus"]:
                pred = extract_markdown_python_block(final_text)
                gold = item.get("gold", "")
                if pred is None:
                    ok, error_msg = False, "python error: No python code block found"
                else:
                    ok, error_msg = run_with_timeout(pred + "\n" + gold, timeout=10)
            else:
                pred_raw, extraction_meta = extract_answer_with_meta(final_text, self.task)
                pred = normalize_answer(pred_raw)
                gold = str(item.get("gold", "")).strip()
                if self.task in ["aime2024", "aime2025"]:
                    try:
                        pred_val = float(pred) if pred is not None else None
                        pred_int = int(pred_val) if pred_val is not None else None
                        ok = pred_int is not None and abs(pred_val - pred_int) < 1e-6 and pred_int == int(gold)
                    except (ValueError, TypeError):
                        ok = False
                        error_msg = f"Value error in parsing answer. Pred: {pred}, Gold: {gold}"
                else:
                    ok = (pred == gold) if (pred and gold) else False

            stop_reason = stop_span = generated_tokens = None
            if meta:
                stop_reason = meta["stop_reasons"][idx]
                stop_span = meta["stop_spans"][idx]
                generated_tokens = meta["generated_tokens"][idx]
            elif stop_regexes:
                stop_reason = "unknown"
                for pattern in stop_regexes:
                    m = re.search(pattern, final_text, re.MULTILINE)
                    if m:
                        stop_reason, stop_span = "stop_pattern", m.group(0)
                        break

            mask = attention_mask[idx].bool()
            results.append({
                "question": item["question"], "gold": gold, "solution": item.get("solution", ""), "context": "",
                "prediction": pred, "raw_prediction": final_text,
                "extraction_source": extraction_meta.get("extraction_source"),
                "extracted_span": extraction_meta.get("extracted_span"),
                "stop_reason": stop_reason, "stop_span": stop_span, "generated_tokens": generated_tokens,
                "agents": [{"name": "Single", "role": "judger", "model_name": wrapper.model_name,
                            "input": prompts[idx], "input_ids": input_ids[idx][mask].to("cpu").tolist(),
                            "input_tokens": tokens_batch[idx], "output": final_text}],
                "correct": ok, "error": error_msg,
            })

        infer_total = infer_end - infer_start
        self.total_infer_time_sec += infer_total
        self.total_infer_batches += 1
        self.total_infer_items += len(items)
        print(f"[baseline] batch_infer_time_sec={infer_total:.4f} per_item_sec={infer_total / max(1, len(items)):.4f} "
              f"batch_size={len(items)} total_infer_time_sec={self.total_infer_time_sec:.4f} "
              f"avg_per_item_sec={self.total_infer_time_sec / max(1, self.total_infer_items):.4f}")
        return results

    def run_item(self, item: Dict) -> Dict:
        return self.run_batch([item])[0]
