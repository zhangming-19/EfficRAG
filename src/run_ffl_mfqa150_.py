import json
import math
import re
import string
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/Llama-2-7b-chat-hf"
DATA = ROOT / "data/processed/multifieldqa_en.json"
OUT = ROOT / "results/ffl_mfqa150_v3_promptalign"
OUT.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 256
RHO = 4
MAX_NEW_TOKENS = 256
INPUT_BUDGET = 3840

PAPER_PROMPT = (
    "Please answer the QUESTION according to the given ARTICLE. "
    "\n\n***ARTICLE***\n{}"
    "\n\n***QUESTION***\n{}"
    "\n\nYou MUST answer the QUESTION directly and MUST NOT give any extra content. "
    "\n\nAnswer:"
)

def prefix(context):
    return PAPER_PROMPT.format(context, "<QUESTION>").split("<QUESTION>")[0]

def generation_prompt(context, question):
    return PAPER_PROMPT.format(context, question)

def chat_ids(content):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
    )

def normalize(text):
    text = text.lower()
    text = "".join(c for c in text if c not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())

def f1(prediction, references):
    pred = normalize(prediction).split()
    scores = []
    for reference in references:
        gold = normalize(reference).split()
        common = sum((Counter(pred) & Counter(gold)).values())
        if common == 0:
            scores.append(0.0)
        else:
            precision = common / len(pred)
            recall = common / len(gold)
            scores.append(2 * precision * recall / (precision + recall))
    return max(scores)

tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    dtype=torch.float16,
    device_map={"": 0},
    local_files_only=True,
    use_safetensors=True,
)
model.eval()

# 明确设置贪心生成，清除默认采样参数。
model.generation_config.do_sample = False
model.generation_config.temperature = 1.0
model.generation_config.top_p = 1.0
model.generation_config.top_k = 50

@torch.inference_mode()
def score_chunk(text, question):
    # 参考旧代码：先构造完整 user 消息，再追加问题 token；
    # 只累加问题 token 的条件对数概率。
    context_prompt = prefix(text)
    prefix_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": context_prompt}],
        tokenize=True,
        add_generation_prompt=False,
    )
    question_ids = tokenizer.encode(question, add_special_tokens=False)
    assert question_ids, "问题 token 为空"

    ids = torch.tensor(
        [prefix_ids + question_ids], device="cuda:0"
    )
    output = model(ids, use_cache=False)
    start = len(prefix_ids) - 1
    logits = output.logits[0, start:start + len(question_ids)].float()
    targets = torch.tensor(question_ids, device="cuda:0")
    log_probs = torch.log_softmax(logits, dim=-1)
    value = log_probs.gather(1, targets[:, None]).sum().item()
    assert math.isfinite(value), "FFL 分数出现非有限值"
    return value

rows = json.loads(DATA.read_text(encoding="utf-8"))
records = []

with (OUT / "predictions.jsonl").open("w", encoding="utf-8") as output:
    for row in rows:
        article_ids = tokenizer.encode(
            row["article"], add_special_tokens=False
        )
        assert article_ids, "上下文为空"

        chunks = []
        for start in range(0, len(article_ids), CHUNK_SIZE):
            ids = article_ids[start:start + CHUNK_SIZE]
            text = tokenizer.decode(ids, skip_special_tokens=True)
            chunks.append({
                "chunk_id": len(chunks),
                "text": text,
                "token_count": len(ids),
            })

        for chunk in chunks:
            chunk["ffl_logprob"] = score_chunk(
                chunk["text"], row["question"]
            )

        n = len(chunks)
        k = min(n, max(1, math.ceil(math.log(n) / math.log(RHO))))
        ranked = sorted(
            chunks, key=lambda c: c["ffl_logprob"], reverse=True
        )

        selected = []
        for candidate in ranked[:k]:
            trial = sorted(
                selected + [candidate], key=lambda c: c["chunk_id"]
            )
            context = " ".join(c["text"] for c in trial)
            prompt = generation_prompt(context, row["question"])
            if len(chat_ids(prompt)) <= INPUT_BUDGET:
                selected = trial

        assert selected, "输入预算不足，未保留任何片段"
        context = " ".join(c["text"] for c in selected)
        prompt = generation_prompt(context, row["question"])
        input_ids = torch.tensor(
            [chat_ids(prompt)], device="cuda:0"
        )
        inputs = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
        }
        input_length = inputs["input_ids"].shape[1]
        assert input_length + MAX_NEW_TOKENS <= model.config.max_position_embeddings

        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        prediction = tokenizer.decode(
            generated[0, input_length:], skip_special_tokens=True
        ).strip()
        score = f1(prediction, row["answer"])

        record = {
            "sample_id": row["sample_id"],
            "question": row["question"],
            "answers": row["answer"],
            "prediction": prediction,
            "generated_tokens": int(generated.shape[1] - input_length),
            "ended_with_eos": bool(
                generated[0, -1].item() == tokenizer.eos_token_id
            ),
            "f1": score,
            "original_context_tokens": len(article_ids),
            "compressed_context_tokens": len(
                tokenizer.encode(context, add_special_tokens=False)
            ),
            "input_tokens": input_length,
            "num_chunks": n,
            "requested_k": k,
            "selected_chunk_ids": [c["chunk_id"] for c in selected],
            "chunk_scores": chunks,
        }
        output.write(json.dumps(record, ensure_ascii=False) + "\n")
        output.flush()
        records.append(record)

        print(
            f'{row["sample_id"]} | chunks={n} | kept={len(selected)} '
            f'| F1={score * 100:.2f} | {prediction}',
            flush=True,
        )

summary = {
    "purpose": "paper_prompt_alignment_with_fixed_generation_settings",
    "method": "FFL",
    "scoring_template_version": "v3_paper_prompt_chat_template",
    "model": str(MODEL),
    "chunk_size": CHUNK_SIZE,
    "rho": RHO,
    "order": "original",
    "max_new_tokens": MAX_NEW_TOKENS,
    "input_budget": INPUT_BUDGET,
    "prompt_template": PAPER_PROMPT,
    "num_samples": len(records),
    "empty_predictions": sum(not r["prediction"] for r in records),
    "mean_f1_percent": 100 * sum(r["f1"] for r in records) / len(records),
}
(OUT / "summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print("\nSummary:", json.dumps(summary, ensure_ascii=False, indent=2))
