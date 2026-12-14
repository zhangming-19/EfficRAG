"""Frozen Llama-2 FFL contexts -> Qwen2.5 answers, with no rescoring or truncation."""
import argparse
import contextlib
import datetime
import fcntl
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import time

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/Qwen2.5-7B/ffl_transfer/mfqa150_v1"
VERSION = "llama2_ffl_frozen_context_to_qwen25_bf16_mfqa150_v1"
ORDERS = ("original", "ascending", "descending", "interleave")
RHOS = ("4", "2", "8", "Max")
GENERATION = dict(max_new_tokens=256, do_sample=False, num_beams=1, repetition_penalty=1.0)

def helpers():
    path = ROOT / "src/Qwen2.5-7B/no_context/run_full.py"
    assert path.is_file(), f"Missing tested No context helper: {path}"
    spec = importlib.util.spec_from_file_location("qwen_no_context_helpers", path)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    assert base.ROOT == ROOT
    return base, path

def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def source_path(length, rho, order):
    if rho == "4" and order == "original":
        name = "ffl_mfqa150_v3_promptalign" if length == 256 else "ffl_mfqa150_L512_v3_promptalign"
    else:
        version = "v4_budgetalign" if rho == "Max" else "v3_promptalign"
        name = f"ffl_mfqa150_L{length}_rho{rho}_{version}_{order}"
    return ROOT / "results" / name / "predictions.jsonl"

def folder(key):
    length, rho, order = key
    return OUT / f"L{length}_rho{rho}_{order}"

@contextlib.contextmanager
def length_lock(length):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/f"L{length}.lock").open("a") as stream:
        try: fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError(f"Another process owns L={length} in {OUT}")
        yield

def tokens(tok, prompt, ref):
    # Do not strip, split, rejoin, rerank, repack, or re-tokenize the source into chunks.
    text = prompt.format(ref["compressed_context"], ref["question"])
    messages = [dict(role="user", content=text)]
    ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text, ids, rendered

def restore_source_text(ref):
    if "chunk_scores" in ref and "selected_chunk_ids" in ref:
        chunks = ref["chunk_scores"]
        chosen = ref["selected_chunk_ids"]
        assert isinstance(chunks, list) and chunks, "Missing saved chunk texts"
        assert isinstance(chosen, list) and chosen and len(set(chosen)) == len(chosen), "Invalid saved selection"
        mapping = {}
        for chunk in chunks:
            chunk_id = chunk["chunk_id"]
            assert isinstance(chunk_id, int) and chunk_id not in mapping
            assert isinstance(chunk["text"], str)
            mapping[chunk_id] = chunk["text"]
        if "num_chunks" in ref: assert ref["num_chunks"] == len(chunks)
        assert all(isinstance(i, int) and i in mapping for i in chosen)
        # Saved selected IDs already encode final order. Do not sort them again.
        text = " ".join(mapping[i] for i in chosen)
        if "compressed_context" in ref:
            assert ref["compressed_context"] == text, "Saved context disagrees with saved chunks and order"
    else:
        text = ref.get("compressed_context")
    assert isinstance(text, str) and text.strip(), "Cannot restore a nonempty frozen source context"
    return text

def restore_source(ref, source_tok, prompt):
    text = restore_source_text(ref)
    context_count = len(source_tok.encode(text, add_special_tokens=False))
    ids = source_tok.apply_chat_template(
        [dict(role="user", content=prompt.format(text, ref["question"]))],
        tokenize=True, add_generation_prompt=True,
    )
    identity = ref.get("sample_id", "unknown")
    assert context_count == ref["compressed_context_tokens"], (
        f"Source context length mismatch for {identity}: restored={context_count}, saved={ref['compressed_context_tokens']}"
    )
    assert len(ids) == ref["input_tokens"], (
        f"Source full-input length mismatch for {identity}: restored={len(ids)}, saved={ref['input_tokens']}"
    )
    # Only the in-memory view is extended. Original Llama result files remain read-only.
    return dict(ref, compressed_context=text)

def prepare(args):
    from transformers import AutoTokenizer
    base, helper_path = helpers()
    setup, setup_path = base.setup_module()
    verified = setup.verify()
    prompt, metric, ffl_source_sha = setup.definitions()
    data = json.loads(base.DATA.read_text(encoding="utf-8"))
    assert len(data) == 150 and len({r["sample_id"] for r in data}) == 150
    tok = AutoTokenizer.from_pretrained(setup.MODEL_DIR, local_files_only=True)
    baseline_config_path = base.OUT / "config.json"
    baseline_config = json.loads(baseline_config_path.read_text())
    assert baseline_config["generation"] == GENERATION and baseline_config["dtype"] == "bfloat16"
    assert baseline_config["attention_implementation"] == "eager" and baseline_config["answer_prompt"] == prompt
    assert baseline_config["revision"] == setup.REVISION and baseline_config["data_sha256"] == base.digest(base.DATA)
    assert baseline_config["tested_setup_script_sha256"] == base.digest(setup_path)
    assert baseline_config["original_ffl_source_sha256"] == ffl_source_sha
    assert baseline_config["model_files_manifest_sha256"] == verified["identity"]["manifest_sha256"]
    current_runtime = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "tokenizers")}
    assert baseline_config["runtime"] == current_runtime, "Runtime differs from the tested No context baseline"
    baseline_rows = base.cached(data, tok, prompt, metric, baseline_config)
    assert len(baseline_rows) == 150, "Finish No context formal evaluation first"
    baseline_summary_path = base.OUT / "summary.json"
    baseline_summary = json.loads(baseline_summary_path.read_text())
    baseline_f1 = 100 * statistics.mean(r["f1"] for r in baseline_rows)
    assert baseline_summary["num_samples"] == 150 and abs(baseline_summary["mean_f1_percent"]-baseline_f1) < 1e-9
    model_config = json.loads((setup.MODEL_DIR/"config.json").read_text())
    maximum = model_config["max_position_embeddings"]
    source_model_dir = ROOT / "models/Llama-2-7b-chat-hf"
    assert source_model_dir.is_dir(), f"Missing source tokenizer: {source_model_dir}"
    source_tok = AutoTokenizer.from_pretrained(source_model_dir, local_files_only=True)
    source_tok_provenance = dict(path=str(source_model_dir), config_sha256=base.digest(source_model_dir/"config.json"),
        tokenizer_files={p.name:base.digest(p) for p in sorted(source_model_dir.iterdir()) if p.is_file()
            and (p.name.startswith("tokenizer") or p.name == "special_tokens_map.json")})
    refs, configs = {}, {}
    for rho in RHOS:
        for length in (256, 512):
            for order in ORDERS:
                if args.length and args.length != length: continue
                if args.rho and args.rho != rho: continue
                if args.order and args.order != order: continue
                key = length, rho, order
                path = source_path(*key)
                assert path.is_file(), f"Missing frozen Llama source result: {path}"
                source = load(path)
                assert len(source) == 150
                source = [restore_source(ref, source_tok, prompt) for ref in source]
                for row, ref in zip(data, source):
                    assert row["sample_id"] == ref["sample_id"] and row["question"] == ref["question"]
                    assert row["answer"] == ref["answers"]
                    assert isinstance(ref["compressed_context"], str) and ref["compressed_context"].strip()
                    assert ref["compressed_context_tokens"] > 0 and ref["input_tokens"] > 0
                    _, ids, _ = tokens(tok, prompt, ref)
                    assert len(ids)+256 <= maximum, f"Qwen context overflow: {key} {row['sample_id']}; do not silently truncate"
                config = dict(version=VERSION, method="FFL: Llama-2 -> Qwen", dataset="multifieldqa_en",
                    purpose="pilot" if args.pilot else "formal_cross_family_transfer", expected_samples=args.limit,
                    chunk_size=length, rho_reference=rho, order=order,
                    source_model="Llama-2-7B-Chat", target_model=setup.REPO, target_revision=setup.REVISION,
                    source_predictions=str(path), source_predictions_sha256=base.digest(path),
                    source_context_restore=dict(policy='single_space_join_saved_chunk_texts_in_saved_selected_id_order_verified_with_source_tokenizer_v1', source_tokenizer=source_tok_provenance),
                    transfer_policy="exact_frozen_source_context_text_and_order_no_target_rescoring",
                    budget_policy="frozen_source_selection_target_tokens_measured_no_extra_context",
                    target_input_limit=maximum, generation=GENERATION, dtype="bfloat16", attention_implementation="eager",
                    eos_token_ids=baseline_config["eos_token_ids"], pad_token_id=baseline_config["pad_token_id"],
                    answer_prompt=prompt, data_sha256=base.digest(base.DATA), original_ffl_source_sha256=ffl_source_sha,
                    no_context_config_sha256=base.digest(baseline_config_path),
                    no_context_predictions_sha256=base.digest(base.OUT/"predictions.jsonl"),
                    no_context_mean_f1_percent=baseline_f1, helpers_sha256=base.digest(helper_path),
                    tested_setup_script_sha256=base.digest(setup_path), runtime=current_runtime,
                    model_files_manifest_sha256=verified["identity"]["manifest_sha256"])
                config_path = folder(key)/"config.json"
                if config_path.exists():
                    previous = json.loads(config_path.read_text())
                    changed = [name for name in set(previous)|set(config) if previous.get(name) != config.get(name)]
                    assert not changed, f"Config mismatch in {changed}: {config_path}; preserve results"
                else: base.save(config_path, config)
                refs[key], configs[key] = source[:args.limit], config
                print(f"SOURCE OK L={length} rho={rho} {order} | frozen=150 | source_token_lengths_checked=150 | evaluating={args.limit}", flush=True)
    return base, setup, tok, prompt, metric, refs, configs, baseline_rows

def validate(record, ref, tok, prompt, metric, config, no_context):
    assert record["version"] == VERSION
    for name in ("sample_id", "question", "answers", "compressed_context"):
        assert record[name] == ref[name], f"Changed frozen source field: {name}"
    assert record["source_context_tokens"] == ref["compressed_context_tokens"]
    assert record["source_input_tokens"] == ref["input_tokens"]
    text, ids, rendered = tokens(tok, prompt, ref)
    assert record["user_prompt"] == text and record["rendered_chat"] == rendered
    assert record["input_tokens"] == len(ids) and len(ids)+256 <= config["target_input_limit"]
    assert record["target_context_tokens"] == len(tok.encode(ref["compressed_context"], add_special_tokens=False))
    generated = record["generated_token_ids"]
    assert generated and all(isinstance(i,int) for i in generated) and record["generated_tokens"] == len(generated) <= 256
    assert record["prediction"] == tok.decode(generated, skip_special_tokens=True).strip()
    assert record["ended_with_eos"] == (generated[-1] in config["eos_token_ids"])
    assert record["hit_generation_limit"] == (len(generated)>=256 and not record["ended_with_eos"])
    score = metric(record["prediction"], ref["answers"])
    assert math.isfinite(score) and 0 <= score <= 1 and abs(score-record["f1"]) < 1e-12
    assert record["no_context_f1"] == no_context["f1"] and no_context["sample_id"] == ref["sample_id"]
    assert math.isfinite(record["generation_seconds"]) and record["generation_seconds"] >= 0

def cached(base, key, refs, tok, prompt, metric, config, baseline):
    path = folder(key)/"predictions.jsonl"
    records = load(path) if path.exists() else []
    assert len(records) <= len(refs)
    for record, ref, no_context in zip(records, refs, baseline):
        validate(record, ref, tok, prompt, metric, config, no_context)
    return records

def summary(base, key, records, config, newly_generated):
    assert len(records) == config["expected_samples"]
    length, rho, order = key
    value = dict(method=config["method"], source_model=config["source_model"], target_model=config["target_model"],
        num_samples=len(records), chunk_size=length, rho_reference=rho, order=order,
        mean_f1_percent=100*statistics.mean(r["f1"] for r in records),
        no_context_mean_f1_percent=100*statistics.mean(r["no_context_f1"] for r in records),
        empty_predictions=sum(not r["prediction"] for r in records),
        hit_generation_limit=sum(r["hit_generation_limit"] for r in records), frozen_context_mismatches=0,
        mean_target_context_tokens=statistics.mean(r["target_context_tokens"] for r in records),
        mean_target_input_tokens=statistics.mean(r["input_tokens"] for r in records),
        mean_source_context_tokens=statistics.mean(r["source_context_tokens"] for r in records),
        newly_generated_predictions=newly_generated, reused_predictions=len(records)-newly_generated,
        dtype="bfloat16", generation=GENERATION)
    value["delta_vs_no_context_f1_points"] = value["mean_f1_percent"]-value["no_context_mean_f1_percent"]
    base.save(folder(key)/"summary.json", value)
    print("GENERATION SUMMARY:", json.dumps(value, ensure_ascii=False), flush=True)
    return value

def run(base, setup, tok, prompt, metric, refs, configs, baseline):
    import torch
    from transformers import AutoModelForCausalLM, GenerationConfig
    model = None
    for key, values in refs.items():
        config = configs[key]
        records = cached(base, key, values, tok, prompt, metric, config, baseline)
        before = len(records)
        print(f"RESUME {key}: {before}/{len(values)}", flush=True)
        for pos in range(before, len(values)):
            ref = values[pos]
            text, ids, rendered = tokens(tok, prompt, ref)
            if model is None:
                assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                free, _ = torch.cuda.mem_get_info(0)
                assert free >= 20*2**30, f"Selected GPU has only {free/2**30:.2f} GiB free; select an available GPU"
                model = AutoModelForCausalLM.from_pretrained(setup.MODEL_DIR, local_files_only=True,
                    dtype=torch.bfloat16, device_map={"":0}, use_safetensors=True, attn_implementation="eager")
                model.eval()
                print(f"MODEL: device={next(model.parameters()).device}; dtype={next(model.parameters()).dtype}", flush=True)
            x = torch.tensor([ids], device=next(model.parameters()).device)
            if pos == before:
                with torch.inference_mode():
                    out = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
                    finite = bool(torch.isfinite(out.logits[0,-1].float()).all().item())
                base.save(folder(key)/"load_check.json", dict(finite_logits=finite, sample_id=ref["sample_id"], dtype="bfloat16"))
                assert finite, "Non-finite logits; preserve load_check.json"
                del out
            gc = GenerationConfig(**GENERATION, eos_token_id=config["eos_token_ids"],
                pad_token_id=config["pad_token_id"], bos_token_id=tok.bos_token_id, use_cache=True)
            torch.cuda.synchronize(); started = time.perf_counter()
            try:
                with torch.inference_mode():
                    y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=gc)
                torch.cuda.synchronize()
            except Exception as error:
                base.save(folder(key)/"generation_failure.json", dict(sample_id=ref["sample_id"],
                    input_tokens=len(ids), error_type=type(error).__name__, error=str(error)))
                raise
            seconds = time.perf_counter()-started
            generated = y[0,len(ids):].tolist()
            assert generated
            prediction = tok.decode(generated, skip_special_tokens=True).strip()
            eos = generated[-1] in config["eos_token_ids"]
            record = dict(version=VERSION, sample_id=ref["sample_id"], question=ref["question"], answers=ref["answers"],
                compressed_context=ref["compressed_context"], source_context_tokens=ref["compressed_context_tokens"],
                source_input_tokens=ref["input_tokens"], target_context_tokens=len(tok.encode(ref["compressed_context"], add_special_tokens=False)),
                user_prompt=text, rendered_chat=rendered, input_tokens=len(ids), generated_token_ids=generated,
                generated_tokens=len(generated), prediction=prediction, ended_with_eos=eos,
                hit_generation_limit=len(generated)>=256 and not eos, generation_seconds=seconds,
                f1=metric(prediction, ref["answers"]), no_context_f1=baseline[pos]["f1"])
            validate(record, ref, tok, prompt, metric, config, baseline[pos])
            base.atomic_text(folder(key)/"predictions.jsonl", "".join(json.dumps(r, ensure_ascii=False, allow_nan=False)+"\n" for r in records+[record]))
            records.append(record)
            print(f"TRANSFER L={key[0]} rho={key[1]} {key[2]} sample={pos} F1={record['f1']*100:.4f}", flush=True)
        assert base.digest(Path(config["source_predictions"])) == config["source_predictions_sha256"], "Source changed during run"
        summary(base, key, records, config, len(records)-before)

def aggregate(base, args, tok, prompt, metric, refs, configs, baseline):
    results = []
    for rho in RHOS:
        if args.rho and args.rho != rho: continue
        values = []
        for length in (256,512):
            for order in ORDERS:
                key = length, rho, order
                records = cached(base, key, refs[key], tok, prompt, metric, configs[key], baseline)
                assert len(records) == 150, f"Incomplete: {key} ({len(records)}/150)"
                value = dict(mean_f1_percent=100*statistics.mean(r["f1"] for r in records),
                    empty=sum(not r["prediction"] for r in records), hit=sum(r["hit_generation_limit"] for r in records))
                values.append(value)
                print(f"FFL Llama->Qwen | rho={rho} | L={length} | {order} | F1={value['mean_f1_percent']:.4f}", flush=True)
        result = dict(rho=rho, configs=8, num_samples_per_config=150,
            mean_f1_percent=statistics.mean(v["mean_f1_percent"] for v in values),
            population_std_f1_percent=statistics.pstdev(v["mean_f1_percent"] for v in values),
            empty=sum(v["empty"] for v in values), hit_limit=sum(v["hit"] for v in values),
            no_context_mean_f1_percent=configs[(256,rho,"original")]["no_context_mean_f1_percent"])
        result["delta_vs_no_context_f1_points"] = result["mean_f1_percent"]-result["no_context_mean_f1_percent"]
        results.append(result)
        print(f"FFL Llama->Qwen rho={rho}: {result['mean_f1_percent']:.4f} ± {result['population_std_f1_percent']:.4f} "
            f"| configs=8 | empty={result['empty']} | hit limit={result['hit_limit']}", flush=True)
    base.save(OUT/(f"aggregate_rho{args.rho}.json" if args.rho else "aggregate_all.json"), results)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check","run","summarize"))
    parser.add_argument("--length", type=int, choices=(256,512))
    parser.add_argument("--rho", choices=RHOS)
    parser.add_argument("--order", choices=ORDERS)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--limit", type=int, default=150)
    args = parser.parse_args()
    global OUT
    if args.pilot: OUT = ROOT / "results/Qwen2.5-7B/ffl_transfer/pilot_v1"
    assert (args.pilot and args.limit == 3) or (not args.pilot and args.limit == 150)
    if args.mode == "summarize": assert not args.pilot and not args.length and not args.order
    else: assert args.length, "Each process must own one length"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    scope = contextlib.nullcontext() if args.mode == "summarize" else length_lock(args.length)
    with scope:
        base, setup, tok, prompt, metric, refs, configs, baseline = prepare(args)
        if args.mode == "run": run(base, setup, tok, prompt, metric, refs, configs, baseline)
        elif args.mode == "summarize": aggregate(base, args, tok, prompt, metric, refs, configs, baseline)
        else:
            counts = [len(cached(base,key,values,tok,prompt,metric,configs[key],baseline)) for key,values in refs.items()]
            print(f"TRANSFER PREFLIGHT PASSED: configurations={len(refs)} cached_predictions={sum(counts)}", flush=True)

if __name__ == "__main__": main()
