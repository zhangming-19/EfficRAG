#!/usr/bin/env python3
"""Freeze an independently partitioned distillation cohort; stdlib only, no inference."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile
import unicodedata

VERSION = 'hotpot300_val50_mfqa150_seed0_v1'
RAW_SHA = '4e9ecb5c8d3b719f624d66b60f8d56bf227f03914f5f0753d6fa1b359d7104ea'
MFQA_SHA = '7491eef55e4aab8ed0e851f8c3569bd10752fb3f2f13082501f3f1fdd7e43f72'
WINDOW = 18

def check(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def jbytes(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()

def lines(rows):
    return ''.join(json.dumps(x, ensure_ascii=False, sort_keys=True) + '\n' for x in rows).encode()

def words(text):
    return re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold())

def norm(text):
    return ' '.join(words(text))

def signatures(text):
    tokens = words(text)
    # All contiguous 18-token windows, no stride or approximate similarity threshold.
    for i in range(max(0, len(tokens) - WINDOW + 1)):
        yield hashlib.blake2b(' '.join(tokens[i:i+WINDOW]).encode(), digest_size=16).digest()

def answer_list(row):
    value = row.get('answers', row.get('answer'))
    if isinstance(value, str):
        value = [value]
    check(isinstance(value, list) and value and all(isinstance(a, str) and a.strip() for a in value),
          'Missing/invalid stored reference answers')
    return value

def contexts(row):
    result = row.get('context')
    check(isinstance(result, list) and result, 'HotpotQA context must be a nonempty list')
    out = []
    for item in result:
        check(isinstance(item, list) and len(item) == 2, 'Invalid HotpotQA context entry')
        title, sentences = item
        check(isinstance(title, str) and title.strip(), 'Empty document title')
        check(isinstance(sentences, list) and sentences and all(isinstance(s, str) for s in sentences),
              'Invalid document sentences')
        text = ''.join(sentences)
        check(text.strip(), 'Empty document body')
        out.append((title, text))
    return out

def article_titles(row):
    article = row.get('article', row.get('context'))
    check(isinstance(article, str) and article.strip(), 'Held-out article must be nonempty text')
    return {norm(t) for t in re.findall(r'(?:^|\n)Passage\s+\d+\s*:\s*\n([^\n]+)', article)
            if norm(t)}

def audit_mfqa_test(rows):
    groups = defaultdict(list)
    identifiers = []
    for row in rows:
        identifier = row.get('sample_id')
        check(isinstance(identifier, (str, int)) and not isinstance(identifier, bool)
              and str(identifier).strip(), 'Invalid MFQA test sample_id')
        identifiers.append(identifier)
        question = row.get('question')
        check(isinstance(question, str) and norm(question), 'Empty/invalid MFQA test question')
        article = row.get('article')
        check(isinstance(article, str) and article.strip(), 'Empty/invalid MFQA test article')
        answer_list(row)
        groups[norm(question)].append(row)
    check(len(set(identifiers)) == len(rows), 'MFQA test sample IDs are not unique')
    duplicates = []
    for question, items in sorted(groups.items()):
        if len(items) > 1:
            content_keys = {(r['question'], r['article'], tuple(answer_list(r))) for r in items}
            duplicates.append({'normalized_question': question,
                               'sample_ids': [r['sample_id'] for r in items],
                               'source_ids': [r.get('source_id') for r in items],
                               'same_question_article_and_answers': len(content_keys) == 1,
                               'action': 'preserve_every_original_test_record'})
    return {'records': len(rows), 'unique_sample_ids': len(set(identifiers)),
            'unique_normalized_questions': len(groups), 'repeated_question_groups': duplicates,
            'test_deduplication_applied': False}

def build(raw, hotpot_a, hotpot_b, mfqa, train_n=300, val_n=50, seed=0):
    check(len(hotpot_a) == len(hotpot_b), 'The two existing HotpotQA test files differ in size')
    check(len({norm(r['question']) for r in hotpot_a}) == len(hotpot_a),
          'Existing HotpotQA test questions are not unique')
    mfqa_audit = audit_mfqa_test(mfqa)
    by_question = defaultdict(list)
    ids = set()
    for row in raw:
        check(isinstance(row.get('_id'), str) and row['_id'] not in ids, 'Invalid/duplicate raw _id')
        ids.add(row['_id'])
        check(isinstance(row.get('question'), str) and norm(row['question']), 'Invalid raw question')
        by_question[norm(row['question'])].append(row)
    protected_ids, protected_titles, aligned = set(), set(), []
    for a, b in zip(hotpot_a, hotpot_b):
        q = norm(a['question'])
        check(q == norm(b['question']), 'Existing HotpotQA test files are not question-aligned')
        check({norm(x) for x in answer_list(a)} == {norm(x) for x in answer_list(b)},
              'Existing HotpotQA test reference answers differ')
        matches = by_question[q]
        check(len(matches) == 1, f'Nonunique/missing official match for test question: {q[:100]}')
        original = matches[0]
        check(norm(original['answer']) in {norm(x) for x in answer_list(a)},
              f'Official answer mismatch: {original["_id"]}')
        protected_ids.add(original['_id'])
        protected_titles.update(norm(t) for t, _ in contexts(original))
        protected_titles.update(article_titles(a))
        protected_titles.update(article_titles(b))
        aligned.append({'existing_sample_id': a.get('sample_id'), 'official_id': original['_id'],
                        'question': a['question']})
    protected_questions = {norm(r['question']) for r in hotpot_a + mfqa}
    protected_text = set()
    print('Building held-out text-overlap index (CPU only)...', flush=True)
    for row in hotpot_a + mfqa:
        text = row.get('article', row.get('context'))
        check(isinstance(text, str) and text.strip(), 'Invalid held-out article')
        protected_text.update(signatures(text))
    # Cache lexical screening on passage bodies; answers/F1/FFL do not enter selection.
    excluded, eligible, title_cache, body_cache = [], [], {}, {}
    for pos, row in enumerate(raw):
        q = norm(row['question'])
        reason = None
        if row['_id'] in protected_ids or q in protected_questions:
            reason = 'heldout_question_or_official_id'
        elif len(by_question[q]) != 1:
            reason = 'duplicate_question_in_raw_pool'
        else:
            try:
                docs = contexts(row)
            except ValueError:
                reason = 'invalid_or_empty_document'
                docs = []
            titles = {norm(t) for t, _ in docs}
            if reason is None and titles & protected_titles:
                reason = 'document_title_overlap_with_existing_hotpot_test'
            if reason is None:
                overlap = False
                for _, text in docs:
                    key = hashlib.sha256(text.encode()).hexdigest()
                    if key not in body_cache:
                        body_cache[key] = any(s in protected_text for s in signatures(text))
                    if body_cache[key]:
                        overlap = True
                        break
                if overlap:
                    reason = 'shared_18token_body_span_with_heldout_articles'
            if reason is None:
                answer_list(row)
                eligible.append(row)
                title_cache[row['_id']] = titles
        if reason:
            excluded.append({'official_id': row['_id'], 'reason': reason})
        if (pos + 1) % 1000 == 0:
            print(f'Screened {pos+1}/{len(raw)} raw questions', flush=True)
    check(len(eligible) >= train_n + val_n,
          f'Insufficient eligible examples after exclusions: {len(eligible)}; no relaxation applied')
    # Fixed order independent of raw array ordering and all new model outcomes.
    eligible.sort(key=lambda r: r['_id'])
    random.Random(seed).shuffle(eligible)
    train = eligible[:train_n]
    train_titles = set().union(*(title_cache[r['_id']] for r in train))
    train_questions = {norm(r['question']) for r in train}
    train_text = set()
    for row in train:
        for _, text in contexts(row):
            train_text.update(signatures(text))
    val, val_skips = [], []
    for row in eligible[train_n:]:
        reason = None
        if title_cache[row['_id']] & train_titles:
            reason = 'document_title_overlap_with_train'
        elif any(s in train_text for _, text in contexts(row) for s in signatures(text)):
            reason = 'shared_18token_body_span_with_train'
        if reason:
            val_skips.append({'official_id': row['_id'], 'reason': reason})
        else:
            val.append(row)
        if len(val) == val_n:
            break
    check(len(val) == val_n, f'Only {len(val)}/{val_n} validation examples available; no relaxation applied')
    check(not train_questions & {norm(r['question']) for r in val}, 'Train/validation question overlap')
    def pack(rows, split):
        output = []
        for row in rows:
            docs = contexts(row)
            article = '\n\n'.join(f'Passage {i+1}:\n{t}\n{text}' for i, (t, text) in enumerate(docs))
            output.append({'sample_id': f'mg_{split}:{row["_id"]}', 'official_id': row['_id'],
                           'question': row['question'], 'article': article, 'answers': answer_list(row),
                           'source_split': 'HotpotQA official development/distractor',
                           'experiment_split': split, 'document_titles': [t for t, _ in docs]})
        return output
    test = [{'sample_id': r['sample_id'], 'source_id': r.get('source_id'), 'question': r['question'],
             'article': r['article'], 'answers': answer_list(r), 'experiment_split': 'test'} for r in mfqa]
    summary = {
        'status': 'PASSED', 'version': VERSION, 'seed': seed,
        'implementation_revision': 'mfqa_duplicate_audit_v1_1',
        'mfqa_test_audit': mfqa_audit,
        'source_pool': 'HotpotQA official development/distractor; custom train/validation partitions',
        'raw_records': len(raw), 'protected_existing_hotpot_test': len(aligned),
        'eligible_after_test_exclusions': len(eligible),
        'excluded_by_first_matching_reason': dict(sorted(Counter(x['reason'] for x in excluded).items())),
        'validation_skips_by_first_matching_reason': dict(sorted(Counter(x['reason'] for x in val_skips).items())),
        'training_questions': len(train), 'validation_questions': len(val), 'test_questions': len(test),
        'test_dataset': 'MFQA-e', 'model_inference_calls': 0,
        'question_and_id_overlap': 0, 'train_val_document_title_overlap': 0,
        'selected_vs_existing_hotpot_document_title_overlap': 0,
        'selected_vs_heldout_article_shared_18token_body_windows': 0,
        'train_val_shared_18token_body_windows': 0,
        'overlap_audit_scope': 'NFKC/casefold word normalization; exact titles and exact contiguous 18-token body windows. '
                               'This is lexical exclusion, not a guarantee against paraphrased semantic overlap.',
        'selection_uses_answers_or_model_scores': False,
        'note': 'Stored answers are used only to verify existing test alignment and retain valid records; '
                'answer content, answerability, F1 and FFL do not determine cohort selection.',
        'training_article_characters': {'min': min(len(r['article']) for r in pack(train, 'train')),
                                        'max': max(len(r['article']) for r in pack(train, 'train'))},
        'granularities_planned': [64, 256, 512],
        'teacher_scores_constructed': False, 'token_lengths_verified': False,
        'no_silent_truncation_or_relaxed_exclusions': True,
    }
    files = {'train.jsonl': lines(pack(train, 'train')), 'validation.jsonl': lines(pack(val, 'validation')),
             'test_mfqa150.jsonl': lines(test), 'protected_hotpot_test_alignment.jsonl': lines(aligned),
             'exclusions.jsonl': lines(excluded), 'validation_candidate_skips.jsonl': lines(val_skips),
             'test_duplicate_audit.json': jbytes(mfqa_audit)}
    return files, summary

def inspect_model(root, relpath, expected_type):
    path = root / relpath
    config = path / 'config.json'
    check(config.is_file(), f'Missing model config: {config}')
    value = json.loads(config.read_text())
    check(value.get('model_type') == expected_type, f'Unexpected model type: {config}')
    indices = sorted(path.glob('*.index.json'))
    indexed = set()
    for index in indices:
        item = json.loads(index.read_text())
        indexed.update(item.get('weight_map', {}).values())
    if indexed:
        check(all((path / x).is_file() for x in indexed), f'Missing model weight shards: {path}')
    else:
        check((path / 'model.safetensors').is_file() or (path / 'pytorch_model.bin').is_file(),
              f'Missing model weights: {path}')
    check((path / 'tokenizer.json').is_file() or (path / 'vocab.txt').is_file(), f'Missing tokenizer: {path}')
    small = {p.name: sha(p) for p in sorted(path.iterdir()) if p.is_file()
             and p.suffix in {'.json', '.txt', '.model'} and p.stat().st_size < 40 * 1024 * 1024}
    return {'path': str(path), 'model_type': value['model_type'], 'small_file_sha256': small,
            'weight_files_present': sorted(indexed) if indexed else
                [p.name for p in path.iterdir() if p.name in ('model.safetensors', 'pytorch_model.bin')],
            'weights_loaded_or_fully_hashed': False}

def write_frozen(path, files):
    if path.exists():
        check(path.is_dir(), f'Output exists and is not a directory: {path}')
        for name, data in files.items():
            check((path / name).is_file() and (path / name).read_bytes() == data,
                  f'Frozen output differs: {path / name}; keep existing data for diagnosis')
        return 'REUSED'
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f'.{path.name}.', dir=path.parent))
    try:
        for name, data in files.items():
            (temp / name).write_bytes(data)
        os.rename(temp, path)
    finally:
        if temp.exists():
            for item in temp.iterdir():
                item.unlink()
            temp.rmdir()
    return 'CREATED'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='/home/feiyang/xle/efficrag_reproduction')
    args = parser.parse_args()
    root = Path(args.root).resolve()
    import fcntl
    lock_dir = root / 'results/multigranularity_ablation'
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        specs = {
            'raw_hotpot': ('data/raw/HotpotQA/hotpot_dev_distractor_v1.json', RAW_SHA, 7405),
            'hotpot_test_a': ('data/processed/hotpotqa.json', None, 200),
            'hotpot_test_b': ('data/processed/hotpotqa200_v3.json', None, 200),
            'mfqa_test': ('data/processed/multifieldqa_en.json', MFQA_SHA, 150),
        }
        rows, sources = {}, {}
        for key, (rel, expected_sha, expected_n) in specs.items():
            path = root / rel
            check(path.is_file(), f'Missing source: {path}')
            digest = sha(path)
            check(expected_sha is None or digest == expected_sha, f'Unexpected source SHA256: {path}')
            data = json.loads(path.read_text(encoding='utf-8'))
            check(isinstance(data, list) and len(data) == expected_n, f'Unexpected record count/schema: {path}')
            rows[key], sources[key] = data, {'path': str(path), 'sha256': digest, 'records': len(data)}
        models = {'teacher': inspect_model(root, 'models/Llama-2-7b-chat-hf', 'llama'),
                  'student': inspect_model(root, 'models/contriever', 'bert')}
        files, summary = build(rows['raw_hotpot'], rows['hotpot_test_a'], rows['hotpot_test_b'], rows['mfqa_test'])
        manifest = {'version': VERSION, 'seed': 0, 'source_files': sources, 'models': models,
                    'script_sha256': sha(Path(__file__)),
                    'file_sha256': {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
                    'data_protocol': summary,
                    'implementation_status': 'New supplemental implementation, not exact reproduction of paper Table 8',
                    'supervision_policy': 'Future FFL teacher uses task/question and context only, never reference answers',
                    'training_checkpoint_and_weight_selection': 'validation only; MFQA150 test remains excluded'}
        files['manifest.json'] = jbytes(manifest)
        output = root / 'data/processed/multigranularity_ablation' / VERSION
        state = write_frozen(output, files)
        summary['output_directory'] = str(output)
        summary['manifest_sha256'] = hashlib.sha256(files['manifest.json']).hexdigest()
        summary['source_files'] = sources
        report = root / 'results/multigranularity_ablation/preparation_v1'
        write_frozen(report, {'summary.json': jbytes(summary)})
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f'MULTIGRANULARITY DATA PREPARATION PASSED: {state}; no model loaded; no inference')

if __name__ == '__main__':
    main()
