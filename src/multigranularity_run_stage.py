#!/usr/bin/env python3
"""Native-granularity token audit, FFL cache and an isolated training smoke test."""
import argparse
import contextlib
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import tempfile
import time
import prepare_data as d

VERSION = 'multigranularity_native_stage1_v1'
DATA_MANIFEST_SHA = '66fcaddbf88e6dae39657d05ffba9472760c7e8de1b91db3b4c88b722afd8121'
TAU = 0.02
GRANULARITIES = (64, 256, 512)
PAPER_PROMPT = ('Please answer the QUESTION according to the given ARTICLE. '
                '\n\n***ARTICLE***\n{}\n\n***QUESTION***\n{}'
                '\n\nYou MUST answer the QUESTION directly and MUST NOT give any extra content. '
                '\n\nAnswer:')
TOKEN_HASHES = {
    'special_tokens_map.json': '6fa06efa2785e450051989a6f8fb4416b10149ded485ddd3f127a40734f5cfd0',
    'tokenizer.json': 'bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e',
    'tokenizer.model': '9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347',
    'tokenizer_config.json': '04aaa6eedd97412f3e63dd2493d2388b82347dd512b89192d3e9b4973a176417'}

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def rows(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]

def digest(data):
    return hashlib.sha256(data).hexdigest()

def freeze(path, value):
    data = d.jbytes(value)
    if path.exists():
        d.check(path.read_bytes() == data, f'Frozen file changed: {path}; preserve for diagnosis')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)

def envelope(value):
    return {'payload': value, 'payload_sha256': digest(d.jbytes(value))}

def cached(path):
    obj = read(path)
    d.check(set(obj) == {'payload', 'payload_sha256'} and
            digest(d.jbytes(obj['payload'])) == obj['payload_sha256'], f'Corrupt cache: {path}')
    return obj['payload']

@contextlib.contextmanager
def lock(base, name):
    path = base / 'locks' / (name + '.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another process owns {name}; do not overlap pilot and formal workers')
        yield

def model_identity(root, rel, model_type):
    item = d.inspect_model(root, rel, model_type)
    path = root / rel
    item['weight_file_fingerprints'] = {
        name: {'bytes': (path/name).stat().st_size, 'mtime_ns': (path/name).stat().st_mtime_ns}
        for name in item['weight_files_present']}
    return item

def score_inputs(tok, text, question):
    # Exactly the original v3 chat-prefix convention, including its instruction suffix.
    prefix = PAPER_PROMPT.format(text, '<QUESTION>').split('<QUESTION>')[0]
    prefix_ids = tok.apply_chat_template([{'role': 'user', 'content': prefix}],
                                         tokenize=True, add_generation_prompt=False)
    question_ids = tok.encode(question, add_special_tokens=False)
    d.check(prefix_ids and question_ids, 'Empty scoring prefix or question')
    return prefix_ids, question_ids

def encoder_windows(tok, text, max_positions=512):
    content = tok.encode(text, add_special_tokens=False)
    capacity = max_positions - tok.num_special_tokens_to_add(pair=False)
    d.check(capacity > 0, 'Invalid Contriever token window')
    parts = [content[i:i+capacity] for i in range(0, len(content), capacity)] or [[]]
    windows = [tok.build_inputs_with_special_tokens(part) for part in parts]
    d.check(all(0 < len(x) <= max_positions for x in windows), 'Encoder window overflow')
    d.check([x for part in parts for x in part] == content, 'Lost or duplicated encoder content tokens')
    return {'windows': windows, 'weights': [max(1, len(x)) for x in parts],
            'content_tokens': len(content)}

def distribution(scores):
    d.check(scores and all(math.isfinite(x) for x in scores), 'Invalid FFL scores')
    values = [s / TAU for s in scores]
    m = max(values)
    z = m + math.log(math.fsum(math.exp(x-m) for x in values))
    logp = [x-z for x in values]
    probs = [math.exp(x) for x in logp]
    entropy = -math.fsum(p*l for p, l in zip(probs, logp))
    return logp, {'max_probability': max(probs), 'entropy_nats': entropy,
                  'normalized_entropy': entropy/math.log(len(scores)) if len(scores)>1 else 0.,
                  'candidates': len(scores), 'temperature': TAU}

class Experiment:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.data = self.root / 'data/processed/multigranularity_ablation' / d.VERSION
        manifest_path = self.data / 'manifest.json'
        d.check(manifest_path.is_file() and d.sha(manifest_path) == DATA_MANIFEST_SHA,
                'Prepared manifest differs from the passed server summary; do not rebuild silently')
        self.manifest = read(manifest_path)
        for name, expected in self.manifest['file_sha256'].items():
            d.check(d.sha(self.data/name) == expected, f'Prepared source changed: {name}')
        self.source = {'train': rows(self.data/'train.jsonl'),
                       'validation': rows(self.data/'validation.jsonl'),
                       'test': rows(self.data/'test_mfqa150.jsonl')}
        d.check([len(self.source[s]) for s in ('train','validation','test')] == [300,50,150],
                'Unexpected frozen cohort sizes')
        self.teacher_path = self.root / 'models/Llama-2-7b-chat-hf'
        self.student_path = self.root / 'models/contriever'
        for name, expected in TOKEN_HASHES.items():
            d.check(d.sha(self.teacher_path/name) == expected, f'Changed Llama tokenizer: {name}')
        self.models = {'teacher': model_identity(self.root, 'models/Llama-2-7b-chat-hf', 'llama'),
                       'student': model_identity(self.root, 'models/contriever', 'bert')}
        self.base = self.root / 'results/multigranularity_ablation/native_stage1_v1'
        self.prepared = self.root / 'data/processed/multigranularity_ablation/native_chunks_v1'
        self.protocol = {'version': VERSION, 'data_manifest_sha256': DATA_MANIFEST_SHA,
                         'implementation_sha256': d.sha(Path(__file__)), 'models': self.models,
                         'teacher': {'target': 'question tokens only; no answer target',
                                     'score': 'sum token log probabilities, original v3 convention',
                                     'distribution': 'softmax(log_FFL / temperature)', 'temperature': TAU,
                                     'dtype': 'float16', 'log_domain_note':
                                     'This explicitly uses log likelihoods as distribution logits; '
                                     'it is not softmax of raw sequence probabilities.'},
                         'student': {'pooling': 'attention-mask mean including special tokens',
                                     'long_text': 'all nonoverlapping 510-content-token windows; '
                                                  'content-token-weighted window mean; no truncation',
                                     'similarity': 'unnormalized dot product', 'dtype': 'float32',
                                     'listwise': 'all native chunks for each question; no random candidate dropping'},
                         'smoke': {'training_questions': 2, 'validation_questions': 1,
                                   'optimizer': 'AdamW', 'learning_rate': 1e-5, 'weight_decay': 0.,
                                   'seed': 0, 'steps': 3, 'effective_questions_per_step': 2,
                                   'purpose': 'interface/gradient/checkpoint checks only; not a formal trained selector'},
                         'formal_plan': {'effective_question_batch': 8, 'max_epochs': 15,
                                         'test_granularity': 256, 'rho': 4,
                                         'smoke_weights_reused_for_formal_training': False}}
        self.protocol_sha = digest(d.jbytes(self.protocol))
        freeze(self.base/'protocol.json', self.protocol)

    def tokenizers(self):
        from transformers import LlamaTokenizerFast, AutoTokenizer
        if not hasattr(self, 'llama'):
            self.llama = LlamaTokenizerFast.from_pretrained(str(self.teacher_path),
                                                           local_files_only=True, from_slow=False)
            self.bert = AutoTokenizer.from_pretrained(str(self.student_path), local_files_only=True,
                                                       use_fast=True)
            cfg = read(self.student_path/'config.json')
            d.check(cfg.get('max_position_embeddings') == 512, 'Unexpected Contriever context window')
            d.check(self.bert.pad_token_id is not None, 'Missing Contriever padding token')
        return self.llama, self.bert

    def load_groups(self, split, size):
        self.verify_prepared()
        return rows(self.prepared/f'{split}_L{size}.jsonl')

    def verify_prepared(self):
        path = self.prepared/'manifest.json'
        d.check(path.is_file(), 'Run prepare first')
        item = read(path)
        d.check(item['protocol_sha256'] == self.protocol_sha, 'Token preparation protocol changed')
        if not hasattr(self, 'verified_prepared'):
            for name, expected in item['file_sha256'].items():
                d.check(d.sha(self.prepared/name) == expected, f'Corrupt prepared chunks: {name}')
            self.verified_prepared = True

    def pilot_ids(self):
        groups = self.load_groups('train',64)
        ordered = sorted(groups, key=lambda r:(r['original_context_tokens'],r['source_position']))
        return [ordered[0]['sample_id'], ordered[-1]['sample_id']], [self.load_groups('validation',64)[0]['sample_id']]

def prepare(exp):
    tok, bert = exp.tokenizers()
    files, statistics_rows = {}, []
    baseline_path = exp.root/'results/ffl_mfqa150_v3_promptalign/predictions.jsonl'
    baseline = rows(baseline_path) if baseline_path.exists() else None
    if baseline is not None:
        d.check(d.sha(baseline_path) == '54f04d418a8548dc7d63124452880bc5f758138fecacbaf76c9907ef38d995a4',
                'Unexpected original FFL cache; do not switch test candidate construction')
        d.check(len(baseline)==150, 'Incomplete original FFL cache')
    for split in ('train','validation','test'):
        sizes = GRANULARITIES if split != 'test' else (256,)
        original_ids = [tok.encode(r['article'],add_special_tokens=False) for r in exp.source[split]]
        for size in sizes:
            groups, token_lengths, prefix_lengths = [], [], []
            long_windows, blank = 0, 0
            for pos, (row, article_ids) in enumerate(zip(exp.source[split],original_ids)):
                d.check(article_ids, f'Empty article: {row["sample_id"]}')
                chunks = []
                for start in range(0,len(article_ids),size):
                    ids = article_ids[start:start+size]
                    text = tok.decode(ids, skip_special_tokens=True)
                    prefix, question = score_inputs(tok,text,row['question'])
                    length = len(prefix)+len(question)
                    d.check(length <= 4096, 'Teacher input overflow; no truncation applied')
                    enc = encoder_windows(bert,text)
                    chunks.append({'chunk_id':len(chunks), 'text':text, 'token_count':len(ids),
                                   'source_start_token':start, 'source_end_token':start+len(ids),
                                   'teacher_input_sha256':digest(d.jbytes(prefix+question)),
                                   'teacher_input_tokens':length, 'encoder':enc})
                    token_lengths.append(enc['content_tokens'])
                    prefix_lengths.append(length)
                    long_windows += int(len(enc['windows'])>1)
                    blank += int(not text.strip())
                d.check(sum(c['token_count'] for c in chunks)==len(article_ids), 'Lost source tokens')
                if split=='test' and baseline is not None:
                    old=baseline[pos]
                    d.check(old['sample_id']==row['sample_id'] and old['question']==row['question'],
                            'Original FFL test cache not aligned')
                    d.check([(c['chunk_id'],c['text'],c['token_count']) for c in chunks] ==
                            [(c['chunk_id'],c['text'],c['token_count']) for c in old['chunk_scores']],
                            'Native test chunks differ from original FFL')
                groups.append({'sample_id':row['sample_id'], 'question':row['question'],
                               'split':split, 'length':size, 'source_position':pos,
                               'original_context_tokens':len(article_ids),
                               'question_encoder':encoder_windows(bert,row['question']), 'chunks':chunks})
            files[f'{split}_L{size}.jsonl']=d.lines(groups)
            statistics_rows.append({'split':split,'length':size,'questions':len(groups),
                                    'chunks':sum(len(g['chunks']) for g in groups),
                                    'min_candidates':min(len(g['chunks']) for g in groups),
                                    'max_candidates':max(len(g['chunks']) for g in groups),
                                    'max_teacher_input_tokens':max(prefix_lengths),
                                    'max_encoder_content_tokens':max(token_lengths),
                                    'chunks_requiring_multiple_encoder_windows':long_windows,
                                    'blank_decoded_chunks_preserved':blank})
            print(f'TOKEN AUDIT {split} L={size}: {statistics_rows[-1]}', flush=True)
    manifest={'protocol_sha256':exp.protocol_sha,
              'file_sha256':{name:digest(raw) for name,raw in files.items()}}
    files['manifest.json']=d.jbytes(manifest)
    d.write_frozen(exp.prepared,files)
    report={'status':'PASSED','protocol_sha256':exp.protocol_sha,'statistics':statistics_rows,
            'model_inference_calls':0,'source_tokens_dropped':0,'encoder_content_tokens_truncated':0,
            'existing_ffl_test_candidates_identical': True if baseline is not None else None,
            'teacher_cases_train_validation':sum(r['chunks'] for r in statistics_rows if r['split']!='test'),
            'test_teacher_cases_planned':0, 'output_directory':str(exp.prepared)}
    freeze(exp.base/'token_audit.json',report)
    print('NATIVE TOKEN AUDIT PASSED',flush=True)

def gpu_check(min_gib):
    import torch
    d.check(torch.cuda.is_available(), 'No CUDA GPU visible')
    free=torch.cuda.mem_get_info(0)[0]/2**30
    d.check(free>=min_gib,f'GPU needs {min_gib} GiB free; available {free:.2f}')

class Teacher:
    def __init__(self,exp):
        import torch
        from transformers import AutoModelForCausalLM
        gpu_check(20)
        self.model=AutoModelForCausalLM.from_pretrained(str(exp.teacher_path),dtype=torch.float16,
                   local_files_only=True,use_safetensors=True,device_map={'':0})
        self.model.eval()
        self.calls=0
        print('TEACHER LOADED: float16; target=question; use_cache=False',flush=True)

    def score(self,prefix,question,failure):
        import torch
        d.check(len(prefix)+len(question)<=self.model.config.max_position_embeddings,'Teacher window exceeded')
        ids=torch.tensor([prefix+question],device='cuda:0')
        torch.cuda.synchronize(); started=time.perf_counter()
        with torch.inference_mode():
            output=self.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
            logits=output.logits[0,len(prefix)-1:len(prefix)-1+len(question)].float()
            if not bool(torch.isfinite(logits).all().item()):
                failure.parent.mkdir(parents=True,exist_ok=True)
                torch.save({'input_ids':prefix+question,'question_logits':logits.cpu()},failure)
                raise ValueError(f'Non-finite teacher logits: {failure}; no dtype fallback')
            values=torch.log_softmax(logits,dim=-1).gather(1,torch.tensor(question,device='cuda:0')[:,None]).flatten()
            raw=values.tolist(); total=float(values.sum().item())
        torch.cuda.synchronize(); seconds=time.perf_counter()-started
        self.calls+=1
        return {'question_token_logprobs':raw,'ffl_logprob':total,'measured_forward_seconds':seconds}

def score_group(exp,group,engine_holder):
    tok,_=exp.tokenizers()
    directory=exp.base/'teacher_cache'/group['split']/f'L{group["length"]}'/f'{group["source_position"]:04d}'
    values=[]; hits=0
    for c in group['chunks']:
        prefix,question=score_inputs(tok,c['text'],group['question'])
        input_hash=digest(d.jbytes(prefix+question))
        d.check(input_hash==c['teacher_input_sha256'],'Teacher prompt changed since token audit')
        expected={'protocol_sha256':exp.protocol_sha,'sample_id':group['sample_id'],
                  'length':group['length'],'chunk_id':c['chunk_id'],'teacher_input_sha256':input_hash,
                  'question_token_count':len(question)}
        path=directory/f'{c["chunk_id"]:04d}.json'
        if path.exists():
            record=cached(path); hits+=1
        else:
            if engine_holder[0] is None:
                engine_holder[0]=Teacher(exp)
            value=engine_holder[0].score(prefix,question,path.with_suffix('.nonfinite.pt'))
            record=dict(expected,**value)
            freeze(path,envelope(record))
        d.check(all(record.get(k)==v for k,v in expected.items()),f'Cache identity mismatch: {path}')
        raw=record.get('question_token_logprobs',[])
        score=record.get('ffl_logprob')
        d.check(len(raw)==len(question) and all(isinstance(x,(float,int)) and math.isfinite(x) and x<=1e-5 for x in raw),
                f'Invalid raw token log probabilities: {path}')
        d.check(isinstance(score,(float,int)) and math.isfinite(score) and
                abs(score-math.fsum(raw))<=max(1e-4,abs(score)*1e-5),f'Invalid sum of token scores: {path}')
        values.append(float(score))
    logp,stats=distribution(values)
    result={'protocol_sha256':exp.protocol_sha,'sample_id':group['sample_id'],'split':group['split'],
            'length':group['length'],'source_position':group['source_position'],
            'ffl_logprobs':values,'teacher_log_distribution':logp,'distribution_statistics':stats}
    freeze(directory/'distribution.json',envelope(result))
    print(f'FFL {group["split"]} L={group["length"]} pos={group["source_position"]} '
          f'chunks={len(values)} cache_hits={hits} top1_mass={stats["max_probability"]:.6f}',flush=True)
    return stats

def selected_groups(exp,pilot=False,worker=None):
    train_ids,val_ids=exp.pilot_ids() if pilot else ([],[])
    output=[]
    for split in ('train','validation'):
        ids=train_ids if split=='train' else val_ids
        for size in GRANULARITIES:
            for group in exp.load_groups(split,size):
                if pilot and group['sample_id'] not in ids:
                    continue
                if worker is not None and group['source_position']%2!=worker:
                    continue
                output.append(group)
    return output

def teacher_run(exp,pilot=False,worker=None):
    with contextlib.ExitStack() as stack:
        names=['teacher0','teacher1'] if pilot else [f'teacher{worker}']
        for name in names: stack.enter_context(lock(exp.base,name))
        if not pilot:
            passed=exp.base/'pilot_passed.json'
            d.check(passed.is_file() and read(passed)['protocol_sha256']==exp.protocol_sha,
                    'Formal teacher scoring requires a passed pilot')
        groups=selected_groups(exp,pilot,worker)
        holder=[None]
        for group in groups: score_group(exp,group,holder)
        print(f'TEACHER {"PILOT" if pilot else "WORKER"} FINISHED: groups={len(groups)} '
              f'new_forward_calls={holder[0].calls if holder[0] else 0}',flush=True)

def get_distribution(exp,group):
    path=exp.base/'teacher_cache'/group['split']/f'L{group["length"]}'/f'{group["source_position"]:04d}'/'distribution.json'
    d.check(path.is_file(),f'Missing teacher distribution: {path}')
    item=cached(path)
    d.check(item['protocol_sha256']==exp.protocol_sha and item['sample_id']==group['sample_id'],
            'Teacher distribution identity mismatch')
    return item

def encode_objects(model,tokenized,pad_id,microbatch=8):
    import torch
    all_windows=[window for obj in tokenized for window in obj['windows']]
    vec=[]
    for start in range(0,len(all_windows),microbatch):
        batch=all_windows[start:start+microbatch]
        width=max(map(len,batch))
        ids=torch.tensor([x+[pad_id]*(width-len(x)) for x in batch],device='cuda:0')
        mask=torch.tensor([[1]*len(x)+[0]*(width-len(x)) for x in batch],device='cuda:0')
        output=model(input_ids=ids,attention_mask=mask).last_hidden_state
        maskf=mask.unsqueeze(-1).to(output.dtype)
        vec.append((output*maskf).sum(1)/maskf.sum(1))
    windows=torch.cat(vec,dim=0)
    result=[]; pos=0
    for obj in tokenized:
        n=len(obj['windows'])
        weight=torch.tensor(obj['weights'],device='cuda:0',dtype=windows.dtype)
        result.append((windows[pos:pos+n]*weight[:,None]).sum(0)/weight.sum())
        pos+=n
    return torch.stack(result)

def student_scores(model,group,pad_id):
    vectors=encode_objects(model,[group['question_encoder']]+[x['encoder'] for x in group['chunks']],pad_id)
    return vectors[1:] @ vectors[0]

def seed_all():
    import numpy as np
    import torch
    random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)

def train_smoke(exp):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel
    with lock(exp.base,'student_smoke'):
        output=exp.base/'pilot_v1/student_smoke'
        if output.exists():
            report=read(output/'summary.json')
            d.check(report['protocol_sha256']==exp.protocol_sha,'Existing smoke training protocol mismatch')
            for name,h in report['checkpoint_file_sha256'].items():
                d.check(d.sha(output/'checkpoint'/name)==h,'Changed smoke checkpoint')
            print('STUDENT SMOKE REUSED',flush=True); return
        exp.tokenizers(); gpu_check(8); seed_all()
        groups=selected_groups(exp,True)
        training=[g for g in groups if g['split']=='train']
        validation=[g for g in groups if g['split']=='validation' and g['length']==256][0]
        for group in groups: get_distribution(exp,group)
        model=AutoModel.from_pretrained(str(exp.student_path),local_files_only=True,dtype=torch.float32).to('cuda:0')
        d.check(all(p.dtype==torch.float32 for p in model.parameters()),'Unexpected student dtype')
        model.train()
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=0.)
        steps=[]
        torch.cuda.reset_peak_memory_stats(0)
        for size in GRANULARITIES:
            batch=[g for g in training if g['length']==size]
            d.check(len(batch)==2,'Smoke mini-batch must contain two training questions')
            optimizer.zero_grad(set_to_none=True)
            losses=[]
            for group in batch:
                score=student_scores(model,group,exp.bert.pad_token_id).float()
                d.check(bool(torch.isfinite(score).all().item()),'Non-finite student scores')
                logq=torch.log_softmax(score/TAU,dim=0)
                logp=torch.tensor(get_distribution(exp,group)['teacher_log_distribution'],device='cuda:0',dtype=torch.float32)
                loss=F.kl_div(logq,logp,reduction='sum',log_target=True)
                d.check(bool(torch.isfinite(loss).item()) and float(loss.item())>=-1e-3,'Invalid KL loss')
                losses.append(float(loss.item()))
                (loss/len(batch)).backward()
            grads=[(n,p) for n,p in model.named_parameters() if p.grad is not None]
            d.check(grads and all(bool(torch.isfinite(p.grad).all().item()) for _,p in grads),
                    'Missing or non-finite gradients')
            probe_name,probe=max(grads,key=lambda pair:float(pair[1].grad.abs().max().item()))
            flat_idx=int(probe.grad.abs().argmax().item())
            before=float(probe.detach().reshape(-1)[flat_idx].item())
            grad_norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0).item())
            d.check(math.isfinite(grad_norm) and grad_norm>=0,'Invalid training gradient norm')
            optimizer.step()
            after=float(probe.detach().reshape(-1)[flat_idx].item())
            steps.append({'length':size,'mean_kl':statistics.mean(losses),'gradient_norm_before_clip':grad_norm,
                          'parameter_probe':probe_name,'probe_before':before,'probe_after':after,
                          'probe_updated':before!=after})
            print(f'STUDENT SMOKE L={size}: KL={statistics.mean(losses):.6f} grad_norm={grad_norm:.6f} '
                  f'probe_updated={before!=after}',flush=True)
        d.check(any(x['probe_updated'] for x in steps),'No parameter update across all smoke steps; '
                'inspect losses/temperature before starting formal training')
        model.eval()
        with torch.inference_mode():
            expected=student_scores(model,validation,exp.bert.pad_token_id).float().cpu()
        peak=torch.cuda.max_memory_allocated(0)/2**30
        output.parent.mkdir(parents=True,exist_ok=True)
        temp=Path(tempfile.mkdtemp(prefix='.student-smoke-',dir=output.parent))
        try:
            checkpoint=temp/'checkpoint'
            model.save_pretrained(str(checkpoint),safe_serialization=True)
            exp.bert.save_pretrained(str(checkpoint))
            del optimizer,model,grads,probe,score,loss,logq,logp
            gc.collect(); torch.cuda.empty_cache()
            restored=AutoModel.from_pretrained(str(checkpoint),local_files_only=True,dtype=torch.float32).to('cuda:0')
            restored.eval()
            with torch.inference_mode():
                actual=student_scores(restored,validation,exp.bert.pad_token_id).float().cpu()
            diff=float((expected-actual).abs().max().item())
            d.check(torch.allclose(expected,actual,rtol=1e-5,atol=1e-5),'Checkpoint round-trip scores differ')
            report={'status':'PASSED','purpose':'technical_smoke_only_not_formal_model',
                    'protocol_sha256':exp.protocol_sha,'training_sample_ids':exp.pilot_ids()[0],
                    'validation_sample_ids':exp.pilot_ids()[1], 'training_steps':steps,
                    'validation_scores':actual.tolist(),'checkpoint_roundtrip_max_abs_diff':diff,
                    'peak_allocated_gib':peak,'base_weights_modified':False,
                    'formal_training_must_start_from_original_contriever':True,
                    'checkpoint_file_sha256':{p.name:d.sha(p) for p in sorted(checkpoint.iterdir()) if p.is_file()}}
            (temp/'summary.json').write_bytes(d.jbytes(report))
            os.rename(temp,output)
        finally:
            # Preserve failed temporary training output for diagnosis; never overwrite it.
            if temp.exists(): print(f'INCOMPLETE SMOKE OUTPUT PRESERVED: {temp}',flush=True)
        print('STUDENT GRADIENT / OPTIMIZER / CHECKPOINT SMOKE PASSED',flush=True)

def pilot_report(exp):
    report_path=exp.base/'pilot_v1/student_smoke/summary.json'
    d.check(report_path.is_file(),'Missing student smoke report')
    train=read(report_path)
    d.check(train['status']=='PASSED' and train['protocol_sha256']==exp.protocol_sha,'Student smoke not passed')
    stats=[]
    forward_seconds=0.
    groups=selected_groups(exp,True)
    for g in groups:
        stats.append(get_distribution(exp,g)['distribution_statistics'])
        directory=exp.base/'teacher_cache'/g['split']/f'L{g["length"]}'/f'{g["source_position"]:04d}'
        for chunk in g['chunks']:
            forward_seconds+=cached(directory/f'{chunk["chunk_id"]:04d}.json')['measured_forward_seconds']
    report={'status':'PASSED','version':VERSION,'protocol_sha256':exp.protocol_sha,
            'pilot_train_ids':exp.pilot_ids()[0],'pilot_validation_ids':exp.pilot_ids()[1],
            'native_question_granularity_groups':len(groups),
            'cached_teacher_chunk_cases':sum(s['candidates'] for s in stats),
            'measured_teacher_forward_seconds_excluding_load':forward_seconds,
            'teacher_distribution_statistics':stats,
            'student_optimizer_steps':len(train['training_steps']),
            'checkpoint_roundtrip_max_abs_diff':train['checkpoint_roundtrip_max_abs_diff'],
            'test_model_inference_calls':0,'answer_generation_calls':0,
            'formal_student_training_completed':False,
            'note':'No F1-improvement or teacher-entropy threshold is used to pass this technical pilot. '
                   'Teacher entropy is reported for review, not silently retuned.'}
    freeze(exp.base/'pilot_passed.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print('MULTIGRANULARITY NATIVE PILOT PASSED',flush=True)

def teacher_summary(exp):
    groups=selected_groups(exp)
    stats=[get_distribution(exp,g)['distribution_statistics'] for g in groups]
    report={'status':'PASSED','protocol_sha256':exp.protocol_sha,'question_granularity_groups':len(groups),
            'cached_teacher_chunk_cases':sum(x['candidates'] for x in stats),
            'mean_top1_mass':statistics.mean(x['max_probability'] for x in stats),
            'mean_normalized_entropy':statistics.mean(x['normalized_entropy'] for x in stats),
            'test_teacher_cases':0,'student_formal_training_completed':False}
    freeze(exp.base/'teacher_summary.json',report)
    print(json.dumps(report,indent=2)); print('FORMAL TEACHER CACHE COMPLETE',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','teacher','student-smoke','pilot-report','teacher-summary'])
    parser.add_argument('--root',default='/home/feiyang/xle/efficrag_reproduction')
    selection=parser.add_mutually_exclusive_group()
    selection.add_argument('--pilot',action='store_true')
    selection.add_argument('--worker',type=int,choices=[0,1])
    args=parser.parse_args()
    exp=Experiment(args.root)
    if args.mode=='prepare':
        with lock(exp.base,'prepare'): prepare(exp)
    elif args.mode=='teacher':
        d.check(args.pilot or args.worker is not None,'Choose --pilot or --worker')
        teacher_run(exp,args.pilot,args.worker)
    elif args.mode=='student-smoke': train_smoke(exp)
    elif args.mode=='pilot-report': pilot_report(exp)
    else: teacher_summary(exp)

if __name__=='__main__': main()
