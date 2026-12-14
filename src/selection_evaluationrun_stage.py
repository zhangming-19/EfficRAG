#!/usr/bin/env python3
"""Frozen MFQA150 answer evaluation for multigranularity supplemental ablations."""
import argparse
from collections import Counter, defaultdict
import contextlib
import gc
import json
import math
from pathlib import Path
import random
import re
import statistics
import string
import time
import run_stage1 as s
import run_stage2 as t

VERSION='mfqa150_L256_rho4_multigranularity_eval_v1'
TRAIN_PROTOCOL='3cdbc10b35b54bf49aae4d35b7577672226a032aabda526eff4dae5b23f8e82f'
TRAIN_SUMMARY='c100040ac3bdc8c6490f83b3b313543bc1d284b1dbaa56ca8dcbc31057c3513d'
WEIGHTS_SUMMARY='ce5ed8351c2c89a18c9fec2621836baed6d2fb596bde25f4fff3439595b0bd3a'
FFL_SHA='54f04d418a8548dc7d63124452880bc5f758138fecacbaf76c9907ef38d995a4'
METHODS=('contriever','single64','single256','single512','uniform','weighted','joint','sequential','ffl')
ENCODERS=('contriever','single64','single256','single512','joint','sequential')
ORDERS=('original','ascending','descending','interleave')
PILOT=(0,38,91)
INPUT_CAP=3840
MAX_NEW=256
LABELS={'contriever':'Contriever (untrained)','single64':'Single-granularity 64',
        'single256':'Single-granularity 256','single512':'Single-granularity 512',
        'uniform':'Uniform probability fusion','weighted':'Weighted probability fusion',
        'joint':'Joint optimization','sequential':'Sequential 64→256→512','ffl':'Direct FFL'}

def normalize(text):
    text=text.lower()
    text=''.join(c for c in text if c not in string.punctuation)
    text=re.sub(r'\b(a|an|the)\b',' ',text)
    return ' '.join(text.split())

def f1(prediction,references):
    pred=normalize(prediction).split();values=[]
    for ref in references:
        gold=normalize(ref).split();common=sum((Counter(pred)&Counter(gold)).values())
        if common==0:values.append(0.)
        else:
            precision=common/len(pred);recall=common/len(gold)
            values.append(2*precision*recall/(precision+recall))
    return max(values)

def input_ids(tok,context,question):
    return tok.apply_chat_template([{'role':'user','content':s.PAPER_PROMPT.format(context,question)}],
                                  tokenize=True,add_generation_prompt=True)

def select(tok,group,values,order):
    chunks=group['chunks'];n=len(chunks)
    s.d.check(len(values)==n and all(math.isfinite(x) for x in values),'Invalid ranking scores')
    k=min(n,max(1,math.ceil(math.log(n)/math.log(4))))
    ranked=sorted(range(n),key=lambda i:(-values[i],i));chosen=[]
    for candidate in ranked[:k]:
        trial=sorted(chosen+[candidate])
        context=' '.join(chunks[i]['text'] for i in trial)
        if len(input_ids(tok,context,group['question']))<=INPUT_CAP:chosen=trial
    s.d.check(chosen,'No chunk retained within input budget')
    if order=='ascending':chosen=sorted(chosen,key=lambda i:(values[i],i))
    elif order in ('descending','interleave'):
        chosen=sorted(chosen,key=lambda i:(-values[i],i))
        if order=='interleave':chosen=chosen[::2]+chosen[1::2][::-1]
    else:s.d.check(order=='original','Unknown context ordering')
    context=' '.join(chunks[i]['text'] for i in chosen)
    ids=input_ids(tok,context,group['question'])
    s.d.check(len(ids)<=INPUT_CAP and len(ids)+MAX_NEW<=4096,'Generation input over budget')
    return {'selected_chunk_ids':chosen,'requested_k':k,'num_chunks':n,
            'input_tokens':len(ids),'compressed_context_tokens':len(tok.encode(context,add_special_tokens=False)),
            'selected_original_chunk_tokens':sum(chunks[i]['token_count'] for i in chosen)},ids

def stat(path):
    value=path.stat()
    return {'bytes':value.st_size,'mtime_ns':value.st_mtime_ns}

def checkpoint_assets(stage2,training):
    assets={}
    for method in t.METHODS:
        item=training['formal_models'][method]
        s.d.check(item['status']=='PASSED' and item['formal_training_completed']
                  and item['optimizer_updates']==150 and item['native_loss_terms']==3600
                  and item['protocol_sha256']==TRAIN_PROTOCOL,'Training budget/status changed')
        expected=stage2.base/'formal_v1'/method/'checkpoints'/f'step_{item["selected_step"]:04d}'
        s.d.check(Path(item['selected_checkpoint'])==expected,'Unexpected selected checkpoint path')
        meta=s.cached(expected/'complete.json')
        s.d.check(meta['method']==method and meta['protocol_sha256']==TRAIN_PROTOCOL and not meta['pilot'],
                  'Checkpoint completion identity mismatch')
        # Optimizer/RNG files are not required to evaluate a selected encoder.
        entries={name:h for name,h in meta['file_sha256'].items() if name.startswith('model/')}
        s.d.check(entries,'Missing selected model files')
        assets[method]={'path':str(expected/'model'),'files':{
            str(expected/name):{'sha256':h,**stat(expected/name)} for name,h in entries.items()}}
    return assets

class Experiment:
    def __init__(self,root):
        self.stage2=t.Experiment(root);self.stage1=self.stage2.stage1;self.root=self.stage1.root
        s.d.check(self.stage2.protocol_sha==TRAIN_PROTOCOL,'Stage-2 training protocol mismatch')
        self.training=s.read(self.stage2.base/'training_summary.json')
        self.weights=s.read(self.stage2.base/'validation_ensemble_weights.json')
        s.d.check(s.digest(s.d.jbytes(self.training))==TRAIN_SUMMARY,'Training summary differs from reviewed results')
        s.d.check(s.digest(s.d.jbytes(self.weights))==WEIGHTS_SUMMARY,'Frozen validation weights changed')
        s.d.check(self.weights['method_order']==['single64','single256','single512'],'Wrong fusion component order')
        self.groups=self.stage1.load_groups('test',256)
        self.test=self.stage1.source['test']
        self.ffl_path=self.root/'results/ffl_mfqa150_v3_promptalign/predictions.jsonl'
        s.d.check(s.d.sha(self.ffl_path)==FFL_SHA,'Original FFL cache differs')
        self.ffl=s.rows(self.ffl_path)
        s.d.check(len(self.groups)==len(self.test)==len(self.ffl)==150,'Incomplete MFQA test data')
        for g,row,old in zip(self.groups,self.test,self.ffl):
            s.d.check(g['sample_id']==row['sample_id']==old['sample_id'] and
                      g['question']==row['question']==old['question'],'Test ID/question alignment mismatch')
            s.d.check([(c['chunk_id'],c['text'],c['token_count']) for c in g['chunks']]==
                      [(c['chunk_id'],c['text'],c['token_count']) for c in old['chunk_scores']],
                      'Test candidate lists differ from direct FFL')
        self.assets=checkpoint_assets(self.stage2,self.training)
        paths=[self.ffl_path]
        for method in ('ffl','contriever'):
            for order in ORDERS:
                path=self.root/f'results/{method}_mfqa150_L256_rho4_v3_promptalign_{order}/predictions.jsonl'
                if path.exists():paths.append(path)
        self.legacy_sources={str(p):s.d.sha(p) for p in paths}
        self.base=self.root/'results/multigranularity_ablation/mfqa150_L256_rho4_eval_v1'
        self.protocol={'version':VERSION,'implementation_sha256':s.d.sha(Path(__file__)),
                       'training_protocol_sha256':TRAIN_PROTOCOL,'training_summary_sha256':TRAIN_SUMMARY,
                       'validation_weights_sha256':WEIGHTS_SUMMARY,'selected_models':self.assets,
                       'generation_model':self.stage1.models['teacher'],
                       'methods':list(METHODS),'orders':list(ORDERS),'samples':150,'chunk_size':256,'rho':4,
                       'selection':'descending score top ceil(log4(n)), original greedy whole-chunk packing',
                       'interleave':'descending[::2] + descending[1::2][::-1]',
                       'generation':{'max_new_tokens':256,'do_sample':False,'num_beams':1,
                                     'repetition_penalty':1.,'dtype':'float16','input_cap':3840},
                       'metric':'original English word-token F1; lowercase, ASCII punctuation and English articles removed; max over references',
                       'uniform_weights':self.weights['uniform']['weights'],
                       'weighted_weights':self.weights['weighted']['weights'],
                       'fusion':'log of weighted mixture of normalized student distributions; stable log arithmetic',
                       'uniform_active_encoders':3,'weighted_active_encoders':sum(w>0 for w in self.weights['weighted']['weights']),
                       'ensemble_training_cost_note':'Per-model budgets match across the five trained encoders. '
                           'Fusion inherits multiple trained models and their aggregate training cost; '
                           'it is not a compute-matched single-encoder ablation. Weight search considered all three singles.',
                       'baseline_encoder':'re-score original Contriever with the same encoder implementation as trained models',
                       'legacy_generation_sources':self.legacy_sources,
                       'legacy_policy':'reuse only unambiguous exact prompt identities after reproduction probes; never select by F1',
                       'empty_or_truncated_policy':'retain and report all outputs; no favorable-score filtering or retries',
                       'pilot_positions':list(PILOT),'workers':'test source position modulo2',
                       'ci':{'draws':2000,'seed':0,'unit':'normalized-question clusters; keep all 150 record weights',
                             'orders':'average within each record before bootstrap','multiple_comparison_adjustment':False},
                       'training_seeds':1,'summary_std':'population SD across four context orders, not training seeds'}
        self.protocol_sha=s.digest(s.d.jbytes(self.protocol))
        s.freeze(self.base/'protocol.json',self.protocol)

    def verify_assets(self,full=False):
        for item in self.assets.values():
            for path,expected in item['files'].items():
                p=Path(path)
                s.d.check(stat(p)=={k:expected[k] for k in ('bytes','mtime_ns')},'Selected model stat fingerprint changed')
                if full:s.d.check(s.d.sha(p)==expected['sha256'],f'Selected model hash differs: {p}')
        if not full:
            checked=self.base/'asset_verification.json'
            s.d.check(checked.is_file() and s.read(checked)['protocol_sha256']==self.protocol_sha,'Run prepare first')

    def generation_key(self,ids):
        return s.digest(s.d.jbytes({'protocol_sha256':self.protocol_sha,'input_ids':ids}))

def prepare(exp):
    exp.verify_assets(full=True);tok,_=exp.stage1.tokenizers()
    index={};ambiguous=set();skip=Counter();source_counts={}
    for filename,source_sha in exp.legacy_sources.items():
        source=s.rows(Path(filename));source_counts[filename]=len(source)
        if len(source)!=150:
            skip['incomplete_legacy_source']+=1;continue
        for pos,old in enumerate(source):
            g=exp.groups[pos];row=exp.test[pos]
            if old.get('sample_id')!=g['sample_id'] or old.get('question')!=g['question']:
                skip['legacy_id_or_question_mismatch']+=1;continue
            if old.get('answers')!=row['answers']:
                skip['legacy_reference_mismatch']+=1;continue
            if [(c['chunk_id'],c['text'],c['token_count']) for c in old.get('chunk_scores',[])]!=\
               [(c['chunk_id'],c['text'],c['token_count']) for c in g['chunks']]:
                skip['legacy_candidate_mismatch']+=1;continue
            chosen=old.get('selected_chunk_ids')
            if not isinstance(chosen,list) or not chosen or len(set(chosen))!=len(chosen) or not all(
                isinstance(i,int) and not isinstance(i,bool) and 0<=i<len(g['chunks']) for i in chosen):
                skip['legacy_selected_ids_invalid']+=1;continue
            ids=input_ids(tok,' '.join(g['chunks'][i]['text'] for i in chosen),g['question'])
            if len(ids)!=old.get('input_tokens') or len(ids)>INPUT_CAP:
                skip['legacy_prompt_length_mismatch']+=1;continue
            pred=old.get('prediction');n=old.get('generated_tokens');eos=old.get('ended_with_eos')
            if not isinstance(pred,str) or not isinstance(n,int) or isinstance(n,bool) or not 0<=n<=MAX_NEW or not isinstance(eos,bool):
                skip['legacy_prediction_metadata_invalid']+=1;continue
            s.d.check(abs(f1(pred,row['answers'])-old['f1'])<1e-8,'Stored legacy F1 inconsistent with its prediction')
            key=exp.generation_key(ids)
            entry={'prediction':pred,'generated_tokens':n,'ended_with_eos':eos,
                   'legacy_source':filename,'legacy_source_sha256':source_sha,'legacy_source_position':pos}
            if key in index and any(index[key][k]!=entry[k] for k in ('prediction','generated_tokens','ended_with_eos')):
                ambiguous.add(key)
            elif key not in index:index[key]=entry
    for key in ambiguous:index.pop(key,None)
    # Direct FFL original selection must match the source experiment before any new inference.
    for g,old in zip(exp.groups,exp.ffl):
        values=[c['ffl_logprob'] for c in old['chunk_scores']]
        selected,_=select(tok,g,values,'original')
        s.d.check(selected['selected_chunk_ids']==old['selected_chunk_ids'],'Direct FFL selection differs from original rho4')
    s.freeze(exp.base/'legacy_index.json',{'protocol_sha256':exp.protocol_sha,'entries':index})
    s.freeze(exp.base/'asset_verification.json',{'status':'PASSED','protocol_sha256':exp.protocol_sha,'full_model_hashes_verified':True})
    report={'status':'PASSED','protocol_sha256':exp.protocol_sha,'test_records':150,
            'unique_normalized_questions':len({s.d.norm(x['question']) for x in exp.test}),
            'methods':len(METHODS),'orders':len(ORDERS),'planned_prediction_rows':150*len(METHODS)*len(ORDERS),
            'legacy_sources':source_counts,'unambiguous_legacy_inputs':len(index),
            'ambiguous_legacy_inputs_not_reused':len(ambiguous),'legacy_skip_reasons':dict(skip),
            'new_teacher_ffl_scoring_calls':0,'test_selection_uses_answers':False,
            'weighted_weights':exp.weights['weighted']['weights'],'weighted_active_encoders':exp.protocol['weighted_active_encoders']}
    s.freeze(exp.base/'preparation_summary.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2));print('MFQA MULTIGRANULARITY EVAL PREPARATION PASSED',flush=True)

def positions(pilot,worker):
    if pilot:return list(PILOT)
    return [i for i in range(150) if i%2==worker]

def score_path(exp,method,pos):return exp.base/'encoder_scores'/method/f'{pos:04d}.json'

def score_expected(exp,method,pos):
    g=exp.groups[pos]
    return {'protocol_sha256':exp.protocol_sha,'method':method,'sample_id':g['sample_id'],
            'source_position':pos,'candidate_encoder_sha256':s.digest(s.d.jbytes({
                'question':g['question_encoder'],'chunks':[c['encoder'] for c in g['chunks']]}))}

def checked_score(exp,method,pos):
    item=s.cached(score_path(exp,method,pos));expected=score_expected(exp,method,pos)
    s.d.check(all(item.get(k)==v for k,v in expected.items()),'Encoder score cache identity mismatch')
    s.d.check(len(item['scores'])==len(exp.groups[pos]['chunks']) and all(math.isfinite(x) for x in item['scores']),
              'Invalid encoder scores')
    s.d.check(item['student_log_distribution']==t.log_distribution(item['scores'],t.STUDENT_T),'Invalid normalized encoder scores')
    return item

def score(exp,pilot,worker):
    import torch
    from transformers import AutoModel
    exp.verify_assets();exp.stage1.tokenizers();indices=positions(pilot,worker)
    with contextlib.ExitStack() as stack:
        for name in (['worker0','worker1'] if pilot else [f'worker{worker}']):stack.enter_context(s.lock(exp.base,name))
        if not pilot:
            marker=exp.base/'pilot_passed.json'
            s.d.check(marker.is_file() and s.read(marker)['protocol_sha256']==exp.protocol_sha,'Run evaluation pilot first')
        for method in ENCODERS:
            missing=[]
            for pos in indices:
                if score_path(exp,method,pos).exists():checked_score(exp,method,pos)
                else:missing.append(pos)
            if not missing:print(f'ENCODER REUSED: {method}',flush=True);continue
            s.gpu_check(5)
            model_path=exp.stage1.student_path if method=='contriever' else Path(exp.assets[method]['path'])
            model=AutoModel.from_pretrained(str(model_path),local_files_only=True,dtype=torch.float32).to('cuda:0')
            model.eval();calls=[0]
            def hook(*args):calls[0]+=1
            handle=model.register_forward_pre_hook(hook)
            for num,pos in enumerate(missing):
                before=calls[0];torch.cuda.synchronize();started=time.perf_counter()
                with torch.inference_mode():value=s.student_scores(model,exp.groups[pos],exp.stage1.bert.pad_token_id).float().cpu().tolist()
                torch.cuda.synchronize();seconds=time.perf_counter()-started
                s.d.check(all(math.isfinite(x) for x in value),'Non-finite test encoder scores')
                item=dict(score_expected(exp,method,pos),scores=value,
                          student_log_distribution=t.log_distribution(value,t.STUDENT_T),
                          measured_forward_seconds=seconds,encoder_forward_calls=calls[0]-before)
                s.freeze(score_path(exp,method,pos),s.envelope(item))
                if num%10==0:print(f'ENCODER {method}: scored {num+1}/{len(missing)}',flush=True)
            handle.remove();del model;gc.collect();torch.cuda.empty_cache()
        print('ENCODER SCORE PHASE COMPLETE',flush=True)

def ranking_scores(exp,pos):
    records={method:checked_score(exp,method,pos) for method in ENCODERS}
    scores={method:record['scores'] for method,record in records.items()}
    parts=[records[m]['student_log_distribution'] for m in ('single64','single256','single512')]
    scores['uniform']=t.mixture_logp(parts,exp.weights['uniform']['weights'])
    scores['weighted']=t.mixture_logp(parts,exp.weights['weighted']['weights'])
    scores['ffl']=[c['ffl_logprob'] for c in exp.ffl[pos]['chunk_scores']]
    return scores

class Generator:
    def __init__(self,exp,worker):
        self.exp=exp;self.worker=worker;self.model=None;self.probed=False;self.calls=0;self.probe_calls=0

    def get(self):
        if self.model is None:
            import torch
            from transformers import AutoModelForCausalLM
            s.gpu_check(20)
            self.model=AutoModelForCausalLM.from_pretrained(str(self.exp.stage1.teacher_path),local_files_only=True,
                           dtype=torch.float16,use_safetensors=True,device_map={'':0})
            self.model.eval();cfg=self.model.generation_config
            cfg.do_sample=False;cfg.temperature=1.;cfg.top_p=1.;cfg.top_k=50
            s.d.check(cfg.num_beams==1 and cfg.num_return_sequences==1 and cfg.repetition_penalty==1.,'Different generation defaults')
            s.d.check(cfg.eos_token_id==self.exp.stage1.llama.eos_token_id,'EOS mismatch')
            print('GENERATOR LOADED: original Llama-2 FP16 / greedy / max_new_tokens256',flush=True)
        return self.model

    def fresh(self,ids,diagnostic,probe=False):
        import torch
        model=self.get()
        s.d.check(0<len(ids)<=INPUT_CAP and len(ids)+MAX_NEW<=model.config.max_position_embeddings,
                  'Fresh generation input exceeds the frozen model window')
        x=torch.tensor([ids],device='cuda:0')
        if not getattr(self,'finite_checked',False):
            with torch.inference_mode():out=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False)
            if not bool(torch.isfinite(out.logits[0,-1].float()).all().item()):
                diagnostic.parent.mkdir(parents=True,exist_ok=True)
                torch.save({'input_ids':ids,'last_logits':out.logits[0,-1].float().cpu()},diagnostic)
                raise ValueError(f'Non-finite generation logits: {diagnostic}; preserve for diagnosis')
            del out;self.finite_checked=True
        torch.cuda.synchronize();started=time.perf_counter()
        with torch.inference_mode():
            output=model.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=MAX_NEW,
                                  do_sample=False,pad_token_id=self.exp.stage1.llama.eos_token_id)
        torch.cuda.synchronize();elapsed=time.perf_counter()-started
        raw=output[0,len(ids):].tolist()
        result={'prediction':self.exp.stage1.llama.decode(raw,skip_special_tokens=True).strip(),
                'generated_tokens':len(raw),'ended_with_eos':bool(raw and raw[-1]==self.exp.stage1.llama.eos_token_id),
                'raw_generated_ids':raw,'measured_generation_seconds':elapsed}
        if probe:self.probe_calls+=1
        else:self.calls+=1
        return result

    def ensure_probes(self):
        if self.probed:return
        path=self.exp.base/'baseline_probes'/f'worker{self.worker}.json'
        if path.exists():
            item=s.cached(path)
            s.d.check(item['protocol_sha256']==self.exp.protocol_sha and item['status']=='PASSED','Baseline probe identity mismatch')
        else:
            records=[]
            for pos in PILOT:
                old=self.exp.ffl[pos];g=self.exp.groups[pos]
                ids=input_ids(self.exp.stage1.llama,' '.join(g['chunks'][i]['text'] for i in old['selected_chunk_ids']),g['question'])
                value=self.fresh(ids,path.with_suffix('.nonfinite.pt'),probe=True)
                expected={k:old[k] for k in ('prediction','generated_tokens','ended_with_eos')}
                if any(value[k]!=v for k,v in expected.items()):
                    s.freeze(path.with_name(f'worker{self.worker}_mismatch_{pos}.json'),
                             {'source_position':pos,'expected':expected,'actual':value,'input_ids':ids})
                    raise ValueError('Original generation reproduction probe differs; do not reuse legacy predictions')
                records.append({'source_position':pos,'input_key':self.exp.generation_key(ids),'prediction':value['prediction']})
            s.freeze(path,s.envelope({'status':'PASSED','protocol_sha256':self.exp.protocol_sha,'records':records}))
        self.probed=True

def prediction_for(exp,engine,ids,legacy):
    key=exp.generation_key(ids);path=exp.base/'generation_cache'/key[:2]/f'{key}.json'
    with s.lock(exp.base,'generation_'+key):
        if path.exists():value=s.cached(path)
        else:
            engine.ensure_probes()
            if key in legacy:
                value=dict(legacy[key],raw_generated_ids=None,measured_generation_seconds=None,source='verified_legacy')
            else:value=dict(engine.fresh(ids,path.with_suffix('.nonfinite.pt')),source='new_generation')
            value.update({'protocol_sha256':exp.protocol_sha,'input_key':key,'input_ids_sha256':s.digest(s.d.jbytes(ids))})
            s.freeze(path,s.envelope(value))
        s.d.check(value['protocol_sha256']==exp.protocol_sha and value['input_key']==key
                  and value['input_ids_sha256']==s.digest(s.d.jbytes(ids)),'Generation cache prompt identity mismatch')
        s.d.check(isinstance(value['prediction'],str) and isinstance(value['generated_tokens'],int)
                  and 0<=value['generated_tokens']<=MAX_NEW and isinstance(value['ended_with_eos'],bool),'Invalid generation metadata')
        if value['raw_generated_ids'] is not None:
            raw=value['raw_generated_ids']
            s.d.check(len(raw)==value['generated_tokens'] and
                      exp.stage1.llama.decode(raw,skip_special_tokens=True).strip()==value['prediction'],
                      'Raw generated token IDs do not reproduce prediction')
        return key,value

def case_path(exp,pilot,method,order,pos):
    return exp.base/('pilot_v1' if pilot else 'formal_v1')/'records'/method/order/f'{pos:04d}.json'

def generate(exp,pilot,worker):
    exp.verify_assets();tok,_=exp.stage1.tokenizers()
    legacy_obj=s.read(exp.base/'legacy_index.json')
    s.d.check(legacy_obj['protocol_sha256']==exp.protocol_sha,'Legacy index protocol mismatch')
    legacy=legacy_obj['entries'];engine=Generator(exp,0 if pilot else worker)
    with contextlib.ExitStack() as stack:
        for name in (['worker0','worker1'] if pilot else [f'worker{worker}']):stack.enter_context(s.lock(exp.base,name))
        if not pilot:
            marker=exp.base/'pilot_passed.json'
            s.d.check(marker.exists() and s.read(marker)['protocol_sha256']==exp.protocol_sha,'Run evaluation pilot first')
        for pos in positions(pilot,worker):
            row=exp.test[pos];g=exp.groups[pos];scores=ranking_scores(exp,pos)
            for method in METHODS:
                for order in ORDERS:
                    chosen,ids=select(tok,g,scores[method],order)
                    key,pred=prediction_for(exp,engine,ids,legacy)
                    record=dict(chosen,protocol_sha256=exp.protocol_sha,source_position=pos,
                                sample_id=row['sample_id'],question=row['question'],answers=row['answers'],
                                method=method,order=order,input_key=key,prediction=pred['prediction'],
                                generated_tokens=pred['generated_tokens'],ended_with_eos=pred['ended_with_eos'],
                                f1=f1(pred['prediction'],row['answers']),
                                original_context_tokens=g['original_context_tokens'],generation_source=pred['source'],
                                empty_prediction=not pred['prediction'].strip(),
                                hit_generation_limit=pred['generated_tokens']>=MAX_NEW and not pred['ended_with_eos'])
                    s.freeze(case_path(exp,pilot,method,order,pos),s.envelope(record))
                    if pilot:s.freeze(case_path(exp,False,method,order,pos),s.envelope(record))
            print(f'GENERATE sample={pos}: {len(METHODS)*len(ORDERS)} logical cases complete; '
                  f'new_generation_calls_this_process={engine.calls}',flush=True)
        print(f'GENERATION PHASE COMPLETE: new_calls={engine.calls}; fresh_reproduction_probes={engine.probe_calls}',flush=True)

def percentile(values,fraction):
    values=sorted(values);p=(len(values)-1)*fraction;i=math.floor(p);j=math.ceil(p)
    return values[i]+(values[j]-values[i])*(p-i)

def clustered_difference_ci(differences,groups,draws=2000):
    sums=[math.fsum(differences[i] for i in group) for group in groups];counts=list(map(len,groups))
    rng=random.Random(0);samples=[]
    for _ in range(draws):
        indices=[rng.randrange(len(groups)) for _ in groups]
        samples.append(math.fsum(sums[i] for i in indices)/sum(counts[i] for i in indices))
    return [percentile(samples,.025),percentile(samples,.975)]

def aggregate(exp,pilot=False):
    indices=positions(True,None) if pilot else list(range(150))
    all_records={};summary={};generation_keys={};table=['| Method | F1 mean ± SD across orders (%) | Mean context tokens | Selector encoders | Empty | Hit limit |',
                                   '| --- | ---: | ---: | ---: | ---: | ---: |']
    for method in METHODS:
        matrix=[];items=[]
        for order in ORDERS:
            current=[]
            for pos in indices:
                path=case_path(exp,pilot,method,order,pos)
                s.d.check(path.is_file(),f'Incomplete prediction set: {path}')
                record=s.cached(path)
                s.d.check(record['protocol_sha256']==exp.protocol_sha and record['source_position']==pos
                          and record['sample_id']==exp.test[pos]['sample_id'] and record['method']==method
                          and record['order']==order,'Prediction record identity mismatch')
                s.d.check(abs(record['f1']-f1(record['prediction'],exp.test[pos]['answers']))<1e-10,'Cached F1 inconsistent')
                current.append(record['f1']*100);items.append(record)
                generation_keys[record['input_key']]=record['generation_source']
            matrix.append(current)
            if not pilot:
                directory=exp.base/'formal_v1'/method/order
                s.d.write_frozen(directory,{'predictions.jsonl':s.d.lines([s.cached(case_path(exp,False,method,order,pos)) for pos in indices])})
        means=[statistics.mean(v) for v in matrix]
        active=0 if method=='ffl' else (3 if method=='uniform' else exp.protocol['weighted_active_encoders'] if method=='weighted' else 1)
        info={'mean_f1_percent':statistics.mean(means),'population_std_across_orders':statistics.pstdev(means),
              'order_f1_percent':dict(zip(ORDERS,means)),'configs':4,'samples_per_config':len(indices),
              'mean_context_tokens':statistics.mean(r['compressed_context_tokens'] for r in items),
              'mean_input_tokens':statistics.mean(r['input_tokens'] for r in items),
              'mean_retained_chunks':statistics.mean(len(r['selected_chunk_ids']) for r in items),
              'active_encoders':active,'empty_predictions':sum(r['empty_prediction'] for r in items),
              'hit_generation_limit':sum(r['hit_generation_limit'] for r in items)}
        summary[method]=info;all_records[method]=matrix
        table.append(f'| {LABELS[method]} | {info["mean_f1_percent"]:.4f} ± {info["population_std_across_orders"]:.4f} | '
                     f'{info["mean_context_tokens"]:.2f} | {active if method!="ffl" else "target LLM"} | '
                     f'{info["empty_predictions"]} | {info["hit_generation_limit"]} |')
    output={'status':'PASSED','protocol_sha256':exp.protocol_sha,'version':VERSION,'pilot':pilot,
            'methods':summary,'prediction_rows':len(METHODS)*len(ORDERS)*len(indices),
            'unique_generation_inputs':len(generation_keys),
            'successful_unique_new_generations':sum(v=='new_generation' for v in generation_keys.values()),
            'unique_legacy_generation_inputs_reused':sum(v=='verified_legacy' for v in generation_keys.values()),
            'training_seeds':1,'new_teacher_ffl_calls':0,'weighted_weights':exp.weights['weighted']['weights'],
            'note':'SD is across context order configurations, not repeated training seeds. All empty/capped answers retained.'}
    directory=exp.base/('pilot_v1' if pilot else 'formal_v1')
    if not pilot:
        clusters=defaultdict(list)
        for pos,row in enumerate(exp.test):clusters[s.d.norm(row['question'])].append(pos)
        groups=[clusters[key] for key in sorted(clusters)]
        s.d.check(len(groups)==149,'Unexpected normalized-question cluster count')
        pairs=[('joint','single256'),('joint','sequential'),('uniform','single256'),('weighted','uniform')]
        results=[];pair_table=['| Contrast | ΔF1 (pp) | 95% paired question-cluster bootstrap interval |',
                              '| --- | ---: | --- |']
        for left,right in pairs:
            differences=[statistics.mean(all_records[left][order][i]-all_records[right][order][i] for order in range(4))
                         for i in range(150)]
            value=statistics.mean(differences);ci=clustered_difference_ci(differences,groups)
            results.append({'left':left,'right':right,'mean_difference_pp':value,'ci95':ci})
            pair_table.append(f'| {LABELS[left]} − {LABELS[right]} | {value:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] |')
        output['paired_comparisons']=results
        output['bootstrap']={'clusters':149,'records':150,'draws':2000,'seed':0,'type':'paired question-cluster percentile',
                             'multiplicity_adjusted':False,'duplicates_preserved_in_main_metrics':True}
        s.freeze(directory/'paired_comparisons.json',{'protocol_sha256':exp.protocol_sha,'comparisons':results,'bootstrap':output['bootstrap']})
        s.d.write_frozen(directory/'tables',{'main_table.md':'\n'.join(table).encode()+b'\n',
                                           'paired_table.md':'\n'.join(pair_table).encode()+b'\n'})
    s.freeze(directory/'summary.json',output)
    if pilot:s.freeze(exp.base/'pilot_passed.json',{'status':'PASSED','protocol_sha256':exp.protocol_sha,
                              'prediction_rows':output['prediction_rows'],'source_positions':list(PILOT),
                              'no_f1_or_empty_or_truncation_based_filtering':True})
    print('\n'.join(table))
    print('MFQA MULTIGRANULARITY '+('EVALUATION PILOT PASSED' if pilot else 'FORMAL ANSWER EVALUATION PASSED'),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','score','generate','summarize'])
    parser.add_argument('--root',default='/home/feiyang/xle/efficrag_reproduction')
    choice=parser.add_mutually_exclusive_group();choice.add_argument('--pilot',action='store_true');choice.add_argument('--worker',type=int,choices=[0,1])
    args=parser.parse_args();exp=Experiment(args.root)
    if args.mode=='prepare':
        with s.lock(exp.base,'prepare'):prepare(exp)
    elif args.mode in ('score','generate'):
        s.d.check(args.pilot or args.worker is not None,'Choose --pilot or --worker')
        (score if args.mode=='score' else generate)(exp,args.pilot,args.worker)
    else:
        with s.lock(exp.base,'aggregate'):aggregate(exp,args.pilot)

if __name__=='__main__':main()
