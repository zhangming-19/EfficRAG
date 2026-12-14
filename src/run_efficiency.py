#!/usr/bin/env python3
"""Audit historical costs, measure one complete offline replay and uncached online requests."""
import argparse
from collections import Counter, defaultdict
import contextlib
import copy
from datetime import datetime, timezone
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import sys
import time

# Existing scripts are imported from the server project, never overwritten.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'multigranularity_ablation'))
import run_stage1 as s
import run_stage2 as t
import run_stage3 as v

VERSION='full_pipeline_efficiency_joint_mfqa30_v1'
OLD_PROTOCOL='de107b8e8f340db6d50786f5245c145589549d9cd179e765804000be05c020a1'
CODE_SHA={'run_stage1.py':'d31d11295c32192ff6519d58201d6d099ec190df46f99b68dc484e5a25b1cf79',
          'run_stage2.py':'1989eb701d0b08de5131a1cd3991fe0ea0c40ab05fef50408bff8bcca8487387',
          'run_stage3.py':'7ca0dc83b284d7298a879ce164b9e9e55dd5fafdbde1646367ef428fc641967a'}
METHODS=('direct_ffl','student_joint')
LABELS={'direct_ffl':'Direct online FFL','student_joint':'Distilled Contriever (joint)'}


def sha_obj(value):return s.digest(s.d.jbytes(value))
def now():return datetime.now(timezone.utc).isoformat()


def gpu_identity():
    import torch
    import importlib.metadata
    device=torch.cuda.get_device_properties(0)
    return {'name':device.name,'total_memory_gib':device.total_memory/2**30,
            'uuid':str(getattr(device,'uuid','unavailable')),
            'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
            'torch':torch.__version__,'cuda_runtime':torch.version.cuda,
            'transformers':importlib.metadata.version('transformers')}


def sample_workload(rows,groups):
    # No F1/teacher scores used; choose unique questions and balance candidate-count terciles.
    seen=set();eligible=[]
    for pos,row in enumerate(rows):
        key=s.d.norm(row['question'])
        if key not in seen:eligible.append(pos);seen.add(key)
    s.d.check(len(eligible)==149,'Unique MFQA question population changed')
    eligible.sort(key=lambda i:(len(groups[i]['chunks']),i))
    bins=[eligible[len(eligible)*j//3:len(eligible)*(j+1)//3] for j in range(3)]
    rng=random.Random(0);selected=[];pilot=[]
    for band in bins:
        chosen=sorted(rng.sample(band,10));selected+=chosen;pilot.append(chosen[0])
    selected=sorted(selected)
    orders=[]
    for repeat in range(3):
        order=selected.copy();random.Random(100+repeat).shuffle(order);orders.append(order)
    return {'positions':selected,'pilot_positions':pilot,'repeat_orders':orders,
            'sampling':'seed0;10 per candidate-count tercile among149 unique questions; no score/answer filtering',
            'bins':[{'population':len(band),'min_chunks':len(groups[band[0]]['chunks']),
                     'max_chunks':len(groups[band[-1]]['chunks'])} for band in bins]}


def bytes_tree(path):
    if not path.exists():return {'bytes':0,'files':0,'exists':False}
    files=[path] if path.is_file() else [p for p in path.rglob('*') if p.is_file()]
    return {'bytes':sum(p.stat().st_size for p in files),'files':len(files),'exists':True}


def parse_teacher_log(text):
    rows=[]
    for line in text.splitlines():
        match=re.search(r'FFL (train|validation) L=(\d+) pos=(\d+) chunks=(\d+) cache_hits=(\d+)',line)
        if match:
            split,size,pos,count,hits=match.groups()
            rows.append({'split':split,'length':int(size),'position':int(pos),'chunks':int(count),'cache_hits':int(hits)})
    finishes=[tuple(map(int,x)) for x in re.findall(r'TEACHER WORKER FINISHED: groups=(\d+) new_forward_calls=(\d+)',text)]
    return {'group_rows':rows,'finish_lines':finishes,
            'logged_chunks':sum(r['chunks'] for r in rows),'logged_cache_hits':sum(r['cache_hits'] for r in rows),
            'logged_new_calls':sum(calls for _,calls in finishes)}


class Experiment:
    def __init__(self,root):
        for name,h in CODE_SHA.items():
            path=Path(s.__file__).parent/name
            s.d.check(s.d.sha(path)==h,f'Existing {name} changed; provide latest script, do not bypass the guard')
        self.old=v.Experiment(root);self.old.verify_assets()
        s.d.check(self.old.protocol_sha==OLD_PROTOCOL,'Old evaluation protocol changed')
        self.root,self.native=self.old.root,self.old.stage1
        self.base=self.root/'results/efficiency_pipeline/joint_mfqa30_v1'
        self.workload=sample_workload(self.old.test,self.old.groups)
        self.logs={
            'teacher_A':self.native.base/'logs/teacher_A.log',
            'teacher_B':self.native.base/'logs/teacher_B.log',
            'joint':self.old.stage2.base/'logs/joint.log'}
        for p in self.logs.values():s.d.check(p.is_file(),f'Missing historical log: {p}')
        self.protocol={'version':VERSION,'implementation_sha256':s.d.sha(Path(__file__)),
            'dependency_sha256':CODE_SHA,'old_evaluation_protocol_sha256':OLD_PROTOCOL,
            'teacher_model':self.native.models['teacher'],'production_student':self.old.assets['joint'],
            'historical_logs':{name:{'path':str(p),'sha256':s.d.sha(p)} for name,p in self.logs.items()},
            'workload':self.workload,'online':{'samples':30,'repeats':3,'length':256,'rho':4,'order':'original',
                'methods':list(METHODS),'batching':'serial requests; encoder window microbatch8; no request concurrency',
                'cache':'no score, vector, selection or answer cache; rebuild chunks from raw article every request',
                'generation':self.old.protocol['generation'],'resident_models':'one Llama for scoring+generation; student method adds one FP32 encoder',
                'latency_scope':'from raw in-memory question/article to decoded answer, excluding metric calculation and benchmark log writes',
                'excluded_shared_frontend':'retrieval/corpus search and disk/network request ingress are not part of these fixed-candidate experiments',
                'throughput':'serial service throughput N/sum(request service times); report batch-wall throughput separately',
                'cold_load_and_warmup':'reported separately; not included in warm request latency',
                'filesystem_cache':'OS page cache not flushed; model load is a fresh-process load, not a guaranteed cold-disk load',
                'warmup_requests':2,'fresh_reproduction_probes':list(v.PILOT)},
            'offline':{'granularities':[64,256,512],'train_questions':300,'validation_questions':50,
                'teacher_cases':12577,'training':'one joint model;150 updates/3600 native KL terms; same optimizer and validation/checkpoint policy',
                'scope':'from frozen local train/validation cohort to selected student; native tokenization, model loads, label serialization, '
                        'all five checkpoints, validation, final checkpoint roundtrip and cleanup included',
                'exclusions':'downloads, environment installation, manual annotation, experimental ablation searches and Python process/provenance setup',
                'gpu_hours':'single reserved GPU; sum of measured stage wall seconds/3600, including CPU preprocessing/wait during this reserved workflow; '
                            'not CUDA-kernel active hours or historical two-GPU elapsed time',
                'replay':'fresh isolated attempt; no label cache hits, no trained checkpoint resume; not used to replace production model'},
            'memory':'track Torch allocated/reserved peaks, capturing peaks before internal resets; shared generator memory included',
            'break_even':'complete offline reserved-GPU seconds / difference in uncached per-query GPU-wall seconds; report whole request and selector-only views',
            'quality':'report measured30-query F1 and previously completed150-query original-order F1; no quality-equivalence claim',
            'seed':0,'bootstrap':{'draws':2000,'seed':0,'unit':'30 paired questions after averaging3 repeats',
                                'scope':'conditional on one measured offline build; does not capture offline-run or training-seed variability'},
            'cost_currency':'GPU hours; no invented cloud price or dollar cost'}
        self.protocol_sha=sha_obj(self.protocol)
        s.freeze(self.base/'protocol.json',self.protocol)

    def audit_required(self):
        item=s.read(self.base/'audit.json')
        s.d.check(item['protocol_sha256']==self.protocol_sha and item['status']=='PASSED','Run CPU audit first')
        return item


def audit(exp):
    exp.old.verify_assets(full=True)
    parsed={name:parse_teacher_log(p.read_text()) for name,p in exp.logs.items() if name.startswith('teacher')}
    logged={}
    for item in parsed.values():
        s.d.check(len(item['finish_lines'])==1,'Teacher log contains multiple runs; inspect before accounting')
        for row in item['group_rows']:
            key=(row['split'],row['length'],row['position'])
            s.d.check(key not in logged,'Duplicate historical teacher group');logged[key]=row
        s.d.check(sum(x['chunks']-x['cache_hits'] for x in item['group_rows'])==item['logged_new_calls'],
                  'Log new calls do not reconcile')
    totals=defaultdict(lambda:{'groups':0,'chunks':0,'historical_forward_seconds':0.,'question_tokens':0})
    expected_fingerprints={};count=0
    for split in ('train','validation'):
        for length in s.GRANULARITIES:
            for group in exp.native.load_groups(split,length):
                key=(split,length,group['source_position'])
                s.d.check(key in logged and logged[key]['chunks']==len(group['chunks']),'Historical log/candidate mismatch')
                directory=exp.native.base/'teacher_cache'/split/f'L{length}'/f'{group["source_position"]:04d}'
                dist=s.get_distribution(exp.native,group)
                s.d.check(len(dist['ffl_logprobs'])==len(group['chunks']),'Historical distribution length changed')
                info=totals[(split,length)];info['groups']+=1
                for chunk,score in zip(group['chunks'],dist['ffl_logprobs']):
                    path=directory/f'{chunk["chunk_id"]:04d}.json';r=s.cached(path)
                    s.d.check(r['protocol_sha256']==exp.native.protocol_sha and r['sample_id']==group['sample_id']
                              and r['chunk_id']==chunk['chunk_id'] and r['ffl_logprob']==score
                              and r['teacher_input_sha256']==chunk['teacher_input_sha256'], 'Historical label identity changed')
                    seconds=r['measured_forward_seconds']
                    s.d.check(math.isfinite(seconds) and seconds>0,'Missing/invalid historical forward timing')
                    s.d.check(abs(math.fsum(r['question_token_logprobs'])-score)<=max(1e-4,abs(score)*1e-5),
                              'Historical raw log probabilities inconsistent')
                    info['chunks']+=1;info['historical_forward_seconds']+=seconds
                    info['question_tokens']+=r['question_token_count'];count+=1
                    expected_fingerprints[str(path.relative_to(exp.native.base))]=s.d.sha(path)
    s.d.check(count==12577 and len(logged)==1050,'Incomplete label accounting')
    new=sum(x['logged_new_calls'] for x in parsed.values());hits=sum(x['logged_cache_hits'] for x in parsed.values())
    s.d.check(new==12474 and hits==103 and new+hits==count,'Unexpected reviewed log totals')
    joint=exp.old.training['formal_models']['joint']
    storage={
        'historical_teacher_cache':bytes_tree(exp.native.base/'teacher_cache'),
        'prepared_native_tokens_including_test':bytes_tree(exp.native.prepared),
        'joint_training_artifacts_all_checkpoints':bytes_tree(exp.old.stage2.base/'formal_v1/joint'),
        'deployment_selected_student_model':bytes_tree(Path(joint['selected_checkpoint'])/'model'),
        'shared_base_generator_weights_and_tokenizers':bytes_tree(exp.native.teacher_path)}
    output={'status':'PASSED','protocol_sha256':exp.protocol_sha,'model_inference_calls':0,
            'unique_successful_teacher_cases':count,'historical_formal_new_calls':new,'historical_pilot_cases_reused':hits,
            'forward_count_scope':'Successful retained label cases reconciled with the two formal logs; unrelated probes/failed historical attempts not recoverable.',
            'teacher_by_split_and_granularity':[dict(split=k[0],length=k[1],**value) for k,value in sorted(totals.items())],
            'historical_teacher_forward_seconds':sum(x['historical_forward_seconds'] for x in totals.values()),
            'historical_training_compute_seconds':joint['measured_train_seconds_excluding_validation_io'],
            'historical_training_peak_allocated_gib':joint['peak_allocated_gib'],
            'historical_full_offline_seconds':None,
            'missing_historical_fields':['full label wall time including load/tokenization/serialization','full training wall time including validation/checkpoint IO','teacher peak memory'],
            'historical_full_time_reconstructable':False,'storage':storage,'workload':exp.workload,
            'teacher_cache_fingerprints_sha256':sha_obj(expected_fingerprints),
            'note':'Forward-only sums and optimizer-only times are incomplete components, NOT full pipeline GPU hours. '
                   'Reference full replay is required for the primary break-even estimate.'}
    s.freeze(exp.base/'audit.json',output)
    print(json.dumps(output,ensure_ascii=False,indent=2));print('EFFICIENCY CPU AUDIT PASSED: no model inference',flush=True)


class PeakTracker:
    def __enter__(self):
        import torch
        self.cuda=torch.cuda;self.allocated=0;self.reserved=0
        self.reset=self.cuda.reset_peak_memory_stats;self.reset(0)
        def intercepted(*args,**kwargs):
            self.capture();return self.reset(*args,**kwargs)
        self.cuda.reset_peak_memory_stats=intercepted
        return self
    def capture(self):
        self.allocated=max(self.allocated,self.cuda.max_memory_allocated(0))
        self.reserved=max(self.reserved,self.cuda.max_memory_reserved(0))
    def __exit__(self,*args):
        self.capture();self.cuda.reset_peak_memory_stats=self.reset
    def report(self):return {'peak_allocated_gib':self.allocated/2**30,'peak_reserved_gib':self.reserved/2**30}


def profile_path(exp,name,pilot):return exp.base/('pilot_v1' if pilot else 'formal_v1')/'profiles'/f'{name}.json'


def measured(exp,name,pilot,operation,gpu=True):
    exp.audit_required();report_path=profile_path(exp,name,pilot)
    if report_path.exists():
        result=s.read(report_path)
        s.d.check(result['protocol_sha256']==exp.protocol_sha and result['status']=='PASSED' and result['pilot']==pilot,
                  'Stored profile identity changed')
        print(f'REUSED MEASURED PROFILE: {name}; original elapsed={result["wall_seconds"]:.3f}s (not zero)',flush=True)
        return result
    if not pilot:
        marker=s.read(exp.base/'pilot_passed.json')
        s.d.check(marker['protocol_sha256']==exp.protocol_sha,'Run efficiency pilot first')
    if name=='offline_training' and not pilot:
        s.d.check(shutil.disk_usage(exp.root).free/2**30>=10,
                  'Need10 GiB free for isolated training/checkpoints; no existing artifacts deleted')
    parent=exp.base/('pilot_v1' if pilot else 'formal_v1')/'attempts'/name
    parent.mkdir(parents=True,exist_ok=True)
    number=1
    while (parent/f'attempt_{number:03d}').exists():number+=1
    work=parent/f'attempt_{number:03d}';work.mkdir()
    if gpu:
        import torch
        s.gpu_check(22);s.seed_all()
    started=now();begin=time.perf_counter()
    try:
        with PeakTracker() if gpu else contextlib.nullcontext() as peaks:
            detail=operation(work)
            if gpu:torch.cuda.synchronize()
        result={'status':'PASSED','protocol_sha256':exp.protocol_sha,'name':name,'pilot':pilot,
                'work_directory':str(work),'started_utc':started,'ended_utc':now(),
                'wall_seconds':time.perf_counter()-begin,'reserved_gpus':1,
                'gpu_model_phase':gpu,'memory':peaks.report() if gpu else None,
                'hardware':gpu_identity() if gpu else None,'details':detail}
        s.freeze(report_path,result)
        print(f'MEASURED {name}: {result["wall_seconds"]:.3f}s memory={result["memory"]}',flush=True)
        return result
    except BaseException as error:
        # Interrupted attempts are not mixed into a supposedly complete cold run.
        s.freeze(work/'failed_attempt.json',{'protocol_sha256':exp.protocol_sha,'started_utc':started,
                 'ended_utc':now(),'elapsed_seconds':time.perf_counter()-begin,'error':repr(error),
                 'note':'Preserved; next command starts a separate full attempt for this stage.'})
        raise


def build_native(exp,work,pilot):
    tok,bert=exp.native.tokenizers();files={};stats=[]
    for split in ('train','validation'):
        rows=exp.native.source[split]
        ids=[tok.encode(row['article'],add_special_tokens=False) for row in rows]
        selected=set(range(len(rows)))
        if pilot:
            train_ids,val_ids=exp.native.pilot_ids()
            selected={i for i,row in enumerate(rows) if row['sample_id'] in (train_ids if split=='train' else val_ids)}
        for length in s.GRANULARITIES:
            old=exp.native.load_groups(split,length);groups=[]
            for pos in sorted(selected):
                row=rows[pos];chunks=[]
                for start in range(0,len(ids[pos]),length):
                    chunk_ids=ids[pos][start:start+length];text=tok.decode(chunk_ids,skip_special_tokens=True)
                    prefix,question=s.score_inputs(tok,text,row['question'])
                    chunks.append({'chunk_id':len(chunks),'text':text,'token_count':len(chunk_ids),
                        'source_start_token':start,'source_end_token':start+len(chunk_ids),
                        'teacher_input_sha256':sha_obj(prefix+question),'teacher_input_tokens':len(prefix)+len(question),
                        'encoder':s.encoder_windows(bert,text)})
                group={'sample_id':row['sample_id'],'question':row['question'],'split':split,'length':length,
                       'source_position':pos,'original_context_tokens':len(ids[pos]),
                       'question_encoder':s.encoder_windows(bert,row['question']),'chunks':chunks}
                s.d.check(group==old[pos],'Fresh native preprocessing differs from the frozen training inputs')
                groups.append(group)
            files[f'{split}_L{length}.jsonl']=s.d.lines(groups)
            stats.append({'split':split,'length':length,'groups':len(groups),'chunks':sum(len(g['chunks']) for g in groups)})
    s.d.write_frozen(work/'native',files)
    return {'native_directory':str(work/'native'),'statistics':stats,
            'file_sha256':{name:s.digest(raw) for name,raw in files.items()},'test_data_preprocessed':False,
            'new_teacher_forward_calls':0,'note':'No test tokenization charged to offline construction; frozen local cohort is the input boundary.'}


def native_from_profile(exp,pilot):
    item=s.read(profile_path(exp,'offline_prepare',pilot))
    s.d.check(item['status']=='PASSED' and item['protocol_sha256']==exp.protocol_sha,'Native replay preparation missing')
    directory=Path(item['details']['native_directory'])
    for name,h in item['details']['file_sha256'].items():s.d.check(s.d.sha(directory/name)==h,'Replay native file changed')
    return directory


def label_replay(exp,work,pilot):
    directory=native_from_profile(exp,pilot)
    replay=copy.copy(exp.native);replay.base=work/'label_cache'
    holder=[None];groups=0;chunks=0;maximum_difference=0.
    for split in ('train','validation'):
        for length in s.GRANULARITIES:
            for group in s.rows(directory/f'{split}_L{length}.jsonl'):
                # Every attempt has an empty label destination; no old scoring cache is read to avoid work.
                s.score_group(replay,group,holder);groups+=1;chunks+=len(group['chunks'])
                old=s.get_distribution(exp.native,group)['ffl_logprobs']
                fresh=s.get_distribution(replay,group)['ffl_logprobs']
                maximum_difference=max(maximum_difference,max(abs(a-b) for a,b in zip(old,fresh)))
    s.d.check(holder[0] is not None and holder[0].calls==chunks,'Fresh offline labeling did not score every chunk')
    if not pilot:s.d.check(groups==1050 and chunks==12577,'Full replay has wrong teacher case count')
    del holder;gc.collect()
    import torch
    torch.cuda.empty_cache()
    return {'label_cache_directory':str(replay.base),'native_directory':str(directory),
            'question_granularity_groups':groups,'target_model_forward_passes':chunks,'cache_hits':0,
            'max_abs_logFFL_difference_vs_original':maximum_difference,
            'storage':bytes_tree(replay.base),'note':'Cost replay labels are isolated and never replace original supervision.'}


def training_replay(exp,work,pilot):
    clone=copy.copy(exp.old.stage2);clone.base=work/'training'
    clone.stage1=copy.copy(exp.native);clone.stage1.tokenizers()
    if not pilot:
        labels=s.read(profile_path(exp,'offline_labels',False))
        s.d.check(labels['protocol_sha256']==exp.protocol_sha and labels['details']['target_model_forward_passes']==12577,
                  'Complete fresh offline labels before training replay')
        cache=copy.copy(exp.native);cache.base=Path(labels['details']['label_cache_directory'])
        native=Path(labels['details']['native_directory'])
        clone.groups={length:s.rows(native/f'train_L{length}.jsonl') for length in s.GRANULARITIES}
        clone.validation=s.rows(native/'validation_L256.jsonl')
        clone.distributions={(length,g['source_position']):t.log_distribution(s.get_distribution(cache,g)['ffl_logprobs'],5.)
                             for length,groups in clone.groups.items() for g in groups}
        clone.val_targets=[t.log_distribution(s.get_distribution(cache,g)['ffl_logprobs'],5.) for g in clone.validation]
    # Preserve the reviewed training algorithm; the original passed technical pilot is reused,
    # and this efficiency package has its own real training pilot as an additional requirement.
    s.freeze(clone.base/'protocol.json',clone.protocol)
    s.freeze(clone.base/'plan.json',s.read(exp.old.stage2.base/'plan.json'))
    if not pilot:s.freeze(clone.base/'pilot_passed.json',s.read(exp.old.stage2.base/'pilot_passed.json'))
    t.train(clone,'joint',pilot)
    report=s.read(clone.base/('pilot_v1' if pilot else 'formal_v1')/'joint/summary.json')
    expected=3 if pilot else 150
    s.d.check(report['optimizer_updates']==expected and report['native_loss_terms']==24*expected,'Training replay budget differs')
    selected=Path(report['selected_checkpoint'])/'model'
    detail={'optimizer_updates':expected,'native_loss_terms':24*expected,'selected_step':report['selected_step'],
            'optimizer_only_seconds':report['measured_train_seconds_excluding_validation_io'],
            'validation_checkpoints':len(report['validation_history']),'checkpoint_roundtrip_max_abs_diff':report['checkpoint_roundtrip_max_abs_diff'],
            'all_training_artifacts':bytes_tree(clone.base),'selected_deployment_model':bytes_tree(selected),
            'selected_checkpoint':str(selected),'target_model_forward_passes':0,
            'production_model_replaced':False,'note':'Outer timer includes initialization/validation/checkpoint serialization/reload/cleanup, not just optimizer steps.'}
    import torch
    gc.collect();torch.cuda.empty_cache()
    return detail


def new_query(exp,pos,student):
    tok=exp.native.llama;row=exp.old.test[pos];ids=tok.encode(row['article'],add_special_tokens=False)
    chunks=[]
    for start in range(0,len(ids),256):
        part=ids[start:start+256];text=tok.decode(part,skip_special_tokens=True)
        chunk={'chunk_id':len(chunks),'text':text,'token_count':len(part)}
        if student:chunk['encoder']=s.encoder_windows(exp.native.bert,text)
        chunks.append(chunk)
    g={'sample_id':row['sample_id'],'question':row['question'],'chunks':chunks,'original_context_tokens':len(ids)}
    if student:g['question_encoder']=s.encoder_windows(exp.native.bert,row['question'])
    s.d.check([(c['chunk_id'],c['text'],c['token_count']) for c in chunks]==
              [(c['chunk_id'],c['text'],c['token_count']) for c in exp.old.groups[pos]['chunks']],
              'Uncached online native chunks differ from the frozen evaluation')
    return g


def direct_scores(model,tok,group):
    import torch
    values=[]
    for chunk in group['chunks']:
        prefix,question=s.score_inputs(tok,chunk['text'],group['question'])
        s.d.check(len(prefix)+len(question)<=4096,'Teacher scoring input exceeds window')
        x=torch.tensor([prefix+question],device='cuda:0')
        with torch.inference_mode():
            out=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False)
            logits=out.logits[0,len(prefix)-1:len(prefix)-1+len(question)].float()
            s.d.check(bool(torch.isfinite(logits).all().item()),'Non-finite online FFL logits; no dtype fallback')
            value=torch.log_softmax(logits,dim=-1).gather(1,torch.tensor(question,device='cuda:0')[:,None]).sum()
            values.append(float(value.item()))
        del out,logits,x,value
    return values


def online(exp,work,pilot,method):
    import torch
    from transformers import AutoModel
    exp.native.tokenizers();student=None
    begin=time.perf_counter();engine=v.Generator(exp.old,0);model=engine.get()
    if method=='student_joint':
        student=AutoModel.from_pretrained(exp.old.assets['joint']['path'],local_files_only=True,dtype=torch.float32).to('cuda:0')
        student.eval()
        for p in student.parameters():p.requires_grad_(False)
    torch.cuda.synchronize();load_seconds=time.perf_counter()-begin
    target_count=[0];student_count=[0]
    h1=model.register_forward_pre_hook(lambda *args:target_count.__setitem__(0,target_count[0]+1))
    h2=student.register_forward_pre_hook(lambda *args:student_count.__setitem__(0,student_count[0]+1)) if student else None
    # Exact generator checks use fresh inference, never previously saved answers.
    for pos in v.PILOT:
        old=exp.old.ffl[pos];g=exp.old.groups[pos]
        context=' '.join(g['chunks'][i]['text'] for i in old['selected_chunk_ids'])
        ids=v.input_ids(exp.native.llama,context,g['question'])
        prediction=engine.fresh(ids,work/f'probe_{pos}.nonfinite.pt',probe=True)
        s.d.check(all(prediction[k]==old[k] for k in ('prediction','generated_tokens','ended_with_eos')),
                  'Fresh generation reproduction differs; preserve diagnostics before benchmarking')
    def query(pos):
        torch.cuda.synchronize();started=time.perf_counter()
        g=new_query(exp,pos,student is not None)
        prepared=time.perf_counter();a=target_count[0];b=student_count[0]
        if student is None:scores=direct_scores(model,exp.native.llama,g)
        else:
            with torch.inference_mode():scores=s.student_scores(student,g,exp.native.bert.pad_token_id).float().cpu().tolist()
        torch.cuda.synchronize();scored=time.perf_counter()
        s.d.check(all(math.isfinite(x) for x in scores),'Non-finite ranking scores')
        scoring_calls=target_count[0]-a;encoder_calls=student_count[0]-b
        if student is None:s.d.check(scoring_calls==len(g['chunks']),'Unexpected online FFL forward count')
        else:s.d.check(scoring_calls==0 and encoder_calls>0,'Student selection unexpectedly calls target model')
        chosen,ids=v.select(exp.native.llama,g,scores,'original')
        selected=time.perf_counter();before=target_count[0]
        pred=engine.fresh(ids,work/f'query_{pos}.nonfinite.pt')
        torch.cuda.synchronize();ended=time.perf_counter()
        return dict(chosen,source_position=pos,sample_id=g['sample_id'],question=g['question'],
                    prediction=pred['prediction'],generated_tokens=pred['generated_tokens'],ended_with_eos=pred['ended_with_eos'],
                    preprocess_seconds=prepared-started,scoring_seconds=scored-prepared,
                    packing_seconds=selected-scored,selector_seconds=selected-started,
                    generation_seconds=ended-selected,end_to_end_seconds=ended-started,
                    target_scoring_forward_passes=scoring_calls,student_forward_passes=encoder_calls,
                    target_generation_forward_passes=target_count[0]-before)
    warm=exp.workload['pilot_positions'][:2]
    for pos in warm:query(pos)
    warm_target,warm_student=target_count[0],student_count[0]
    torch.cuda.reset_peak_memory_stats(0)
    records=[];orders=[exp.workload['pilot_positions']] if pilot else exp.workload['repeat_orders']
    batch_started=time.perf_counter()
    for repeat,indices in enumerate(orders):
        for pos in indices:
            record=query(pos)
            # F1 and benchmark output IO are outside the timed service interval.
            record.update(repeat=repeat,method=method,f1=v.f1(record['prediction'],exp.old.test[pos]['answers']))
            record['empty_prediction']=not record['prediction'].strip()
            record['hit_generation_limit']=record['generated_tokens']>=256 and not record['ended_with_eos']
            records.append(record)
            s.freeze(work/'requests'/f'r{repeat}_{pos:04d}.json',s.envelope(record))
            print(f'ONLINE {method} repeat={repeat} pos={pos} chunks={record["num_chunks"]} '
                  f'select={record["selector_seconds"]:.4f}s total={record["end_to_end_seconds"]:.4f}s',flush=True)
    batch_wall=time.perf_counter()-batch_started
    request_memory={'peak_allocated_gib':torch.cuda.max_memory_allocated(0)/2**30,
                    'peak_reserved_gib':torch.cuda.max_memory_reserved(0)/2**30}
    h1.remove()
    if h2:h2.remove()
    del student,model,engine;gc.collect();torch.cuda.empty_cache()
    device=torch.cuda.get_device_properties(0)
    return {'method':method,'requests':records,'model_load_seconds':load_seconds,
            'request_memory':request_memory,'batch_wall_seconds_including_benchmark_writes':batch_wall,
            'probe_and_warmup_target_forward_passes':warm_target,'probe_and_warmup_student_forward_passes':warm_student,
            'fresh_reproduction_probes':3,'warmup_requests':2,'cache_hits':0,
            'device':{'name':device.name,'total_memory_gib':device.total_memory/2**30},
            'selector_checkpoint_used':exp.old.assets['joint']['path'] if method=='student_joint' else None}


def pilot_summary(exp):
    names=['offline_prepare','offline_labels','offline_training','online_direct_ffl','online_student_joint']
    reports=[s.read(profile_path(exp,name,True)) for name in names]
    s.d.check(all(x['status']=='PASSED' and x['protocol_sha256']==exp.protocol_sha and x['pilot'] for x in reports),
              'Incomplete efficiency pilot')
    s.d.check(reports[2]['details']['optimizer_updates']==3,'Training pilot not completed')
    for item in reports[-2:]:s.d.check(len(item['details']['requests'])==3 and item['details']['cache_hits']==0,'Online pilot incomplete')
    result={'status':'PASSED','protocol_sha256':exp.protocol_sha,'profiles':names,
            'no_f1_speedup_or_truncation_threshold':True,'pilot_costs_used_for_formal_break_even':False}
    s.freeze(exp.base/'pilot_passed.json',result)
    print('FULL PIPELINE EFFICIENCY PILOT PASSED',flush=True)


def describe(values):
    return {'mean':statistics.mean(values),'median':statistics.median(values),
            'p95':v.percentile(values,.95),'min':min(values),'max':max(values)}


def break_even(offline,direct,student):
    saving=direct-student
    return {'offline_gpu_seconds':offline,'saving_gpu_seconds_per_query':saving,
            'queries':math.ceil(offline/saving) if saving>0 else None,
            'finite':saving>0}


def paired_saving(a,b,field):
    def average(rows):
        grouped=defaultdict(list)
        for row in rows:grouped[row['source_position']].append(row[field])
        s.d.check(all(len(x)==3 for x in grouped.values()) and len(grouped)==30,'Incomplete repeated workload')
        return {pos:statistics.mean(value) for pos,value in grouped.items()}
    left,right=average(a),average(b)
    s.d.check(set(left)==set(right),'Methods benchmark different questions')
    diff=[left[pos]-right[pos] for pos in sorted(left)]
    interval=v.clustered_difference_ci(diff,[[i] for i in range(len(diff))])
    return statistics.mean(diff),interval


def summarize(exp):
    exp.audit_required();profiles={}
    for name in ['offline_prepare','offline_labels','offline_training','online_direct_ffl','online_student_joint']:
        item=s.read(profile_path(exp,name,False))
        s.d.check(item['status']=='PASSED' and item['protocol_sha256']==exp.protocol_sha and not item['pilot'],
                  f'Incomplete formal profile: {name}')
        profiles[name]=item
    offline=sum(profiles[name]['wall_seconds'] for name in ('offline_prepare','offline_labels','offline_training'))
    s.d.check(profiles['offline_labels']['details']['target_model_forward_passes']==12577 and
              profiles['offline_training']['details']['optimizer_updates']==150,'Formal offline work incomplete')
    reports={};online_table=['| Method | F1 (150 questions, original order, %) | Selector mean (s/query) | End-to-end mean (s/query) | Serial queries/s | Peak allocated / reserved (GiB) |',
                            '| --- | ---: | ---: | ---: | ---: | ---: |']
    for method in METHODS:
        detail=profiles['online_'+method]['details'];records=detail['requests']
        s.d.check(len(records)==90 and detail['cache_hits']==0,'Formal online needs30 questions x3 repeats and zero cache hits')
        for repeat in range(3):
            s.d.check([r['source_position'] for r in records if r['repeat']==repeat]==exp.workload['repeat_orders'][repeat],
                      'Formal repeat order changed')
        for r in records:
            s.d.check(abs(r['f1']-v.f1(r['prediction'],exp.old.test[r['source_position']]['answers']))<1e-10,
                      'Measured answer/F1 inconsistent')
        total=sum(r['end_to_end_seconds'] for r in records)
        baseline='ffl' if method=='direct_ffl' else 'joint'
        old=[v.f1(s.cached(v.case_path(exp.old,False,baseline,'original',pos))['prediction'],exp.old.test[pos]['answers'])*100
             for pos in range(150)]
        info={'selector_seconds':describe([r['selector_seconds'] for r in records]),
              'end_to_end_seconds':describe([r['end_to_end_seconds'] for r in records]),
              'generation_seconds':describe([r['generation_seconds'] for r in records]),
              'serial_service_queries_per_second':len(records)/total,
              'batch_wall_queries_per_second':len(records)/detail['batch_wall_seconds_including_benchmark_writes'],
              'mean_generated_tokens':statistics.mean(r['generated_tokens'] for r in records),
              'f1_percent_benchmark30':statistics.mean(r['f1']*100 for r in records),
              'f1_percent_full150_original_order':statistics.mean(old),'memory':detail['request_memory'],
              'cold_model_load_seconds':detail['model_load_seconds'],
              'target_scoring_forward_passes':sum(r['target_scoring_forward_passes'] for r in records),
              'target_generation_forward_passes':sum(r['target_generation_forward_passes'] for r in records),
              'student_forward_passes':sum(r['student_forward_passes'] for r in records),
              'empty':sum(r['empty_prediction'] for r in records),'hit_limit':sum(r['hit_generation_limit'] for r in records)}
        reports[method]=info
        mem=info['memory']
        online_table.append(f'| {LABELS[method]} | {info["f1_percent_full150_original_order"]:.4f} | '
            f'{info["selector_seconds"]["mean"]:.4f} | {info["end_to_end_seconds"]["mean"]:.4f} | '
            f'{info["serial_service_queries_per_second"]:.4f} | {mem["peak_allocated_gib"]:.3f} / {mem["peak_reserved_gib"]:.3f} |')
    direct=profiles['online_direct_ffl']['details']['requests'];student=profiles['online_student_joint']['details']['requests']
    hardware=[profiles[name]['hardware'] for name in ('offline_labels','offline_training','online_direct_ffl','online_student_joint')]
    s.d.check(all(h==hardware[0] for h in hardware),'Measured stages used different GPU identities or runtime versions')
    curves={};curve_rows=['queries,direct_full_gpu_hours,student_full_gpu_hours,direct_selector_gpu_hours,student_selector_gpu_hours']
    for field,label in [('end_to_end_seconds','full_request'),('selector_seconds','selector_only')]:
        a=statistics.mean(r[field] for r in direct);b=statistics.mean(r[field] for r in student)
        savings,ci=paired_saving(direct,student,field)
        item=break_even(offline,a,b)
        item['saving_ci95_seconds']=ci
        item['query_interval_from_savings_ci']={'lower':math.ceil(offline/ci[1]) if ci[1]>0 else None,
                                                 'upper':math.ceil(offline/ci[0]) if ci[0]>0 else None,
                                                 'upper_unbounded':ci[0]<=0}
        item['direct_seconds_per_query']=a;item['student_seconds_per_query']=b
        s.d.check(abs(savings-(a-b))<1e-8,'Repeated paired averages inconsistent')
        curves[label]=item
    # Model cold starts are separate from the main persistent-service comparison.
    startup=reports['student_joint']['cold_model_load_seconds']-reports['direct_ffl']['cold_model_load_seconds']
    curves['full_request_with_measured_startup_difference']=break_even(max(0.,offline+startup),
                    curves['full_request']['direct_seconds_per_query'],curves['full_request']['student_seconds_per_query'])
    finite=[x['queries'] for x in curves.values() if x['finite']]
    horizon=max(1000,min(10000000,2*max(finite,default=10000)))
    for n in sorted(set([0,100,500,1000,5000,10000,horizon]+[int(horizon*j/100) for j in range(101)]+finite)):
        f,q=curves['full_request'],curves['selector_only']
        curve_rows.append(f'{n},{n*f["direct_seconds_per_query"]/3600},{(offline+n*f["student_seconds_per_query"])/3600},'
                          f'{n*q["direct_seconds_per_query"]/3600},{(offline+n*q["student_seconds_per_query"])/3600}')
    offline_table=['| Stage | Complete wall seconds | Single reserved-GPU hours | Target-model forward passes | Peak allocated / reserved (GiB) | Artifacts (GiB) |',
                   '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name in ('offline_prepare','offline_labels','offline_training'):
        p=profiles[name];detail=p['details'];memory=p['memory']
        cell='CPU preprocessing' if memory is None else f'{memory["peak_allocated_gib"]:.3f} / {memory["peak_reserved_gib"]:.3f}'
        storage=(bytes_tree(Path(detail['native_directory'])) if name=='offline_prepare' else
                 detail['storage'] if name=='offline_labels' else detail['all_training_artifacts'])
        offline_table.append(f'| {name} | {p["wall_seconds"]:.3f} | {p["wall_seconds"]/3600:.6f} | '
                             f'{detail.get("target_model_forward_passes",0)} | {cell} | {storage["bytes"]/2**30:.4f} |')
    offline_table.append(f'| Total | {offline:.3f} | {offline/3600:.6f} | 12577 | — | — |')
    result={'status':'PASSED','protocol_sha256':exp.protocol_sha,'version':VERSION,'production_student':'original frozen joint checkpoint',
            'offline_full_wall_seconds':offline,'offline_single_reserved_gpu_hours':offline/3600,
            'offline_profiles':{name:{k:p[k] for k in ('wall_seconds','memory','details')} for name,p in profiles.items() if name.startswith('offline')},
            'online':reports,'break_even':curves,'hardware':hardware[0],'timing_queries':30,'repeats':3,'full150_quality_order':'original',
            'historical_costs_are_not_added_again':True,'pilot_and_research_costs_excluded_and_reported_separately':True,
            'note':'Measured fixed-candidate compression+generation pipeline. External retrieval/ingress, downloads and environment setup are outside scope. '
                   'Reference offline replay is fresh single-GPU measurement, not historical two-worker elapsed time. '
                   'Break-even estimates assume comparable future workloads and no retraining; they do not imply quality equivalence.'}
    output=exp.base/'formal_v1'
    s.d.write_frozen(output/'tables',{'offline_cost.md':('\n'.join(offline_table)+'\n').encode(),
                                    'online_cost.md':('\n'.join(online_table)+'\n').encode(),
                                    'amortization.csv':('\n'.join(curve_rows)+'\n').encode()})
    s.freeze(output/'summary.json',result)
    print('\n'.join(offline_table));print('\n'.join(online_table))
    print('BREAK-EVEN:',json.dumps(curves,ensure_ascii=False,indent=2))
    print('FULL PIPELINE EFFICIENCY EVALUATION PASSED',flush=True)


def plot(exp):
    # Optional renderer; absence of matplotlib never invalidates measurements.
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('Plot renderer unavailable; amortization.csv saved. No package installation required.',flush=True);return
    import csv
    rows=list(csv.DictReader((exp.base/'formal_v1/tables/amortization.csv').open()))
    fig,ax=plt.subplots(figsize=(6.6,4.2))
    x=[int(r['queries']) for r in rows]
    ax.plot(x,[float(r['direct_full_gpu_hours']) for r in rows],label='Direct online FFL')
    ax.plot(x,[float(r['student_full_gpu_hours']) for r in rows],label='Distilled selector + offline cost')
    summary=s.read(exp.base/'formal_v1/summary.json');point=summary['break_even']['full_request']['queries']
    if point is not None:ax.axvline(point,color='gray',linestyle='--',label=f'Break-even: {point:,} queries')
    ax.set_xlabel('Number of queries');ax.set_ylabel('Cumulative reserved GPU-hours')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    directory=exp.base/'formal_v1/figures';directory.mkdir(exist_ok=True)
    fig.savefig(directory/'amortization.png',dpi=220);fig.savefig(directory/'amortization.pdf');plt.close(fig)
    print(f'MEASURED AMORTIZATION FIGURE SAVED: {directory}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['audit','offline-prepare','offline-labels','offline-training','online','pilot-report','summarize','plot'])
    parser.add_argument('--root',default='/home/feiyang/xle/efficrag_reproduction')
    parser.add_argument('--pilot',action='store_true');parser.add_argument('--method',choices=METHODS)
    args=parser.parse_args();exp=Experiment(args.root)
    with s.lock(exp.base,'exclusive_run'):
        if args.mode=='audit':audit(exp)
        elif args.mode=='pilot-report':pilot_summary(exp)
        elif args.mode=='summarize':summarize(exp)
        elif args.mode=='plot':plot(exp)
        elif args.mode=='online':
            s.d.check(args.method is not None,'--method required')
            measured(exp,'online_'+args.method,args.pilot,lambda work:online(exp,work,args.pilot,args.method))
        else:
            functions={'offline-prepare':build_native,'offline-labels':label_replay,'offline-training':training_replay}
            measured(exp,args.mode.replace('-','_'),args.pilot,lambda work:functions[args.mode](exp,work,args.pilot),
                     gpu=args.mode!='offline-prepare')


if __name__=='__main__':main()
