#!/usr/bin/env python3
"""Supervision/update-budget-matched training. No target-LLM or test inference."""
import argparse
import contextlib
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import tempfile
import time
import run_stage1 as s
import audit_teacher_temperature_v1 as audit

VERSION='matched_native_training_teacher5_v1'
AUDIT_SHA='139c0e4c3408e9219faf9cf43f16f480667cf45df9ecbf1647f847f0bf37a870'
METHODS=('single64','single256','single512','joint','sequential')
TEACHER_T=5.
STUDENT_T=.02
BATCH_TERMS=24
TOTAL_TERMS=3600
STEPS=150
CHECKPOINT_STEPS=(30,60,90,120,150)

def log_distribution(scores,temperature):
    s.d.check(scores and temperature>0 and all(math.isfinite(x) for x in scores),'Invalid distribution inputs')
    maximum=max(scores)
    shifted=[(x-maximum)/temperature for x in scores]
    logz=math.log(math.fsum(math.exp(x) for x in shifted))
    return [x-logz for x in shifted]

def kl_value(logp,logq):
    s.d.check(len(logp)==len(logq) and all(math.isfinite(x) for x in logp+logq),'Invalid KL inputs')
    value=math.fsum(math.exp(p)*(p-q) for p,q in zip(logp,logq))
    s.d.check(value>=-1e-8,'Negative KL outside numerical tolerance')
    return max(0.,value)

def schedule(method,n=300):
    s.d.check(method in METHODS and n==300,'Unexpected schedule configuration')
    rng=random.Random(0)
    orders=[]
    for _ in range(12):
        order=list(range(n));rng.shuffle(order);orders.append(order)
    if method.startswith('single'):
        size=int(method[6:]);events=[(size,i) for order in orders for i in order]
    elif method=='joint':
        events=[(size,i) for order in orders[:4] for i in order for size in s.GRANULARITIES]
    else:
        events=[(size,i) for size in s.GRANULARITIES for order in orders[:4] for i in order]
    s.d.check(len(events)==TOTAL_TERMS and len(events)%BATCH_TERMS==0,'Training budget mismatch')
    if method=='joint':
        for j in range(0,len(events),3):
            s.d.check([x[0] for x in events[j:j+3]]==list(s.GRANULARITIES)
                      and len({x[1] for x in events[j:j+3]})==1,'Joint loss triple split')
    return events

def group_statistics(events,groups):
    return {'native_loss_terms':len(events),'optimizer_updates':len(events)//BATCH_TERMS,
            'single_candidate_loss_terms':sum(len(groups[size][i]['chunks'])==1 for size,i in events),
            'multiple_candidate_loss_terms':sum(len(groups[size][i]['chunks'])>1 for size,i in events),
            'terms_by_granularity':{str(size):sum(a==size for a,_ in events) for size in s.GRANULARITIES},
            'encoder_windows_including_question':sum(len(groups[size][i]['question_encoder']['windows'])+
                sum(len(c['encoder']['windows']) for c in groups[size][i]['chunks']) for size,i in events),
            'encoder_input_tokens_including_special_tokens':sum(
                sum(len(w) for w in groups[size][i]['question_encoder']['windows'])+
                sum(len(w) for c in groups[size][i]['chunks'] for w in c['encoder']['windows'])
                for size,i in events),
            'native_context_chunks_processed':sum(len(groups[size][i]['chunks']) for size,i in events)}

class Experiment:
    def __init__(self,root):
        self.stage1=s.Experiment(root)
        self.root=self.stage1.root
        s.d.check(self.stage1.protocol_sha==audit.EXPECTED_PROTOCOL,'Stage-1 protocol mismatch')
        audit_path=self.stage1.base/'temperature_audit_v1/summary.json'
        s.d.check(audit_path.is_file(),'Run train-only temperature audit first')
        result=s.read(audit_path)
        s.d.check(s.digest(s.d.jbytes(result))==AUDIT_SHA,'Training temperature audit changed')
        self.base=self.root/'results/multigranularity_ablation/matched_training_teacher5_v1'
        self.groups={size:self.stage1.load_groups('train',size) for size in s.GRANULARITIES}
        self.validation=self.stage1.load_groups('validation',256)
        self.distributions={}
        for size,groups in self.groups.items():
            for g in groups:
                scores=s.get_distribution(self.stage1,g)['ffl_logprobs']
                s.d.check(len(scores)==len(g['chunks']),'Teacher/candidate length mismatch')
                self.distributions[(size,g['source_position'])]=log_distribution(scores,TEACHER_T)
        self.val_targets=[log_distribution(s.get_distribution(self.stage1,g)['ffl_logprobs'],TEACHER_T)
                          for g in self.validation]
        self.protocol={'version':VERSION,'stage1_protocol_sha256':self.stage1.protocol_sha,
                       'implementation_sha256':s.d.sha(Path(__file__)),
                       'temperature_audit_canonical_sha256':AUDIT_SHA,
                       'teacher_temperature':TEACHER_T,'student_temperature':STUDENT_T,
                       'temperature_selection':'Fixed before formal training/test generation from training-score '
                           'entropy diagnostics; not selected using validation/test F1; no optimality claim.',
                       'methods':list(METHODS),'seed':0,'native_loss_terms_per_model':TOTAL_TERMS,
                       'native_loss_terms_per_optimizer_update':BATCH_TERMS,'optimizer_updates_per_model':STEPS,
                       'single_granularity_passes':12,'multi_passes_per_granularity':4,
                       'joint_question_occurrences_per_full_update':8,'single_question_granularity_terms_per_update':24,
                       'joint_definition':'For each question compute native KL64, KL256, KL512; accumulate '
                           'all three before any optimizer update. Eight triples/update; average 24 losses.',
                       'sequential_definition':'4 passes L64, then 4 passes L256, then 4 passes L512; '
                           'same per-granularity question orders/exposure as joint; no mixed-granularity boundary batch.',
                       'budget_note':'Native supervision terms and update counts match, actual token counts/time '
                           'may differ by granularity and are separately reported. This supplemental budget '
                           'is 12 single-granularity-equivalent passes, below the paper maximum of 15; '
                           '24 native terms per update is explicit, not an exact paper batch-8 reproduction.',
                       'optimizer':{'name':'AdamW','lr':1e-5,'weight_decay':0.,'betas':[.9,.999],
                                    'eps':1e-8,'gradient_clip_norm':1.,'scheduler':None},
                       'precision':'float32','base_checkpoint':'original local Contriever; never smoke weights',
                       'checkpoint_steps':list(CHECKPOINT_STEPS),
                       'checkpoint_selection':'minimum mean validation KL to L256 teacher at T=5, '
                           'over five trained checkpoints; ties earlier step; initial validation diagnostic only',
                       'validation_questions':50,'test_forward_calls':0,'target_llm_calls':0,
                       'ensemble_plan':{'type':'late fusion of normalized student probability distributions',
                           'uniform':[1/3,1/3,1/3], 'weighted_grid':'nonnegative simplex in 0.25 increments plus uniform',
                           'weight_selection':'minimum validation KL to same L256 teacher; no reference answers/F1',
                           'test_inference_cost':'three separately trained single-granularity models; report separately'},
                       'runtime_versions':{name:importlib.metadata.version(name) for name in
                                           ('torch','transformers','numpy')}}
        self.protocol_sha=s.digest(s.d.jbytes(self.protocol))
        s.freeze(self.base/'protocol.json',self.protocol)

    def verify_plan(self):
        p=self.base/'plan.json'
        s.d.check(p.is_file() and s.read(p)['protocol_sha256']==self.protocol_sha,'Run prepare first')
        return s.read(p)

def prepare(exp):
    # Re-run the read-only integrity audit; this performs zero model inference.
    result=audit.audit(exp.stage1)
    s.d.check(s.digest(s.d.jbytes(result))==AUDIT_SHA,'Raw teacher cache no longer matches the reviewed audit')
    available=shutil.disk_usage(exp.root).free/2**30
    s.d.check(available>=40,'Need 40 GiB free for five models/checkpoints/optimizer states; no files removed')
    methods={method:group_statistics(schedule(method),exp.groups) for method in METHODS}
    plan={'status':'PASSED','protocol_sha256':exp.protocol_sha,'methods':methods,
          'schedules_sha256':{method:s.digest(s.d.jbytes(schedule(method))) for method in METHODS},
          'total_models':5,'training_questions':300,'validation_questions':50,'test_forward_calls':0,
          'teacher_score_inference_calls':0,'checkpoint_selection_uses_answers':False,
          'note':'All cohorts, teacher temperature, schedules, budgets and validation criterion fixed before training.'}
    s.freeze(exp.base/'plan.json',plan)
    print(json.dumps(plan,ensure_ascii=False,indent=2));print('MATCHED TRAINING PLAN FROZEN',flush=True)

def rng_state():
    import numpy as np
    import torch
    n=np.random.get_state()
    return {'python':random.getstate(),'numpy':[n[0],n[1].tolist(),n[2],n[3],n[4]],
            'torch_cpu':torch.get_rng_state().tolist(),'torch_cuda':torch.cuda.get_rng_state(0).tolist()}

def restore_rng(state):
    import numpy as np
    import torch
    def tuples(value):return tuple(tuples(x) for x in value) if isinstance(value,list) else value
    random.setstate(tuples(state['python']))
    n=state['numpy'];np.random.set_state((n[0],np.asarray(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(torch.tensor(state['torch_cpu'],dtype=torch.uint8))
    torch.cuda.set_rng_state(torch.tensor(state['torch_cuda'],dtype=torch.uint8),device=0)

def validate(model,exp,limit=None):
    import torch
    model.eval();scores=[];losses=[]
    for g,target in zip(exp.validation[:limit],exp.val_targets[:limit]):
        with torch.inference_mode():
            value=s.student_scores(model,g,exp.stage1.bert.pad_token_id).float().cpu().tolist()
        s.d.check(all(math.isfinite(x) for x in value),'Non-finite validation student score')
        lp=log_distribution(value,STUDENT_T)
        losses.append(kl_value(target,lp))
        scores.append({'sample_id':g['sample_id'],'scores':value,
                       'student_log_distribution':lp,'teacher_log_distribution':target})
    s.d.check(scores,'Empty validation population')
    return statistics.mean(losses),scores

def checkpoint_metadata(path,exp,method,pilot,need_optimizer=False):
    meta=s.cached(path/'complete.json')
    s.d.check(meta['protocol_sha256']==exp.protocol_sha and meta['method']==method
              and meta['pilot']==pilot,'Checkpoint identity mismatch')
    for name,expected in meta['file_sha256'].items():
        # Every referenced file is retained; optimizer states are never silently pruned.
        s.d.check(s.d.sha(path/name)==expected,f'Corrupt/incomplete checkpoint: {path/name}')
    if need_optimizer:s.d.check((path/'optimizer.pt').is_file(),'Missing optimizer resume state')
    return meta

def save_checkpoint(model,optimizer,exp,method,pilot,step,history,initial,elapsed,peak,validation_scores):
    import torch
    parent=exp.base/('pilot_v1' if pilot else 'formal_v1')/method/'checkpoints'
    parent.mkdir(parents=True,exist_ok=True)
    output=parent/f'step_{step:04d}'
    s.d.check(not output.exists(),'Checkpoint destination already exists; resume instead of overwriting')
    temp=Path(tempfile.mkdtemp(prefix='.checkpoint-',dir=parent))
    try:
        model.save_pretrained(str(temp/'model'),safe_serialization=True)
        exp.stage1.bert.save_pretrained(str(temp/'model'))
        torch.save(optimizer.state_dict(),temp/'optimizer.pt')
        (temp/'rng.json').write_bytes(s.d.jbytes(rng_state()))
        (temp/'validation_scores.json').write_bytes(s.d.jbytes(validation_scores))
        files={str(p.relative_to(temp)):s.d.sha(p) for p in sorted(temp.rglob('*')) if p.is_file()}
        meta={'protocol_sha256':exp.protocol_sha,'method':method,'pilot':pilot,'step':step,
              'native_terms_processed':step*BATCH_TERMS,'validation_history':history,
              'initial_validation_kl':initial,'measured_train_seconds':elapsed,
              'peak_allocated_gib':peak,'file_sha256':files}
        (temp/'complete.json').write_bytes(s.d.jbytes(s.envelope(meta)))
        os.rename(temp,output)
    finally:
        if temp.exists():print(f'INCOMPLETE CHECKPOINT PRESERVED: {temp}',flush=True)
    return output

def train(exp,method,pilot=False):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel
    plan=exp.verify_plan()
    s.d.check(not pilot or method=='joint','Pilot trains joint only, using all three native losses')
    directory=exp.base/('pilot_v1' if pilot else 'formal_v1')/method
    with s.lock(exp.base,('pilot_' if pilot else 'formal_')+method):
        if (directory/'summary.json').is_file():
            done=s.read(directory/'summary.json')
            s.d.check(done['protocol_sha256']==exp.protocol_sha and done['method']==method,'Completed model identity mismatch')
            checkpoint_metadata(Path(done['selected_checkpoint']),exp,method,pilot)
            print(f'REUSED COMPLETE MODEL: {method}',flush=True);return
        if not pilot:
            marker=exp.base/'pilot_passed.json'
            s.d.check(marker.is_file() and s.read(marker)['protocol_sha256']==exp.protocol_sha,'Run the training pilot first')
        exp.stage1.tokenizers();s.gpu_check(8);s.seed_all()
        events=schedule(method);max_steps=3 if pilot else STEPS
        if pilot:events=events[:max_steps*BATCH_TERMS]
        milestones=(3,) if pilot else CHECKPOINT_STEPS
        val_limit=4 if pilot else None
        checkpoints=sorted((directory/'checkpoints').glob('step_*/complete.json'))
        completed=[]
        for path in checkpoints:
            meta=checkpoint_metadata(path.parent,exp,method,pilot,need_optimizer=True)
            completed.append((meta['step'],path.parent,meta))
        last=max(completed,key=lambda x:x[0]) if completed else None
        model_path=last[1]/'model' if last else exp.stage1.student_path
        model=AutoModel.from_pretrained(str(model_path),local_files_only=True,dtype=torch.float32).to('cuda:0')
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=0.,betas=(.9,.999),eps=1e-8)
        history=[];elapsed=0.;peak=0.;start_step=0
        if last:
            state=torch.load(last[1]/'optimizer.pt',map_location='cpu',weights_only=True)
            optimizer.load_state_dict(state);del state
            for state in optimizer.state.values():
                for k,v in state.items():
                    if torch.is_tensor(v) and k!='step':state[k]=v.to('cuda:0')
            meta=last[2];history=meta['validation_history'];initial=meta['initial_validation_kl']
            elapsed=meta['measured_train_seconds'];peak=meta['peak_allocated_gib'];start_step=meta['step']
            restore_rng(s.read(last[1]/'rng.json'))
            print(f'RESUME {method}: step={start_step}',flush=True)
        else:
            initial,_=validate(model,exp,val_limit)
            print(f'INITIAL {method}: validation_KL={initial:.6f}',flush=True)
        torch.cuda.reset_peak_memory_stats(0)
        update_count=0
        for step in range(start_step+1,max_steps+1):
            batch=events[(step-1)*BATCH_TERMS:step*BATCH_TERMS]
            s.d.check(len(batch)==BATCH_TERMS,'Incomplete native-loss batch')
            optimizer.zero_grad(set_to_none=True);model.train();losses=[]
            torch.cuda.synchronize();started=time.perf_counter()
            for size,pos in batch:
                g=exp.groups[size][pos]
                score=s.student_scores(model,g,exp.stage1.bert.pad_token_id).float()
                s.d.check(bool(torch.isfinite(score).all().item()),'Non-finite student train scores')
                logq=torch.log_softmax(score/STUDENT_T,dim=0)
                logp=torch.tensor(exp.distributions[(size,pos)],device='cuda:0',dtype=torch.float32)
                loss=F.kl_div(logq,logp,reduction='sum',log_target=True)
                s.d.check(bool(torch.isfinite(loss).item()) and float(loss.item())>=-1e-3,'Invalid KL loss')
                losses.append(float(loss.item()));(loss/BATCH_TERMS).backward()
            parameters=[p for p in model.parameters() if p.grad is not None]
            s.d.check(parameters and all(bool(torch.isfinite(p.grad).all().item()) for p in parameters),
                      'Missing or non-finite gradients')
            probe=max(parameters,key=lambda p:float(p.grad.abs().max().item()))
            index=int(probe.grad.abs().argmax().item())
            before=float(probe.detach().reshape(-1)[index].item())
            norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.).item())
            s.d.check(math.isfinite(norm) and norm>=0,'Invalid gradient norm')
            optimizer.step()
            changed=before!=float(probe.detach().reshape(-1)[index].item())
            update_count+=int(changed)
            torch.cuda.synchronize();elapsed+=time.perf_counter()-started
            peak=max(peak,torch.cuda.max_memory_allocated(0)/2**30)
            if step==1 or step%10==0 or step in milestones:
                print(f'TRAIN {method} step={step}/{max_steps} terms={step*BATCH_TERMS} '
                      f'KL={statistics.mean(losses):.6f} grad_norm={norm:.6f}',flush=True)
            if step in milestones:
                value,values=validate(model,exp,val_limit)
                history.append({'step':step,'native_terms':step*BATCH_TERMS,'validation_kl':value})
                saved=save_checkpoint(model,optimizer,exp,method,pilot,step,history,initial,elapsed,peak,values)
                print(f'VALIDATE {method}: step={step} KL={value:.6f} saved={saved}',flush=True)
        s.d.check(history and history[-1]['step']==max_steps,'Training did not finish')
        s.d.check(start_step>0 or update_count>0,'No checked parameter updates during training')
        selected=min(history,key=lambda x:(x['validation_kl'],x['step']))
        selected_path=directory/'checkpoints'/f'step_{selected["step"]:04d}'
        # Drop all graph/optimizer/model references before independently loading the chosen checkpoint.
        del optimizer,model
        if start_step<max_steps:del parameters,probe,score,logp,logq,loss
        gc.collect();torch.cuda.empty_cache()
        restored=AutoModel.from_pretrained(str(selected_path/'model'),local_files_only=True,dtype=torch.float32).to('cuda:0')
        recomputed,recomputed_scores=validate(restored,exp,val_limit)
        expected=s.read(selected_path/'validation_scores.json')
        max_diff=max(abs(x-y) for a,b in zip(expected,recomputed_scores) for x,y in zip(a['scores'],b['scores']))
        s.d.check(abs(recomputed-selected['validation_kl'])<=1e-5 and max_diff<=1e-5,
                  'Selected checkpoint roundtrip validation differs')
        summary={'status':'PASSED','protocol_sha256':exp.protocol_sha,'method':method,'pilot':pilot,
                 'optimizer_updates':max_steps,'native_loss_terms':max_steps*BATCH_TERMS,
                 'budget':group_statistics(events,exp.groups),'initial_validation_kl':initial,
                 'validation_history':history,'selected_step':selected['step'],
                 'selected_validation_kl':selected['validation_kl'],'selected_checkpoint':str(selected_path),
                 'checkpoint_roundtrip_max_abs_diff':max_diff,'peak_allocated_gib':peak,
                 'measured_train_seconds_excluding_validation_io':elapsed,
                 'validation_questions':len(recomputed_scores),'test_forward_calls':0,'target_llm_calls':0,
                 'base_weights_modified':False,'training_initialized_from_smoke':False,
                 'formal_training_completed':not pilot}
        s.freeze(directory/'summary.json',summary)
        if pilot:
            s.freeze(exp.base/'pilot_passed.json',summary)
            print('MATCHED TRAINING PILOT PASSED',flush=True)
        else:print(f'FORMAL STUDENT TRAINING PASSED: {method}',flush=True)

def mixture_logp(log_distributions,weights):
    s.d.check(len(weights)==3 and abs(sum(weights)-1)<1e-8 and min(weights)>=0,'Invalid fusion weights')
    result=[]
    for values in zip(*log_distributions):
        terms=[p+math.log(w) for p,w in zip(values,weights) if w>0]
        maximum=max(terms)
        result.append(maximum+math.log(math.fsum(math.exp(x-maximum) for x in terms)))
    return result

def summarize(exp):
    exp.verify_plan();records={};val=[]
    for method in METHODS:
        path=exp.base/'formal_v1'/method/'summary.json'
        s.d.check(path.is_file(),f'Missing completed model: {method}')
        item=s.read(path)
        s.d.check(item['status']=='PASSED' and item['protocol_sha256']==exp.protocol_sha
                  and item['optimizer_updates']==STEPS and item['native_loss_terms']==TOTAL_TERMS,
                  'Formal model budget/protocol mismatch')
        checkpoint_metadata(Path(item['selected_checkpoint']),exp,method,False)
        records[method]=item
    for method in METHODS[:3]:
        values=s.read(Path(records[method]['selected_checkpoint'])/'validation_scores.json')
        s.d.check(len(values)==50 and all(v['sample_id']==g['sample_id'] for v,g in zip(values,exp.validation)),
                  'Single-model validation scores not aligned')
        val.append(values)
    uniform=(1/3,1/3,1/3)
    grid=[(i/4,j/4,(4-i-j)/4) for i in range(5) for j in range(5-i)]+[uniform]
    candidates=[]
    for weights in grid:
        losses=[]
        for pos,target in enumerate(exp.val_targets):
            lp=mixture_logp([values[pos]['student_log_distribution'] for values in val],weights)
            losses.append(kl_value(target,lp))
        candidates.append({'weights':list(weights),'validation_kl':statistics.mean(losses)})
    # Numerical ties choose the weights closest to uniform, then lexicographic order.
    minimum=min(x['validation_kl'] for x in candidates)
    tied=[x for x in candidates if x['validation_kl']<=minimum+1e-12]
    chosen=min(tied,key=lambda x:(sum((w-1/3)**2 for w in x['weights']),x['weights']))
    uniform_result=next(x for x in candidates if x['weights']==list(uniform))
    ensemble={'protocol_sha256':exp.protocol_sha,'method_order':list(METHODS[:3]),
              'fusion':'weighted mixture of three within-question normalized student probability distributions',
              'uniform':uniform_result,'weighted':chosen,'all_grid_candidates':candidates,
              'selection_uses_answers_or_f1':False,'validation_questions':50,
              'test_forward_calls':0,'inference_models_per_ensemble':3}
    s.freeze(exp.base/'validation_ensemble_weights.json',ensemble)
    report={'status':'PASSED','protocol_sha256':exp.protocol_sha,'teacher_temperature':TEACHER_T,
            'student_temperature':STUDENT_T,'formal_models':records,'ensemble':ensemble,
            'test_forward_calls':0,'target_llm_calls':0,'answer_generation_evaluation_completed':False}
    s.freeze(exp.base/'training_summary.json',report)
    print('| method | updates | native loss terms | best validation KL | selected step |')
    print('| --- | ---: | ---: | ---: | ---: |')
    for method,item in records.items():
        print(f'| {method} | {item["optimizer_updates"]} | {item["native_loss_terms"]} | '
              f'{item["selected_validation_kl"]:.6f} | {item["selected_step"]} |')
    print('VALIDATION-ONLY FUSION WEIGHTS:',json.dumps(chosen))
    print('ALL FIVE STUDENT MODELS COMPLETE; MFQA TEST NOT YET EVALUATED',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','train','summarize'])
    p.add_argument('--root',default='/home/feiyang/xle/efficrag_reproduction')
    p.add_argument('--method',choices=METHODS)
    p.add_argument('--pilot',action='store_true')
    args=p.parse_args();exp=Experiment(args.root)
    if args.mode=='prepare':
        with s.lock(exp.base,'prepare'):prepare(exp)
    elif args.mode=='train':
        s.d.check(args.method is not None,'Choose --method');train(exp,args.method,args.pilot)
    else:summarize(exp)

if __name__=='__main__':main()
