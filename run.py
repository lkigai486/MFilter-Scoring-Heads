from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import secrets
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'code/model'
TRAIN = ROOT / 'code/training/train_m_head_small.py'
EVAL = MODEL / 'tools/eval_hpatches_xfeat_mfilter.py'
DATA = ROOT / 'data'
BLOCK = ['--conv-residual', '--conv-c1', '8', '--conv-c2', '16', '--conv-kernel', '5', '--conv-pool', 'max']
HEADS = {'mlp': ['--model-type', 'mlp'], 'conv': ['--model-type', 'conv1d', *BLOCK, '--conv-no-skip'], 'conv_res': ['--model-type', 'conv1d', *BLOCK], 'res': ['--model-type', 'residual_dense', *BLOCK, '--dense-rank', '11']}

def execute(script, args, env):
    subprocess.run([sys.executable, str(script), *map(str, args)], cwd=ROOT, env=env, check=True)

def evaluate(ck, out, args, env):
    for name in ('m_head.pt', 'scaler.joblib'):
        if not (ck/name).is_file(): raise FileNotFoundError(ck/name)
    execute(EVAL, ['--project', MODEL, '--dataset-root', args.images, '--out-dir', out, '--method', 'mfilter', '--device', args.device, '--source-top-k', 4096, '--retain-ratio', .90, '--min-keep', 100, '--ransac-thr', 3, '--m-model-path', ck/'m_head.pt', '--m-scaler-path', ck/'scaler.joblib'], env)
    return json.loads((out/'hpatches_mfilter_summary.json').read_text(encoding='utf8'))

def to_csv(path, values):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)

def summarize(path, rows):
    to_csv(path/'per_run.csv',rows)
    long=[]
    for h in dict.fromkeys(r['head'] for r in rows):
        group=[r for r in rows if r['head']==h]
        for k in group[0]:
            vs=[float(r[k]) for r in group if isinstance(r[k],(int,float))]
            if vs: long.append(dict(head=h,metric=k,runs=len(vs),mean=statistics.mean(vs),sample_sd=statistics.stdev(vs) if len(vs)>1 else ''))
    to_csv(path/'summary.csv',long)
    fields=list(rows[0]); text=['| '+' | '.join(fields)+' |','| '+' | '.join(['---']*len(fields))+' |']
    for r in rows: text.append('| '+' | '.join(str(r[k]) for k in fields)+' |')
    (path/'per_run.md').write_text('\n'.join(text)+'\n',encoding='utf8')

def main():
    p=argparse.ArgumentParser(description='Train or evaluate MFilter scoring heads.');p.add_argument('action',choices=('train','eval','check'));p.add_argument('--head',choices=[*HEADS,'all'],default='all');p.add_argument('--repeat',type=int,default=1);p.add_argument('--out',type=Path);p.add_argument('--weights',type=Path);p.add_argument('--run',default='R01');p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--epochs',type=int,default=20);p.add_argument('--batch-size',type=int,default=8192);p.add_argument('--workers',type=int,default=0 if os.name=='nt' else 2);p.add_argument('--data',type=Path,default=DATA);p.add_argument('--images',type=Path,default=DATA/'hpatches_test_20');p.add_argument('--train-only',action='store_true')
    args=p.parse_args()
    if args.action=='check': subprocess.run([sys.executable,str(ROOT/'code/tools/check_results.py')],check=True);return
    if not args.out or min(args.repeat,args.epochs,args.batch_size)<1 or args.workers<0: p.error('Specify an unused --out directory and positive experiment sizes.')
    if args.action=='eval' and (args.repeat!=1 or args.train_only):p.error('eval uses --run or --weights; --repeat and --train-only apply to training.')
    if args.weights and (args.action!='eval' or args.head=='all'):p.error('--weights requires eval with one head.')
    args.images=args.images.resolve();args.data=args.data.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS=env.get('OMP_NUM_THREADS','4'));env['MFILTER_DEVICE']=args.device
    if args.device=='cpu': env['CUDA_VISIBLE_DEVICES']=''
    else:
        import torch
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; select --device cpu or install the CUDA build of PyTorch.')
    heads=list(HEADS) if args.head=='all' else [args.head];secret=env.get('MFILTER_RUN_KEY') or secrets.token_hex(32); records=[]
    for i in range(args.repeat):
        label=f'R{i+1:02d}' if args.action=='train' else args.run
        if not label.isalnum():p.error('--run must be alphanumeric')
        value=int.from_bytes(hashlib.blake2s(f'{secret}/{i}'.encode(),digest_size=4).digest(),'big')%(2**30)
        for head in heads:
            dst=out/head/label;dst.mkdir(parents=True);row={'head':head,'run':label};ck=dst
            if args.action=='train':
                start=time.perf_counter();execute(TRAIN,['--mode','train-manifest','--package-root',MODEL,'--features-npz',args.data/'features.npz','--manifest',args.data/'features_manifest.json','--out-dir',dst,'--device',args.device,'--epochs',args.epochs,'--batch-size',args.batch_size,'--num-workers',args.workers,'--seed',value,'--vectorized-batches','--skip-inference-check','--report-cache-test',*HEADS[head]], env)
                tr=json.loads((dst/'train_summary.json').read_text('utf8'));row.update(parameters=tr['n_params'],epochs=args.epochs,train_wall_s=time.perf_counter()-start,best_epoch=tr['best_epoch'],val_ap=tr['final_val']['ap'],val_roc_auc=tr['final_val']['roc_auc'],last_loss=tr['history'][-1]['loss'],cache_test_ap=tr['cache_test']['ap'],cache_test_roc_auc=tr['cache_test']['roc_auc'])
            else:ck=args.weights.resolve() if args.weights else ROOT/'weights/main'/head/label
            if not args.train_only:
                met=evaluate(ck,dst/'eval',args,env);row.update({k:v for k,v in met.items() if isinstance(v,(int,float))})
            records.append(row);summarize(out,records)
if __name__=='__main__':main()

