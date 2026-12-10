from pathlib import Path
import csv, json, math, statistics as st
from bisect import bisect_right

ROOT=Path(__file__).resolve().parents[2]
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def auc(errors,h):
    values=[0.]+sorted(x for x in errors if math.isfinite(x));n=len(errors);i=bisect_right(values,h);x=values[:i]+[h];y=[k/n for k in range(i)]+[(i-1)/n];return 100*sum((b-a)*(c+d)/2 for a,b,c,d in zip(x,x[1:],y,y[1:]))/h

def verify():
    rows=read(ROOT/'results/per_run.csv');base={};counts={};checks=0
    for r in rows:
        sk,head,run=r['source'],r['head'],r['run'];d=ROOT/'results'/sk/head/run;z=read(d/'hpatches_mfilter_per_pair.csv');assert len(z)==100 and len({(t['seq'],t['pair']) for t in z})==100
        counts_here={(t['seq'],t['pair']):int(t['num_matches']) for t in z};assert counts.setdefault(sk,counts_here)==counts_here
        errors=[float(t['corner_error']) for t in z];g=json.loads((d/'hpatches_mfilter_summary.json').read_text());metrics={f'H-AUC@{h}':auc(errors,h) for h in (3,5,10)};k=sum(int(t['num_matches']) for t in z);n=sum(int(t['num_inliers']) for t in z);metrics.update({'MMA@3':st.mean(float(t['mma3']) for t in z),'avg_matches':k/len(z),'inlier_ratio':n/k})
        for m,value in metrics.items():assert math.isclose(value,float(r[m]),abs_tol=2e-5) and math.isclose(value,g[m],abs_tol=2e-5),(sk,head,run,m,value,r[m]);checks+=1
        base[sk,head,run]=metrics
    changes=read(ROOT/'results/paired_differences.csv');
    for row in changes:
        key=row['metric'];model=row['contrast'].split()[0]
        if key not in ('H-AUC@3','H-AUC@5','H-AUC@10','MMA@3','avg_matches','inlier_ratio'):continue
        vals=[base['paired',model,x][key]-base['paired','conv_res',x][key] for x in ('R01','R02','R03')];assert math.isclose(st.mean(vals),float(row['mean_delta']),abs_tol=3e-6);checks+=1
    print(f'{len(rows)} evaluations, {len(rows)*100} pair rows, {checks} metric checks passed.')
if __name__=='__main__':verify()
