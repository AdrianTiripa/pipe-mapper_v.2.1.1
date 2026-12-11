"""Score findings against a by-eye check list for THIS recording (tuning aid, not the survey).
    python tune\\deveval.py runs\\VIDEO\\v2.1_cable\\cache\\regions.pkl
"""
import pickle, sys, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from devlabels import LABELS
def caught(f, fr, x, y, pad=40, df=15):
    obs = list(f['obs']) + (list(f['linked']['obs']) if f.get('linked') else [])
    for o in obs:
        if abs(o['frame']-fr)<=df:
            x0,y0,x1,y1=o['bbox']
            if x0-pad<=x<=x1+pad and y0-pad<=y<=y1+pad: return True
    return False
def evaluate(F, label=''):
    print(f"== {label}: {len(F)} findings")
    hits=set(); ranks=[]
    for n,fr,x,y in LABELS:
        r=[i for i,f in enumerate(F) if caught(f,fr,x,y)]
        best=r[0]+1 if r else None; ranks.append(best)
        f=F[r[0]] if r else None
        hits.update(r)
        print(f"  {n:30s} rank {best if best else 'MISSED':>6}  {'' if f is None else (('%.3f m'%f['station_m']) if f['station_m'] is not None else 'no station')+' | '+f['method']}")
    top=lambda k: sum(1 for b in ranks if b and b<=k)
    unexplained30=sum(1 for i in range(min(30,len(F))) if i not in hits)
    print(f"  caught: top10 {top(10)}, top20 {top(20)}, top40 {top(40)}, anywhere {sum(1 for b in ranks if b)}/{len(LABELS)}; top-30 findings matching no label: {unexplained30}")
if __name__=='__main__':
    F=pickle.load(open(sys.argv[1],'rb')); F=F['value'] if isinstance(F,dict) and 'value' in F else F
    evaluate(F, sys.argv[1].split('/')[-1])
