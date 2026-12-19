"""Evaluate late fusion with fixed V5 decisions and optional neural overrides."""
import sys
import json
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.model_selection import StratifiedKFold
from .evaluate import read, save, score
from .tune_weights import encode, decode

CONFIG = {'Goods':(1,5),'Transport':(1,2),'Realty':(0,2),'Services':(0,2)}


def fuse(old, neural, weight, mode):
    if not weight:
        return old
    dist = dict(neural)
    dist['NONE'] = max(0.,1-sum(neural.values()))
    dist[old] = dist.get(old,0) + (1-weight)/weight
    choice = max(dist,key=dist.get)
    if mode=='rerank' and 'NONE' in (old,choice):
        return old
    if mode=='recover' and old!='NONE':
        return old
    return choice


def evaluate(v,t,baseline,neural):
    options = [(0,'fixed')]+[(w,m) for w in (.52,.55,.60,.65) for m in ('all','rerank','recover')]
    results = [[fuse(x,d,w,m) for x,d in zip(baseline,neural,strict=True)] for w,m in options]
    n = len(v)
    for opt,p in zip(options,results):
        print(opt,round(score(v,p[:n],False),6),Counter((x==r['target'],y==r['target'])
             for x,y,r in zip(baseline,p,v) if x!=y))
    labels = [r['vertical']+str(r['target']=='NONE') for r in v]
    full = np.array([score(v,p[:n],False) for p in results])
    y = np.array([r['target'] for r in v])
    groups = np.array([r['vertical'] for r in v])
    p = np.array([x[:n] for x in results])
    c = np.stack([(p==y)&(y!='NONE'), (p!='NONE').astype(int)+(y!='NONE')],axis=-1)
    def counts(idx):
        return np.stack([c[:,idx[groups[idx]==g]].sum(axis=1) for g in sorted(set(groups))],axis=1)
    def macro(x):
        return (2*x[...,0]/np.maximum(x[...,1],1)).mean(axis=-1)
    total = counts(np.arange(n))
    assert np.allclose(macro(total),full)
    scores,choices = [],[]
    for seed in range(42,62):
        oof = np.zeros_like(total[0])
        for _,h in StratifiedKFold(5,shuffle=True,random_state=seed).split(v,labels):
            hold = counts(h)
            j = macro(total-hold).argmax()
            choices.append(options[j])
            oof += hold[j]
        scores.append(macro(oof))
    print('held out',np.mean(scores),min(scores),max(scores),sum(x>full[0] for x in scores),Counter(choices))
    j = full[1:].argmax()+1
    print('best experimental',options[j])
    score(v,results[j][:n])
    print('test changes',sum(x!=y for x,y in zip(baseline[n:],results[j][n:])))
    save(t,results[j][n:],'answer_v6_experimental.csv')


if __name__=='__main__':
    v,t = [read(sys.argv[1],s) for s in ('val','test')]
    models = [json.loads(Path(s+'.json').read_text(encoding='utf8'))
              for s in ('expanded','transformer','strong','large','neural')]
    baseline = decode(v+t,models[0],encode(models[:4]),CONFIG)
    evaluate(v,t,baseline,models[4])
