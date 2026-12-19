"""Evaluate the fixed V9 hybrid and the V7/V8 routing decision."""
import json
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.model_selection import StratifiedKFold
from .evaluate import read, save, score, check, VERTICALS
from .compare_llm import chosen, compare, codes
from .tune_weights import encode, decode
from .fusion_v6 import CONFIG


def f1(stats):
    return 2*stats[...,0]/np.maximum(stats[...,1],1)


def experiment(v,t,old,new,path='answer_v9.csv'):
    n=len(v)
    all_rows=v+t
    names=['V5','V6','V7','V8','V9']
    models=[old['v5'],old['v6'],old['vote'],new['vote']]
    models.append([b if r['vertical'] in ('Goods','Transport') else a
                   for r,a,b in zip(all_rows,models[2],models[3],strict=True)])
    for name,p in zip(names,models):
        print(name)
        score(v,p[:n])
        if name!='V9':
            print('changes: fixed,broken,still wrong',Counter(
                (x==r['target'],y==r['target']) for x,y,r in zip(p,models[-1],v) if x!=y))
            print('test differences',Counter(r['vertical'] for x,y,r in zip(p[n:],models[-1][n:],t) if x!=y))
    save(t,models[-1][n:],path)
    assert check(t,path)==models[-1][n:]
    y=np.array([r['target'] for r in v])
    p=np.asarray([x[:n] for x in models])
    cats=np.array([r['vertical'] for r in v])
    stats=np.stack([(p==y)&(p!='NONE'),(p!='NONE').astype(int)+(y!='NONE')],axis=-1)
    rng=np.random.default_rng(42)
    boot=np.zeros((10000,5))
    # Paired sampling with replacement inside each vertical. Identical outcomes
    # are grouped so each draw needs only a small multinomial count vector.
    for g in VERTICALS:
        s=stats[:,cats==g,:].transpose(1,0,2).reshape(-1,10)
        values,freq=np.unique(s,axis=0,return_counts=True)
        sampled=rng.multinomial(len(s),freq/len(s),size=len(boot))@values
        boot+=f1(sampled.reshape(-1,5,2))/4
    for j in range(4):
        print('V9 minus',names[j],np.quantile(boot[:,4]-boot[:,j],[.025,.975]))
    labels=[r['vertical']+str(r['target']=='NONE') for r in v]
    splits=[list(StratifiedKFold(5,shuffle=True,random_state=i).split(v,labels))
            for i in range(42,62)]
    totals=np.zeros((20,4,2))
    routes=np.zeros((20,5,4),int)
    for j,g in enumerate(VERTICALS):
        s=stats[2:4]*(cats==g)[None,:,None]
        total=s.sum(axis=1)
        for rep,folds in enumerate(splits):
            for fold,(_,h) in enumerate(folds):
                held=s[:,h].sum(axis=1)
                # Select on the complement, keep V7 for a tie.
                pick=f1(total-held).argmax()
                routes[rep,fold,j]=pick
                totals[rep,j]+=held[pick]
        print(g,'V8 choices',routes[:,:,j].sum(),'of 100, held-out',f1(totals[:,j]).mean())
    wanted=np.array([g in ('Goods','Transport') for g in VERTICALS])
    print('Exact V9 routes',np.all(routes==wanted,axis=2).sum())
    scores=f1(totals).mean(axis=1)
    print('selection mean,min,max',scores.mean(),scores.min(),scores.max())
    print('wins vs V7',sum(scores>score(v,models[2][:n],False)))


if __name__=='__main__':
    v,t=[read(sys.argv[1],s) for s in ('val','test')]
    models=[json.loads(Path(s+'.json').read_text(encoding='utf8'))
            for s in ('expanded','transformer','strong','large','neural')]
    nn=models[-1]
    v5=decode(v+t,models[0],encode(models[:4]),CONFIG)
    ids=[i for i,(r,x,d) in enumerate(zip(v+t,v5,nn)) if chosen(r,x,d)]
    results=[]
    for file in ('llm.json','dora.json'):
        raw=json.loads(Path(file).read_text())
        assert sorted(map(int,raw))==ids
        results.append(compare(v,t,v5,nn,ids,[codes(raw[str(i)]) for i in ids]))
    experiment(v,t,*results)
