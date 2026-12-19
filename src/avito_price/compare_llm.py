from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from sklearn.model_selection import StratifiedKFold
from .evaluate import read,save,score
from .tune_weights import encode,decode
from .fusion_v6 import fuse,CONFIG

def chosen(r,x,d):
    q=max(d.values(),default=0)
    y=max(d,key=d.get) if q>=.35 else 'NONE'
    return 0<len(d)<=9 and (x!=y or (r['vertical']=='Services' and (.05<=q<=.95 or x!='NONE')))

def codes(pair):
    x,y=map(np.asarray,pair)
    i=int((x+y).argmax())
    stable=x.argmax()==y.argmax()
    return i + (20 if stable and min(x[i],y[i])>=.9 else 10 if stable else 0)


def compare(v,t,v5,nn,ids,answers):
    v6=[fuse(x,d,.55,'rerank') for x,d in zip(v5,nn,strict=True)]
    assert len(answers)==len(ids)
    res={'v5':v5,'v6':v6}
    n=len(v)
    for mode in ('direct','stable','confident','rerank','vote'):
        pred=v6.copy()
        for i,code in zip(ids,answers):
            q,j=divmod(code,10)
            y=(['NONE']+sorted(nn[i]))[j]
            neural=max(nn[i],key=nn[i].get) if max(nn[i].values())>=.35 else 'NONE'
            if (mode=='direct' or (mode=='stable' and q) or
                (mode=='confident' and q==2) or
                (mode=='rerank' and q and 'NONE' not in (y,v6[i])) or
                (mode=='vote' and q and neural==y)):
                pred[i]=y
        res[mode]=pred
    for name,p in res.items():
        print(name)
        score(v,p[:n])
        print('Changes vs V6',Counter((x==r['target'],y==r['target']) for x,y,r in zip(v6,p,v) if x!=y),
              'test',sum(x!=y for x,y in zip(v6[n:],p[n:])))
    print('Stable on val',sum(c>=10 for i,c in zip(ids,answers) if i<n))
    labels=[r['vertical']+str(r['target']=='NONE') for r in v]
    scores=[]
    for seed in range(42,62):
        oof=['NONE']*n
        for fit,hold in StratifiedKFold(5,shuffle=True,random_state=seed).split(v,labels):
            rows=[v[i] for i in fit]
            best=max(res,key=lambda k:score(rows,[res[k][i] for i in fit],False))
            for i in hold:oof[i]=res[best][i]
        scores.append(score(v,oof,False))
    print('held out',np.mean(scores),min(scores),max(scores))
    return res


if __name__=='__main__':
    v,t=[read(sys.argv[1],s) for s in ('val','test')]
    models=[json.loads(Path(s+'.json').read_text(encoding='utf8'))
            for s in ('expanded','transformer','strong','large','neural')]
    nn=models[-1]
    v5=decode(v+t,models[0],encode(models[:4]),CONFIG)
    ids=[i for i,(r,x,d) in enumerate(zip(v+t,v5,nn)) if chosen(r,x,d)]
    if not Path('llm.json').exists():
        print(' '.join(map(str,ids)))
    else:
        raw=json.loads(Path('llm.json').read_text())
        assert sorted(map(int,raw))==ids
        res=compare(v,t,v5,nn,ids,[codes(raw[str(i)]) for i in ids])
        save(t,res['vote'][len(v):],'answer_v7_experimental.csv')
