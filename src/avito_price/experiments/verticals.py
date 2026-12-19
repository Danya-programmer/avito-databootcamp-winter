"""Evaluate per-vertical model selection without fitting on the scored fold."""
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from ..evaluate import read, save, VERTICALS

# CatBoost, tiny2, base, threshold. First entry wins ties.
OPTIONS = [(.45,.20,.35,.35), (.60,.20,.20,.35), (.25,.25,.50,.35),
           (.25,.50,.25,.35), (.50,0,.50,.35), (.45,.20,.35,.30),
           (.45,.20,.35,.40), (.65,.35,0,.35), (0,0,1,.35)]


def predictions(models, svc):
    outputs = [[] for _ in range(len(OPTIONS)+6)]
    for left, tiny, base, specialist in zip(*models, svc, strict=True):
        assert left.keys() == tiny.keys() == base.keys()
        for j, (a,b,c,t) in enumerate(OPTIONS):
            probs = {k:a*left[k]+b*tiny[k]+c*base[k] for k in sorted(left)}
            key = max(probs, key=probs.get, default='NONE')
            q = probs.get(key, 0)
            outputs[j].append(key if q >= t else 'NONE')
            if j == 0:
                for i,w in enumerate((.1,.2)):
                    adjusted = (1-w)*q + w*specialist.get(key,0)
                    outputs[len(OPTIONS)+i].append(key if adjusted >= t else 'NONE')
        top = max(specialist, key=specialist.get, default='NONE')
        for i,t in enumerate((.25,.30,.35,.40)):
            outputs[len(OPTIONS)+2+i].append(top if specialist.get(top,0)>=t else 'NONE')
    return outputs


def evaluate(val, pred):
    y = np.array([r['target'] for r in val])
    vert = np.array([r['vertical'] for r in val])
    p = np.array([row[:len(val)] for row in pred])
    counts = np.stack([(p==y)&(p!='NONE'), (p!='NONE').astype(int)+(y!='NONE')], axis=2)
    labels = [r['vertical']+str(r['target']=='NONE') for r in val]
    splits = [list(StratifiedKFold(5,shuffle=True,random_state=s).split(val,labels))
              for s in range(42,62)]
    def f1(n):
        return 2*n[...,0]/np.maximum(n[...,1],1)
    results = {}
    for g in VERTICALS:
        local = counts * (vert==g)[None,:,None]
        total = local.sum(axis=1)
        print(g, 'full val', f1(total).round(5))
        hold = np.array([[local[:,h].sum(axis=1) for _,h in folds] for folds in splits])
        choices = {'fixed':[0], 'weights':list(range(5))+[7,8],
                   'weights_threshold':list(range(9))}
        if g=='Services':
            choices.update(specialist=[11,12,13,14], adjust=[0,9,10])
        for method, ids in choices.items():
            idx = np.array(ids)[f1(total-hold)[:,:,ids].argmax(axis=2)]
            selected = hold[np.arange(20)[:,None],np.arange(5),idx]
            scores = f1(selected.sum(axis=1))
            print(method, scores.mean().round(6), np.bincount(idx.ravel()))
            results[g,method] = scores
    for method in ('fixed','weights','weights_threshold','adjust'):
        values = np.mean([results.get((g,method),results[g,'fixed']) for g in VERTICALS],axis=0)
        print(method, values.mean(), values.min(), values.max())


def main(source):
    val, test = [read(source,k) for k in ('val','test')]
    models = [json.loads(Path(k+'.json').read_text(encoding='utf8'))
              for k in ('expanded','transformer','strong','services')]
    pred = predictions(models[:3],models[3])
    evaluate(val,pred)
    chosen = [pred[int(r['vertical'] == 'Transport')][i]
              for i, r in enumerate(val + test)]
    from ..evaluate import score
    print('Transport-only variant selected after validation')
    score(val, chosen[:len(val)])
    save(test, chosen[len(val):], 'answer_v3_transport.csv')


if __name__ == '__main__':
    main(sys.argv[1])
