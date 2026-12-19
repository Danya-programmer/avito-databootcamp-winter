"""Repeated held-out selection on validation predictions, before manual rules."""
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from .evaluate import read, save, VERTICALS
from .services_rules import adjust

WEIGHTS = [[.3375,.15,.2625,.25],[.45,.15,.15,.25],[.25,.25,.25,.25],
           [.4,.1,.2,.3],[.3,.1,.2,.4],[.3,.2,.35,.15],[.5,.1,.25,.15],
           [.2,.15,.25,.4],[.35,.25,.15,.25]]
THRESHOLDS = [.25,.30,.35,.40,.45,.50]


def encode(models):
    matrix = []
    for group in zip(*models, strict=True):
        keys = sorted(group[0])
        assert all(sorted(d)==keys for d in group)
        row = []
        for weights in WEIGHTS:
            scores = [sum(w*d[k] for w,d in zip(weights,group)) for k in keys]
            high = max(scores, default=0)
            n = sum(t <= high for t in THRESHOLDS)
            row.append(6*scores.index(high)+n if n else 0)
        matrix.append(row)
    return np.array(matrix)


def f1(counts):
    return 2*counts[...,0]/np.maximum(counts[...,1],1)


def experiment(rows, keys, matrix):
    truth = np.array([0 if r['target']=='NONE' else
                      sorted(d).index(r['target'])+1 if r['target'] in d else -1
                      for r,d in zip(rows,keys,strict=True)])
    categories = np.array([r['vertical'] for r in rows])
    labels = [r['vertical']+str(r['target']=='NONE') for r in rows]
    folds = [list(StratifiedKFold(5,shuffle=True,random_state=seed).split(rows, labels))
             for seed in range(42,62)]
    results = {}
    selected_config = {}
    for g in VERTICALS:
        ref = int(g=='Transport')
        order = [ref]+[i for i in range(len(WEIGHTS)) if i!=ref]
        options = [(w,t) for t in (2,1,3,0,4,5) for w in order]
        preds = np.array([np.where((matrix[:,w]-1)%6>=t, (matrix[:,w]+5)//6, 0)
                          for w,t in options])
        counts = np.stack([(preds==truth)&(truth!=0),
                           (preds>0).astype(int)+(truth!=0)],axis=-1)
        counts[:,categories!=g] = 0
        total = counts.sum(axis=1)
        hold = np.array([[counts[:,h].sum(axis=1) for _,h in splits] for splits in folds])
        train = total-hold
        print(g, 'V4',f1(total)[0])
        for method, ids in [('fixed',[0]),('weights',list(range(9))),
                            ('threshold',list(range(0,54,9))),('joint',list(range(54))),
                            ('guarded',list(range(54)))]:
            def select(data):
                values = f1(data)
                if method=='guarded':
                    # Require an F1 gain equivalent to 3 extra exact matches.
                    values = values.copy()
                    values[...,0] += 6/np.maximum(data[...,0,1],1)
                return np.array(ids)[values[...,ids].argmax(axis=-1)]
            picked = select(train)
            selected = hold[np.arange(len(folds))[:,None],np.arange(5),picked]
            scores = f1(selected.sum(axis=1))
            j = select(total)
            w,t = options[j]
            if method == 'guarded':
                selected_config[g] = (w, t)
            print(method, 'held-out',round(scores.mean(),6),'fit',round(f1(total)[j],6),
                  'weight_id',w,'threshold',THRESHOLDS[t],'frequency',int((picked==j).sum()))
            results.setdefault(method,[]).append(scores)
    for method, values in results.items():
        scores = np.mean(values,axis=0)
        print(method, scores.mean(), scores.min(), scores.max(),
              'wins', (scores>np.mean(results['fixed'],axis=0)).sum())
    return selected_config


def decode(rows, keys, matrix, config):
    output = []
    for row, d, codes in zip(rows, keys, matrix, strict=True):
        w, t = config[row['vertical']]
        code = codes[w]
        price = sorted(d)[(code-1)//6] if code and (code-1)%6 >= t else 'NONE'
        output.append(adjust(row, d, price))
    return output


if __name__ == '__main__':
    rows = read(sys.argv[1],'val')
    test = read(sys.argv[1],'test')
    models = [json.loads(Path(k+'.json').read_text(encoding='utf8'))
              for k in ('expanded','transformer','strong','large')]
    matrix = encode(models)
    n = len(rows)
    config = experiment(rows,models[0][:n],matrix[:n])
    print('Selected', config)
    save(test, decode(test,models[0][n:],matrix[n:],config), 'answer_v5.csv')
