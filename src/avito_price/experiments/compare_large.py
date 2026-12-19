"""Evaluate the frozen v2/v3 models and RuRoBERTa-large, with and without Services rules."""
import json
import sys
from collections import Counter
from pathlib import Path

from sklearn.model_selection import StratifiedKFold

from ..evaluate import read, save, score
from ..services_rules import adjust


def predict(rows, models):
    result = {k: [] for k in ('v2', 'v3', 'large', 'four')}
    for row, cat, tiny, base, large in zip(rows, *models, strict=True):
        if not cat.keys() == tiny.keys() == base.keys() == large.keys():
            raise ValueError('Different candidate sets. Check dataset versions and row order.')
        predictions = {name: ('NONE', 0.) for name in result}
        for key in sorted(cat):
            v2 = .45*cat[key] + .20*tiny[key] + .35*base[key]
            v3 = (.60*cat[key] + .20*tiny[key] + .20*base[key]
                  if row['vertical'] == 'Transport' else v2)
            for name, prob in [('v2', v2), ('v3', v3), ('large', large[key]),
                               ('four', .75*v3 + .25*large[key])]:
                if prob > predictions[name][1]:
                    predictions[name] = key, prob
        for name, (key, prob) in predictions.items():
            result[name].append(key if prob >= .35 else 'NONE')
    return result


def with_rules(rows, keys, pred):
    return [adjust(r, d, x) for r, d, x in zip(rows, keys, pred, strict=True)]


def compare(val, results):
    labels = [r['vertical']+str(r['target']=='NONE') for r in val]
    folds = list(StratifiedKFold(5,shuffle=True,random_state=42).split(val,labels))
    for name, pred in results.items():
        p = pred[:len(val)]
        print(name)
        score(val, p)
        print('Folds:', [round(score([val[i] for i in h], [p[i] for i in h], False), 5)
                         for _,h in folds])
        print('Services errors', Counter(
            'miss' if x=='NONE' else 'extra' if r['target']=='NONE' else 'wrong price'
            for r,x in zip(val,p) if r['vertical']=='Services' and r['target']!=x))
        print('Changes vs v3', Counter(
            (old==r['target'], new==r['target']) for r,old,new in zip(val,results['v3'],p)
            if old!=new))


def main(source):
    val, test = read(source,'val'), read(source,'test')
    rows = val+test
    models = [json.loads(Path(name+'.json').read_text(encoding='utf8'))
              for name in ('expanded','transformer','strong','large')]
    results = predict(rows, models)
    for name in ('v3','four'):
        results[name+'_rules'] = with_rules(rows,models[0],results[name])
    compare(val,results)
    for name in ('four','four_rules'):
        save(test,results[name][len(val):],'answer_'+name+'.csv')


if __name__ == '__main__':
    main(sys.argv[1])
