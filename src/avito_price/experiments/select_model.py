"""Compare models with cross-validated threshold and ensemble selection."""
import json
import sys
from sklearn.model_selection import StratifiedKFold
from ..evaluate import read, score, save


def blend(a, b, weight):
    for left, right in zip(a, b, strict=True):
        combined = {k: (1-weight)*left.get(k, 0) + weight*right.get(k, 0)
                    for k in left.keys() | right.keys()}
        top = max(sorted(combined), key=combined.get, default='NONE')
        yield top, combined.get(top, 0)


def main(source, transformer_path=None):
    val, test = [read(source, split) for split in ('val', 'test')]
    pairs = [('candidates.json', 'expanded.json')]
    if transformer_path:
        pairs.append(('expanded.json', transformer_path))
    configs = []
    for left, right in pairs:
        with open(left, encoding='utf8') as file:
            a = json.load(file)
        with open(right, encoding='utf8') as file:
            b = json.load(file)
        for weight in (0, .35, .65, .85, 1):
            ranked = list(blend(a, b, weight))
            for threshold in (.3, .35, .4, .45, .5):
                configs.append(((left, right, weight, threshold),
                                [p if q >= threshold else 'NONE' for p,q in ranked]))
    def select(index, candidates):
        rows = [val[i] for i in index]
        return max(candidates, key=lambda config:
                   score(rows,[config[1][i] for i in index], False))
    labels = [r['vertical']+str(r['target']=='NONE') for r in val]
    folds = list(StratifiedKFold(5,shuffle=True,random_state=42).split(val,labels))
    families = {'All candidates': configs}
    if transformer_path:
        families = {
            'Expanded CatBoost (tuned threshold)': [
                c for c in configs if c[0][1]=='expanded.json' and c[0][2]==1
            ],
            'RuBERT (tuned threshold)': [
                c for c in configs if c[0][1]==transformer_path and c[0][2]==1
            ],
            **families,
        }
        print('Current CatBoost (fixed threshold 0.30)')
        current = next(pred for params,pred in configs
                       if params[1:] == ('expanded.json', 1, .3))
        score(val,current[:len(val)])
    for family, options in families.items():
        held_out = ['NONE']*len(val)
        print(f'Cross-validated selection — {family}')
        for fit, hold in folds:
            params, pred = select(fit, options)
            print('Fold configuration:', params)
            for i in hold:
                held_out[i] = pred[i]
        score(val, held_out)
    params, pred = select(range(len(val)), configs)
    print('Final configuration and score on its tuning data:', params)
    score(val,pred[:len(val)])
    save(test,pred[len(val):],'answer_gpu.csv' if transformer_path else 'answer.csv')


if __name__ == '__main__':
    main(*sys.argv[1:])
