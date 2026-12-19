"""Use expanded.json and transformer.json from Kaggle v1 and strong.json from v2."""
import json
import sys
from pathlib import Path
from collections import Counter

from sklearn.model_selection import StratifiedKFold
from ..evaluate import read, save, score


def main(source):
    val, test = [read(source, split) for split in ('val', 'test')]
    models = [json.loads(Path(name + '.json').read_text(encoding='utf8'))
              for name in ('expanded', 'transformer', 'strong')]
    labels = [r['vertical'] + str(r['target'] == 'NONE') for r in val]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(val, labels))
    for name, weights in [('v1', (.65, .35, 0)), ('base', (0, 0, 1)),
                          ('v2', (.45, .20, .35))]:
        pred = []
        for rows in zip(*models, strict=True):
            if not rows[0].keys() == rows[1].keys() == rows[2].keys():
                raise ValueError(f'Candidate mismatch at {len(pred)}')
            scores = {k: sum(w * row[k] for w, row in zip(weights, rows))
                      for k in sorted(rows[0])}
            top = max(scores, key=scores.get, default='NONE')
            pred.append(top if scores.get(top, 0) >= .35 else 'NONE')
        print(name)
        score(val, pred[:len(val)])
        print('Services', Counter(
            'miss' if p == 'NONE' else 'extra' if r['target'] == 'NONE' else 'wrong'
            for r, p in zip(val, pred) if r['vertical'] == 'Services' and p != r['target']))
        print('Fixed configurations by fold', [
            score([val[i] for i in h], [pred[i] for i in h], False) for _, h in folds])
        if name == 'v2':
            save(test, pred[len(val):], 'answer_v2.csv')


if __name__ == '__main__':
    main(sys.argv[1])
