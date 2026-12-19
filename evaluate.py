"""Exact span F1 and strict submission checks."""
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

VERTICALS = ('Goods', 'Transport', 'Realty', 'Services')


def read(source, split):
    name = split + '.csv'
    if Path(source).is_dir():
        raw = (Path(source) / name).read_bytes()
    else:
        with zipfile.ZipFile(source) as z:
            raw = z.read(name)
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline='')))


def check(rows, path):
    with open(path, encoding='utf-8', newline='') as f:
        reader = csv.reader(f, strict=True)
        if next(reader) != ['chat_id', 'target_price']:
            raise ValueError('Invalid header')
        result = {}
        for key, price in reader:
            if key in result or not price.strip() or price.strip() != price:
                raise ValueError(key)
            result[key] = price
    if len(result) != len(rows) or result.keys() != {r['chat_id'] for r in rows}:
        raise ValueError('IDs differ')
    return [result[r['chat_id']] for r in rows]


def score(rows, predictions, verbose=True):
    counts = {v: [0, 0, 0] for v in VERTICALS}
    for r, p in zip(rows, predictions, strict=True):
        t = r['target']
        c = counts[r['vertical']]
        c[0] += p != 'NONE'
        c[1] += t != 'NONE'
        c[2] += p == t != 'NONE'
    scores = {}
    for v, (p, t, c) in counts.items():
        scores[v] = 2*c / max(p+t, 1)
        if verbose:
            print(f'{v:10} P={p} T={t} C={c} F1={scores[v]:.5f}')
    macro = sum(scores.values())/4
    if verbose:
        print(f'Macro F1={macro:.6f}')
    return macro


def save(rows, prices, path):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['chat_id', 'target_price'])
        for r, p in zip(rows, prices, strict=True):
            if p != 'NONE' and not any(p in m['text'] and not m['side']
                                       for m in json.loads(r['payload'])):
                raise ValueError(r['chat_id'])
            writer.writerow([r['chat_id'], p])
    if check(rows, path) != prices:
        raise ValueError('CSV round trip failed')


if __name__ == '__main__':
    source, split, path = sys.argv[1:]
    rows = read(source, split)
    pred = check(rows, path)
    print('Valid rows:', len(pred))
    if split != 'test':
        score(rows, pred)
