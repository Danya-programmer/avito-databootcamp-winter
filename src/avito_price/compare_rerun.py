"""Verify two test submissions against the same source, preserving price strings."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from .evaluate import VERTICALS, check, read


def compare(source, reference, rerun):
    rows = read(source, 'test')
    a, b = [check(rows, p) for p in (reference, rerun)]
    for path, prices in ((reference, a), (rerun, b)):
        print(Path(path).name, hashlib.sha256(Path(path).read_bytes()).hexdigest(),
              'prices', len(prices) - prices.count('NONE'))
        for r, p in zip(rows, prices, strict=True):
            if p != 'NONE' and not any(not m['side'] and p in m['text']
                                       for m in json.loads(r['payload'])):
                raise ValueError(f"Invalid buyer span in {path} for {r['chat_id']}")
    changes = {v: Counter() for v in VERTICALS}
    for r, old, new in zip(rows, a, b, strict=True):
        if old != new:
            kind = 'added' if old == 'NONE' else 'removed' if new == 'NONE' else 'changed'
            changes[r['vertical']][kind] += 1
    for v, counts in changes.items():
        print(v, counts.total(), dict(counts))
    print('Matches', sum(x == y for x, y in zip(a, b)), '/', len(rows))
    return changes


if __name__ == '__main__':
    compare(*sys.argv[1:])
