"""Paired V7/DoRA evaluation on the same preselected chats."""
import sys
import json
from pathlib import Path
from ..compare_llm import chosen, compare, codes
from ..tune_weights import encode, decode
from ..fusion_v6 import CONFIG
from ..evaluate import read, score, save


def report(v, t, ids, old, updated):
    n = len(v)
    selected = [i for i in ids if i < n]
    services = [i for i in selected if v[i]['vertical']=='Services']
    for name,p in [('V5',old['v5']),('V6',old['v6']),('V7',old['vote']),
                   ('V8',updated['vote']),('base direct',old['direct']),
                   ('DoRA direct',updated['direct'])]:
        print(name)
        score(v,p[:n])
        for group in (selected,services):
            print(sum(p[i]==v[i]['target'] for i in group),'of',len(group))
    print('V7 to V8 changes on test',sum(x!=y for x,y in zip(old['vote'][n:],updated['vote'][n:])))
    save(t,updated['vote'][n:],'answer_v8_experimental.csv')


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
    report(v,t,ids,*results)
