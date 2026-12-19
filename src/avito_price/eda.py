"""Aggregate-only EDA. Run with a data folder or the original ZIP."""
import json
import re
import sys
from itertools import combinations
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from .evaluate import read, VERTICALS
from .candidates import extract, learned_patterns


def main(source):
    data = {s: read(source, s) for s in ('train', 'val', 'test')}
    patterns = learned_patterns(data['train'])
    stats = {}
    seen = {}
    for split, rows in data.items():
        ids = {r['chat_id'] for r in rows}
        dialogs = {r['payload'] for r in rows}
        seen[split] = ids, dialogs
        by_id = {}
        for r in rows:
            by_id.setdefault(r['chat_id'], []).append(r)
        duplicates = [pair for pair in by_id.values() if len(pair)>1]
        print('Repeated IDs, identical payload, conflicting labels',len(duplicates),
              sum(len({r['payload'] for r in pair})==1 for pair in duplicates),
              sum(len({r.get('target') for r in pair})>1 for pair in duplicates))
        print(split, len(rows), 'unique IDs, payloads', len(ids), len(dialogs))
        for category in (*VERTICALS, 'Total'):
            group = [r for r in rows if r['vertical']==category or category=='Total']
            if category=='Total':
                records = [rec for v in VERTICALS for rec in stats[split,v]]
            else:
                records = []
                for r in group:
                    messages = json.loads(r['payload'])
                    buyer = [m['text'] for m in messages if not m['side']]
                    target = r.get('target','NONE')
                    keys = {x[0] for x in extract(r,patterns)}
                    basic = {x[0] for x in extract(r)}
                    records.append((len(messages),len(keys),target!='NONE',
                                    target in basic,target in keys,
                                    any(target in m for m in buyer),
                                    bool(re.search(r'[^0-9]',target))))
            stats[split,category] = records
            x = np.asarray(records)
            pos = x[x[:,2]==1]
            print(category,len(group),'p50/p90 messages',np.percentile(x[:,0],[50,90]),
                  'no/multiple candidates',(x[:,1]==0).sum(),(x[:,1]>1).sum(),
                  'price/basic/expanded/buyer/non-digit',pos[:,2:].sum(0) if split!='test' else '-')
    for s,t in combinations(data,2):
        print(s,t,'shared IDs, exact payloads',*[len(a & b) for a,b in zip(seen[s],seen[t])])
    print('Shared train/val payloads with NONE in val',
          sum(r['payload'] in seen['train'][1] and r['target']=='NONE' for r in data['val']))
    fig,axes = plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
    for ax, title, field in zip(axes,['Диалоги с ценой покупателя','Два и более кандидата'],[2,1]):
        for j,(s,color) in enumerate(zip(data,['#17579a','#008879','#e59635'])):
            if field==2 and s=='test':
                continue
            values = [100*np.mean(np.array(stats[s,v])[:,field]>= (1 if field==2 else 2)) for v in VERTICALS]
            bars=ax.barh(np.arange(4)+j*.24,values,height=.22,label=s,color=color)
            ax.bar_label(bars,fmt='%.1f%%',padding=3,fontsize=9)
        ax.set_yticks(np.arange(4)+(.12 if field==2 else .24),VERTICALS)
        ax.invert_yaxis()
        ax.set_title(title,loc='left',fontweight='bold',pad=12)
        ax.set_xlim(0,max(b.get_width() for b in ax.patches)*1.24)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.legend(loc='upper left',bbox_to_anchor=(0,-.02),ncol=3,frameon=False)
    Path('docs/assets').mkdir(parents=True, exist_ok=True)
    fig.savefig('docs/assets/eda.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main(sys.argv[1])
