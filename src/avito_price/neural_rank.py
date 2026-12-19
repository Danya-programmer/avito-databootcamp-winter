"""Chat-level listwise price ranking. NONE is the zero-logit reference."""
import sys
import json
import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from .candidates import extract, learned_patterns
from .evaluate import read, score

class PriceRanker(nn.Module):
    def __init__(self, width, n):
        super().__init__()
        self.text = nn.Linear(width, 48)
        self.hidden = nn.Sequential(nn.Linear(n+48,64),nn.SiLU(),nn.Dropout(.25))
        self.head = nn.Sequential(nn.Linear(128,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self, docs, features, group, size):
        h = self.hidden(torch.cat([features,self.text(docs)],1))
        pooled = h.new_zeros(size,64).index_add_(0,group,h)
        pooled = pooled / torch.bincount(group,minlength=size).clamp(min=1)[:,None]
        return self.head(torch.cat([h,pooled[group]],1)).flatten()


def main(source):
    torch.set_num_threads(4)
    train,val,test = [read(source,k) for k in ('train','val','test')]
    rows = train+val+test
    pats = learned_patterns(train)
    items = [(i,*x) for i,r in enumerate(rows) for x in extract(r,pats)]
    ids, spans, feat, texts = zip(*items)
    n = np.searchsorted(ids,len(train))
    features = np.log1p(np.asarray(feat,dtype=np.float32))
    features = torch.tensor(((features-features[:n].mean(0))/features[:n].std(0).clip(.1)).clip(-5,5))
    import scipy.sparse as sp
    xs = []
    for docs,limit in zip(zip(*texts),[4500,2500,2000]):
        vec = TfidfVectorizer(analyzer='char',ngram_range=(2,5),min_df=6,
                              max_features=limit,sublinear_tf=True,dtype=np.float32)
        vec.fit(docs[:n])
        xs.append(vec.transform(docs))
    x = sp.hstack(xs,format='csr')
    groups = [[] for _ in rows]
    for j,i in enumerate(ids):
        groups[i].append(j)
    fit = [i for i in range(len(train)) if groups[i] and
           (train[i]['target']=='NONE' or any(spans[j]==train[i]['target'] for j in groups[i]))]
    print('Train chats with candidates',len(fit),'features',x.shape,flush=True)
    def batch(indices):
        lengths = [len(groups[i]) for i in indices]
        ix = np.array([j for i in indices for j in groups[i]],dtype=int)
        group = torch.from_numpy(np.repeat(np.arange(len(indices)),lengths)).long()
        pos = torch.arange(len(ix))-torch.tensor(np.repeat(np.cumsum(lengths)-lengths,lengths))
        logits = model(torch.from_numpy(x[ix].toarray()),features[ix],group,len(indices))
        z = logits.new_full((len(indices),1+max(lengths)),-1e5)
        z[:,0] = 0
        z[group,pos+1] = logits
        return z,ix,group,pos
    out = [{} for _ in val+test]
    seeds = [42,73,107]
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = PriceRanker(x.shape[1],features.shape[1])
        opt = torch.optim.AdamW(model.parameters(),lr=.003)
        for epoch in range(7):
            order = rng.permutation(fit)
            losses = []
            for start in range(0,len(order),256):
                indices = order[start:start+256]
                z,ix,g,pos = batch(indices)
                correct = torch.zeros_like(z,dtype=torch.bool)
                correct[:,0] = torch.tensor([train[i]['target']=='NONE' for i in indices])
                correct[g,pos+1] = torch.tensor([spans[j]==train[ids[j]]['target'] for j in ix])
                loss = -torch.logsumexp(z.log_softmax(1).masked_fill(~correct,-1e5),1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            print(seed,epoch+1,round(np.mean(losses),4),flush=True)
        model.eval()
        with torch.no_grad():
            for start in range(len(train),len(rows),256):
                indices = range(start,min(start+256,len(rows)))
                z,ix,g,pos = batch(indices)
                probs = z.softmax(1)[g,pos+1].tolist()
                for j,q in zip(ix,probs):
                    d = out[ids[j]-len(train)]
                    d[spans[j]] = d.get(spans[j],0)+q/len(seeds)
    with open('neural.json','w',encoding='utf8') as f:
        json.dump(out,f,ensure_ascii=False)
    score(val,[max(d,key=d.get) if max(d.values(),default=0)>=.35 else 'NONE' for d in out[:len(val)]])

if __name__ == '__main__':
    main(sys.argv[1])
