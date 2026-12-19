"""Learn to rank buyer spans using out-of-fold context scores."""
import json
import re
import sys
import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from .evaluate import read, VERTICALS, score, save

PRICE = re.compile(
    r'(?:\d+(?:[ \xa0.,]\d{3})*(?:[.,]\d+)?|'
    r'\b(?:миллион\w*|лям\w*|полтора|пятьсот|тысяч[ауи]?|сотк[ау]|полтинник|полляма)\b)'
    r'(?:[ \xa0]?(?:тыс(?:яч[аиу]?)?|млрд|миллион\w*|мил|млн?|лям\w*|[тткkmм])\b\.?(?=\s*р)|'
    r'[ \xa0]?(?:тыс(?:яч[аиу]?)?|млрд|миллион\w*|мил|млн?|лям\w*|[ткkmм])(?=\W|р|$))?'
    r'(?:[ \xa0]?(?:руб(?:лей|ля|ль)?\b|р\b|₽|\$))?', re.I)


def learned_patterns(train):
    shapes = set()
    for row in train:
        target = row['target']
        if target == 'NONE' or not target or target != target.strip():
            continue
        parts = re.split(r'(\d+)', target)
        shapes.add(''.join(r'\d+' if p.isdecimal() else re.escape(p) for p in parts))
    return [re.compile(r'(?<!\w)'+s+r'(?!\w)', re.I) for s in sorted(shapes)
            if s != r'\d+']


def extract(row, patterns=(), contextual=False):
    msgs = json.loads(row['payload'])
    found = []
    for i, msg in enumerate(msgs):
        if msg['side']:
            continue
        source = msg['text']
        original = list(PRICE.finditer(source))
        matches = {m.span(): (m, True) for m in original}
        if re.search(r'\d|тыс|мил|лям|сто|сот|пять|десят|пол',source,re.I):
            for pattern in patterns:
                for m in pattern.finditer(source):
                    if not re.match(r'\d[.,]\d', source[m.end()-1:m.end()+2]):
                        matches.setdefault(m.span(), (m, False))
        for m, original_match in sorted(matches.values(), key=lambda item:item[0].span()):
            if not re.search(r'<[^>]*$', source[:m.start()]):
                found.append((i,m,original_match))
    for j, (i, m, original_match) in enumerate(found):
        raw = m.group()
        s = m.string.lower()
        a, b = m.span()
        prev = msgs[i-1]['text'].lower() if i else ''
        after = msgs[i+1]['text'].lower() if i+1 < len(msgs) else ''
        if contextual:
            buyer_turn = m.string[max(0,a-220):a]+' [ '+raw+' ] '+m.string[b:b+220]
            surrounding = (row['vertical']+' | Перед: '+prev[-130:]+' | После: '+after[:130])
            yield raw, buyer_turn, surrounding
            continue
        digits = re.sub(r'\D', '', raw)
        value = int(digits[:12] or 0)
        left, right = s[:a], s[b:]
        context = re.sub(r'\d+', '#', '^'+left[-72:]+' @ '+right[:72]+'$')
        local = [re.sub(r'\d+', '#', part) for part in (left,right)]
        other = re.sub(r'\d+', '#', prev[-70:]+' | '+after[:80])
        f = [int(row['vertical']==v) for v in VERTICALS]
        f += [len(msgs), i, len(msgs)-i, len(found), j, len(found)-j,
              len(left.strip()), len(right.strip()), len(s), len(raw), len(digits), value,
              len(digits)-len(digits.rstrip('0')), int(raw in prev), int(raw in after),
              int(bool(re.search(r'[а-яa-z₽]', raw.lower()))), int(s.endswith('?')),
              int(bool(re.search(r'\bза\s*$', left))), int(bool(re.search(r'\bдо\s*$', left))),
              int(bool(re.match(r'\s*(?:отда|заб|возь|куп|уступ|заберу)',right))),
              int(bool(re.search('бюджет|предлага|готов|забра|куплю|максим|рассмотр|уступ',s))),
              int(bool(re.search('достав|скид|доплат|обмен|сброс|скин',s))),
              int(bool(re.search('нет|мал[оа]|низк|дешев|торг|миним|уступ|готов|отда',after)))]
        if patterns:
            f += [int(original_match), sum(k==i and other_m.start()==a
                                           for k,other_m,_ in found),
                  int(bool(re.search(r'\d[.,]\d',raw))),
                  int(raw.endswith('.')), raw.count(' '), raw.count('\xa0')]
        yield raw, f, [context,local[0][-16:]+'@'+local[1][:16],other]


def main(source, expanded=False, vertical=None):
    train, val, test = [read(source, k) for k in ('train','val','test')]
    original_rows = val + test
    if vertical:
        train, val, test = [[r for r in split if r['vertical'] == vertical]
                            for split in (train, val, test)]
    rows = train+val+test
    patterns = learned_patterns(train) if expanded else ()
    data = [(i,*item) for i,r in enumerate(rows) for item in extract(r,patterns)]
    ids, spans, feat, texts = zip(*data)
    n = np.searchsorted(ids, len(train))
    y = np.array([rows[i]['target']==p for i,p in zip(ids[:n], spans[:n])], dtype=int)
    groups = [rows[i]['chat_id'] for i in ids[:n]]
    folds = list(GroupKFold(5).split(y,y,groups))
    features = [np.array(feat)]
    print('Candidates',len(data),flush=True)
    for docs in zip(*texts):
        vec = TfidfVectorizer(analyzer='char',ngram_range=(2,5),min_df=4,sublinear_tf=True)
        x = vec.fit_transform(docs[:n])
        xt = vec.transform(docs[n:])
        prob = np.zeros(len(data))
        for tr, va in folds:
            model = LogisticRegression(C=10,solver='liblinear',random_state=42).fit(x[tr],y[tr])
            prob[va] = model.decision_function(x[va])
            prob[n:] += model.decision_function(xt)/len(folds)
        features.append(prob[:,None])
        print('Context ready',flush=True)
    x = np.hstack(features)
    pred = np.zeros(len(data)-n)
    for seed in range(3):
        model = CatBoostClassifier(iterations=450, depth=6, learning_rate=.065, random_seed=seed,
                                   thread_count=5, verbose=False, allow_writing_files=False)
        model.fit(x[:n],y)
        pred += model.predict_proba(x[n:])[:,1]/3
    out = [{} for _ in val+test]
    for i,p,q in zip(ids[n:],spans[n:],pred):
        d = out[i-len(train)]
        d[p] = max(d.get(p,0),q)
    if vertical:
        predictions = iter(out)
        out = [next(predictions) if row['vertical']==vertical else {} for row in original_rows]
        assert next(predictions, None) is None
        with open(vertical.lower()+'.json', 'w', encoding='utf8') as f:
            json.dump(out,f,ensure_ascii=False)
        return
    with open('expanded.json' if expanded else 'candidates.json','w',encoding='utf8') as f:
        json.dump(out,f,ensure_ascii=False)
    prices = [max(d,key=d.get) if max(d.values(),default=0)>=.4 else 'NONE' for d in out]
    score(val,prices[:len(val)])
    if not expanded:
        save(test,prices[len(val):],'answer.csv')


if __name__ == '__main__':
    main(sys.argv[1], '--expanded' in sys.argv[2:])
