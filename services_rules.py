"""Conservative Services adjustments based only on messages from the buyer."""
import json
import re

SOLD = re.compile(r'\b(?:продал[аи]?|продан[аоы]?|купил[аи]?|куплен[аоы]?)\s+(?:уже\s+)?за\s*$', re.I)
OFFER = re.compile(r'\b(?:готов[аы]?|могу|можем|смогу)\s+(?:отдать|заплатить|дать|оплатить|купить)(?:\s+за)?\s*$', re.I)
BUDGET = re.compile(r'\b(?:бюджет(?:ом)?|максимум|ближе\s+к)\s*(?:до|в|около)?\s*[:=-]?\s*$', re.I)
CAP = re.compile(r'^\s*[-–—,]?\s*(?:потолок|максимум)\b', re.I)
UNIT = re.compile(r'^\s*(?:кв|раза|лист|досок|скину|шт|кг|км|мм|см|м2|минут|час|дн|дней|метр|чел|рублей скидк|%|:)\w*', re.I)


def signals(row, keys):
    found, sold, live = [], set(), set()
    for msg in json.loads(row['payload']):
        if msg['side']:
            continue
        text = msg['text']
        for k in keys:
            if not k or not k[0].isdecimal():
                continue
            for m in re.finditer(r'(?<!\d)'+re.escape(k)+r'(?!\d)', text):
                l, r = text[:m.start()], text[m.end():]
                if SOLD.search(l):
                    sold.add(k)
                    continue
                live.add(k)
                if UNIT.search(r) or re.search(r'доплат|скидк',l[-32:],re.I):
                    continue
                if re.search(r'[-–—]\s*\d', k + r[:5]) or k.lower().endswith('м'):
                    continue
                if OFFER.search(l):
                    found.append(('offer', k))
                elif re.search(r'пробег|километр|возраст|площадь|размер', l[-32:], re.I):
                    continue
                elif BUDGET.search(l) or CAP.search(r):
                    found.append(('budget', k))
    return found, sold-live

def adjust(row, keys, predicted):
    if row['vertical'] != 'Services':
        return predicted
    found, sold = signals(row, keys)
    if predicted in sold:
        return 'NONE'
    unique = {k for _, k in found}
    if len(unique) == 1 and (predicted == 'NONE' or any(tag == 'offer' for tag, _ in found)):
        return next(iter(unique))
    return predicted
