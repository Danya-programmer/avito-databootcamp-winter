"""Fine-tune a Russian BERT model on candidate prices, then export scores."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .candidates import extract, learned_patterns
from .evaluate import read


def encode(rows, patterns, tokenizer):
    records = [(i, price, buyer, nearby, price == row.get('target'))
               for i, row in enumerate(rows)
               for price, buyer, nearby in extract(row, patterns, contextual=True)]
    examples = []
    for start in range(0, len(records), 512):
        chunk = records[start:start+512]
        tokenized = tokenizer([r[2] for r in chunk], [r[3] for r in chunk],
                              padding='max_length', truncation=True, max_length=224,
                              return_tensors='pt')
        examples.append((tokenized.input_ids, tokenized.attention_mask,
                         torch.tensor([r[4] for r in chunk], dtype=torch.long)))
    arrays = [torch.cat(parts) for parts in zip(*examples, strict=True)]
    return records, TensorDataset(*arrays)


def model_args(batch, device):
    return {'input_ids': batch[0].to(device), 'attention_mask': batch[1].to(device)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('--model', default='cointegrated/rubert-tiny2')
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--output', type=Path, default=Path('transformer.json'))
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train, val, test = [read(args.source, split)[:args.limit]
                        for split in ('train', 'val', 'test')]
    patterns = learned_patterns(train)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
    model.to(device)
    _, train_data = encode(train, patterns, tokenizer)
    records, predict_data = encode(val+test, patterns, tokenizer)
    batches = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1, end_factor=.1,
        total_iters=len(batches)*args.epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type=='cuda')
    for epoch in range(args.epochs):
        model.train()
        losses = torch.zeros((), device=device)
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type=='cuda'):
                loss = model(**model_args(batch, device), labels=batch[2].to(device)).loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses += loss.detach()
        print(f'Epoch {epoch+1}: loss={losses.item()/len(batches):.5f}', flush=True)

    out = [{} for _ in val+test]
    model.eval()
    cursor = 0
    with torch.inference_mode():
        for batch in DataLoader(predict_data, batch_size=args.batch_size*2):
            probs = model(**model_args(batch, device)).logits.softmax(dim=1)[:,1].tolist()
            for (i,p,*_), q in zip(records[cursor:cursor+len(probs)], probs, strict=True):
                out[i][p] = max(out[i].get(p,0), q)
            cursor += len(probs)
    with args.output.open('w', encoding='utf8') as f:
        json.dump(out,f,ensure_ascii=False)


if __name__ == '__main__':
    main()
