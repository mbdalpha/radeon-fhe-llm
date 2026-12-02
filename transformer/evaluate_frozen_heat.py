"""Score the last word of the English LAMBADA test documents."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, GPT2Config

from train_frozen_heat import digest, load_heat, reload_folded


def load_examples(tokenizer, path):
    examples = []
    for text in pq.read_table(path, columns=['text'])['text'].to_pylist():
        prompt, word = text.strip().rsplit(' ', 1)
        context = tokenizer.encode(prompt, add_special_tokens=False)
        target = tokenizer.encode(' ' + word, add_special_tokens=False)
        if not context or not target or context + target != tokenizer.encode(text.strip(), add_special_tokens=False):
            raise ValueError('LAMBADA target does not fall on a token boundary')
        examples.append((context, target))
    return sorted(examples, key=lambda e: len(e[0]) + len(e[1]))


@torch.inference_mode()
def evaluate(model, examples, pad):
    device = next(model.parameters()).device
    nll, correct, total_tokens = 0.0, 0, 0
    batch_size = 12
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        width = max(len(context) + len(target) - 1 for context, target in batch)
        ids = torch.full((len(batch), width), pad, dtype=torch.long, device=device)
        for idx, (context, target) in enumerate(batch):
            tokens = (context + target)[:-1]
            ids[idx, :len(tokens)] = torch.tensor(tokens, device=device)
        logits = model(ids, use_cache=False).logits
        target_logits = torch.cat([logits[idx, len(context) - 1:len(context) + len(target) - 1]
                                   for idx, (context, target) in enumerate(batch)])
        expected = torch.tensor([token for _, target in batch for token in target], device=device)
        nll += float(F.cross_entropy(target_logits.float(), expected, reduction='sum'))
        ok = target_logits.argmax(-1).eq(expected)
        correct += sum(part.all().item() for part in ok.split([len(target) for _, target in batch]))
        total_tokens += expected.numel()
    return {'examples': len(examples), 'target_tokens': total_tokens,
            'target_nll': nll / total_tokens, 'last_word_exact_match': correct / len(examples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'heat', 'data', 'candidates', 'control', 'out'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = GPT2Config.from_pretrained(args.base, local_files_only=True)
    config._attn_implementation = 'sdpa'
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    data = load_examples(tok, args.data)
    scores = {'data_sha256': digest(args.data), 'models': {}}
    device = torch.device('cuda')
    teacher = load_heat(config, args.heat, device)
    scores['models']['heat'] = evaluate(teacher, data, tok.eos_token_id)
    del teacher
    paths = {'tuned': (args.control / 'tuned.pt', ()),
             'late': (args.candidates / 'late.pt', range(6, 12)),
             'all': (args.candidates / 'all.pt', range(12))}
    for name, (path, layers) in paths.items():
        model = reload_folded(config, path, layers, device)
        scores['models'][name] = evaluate(model, data, tok.eos_token_id)
        print(name, scores['models'][name], flush=True)
        del model
    args.out.write_text(json.dumps(scores, indent=2) + '\n')


if __name__ == '__main__':
    main()
