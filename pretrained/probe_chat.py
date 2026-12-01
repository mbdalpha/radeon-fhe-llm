import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer


QUESTIONS = (
    ("What is the capital of Ireland? Reply with the city name only.", "Dublin"),
    ("What is 7 + 5? Reply with the number only.", "12"),
    ("Convert two meters to centimeters. Reply with the number only.", "200"),
    ("What is the opposite of cold? Reply with one word.", "hot"),
    ("Complete the sequence: 2, 4, 6, 8, __. Reply with the missing number.", "10"),
    ("What is the largest planet in our solar system? Reply with the planet name only.", "Jupiter"),
    ("What is the primary language of Brazil? Reply with the language name only.", "Portuguese"),
    ("Which gas do plants absorb during photosynthesis? Reply with the gas name only.", "carbon dioxide"),
    ("Put these three letters in alphabetical order: C, A, B. Reply with the letters only, with no separators.", "ABC"),
    ("How many sides does a hexagon have? Reply with the number only.", "6"),
)

CONFIRMATION_QUESTIONS = (
    ("Name the capital city of Japan. Give only the city name.", "Tokyo"),
    ("Multiply 4 by 3. Give only the result.", "12"),
    ("One kilogram is how many grams? Give only the number.", "1000"),
    ("Write an antonym of 'open'. Give just one word.", "closed"),
    ("Fill the last term: 5, 10, 15, 20, __. Give only the number.", "25"),
    ("Which planet is closest to the Sun? Give only its name.", "Mercury"),
    ("Which language is predominant in Mexico? Give only its name.", "Spanish"),
    ("What is the chemical symbol for gold? Give only the symbol.", "Au"),
    ("Order the letters D, B, F alphabetically and concatenate them. Give only the result.", "BDF"),
    ("How many sides does a pentagon have? Give only the number.", "5"),
)


@torch.inference_mode()
def probe(model, tokenizer, device, questions):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prompt = [encode("User:\n") + encode(question + "\n\n") + encode("Assistant:\n") for question, _ in questions]
    generated = [[] for _ in questions]
    finished = set()
    end = tokenizer.token_to_id("<|endoftext|>")
    pad = tokenizer.token_to_id("<|padding|>")
    model.eval()
    for _ in range(16):
        live = [i for i in range(len(prompt)) if i not in finished]
        if not live:
            break
        rows = [prompt[i] + generated[i] for i in live]
        width = max(map(len, rows))
        ids = torch.tensor([row + [pad] * (width - len(row)) for row in rows], device=device)
        logits = model(ids)
        for i, row, predictions in zip(live, rows, logits):
            token = int(predictions[len(row) - 1].argmax())
            if token == end:
                finished.add(i)
                continue
            generated[i].append(token)
            if "\n" in tokenizer.decode(generated[i]).strip():
                finished.add(i)

    results = []
    for (question, expected), tokens in zip(questions, generated):
        response = tokenizer.decode(tokens).strip()
        first_line = response.split("\n", 1)[0].strip().strip(' .!"\'').casefold()
        if expected.isdecimal():
            first_line = first_line.replace(",", "")
        results.append({"question": question, "expected": expected, "response": response,
                        "matched_first_line": first_line == expected.casefold()})
    return {"matched_first_lines": sum(item["matched_first_line"] for item in results), "examples": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("candidates", nargs="+", type=Path)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.root))
    from finetune import load_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer.from_file(str(args.root / "inputs/tokenizer.json"))
    model, _ = load_model(args.root, device)

    def measure():
        measured = {"direct": probe(model, tokenizer, device, QUESTIONS)}
        if args.confirm:
            measured["confirmation"] = probe(model, tokenizer, device, CONFIRMATION_QUESTIONS)
        return measured

    result = {"base": measure()}
    for candidate in args.candidates:
        weights = candidate / "pbd430a_weights.npz"
        with weights.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != json.loads((candidate / "metrics.json").read_text())["weights_sha256"]:
            raise ValueError(f"checkpoint digest mismatch for {candidate.name}")
        with np.load(weights, allow_pickle=False) as archive:
            model.load_state_dict({name: torch.from_numpy(archive[name]) for name in archive.files}, strict=True)
        result[candidate.name] = measure()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
