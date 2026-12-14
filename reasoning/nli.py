"""NLI / contradiction detection: pretrained cross-encoder vs lexical baseline (Req C, used in E/F).

Model: cross-encoder/nli-deberta-v3-small. A CROSS-encoder reads premise and hypothesis together
in one input ([CLS] premise [SEP] hypothesis [SEP]), so every word of one can attend to every word
of the other, and outputs 3 scores: contradiction / entailment / neutral.
Baseline (rules fixed before looking at results): share of hypothesis words found in the premise;
high overlap + a new number or a negation mismatch -> contradiction; overlap >= 0.8 -> entailment.
Evaluated on the 55 hand-labelled pairs in data/nli/pairs.csv.
Run from the repository root:  python reasoning/nli.py
"""
import collections
import csv
import re
import time

import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
LABELS = ["contradiction", "entailment", "neutral"]
WORD = re.compile(r"[a-z]+|\d+(?:[.,]\d+)?")
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
NEGATION = {"no", "not", "never", "none", "without"}


def lexical_baseline(premise, hypothesis):
    p, h = set(WORD.findall(premise.lower())), set(WORD.findall(hypothesis.lower()))
    overlap = len(p & h) / max(len(h), 1)                       # share of hypothesis words in premise
    new_number = bool(set(NUMBER.findall(hypothesis)) - set(NUMBER.findall(premise)))
    negation_mismatch = (NEGATION & p) != (NEGATION & h)
    if overlap >= 0.5 and (new_number or negation_mismatch):
        return "contradiction"
    if overlap >= 0.8:
        return "entailment"
    return "neutral"


class NLI:
    def __init__(self, model_name=MODEL_NAME):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        self.id2label = {i: label.lower() for i, label in self.model.config.id2label.items()}

    def predict(self, pairs, batch_size=16):
        """pairs: [(premise, hypothesis)]. Returns [(label, {label: probability})]."""
        out = []
        for i in range(0, len(pairs), batch_size):
            premises, hypotheses = zip(*pairs[i:i + batch_size])
            enc = self.tokenizer(list(premises), list(hypotheses), padding=True, truncation=True,
                                 max_length=512, return_tensors="pt")
            with torch.no_grad():
                probs = self.model(**enc).logits.softmax(dim=-1)
            for row in probs:
                scores = {self.id2label[j]: float(p) for j, p in enumerate(row)}
                out.append((max(scores, key=scores.get), scores))
        return out


if __name__ == "__main__":
    rows = list(csv.DictReader(open("data/nli/pairs.csv", encoding="utf-8")))
    gold = [r["label"] for r in rows]
    pairs = [(r["premise"], r["hypothesis"]) for r in rows]

    baseline = [lexical_baseline(p, h) for p, h in pairs]
    nli = NLI()
    start = time.perf_counter()
    model_out = nli.predict(pairs)
    ms = (time.perf_counter() - start) * 1000 / len(pairs)
    model = [label for label, _ in model_out]

    print(f"pairs: {len(rows)}  {dict(collections.Counter(gold))}   model: {ms:.0f} ms/pair\n")
    print(f"{'method':<10}{'accuracy':>10}{'macro-F1':>10}{'contradiction F1':>18}")
    for name, pred in [("lexical", baseline), ("deberta", model)]:
        acc = sum(p == g for p, g in zip(pred, gold)) / len(gold)
        macro = f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0)
        contra = f1_score(gold, pred, labels=["contradiction"], average="macro", zero_division=0)
        print(f"{name:<10}{acc:>10.3f}{macro:>10.3f}{contra:>18.3f}")

    print("\ndeberta per label:")
    print(classification_report(gold, model, labels=LABELS, digits=3, zero_division=0))
    print("confusion matrix (rows = true, columns = predicted):", LABELS)
    print(confusion_matrix(gold, model, labels=LABELS))

    print("\nwhat the model predicts per REASON tag (Req E: period/entity/scope should NOT be contradiction):")
    by_reason = collections.defaultdict(collections.Counter)
    for r, p in zip(rows, model):
        by_reason[r["reason"]][p] += 1
    for reason, counts in sorted(by_reason.items()):
        print(f"   {reason:<12} {dict(counts)}")

    print("\nmodel errors:")
    for r, (p, scores) in zip(rows, model_out):
        if p != r["label"]:
            print(f"   {r['pair_id']} true {r['label']:<13} pred {p:<13} ({scores[p]:.2f})  [{r['reason']}]  "
                  f"{r['hypothesis'][:70]}")