"""Query-intent classifier: fine-tuned transformer vs two baselines (Req C).

Split BY TEMPLATE: per intent, 2 of the 8 templates and 3 of the 10 hand-written queries are
held out for testing, so test queries have wording the model never saw in training.
Compared on the same test set:
  1. rules     the router's hand-written rules (D15); they can only output 4 of the 6 intents
  2. tfidf     TF-IDF (words + word pairs) + logistic regression
  3. minilm    all-MiniLM-L6-v2 with a classification head, fine-tuned (all weights updated)
Run from the repository root:  python training/intent_train.py
"""
import csv
import pathlib
import random
import sys
import time

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, "retrieval")
from router import route_rules as route       # type: ignore     # noqa: E402

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OUT_DIR = pathlib.Path("models/intent")
EPOCHS, BATCH, LR, SEED = 10, 16, 5e-5, 42

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ---- 1. split by template ----
rows = list(csv.DictReader(open("data/intent/train_pool.csv", encoding="utf-8")))
labels = sorted({r["intent"] for r in rows})
test_groups = set()
for intent in labels:
    templates = sorted({r["template"] for r in rows if r["intent"] == intent and r["origin"] == "template"})
    hand = sorted({r["template"] for r in rows if r["intent"] == intent and r["origin"] == "hand"})
    test_groups |= set(random.sample(templates, 2)) | set(random.sample(hand, 3))
train = [r for r in rows if r["template"] not in test_groups]
test = [r for r in rows if r["template"] in test_groups]
X_train, y_train = [r["query"] for r in train], [r["intent"] for r in train]
X_test, y_test = [r["query"] for r in test], [r["intent"] for r in test]
print(f"train {len(train)}  test {len(test)}  (test = held-out templates + hand-written queries)")

results = {}
# ---- 2. baseline: rules ----
results["rules"] = [route(q)[0] for q in X_test]
# ---- 3. baseline: TF-IDF + logistic regression ----
tfidf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                      LogisticRegression(max_iter=1000))
tfidf.fit(X_train, y_train)
results["tfidf"] = list(tfidf.predict(X_test))

# ---- 4. fine-tune the transformer ----
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(labels), id2label=dict(enumerate(labels)),
    label2id={l: i for i, l in enumerate(labels)})
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
y_ids = torch.tensor([labels.index(y) for y in y_train])

start = time.perf_counter()
model.train()
for epoch in range(EPOCHS):
    order = torch.randperm(len(X_train))
    total = 0.0
    for i in range(0, len(order), BATCH):
        idx = order[i:i + BATCH]
        batch = tokenizer([X_train[j] for j in idx], padding=True, truncation=True, return_tensors="pt")
        loss = model(**batch, labels=y_ids[idx]).loss      # cross-entropy over the 6 intents
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total += loss.item() * len(idx)
    print(f"epoch {epoch + 1:>2}  training loss {total / len(X_train):.3f}")
train_seconds = time.perf_counter() - start

model.eval()
start = time.perf_counter()
with torch.no_grad():
    logits = model(**tokenizer(X_test, padding=True, truncation=True, return_tensors="pt")).logits
results["minilm"] = [labels[i] for i in logits.argmax(dim=1).tolist()]
ms_per_query = (time.perf_counter() - start) * 1000 / len(X_test)

# ---- 5. compare ----
print(f"\nfine-tuning time {train_seconds:.0f} s, inference {ms_per_query:.1f} ms/query\n")
print(f"{'model':<8}{'accuracy':>10}{'macro-F1':>10}")
for name, pred in results.items():
    acc = np.mean(np.array(pred) == np.array(y_test))
    print(f"{name:<8}{acc:>10.3f}{f1_score(y_test, pred, average='macro', labels=labels):>10.3f}")
print("\nfine-tuned model, per intent:")
print(classification_report(y_test, results["minilm"], labels=labels, digits=3, zero_division=0))
print("confusion matrix (rows = true, columns = predicted):", labels)
print(confusion_matrix(y_test, results["minilm"], labels=labels))
print("\nerrors of the fine-tuned model:")
for q, t, p in zip(X_test, y_test, results["minilm"]):
    if t != p:
        print(f"   true {t:<13} predicted {p:<13} {q}")

OUT_DIR.mkdir(parents=True, exist_ok=True)
model.save_pretrained(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
print(f"\nmodel saved -> {OUT_DIR}")