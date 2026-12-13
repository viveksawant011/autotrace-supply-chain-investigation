"""Step 24/25 - document-type classifier: TF-IDF + logistic regression (Req A).

Classes = the four kinds of document in our corpus. When a user uploads an unknown
document, the classifier tells the system what kind of document it is.
Evaluation: 5-fold cross-validation GROUPED BY COMPANY / ARTICLE, so paragraphs of the
same company (incl. its near-duplicate FY2021/FY2022 paragraphs) are never in both
training and test data. Baseline: always predict the most frequent class.
Run from the repository root:  python ingest/doctype.py
"""
import pathlib

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from db import connect
from textprep import mask_names

LABELS = {"nhtsa": "recall_notice", "annual_report": "annual_report",
          "sec_10k": "regulatory_filing", "wikipedia": "encyclopedia"}
MODEL_PATH = pathlib.Path("models/doctype.joblib")

rows = connect().execute("SELECT source, company, title, text FROM documents").fetchall()
texts = [text for _, _, _, text in rows]
labels = np.array([LABELS[source] for source, _, _, _ in rows])
# group = company; Wikipedia has no company, so the article name is the group
groups = [company or title.rsplit(", paragraph", 1)[0] for _, company, title, _ in rows]

model = make_pipeline(
    TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2),
    LogisticRegression(max_iter=1000, class_weight="balanced"),
)

# Two variants: the raw text, and the text with capitalised words (names) masked.
masked = [mask_names(t) for t in texts]
pred_raw = cross_val_predict(model, texts, labels, groups=groups, cv=GroupKFold(n_splits=5))
predicted = cross_val_predict(model, masked, labels, groups=groups, cv=GroupKFold(n_splits=5))

majority = max(set(labels), key=list(labels).count)
baseline = np.full(len(labels), majority)
print(f"documents: {len(labels)}   groups (companies/articles): {len(set(groups))}")
for name, pred in [(f"baseline (always {majority})", baseline),
                   ("TF-IDF + LogReg, raw text", pred_raw),
                   ("TF-IDF + LogReg, names masked", predicted)]:
    print(f"{name:<36} accuracy {np.mean(pred == labels):.3f}  "
          f"macro-F1 {f1_score(labels, pred, average='macro'):.3f}")

print("\nnames-masked model:")
print(classification_report(labels, predicted, digits=3))
classes = sorted(set(labels.tolist()))
print("confusion matrix (rows = true, columns = predicted):", classes)
print(confusion_matrix(labels, predicted, labels=classes))

# Final model on all documents, saved for the app (classifying uploads).
model.fit(masked, labels)       # the app must call mask_names() before predict()
MODEL_PATH.parent.mkdir(exist_ok=True)
joblib.dump(model, MODEL_PATH)
print(f"\nmodel saved -> {MODEL_PATH}")

# What did it learn? The 8 words/phrases with the highest weight per class.
vectorizer, classifier = model.named_steps.values()
vocab = vectorizer.get_feature_names_out()
for cls, weights in zip(classifier.classes_, classifier.coef_):
    print(f"{cls:<18}: {', '.join(vocab[np.argsort(weights)[-8:][::-1]])}")