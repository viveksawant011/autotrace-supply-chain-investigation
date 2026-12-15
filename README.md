# AutoTrace: Multi-Document Investigation of Automotive Recalls and Supplier Disruptions

AutoTrace answers questions about automotive recalls and supply-chain disruptions (for example the
2020–2023 semiconductor shortage) by combining evidence from four kinds of documents: NHTSA recall
notices, OEM/supplier annual reports, SEC 10-K filings and Wikipedia. Every answer is a list of
**verified facts with citations**. If the evidence is too weak, the system **abstains** instead of guessing.

Course project, SRH University. Author: Vivek Sawant.

---

## Contents

1. [Architecture](#1-architecture)
2. [Results at a glance](#2-results-at-a-glance)
3. [Repository structure](#3-repository-structure)
4. [Installation](#4-installation)
5. [Data and lawful access](#5-data-and-lawful-access)
6. [Reproducing the system, step by step](#6-reproducing-the-system-step-by-step)
7. [Running the app](#7-running-the-app)
8. [Model configuration](#8-model-configuration)
9. [Evaluation data, ground truth and results](#9-evaluation-data-ground-truth-and-results)
10. [Known limitations](#10-known-limitations)
11. [Troubleshooting](#11-troubleshooting)
12. [External resources and references](#12-external-resources-and-references)
13. [Use of generative AI](#13-use-of-generative-ai)

---

## 1. Architecture

![AutoTrace architecture](report/architecture.png)

The system has two halves.

**Building the knowledge base (offline, incremental).**
Documents are collected with their provenance, cleaned (PDF header/footer removal, de-hyphenation),
reduced to the pages and paragraphs that discuss disruptions, and stored in SQLite as citable units.
Each document is split into passages (128 words, 32-word overlap), checked for near-duplicates
(MinHash + LSH), classified by document type, and tagged with named entities and supplier–customer
relations. Three search indexes are built: keyword (BM25, written from scratch), meaning
(MiniLM embeddings in FAISS) and companies/dates (from the entity and relation tables).
New documents uploaded in the app go through the same steps without rebuilding anything.

**Answering a question (online, about 1 s).**

| Step                    | What happens                                                                                                                                                                                       |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Understand the question | A fine-tuned MiniLM classifier assigns one of 6 intents: exact, semantic, temporal, relational, multi-hop, contradiction.                                                                          |
| Find passages           | The intent sets the weights of the three retrievers; their rankings are merged with Reciprocal Rank Fusion. The top 8 passages are used.                                                           |
| Multi-hop (if needed)   | Questions such as "Which carmakers could be hit if Aptiv runs short of chips?" are decomposed: hop 1 finds supplier–customer links, hop 2 finds evidence for each partner in a different document. |
| Collect evidence        | Five sections: supported facts, conflicting evidence (NLI, with a reason tag: different entity / period / scope / genuine), inferred conclusions, missing information, uncertainty.                |
| Check facts             | Each fact is checked against its own source: NLI entailment, numbers and company names must appear. Coverage of the question decides between **answer** and **abstain**.                           |

Every design decision, with the measurement behind it, is recorded in
[`report/decisions.md`](report/decisions.md) (D1–D25).

---

## 2. Results at a glance

All numbers come from the files in `report/evidence/`. Retrieval is evaluated on 54 answerable
questions; answers on all 60 frozen questions (6 of them unanswerable by design).

**Retrieval** (`eval_results.txt`, frozen evaluation, D23)

| Strategy                       | R@5       | R@10      | MRR       | nDCG@10   |
| ------------------------------ | --------- | --------- | --------- | --------- |
| BM25                           | 0.759     | 0.852     | 0.682     | 0.695     |
| Dense (MiniLM)                 | 0.731     | 0.833     | 0.571     | 0.612     |
| Entity / date                  | 0.278     | 0.361     | 0.195     | 0.225     |
| **Hybrid (BM25 + dense, RRF)** | **0.787** | **0.870** | **0.705** | **0.720** |
| Router (intent model)          | 0.713     | 0.833     | 0.630     | 0.669     |

**Answers, full system.** The frozen result is the official one. The post-hoc column shows the same test
set after three fixes made _after_ seeing the frozen results (D24), so it is optimistic.

| Metric                                                              | Frozen (D23) | Post-hoc (D24)                  |
| ------------------------------------------------------------------- | ------------ | ------------------------------- |
| Answered (54 answerable)                                            | 0.870        | 0.963                           |
| Unanswerable correctly abstained                                    | 3/6          | 4/6                             |
| Reference recall                                                    | 0.540        | 0.672                           |
| Citation hit (answered, and a cited fact comes from a gold passage) | 0.667        | 0.759                           |
| False "genuine conflict" (8 contradiction questions)                | 2/8          | 2/8                             |
| Time per question                                                   | 0.97 s       | 0.95 s (1.40 s single-threaded) |

**Components against their baselines**

| Component                                   | Baseline                            | Model                                                 | Evidence             |
| ------------------------------------------- | ----------------------------------- | ----------------------------------------------------- | -------------------- |
| Query intent (66 held-out queries)          | rules 0.606 / TF-IDF 0.864 accuracy | fine-tuned MiniLM **0.985**                           | `intent.txt`         |
| Query intent (54 real evaluation questions) | –                                   | fine-tuned MiniLM **0.463** (distribution shift, D26) | `eval_recheck.txt`   |
| NLI (55 hand-labelled pairs)                | lexical overlap 0.582 accuracy      | DeBERTa-v3-small **0.818**                            | `nli.txt`            |
| Verifier (39 test claims)                   | NLI only F1 0.968                   | NLI + number + entity checks **F1 1.000**             | `verifier.txt`       |
| Document type (452 docs, grouped 5-fold CV) | majority class macro-F1 0.191       | TF-IDF + LogReg, names masked **0.836**               | `step25_doctype.txt` |
| Near-duplicates (vs brute force)            | brute force 0.97 s                  | MinHash + LSH 0.55 s, recall 57/60                    | `step22_dedup.txt`   |

Citation hits were corrected after the final review so that an abstention never counts as a hit (D26).
**Recommended configuration:** the hybrid retriever, which is best in every measurement; the app uses it by default.

With 54 questions, a 95 % confidence interval is roughly ±12 percentage points, and abstention rests on
only 6 questions. Small differences between configurations are therefore not significant (see D23–D25).

---

## 3. Repository structure

```
app/                Streamlit app (app.py), upload pipeline (upload.py), styling (style.py)
ingest/             collection, extraction, storage, dedup, doc-type classifier, NER, relations
retrieval/          BM25 (from scratch), dense (MiniLM + FAISS), entity/date retriever, router + RRF
training/           intent training data and fine-tuning of the intent classifier
reasoning/          NLI, multi-hop decomposer, evidence builder, verifier, end-to-end pipeline
evaluation/         tools to build the test sets, and the official evaluation script
optimisation/       resource-constrained experiments (chunk size, model, depth, context, ANN index)
data/metadata/      provenance catalogues: one row per source document (URL, date, licence, IDs)
data/eval/          60 frozen evaluation questions with reference answers and gold passages
data/claims/        80 claims for evaluating the verifier
data/nli/           55 labelled sentence pairs for evaluating NLI / contradiction detection
data/intent/        training pool and hand-written queries for the intent classifier
report/             architecture diagram, decision log (decisions.md), measured results (evidence/)
scratch/            early exploratory scripts, not part of the pipeline
.streamlit/         app theme
```

Not in the repository (git-ignored, rebuilt by the scripts in section 6): `data/raw/`,
`data/processed/`, `data/autotrace.db`, `models/`.

---

## 4. Installation

Tested with Python 3.12 on macOS (Apple Silicon). CPU only, no GPU needed.

```bash
git clone https://github.com/viveksawant011/autotrace-supply-chain-investigation.git
cd autotrace-supply-chain-investigation
python3.12 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

`requirements.txt` pins every direct dependency. The pretrained models in section 8 are downloaded
from the Hugging Face Hub on first use (under 1 GB in total).

**Run every command from the repository root.** All scripts use paths relative to it.

---

## 5. Data and lawful access

The raw documents are **not redistributed** in this repository: some are copyrighted, and all of them
can be downloaded again from their original sources. Each catalogue in `data/metadata/` records, for every
document, the source URL, retrieval date, licence and the identifier that pins the exact version.

| Source               | Units used                                                                                 | Licence / terms                                                        | How to obtain                                                                                | Version pinned by                        |
| -------------------- | ------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- | ---------------------------------------- |
| NHTSA Recalls API    | 62 recall campaigns (BMW, Mercedes-Benz, VW, Audi, Porsche)                                | US government work, public domain                                      | `ingest/collect_recalls.py`, `ingest/add_recent_recalls.py`                                  | campaign number in `nhtsa_catalogue.csv` |
| Annual reports (PDF) | BMW Group Report 2022 and 2025, Continental Annual Report 2022 and 2025; 49 selected pages | Publicly available company reports, cited; non-commercial academic use | **Manual download** from the URLs in `pdf_catalogue.csv`, saved as `data/raw/pdf/<filename>` | URL + filename in `pdf_catalogue.csv`    |
| SEC EDGAR 10-K       | Aptiv, BorgWarner, Lear, Visteon, NXP; fiscal years 2021 and 2022; 280 paragraphs          | US public record                                                       | `ingest/collect_sec.py`                                                                      | accession number in `sec_catalogue.csv`  |
| Wikipedia            | 23 articles; 61 paragraphs                                                                 | CC BY-SA 4.0                                                           | `ingest/collect_wikipedia.py`                                                                | revision ID in `wikipedia_catalogue.csv` |

**Access rules that the scripts follow**

- **SEC EDGAR** requires a User-Agent that identifies you and allows at most 10 requests per second.
  Replace the name and e-mail in `HEADERS` in `ingest/collect_sec.py` (and in `ingest/collect_wikipedia.py`)
  with your own before running them.
- **Wikipedia** is used through the MediaWiki API. When the catalogue exists, the script downloads exactly the
  revisions listed in it (`oldid`), so the text is the same as in this project.
- **NHTSA**: the API keeps adding new recalls, so re-running the collection scripts can return a different set
  of campaigns. The 62 campaigns used are listed in `nhtsa_catalogue.csv`.

Corpus after selection: **452 documents, 88,656 words, 1,025 passages** (`report/decisions.md`, corpus summary).

---

## 6. Reproducing the system, step by step

Each script prints its results; the evidence files in `report/evidence/` are those printouts.
The scripts are safe to run again.

```bash
# 1. Collect and extract the sources (needs internet; see section 5)
python ingest/collect_recalls.py
python ingest/add_recent_recalls.py
python ingest/audit_nhtsa.py                 # integrity checks of the recall data
# -> download the 4 PDFs listed in data/metadata/pdf_catalogue.csv into data/raw/pdf/
python ingest/extract_pdfs.py                # text per page, header/footer removal
python ingest/select_pdf_pages.py            # keep pages about disruptions
python ingest/collect_sec.py
python ingest/extract_sec.py                 # relevant 10-K paragraphs
python ingest/collect_wikipedia.py
python ingest/extract_wikipedia.py           # relevant Wikipedia paragraphs

# 2. Build the knowledge base
python ingest/build_db.py                    # -> data/autotrace.db (documents + chunks)
python ingest/dedup.py                       # near-duplicates (MinHash + LSH)
python ingest/doctype.py                     # -> models/doctype.joblib
python ingest/ner.py                         # entities
python ingest/relations.py                   # supplier-customer relations

# 3. Retrieval
python retrieval/bm25.py                     # BM25 demo (index is built in memory)
python retrieval/dense.py                    # -> models/dense.faiss, models/dense_ids.json
python retrieval/entity.py
python training/make_intent_data.py          # -> data/intent/train_pool.csv
python training/intent_train.py              # -> models/intent/ (fine-tuned classifier)
python retrieval/router.py

# 4. Reasoning
python reasoning/nli.py                      # NLI model vs lexical baseline
python reasoning/decomposer.py               # multi-hop demo
python reasoning/evidence.py                 # evidence builder + conflict reason check
python reasoning/verifier.py                 # verifier on the claim set
python reasoning/pipeline.py                 # end-to-end demo questions

# 5. Evaluation and optimisation
python evaluation/run_eval.py                # 60 frozen questions, baselines, ablations
python evaluation/recheck_saved.py           # corrected cite hit + intent accuracy from saved results (D26)
python optimisation/grid.py chunks
python optimisation/grid.py depth
python optimisation/grid.py ann
python optimisation/grid.py context
```

Steps 1–2 take a few minutes; `run_eval.py` and `grid.py context` take about 5 minutes each on a laptop CPU.

**Frozen vs post-hoc evaluation.** The current code includes the post-hoc fixes of D24, so `run_eval.py`
reproduces `report/evidence/eval_results_posthoc.txt`. The official frozen numbers
(`eval_results.txt`) were produced by commit `eb35204`:

```bash
git checkout eb35204 && python evaluation/run_eval.py && git checkout main
```

**Seeds.** All sampling and training use fixed seeds (42; 7 and 13 for the extraction spot checks), and
entity-retriever ties are broken by passage ID, so repeated runs on the same machine should give the same results.

---

## 7. Running the app

```bash
streamlit run app/app.py
```

The browser opens at `http://localhost:8501`. The first start loads all models, which takes a little while.

- **Investigate:** type a question or click an example. You get the verdict (answer or abstain), the
  verified facts with numbered citations, the five evidence sections, and "How this answer was produced"
  (intent, retriever weights, multi-hop plan, fused ranking, time per stage). Settings let you change the
  retrieval strategy, switch decomposition or the verifier off, and set how many passages are used.
- **Compare strategies:** the top 5 passages for each retrieval strategy side by side, how many passages
  they share, and optionally the full pipeline for each strategy and for the two ablations.
- **Add a document (sidebar):** upload a PDF or text file. Each page is classified by document type
  ("unknown" if the classifier is less than 50 % sure), checked for near-duplicates, tagged with entities
  and relations, and added to all three indexes without rebuilding them.

Uploaded documents are stored with `source = 'upload'`. Remove them before re-running the evaluation:

```bash
python app/upload.py reset
```

---

## 8. Model configuration

| Component                      | Model / method                                                              | Key settings                                                                    | Saved to                | Rebuilt by                 |
| ------------------------------ | --------------------------------------------------------------------------- | ------------------------------------------------------------------------------- | ----------------------- | -------------------------- |
| Chunking                       | fixed word windows                                                          | 128 words, 32-word overlap                                                      | database                | `ingest/build_db.py`       |
| Near-duplicates                | MinHash + LSH (datasketch)                                                  | word 5-gram shingles, 128 permutations, Jaccard ≥ 0.8                           | `duplicates` table      | `ingest/dedup.py`          |
| Document type                  | TF-IDF (1–2 grams, min_df 2, sublinear tf) + logistic regression (balanced) | capitalised words masked                                                        | `models/doctype.joblib` | `ingest/doctype.py`        |
| NER                            | spaCy `en_core_web_sm` + EntityRuler gazetteer                              | 25 companies + NHTSA, each with a canonical ID                                  | `entities` table        | `ingest/ner.py`            |
| Relations                      | rules on the spaCy dependency parse                                         | customer rule + subject–verb–object rule                                        | `relations` table       | `ingest/relations.py`      |
| Keyword search                 | BM25, own implementation                                                    | k1 = 1.5, b = 0.75, IDF = ln(1 + (N − n + 0.5)/(n + 0.5)), Porter stemming      | in memory               | at start-up                |
| Meaning search                 | `sentence-transformers/all-MiniLM-L6-v2` + FAISS `IndexFlatIP`              | 384-d, normalised vectors (cosine), exact search                                | `models/dense.faiss`    | `retrieval/dense.py`       |
| Intent classifier              | `all-MiniLM-L6-v2`, fine-tuned (all weights)                                | 6 classes, 10 epochs, batch 16, AdamW lr 5e-5, seed 42                          | `models/intent/`        | `training/intent_train.py` |
| Fusion                         | Reciprocal Rank Fusion                                                      | K = 60, 50 results per retriever, weights per intent (`retrieval/router.py`)    | –                       | –                          |
| NLI                            | `cross-encoder/nli-deberta-v3-small` (pretrained, not fine-tuned)           | 3 labels: contradiction / entailment / neutral                                  | Hugging Face cache      | downloaded                 |
| Evidence builder               | MiniLM similarity + NLI                                                     | support if similarity ≥ 0.35; conflicts checked for pairs with similarity ≥ 0.6 | –                       | –                          |
| Verifier                       | NLI + number and entity checks                                              | supported if score ≥ 0.5; abstain if coverage < 0.5                             | –                       | –                          |
| Final configuration (D25, D26) | –                                                                           | 128-word chunks, MiniLM, exact index, 8 passages per answer, hybrid retrieval   | –                       | –                          |

---

## 9. Evaluation data, ground truth and results

| File                     | Contents                                                                                                                                                                           | How it was made                                                                                                                                                              |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `data/eval/queries.csv`  | 60 questions in 7 categories (10 lexical, 10 semantic, 8 temporal, 8 relational, 10 multi-hop, 8 contradiction, 6 unanswerable), each with a reference answer and gold passage IDs | Written by hand; gold passages found with `evaluation/eval_tools.py` and checked by reading the passage text. **Frozen** (commit `1a1e43d`) before the system was evaluated. |
| `data/claims/claims.csv` | 80 claims (supported / unsupported), split dev 41 / test 39                                                                                                                        | `evaluation/make_claims.py`: verbatim, number changed, company swapped, wrong citation; then checked by hand                                                                 |
| `data/nli/pairs.csv`     | 55 sentence pairs: 37 neutral, 10 entailment, 8 contradiction, with reason tags                                                                                                    | Candidates from `evaluation/make_nli_candidates.py`, labelled and cleaned (see the AI usage declaration)                                                                     |
| `data/intent/`           | 251 training/test queries for the intent classifier                                                                                                                                | `training/make_intent_data.py` (templates) + 60 hand-written queries; none appear in the evaluation set                                                                      |
| `report/evidence/`       | the printed output of every experiment                                                                                                                                             | the scripts in section 6                                                                                                                                                     |

Main result files: `eval_results.txt` (frozen), `eval_recheck.txt` (D26 corrections), `eval_results_posthoc.txt`, `eval_per_question_frozen.csv`
and `eval_per_question_posthoc.csv` (per-question results for the failure analysis), and `grid_*.txt`
(optimisation).

**Bias note.** Gold passages were found with a BM25 + dense search tool, which favours those two retrievers
in the retrieval evaluation (D23).

---

## 10. Known limitations

- **Small test set:** 54 answerable and 6 unanswerable questions; differences of a few points are within noise.
- **Intent model:** 0.985 on template-based test queries but 0.463 on the real evaluation questions (D26), so
  the hybrid retriever is used by default and multi-hop decomposition is sometimes triggered unnecessarily.
- **Abstention:** 2 of 6 unanswerable questions are still answered (D24).
- **Conflict tagger:** has no "different object" reason, so two different recalls of the same company
  and year can be tagged as a genuine conflict (2 of 8).
- **Multi-hop:** rule-based patterns cover supplier→customer and customer→supplier chains, not every
  possible question shape.
- **Extraction:** the PDF header/footer rules were tuned on the BMW and Continental reports; other
  layouts uploaded in the app use plain page text.
- **Answers are extractive:** the system returns verified sentences from the sources; it does not write
  free-text summaries.

---

## 11. Troubleshooting

| Problem                                                | Fix                                                                                                                                                                                        |
| ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `segmentation fault` on macOS                          | PyTorch and FAISS each bring their own OpenMP library. Run with `OMP_NUM_THREADS=1` (e.g. `OMP_NUM_THREADS=1 streamlit run app/app.py`). The app imports torch before faiss to avoid this. |
| `OSError: [E050] Can't find model 'en_core_web_sm'`    | `python -m spacy download en_core_web_sm`                                                                                                                                                  |
| `FileNotFoundError: models/...` or `data/autotrace.db` | Run steps 2 and 3 of section 6 first.                                                                                                                                                      |
| Hugging Face rate-limit warning                        | Harmless; optionally set `HF_TOKEN`.                                                                                                                                                       |
| SEC returns 403                                        | Put your own name and e-mail in the User-Agent (section 5).                                                                                                                                |

---

## 12. External resources and references

**Pretrained models**

- all-MiniLM-L6-v2: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- nli-deberta-v3-small: https://huggingface.co/cross-encoder/nli-deberta-v3-small
- bge-small-en-v1.5 (compared in D25 only): https://huggingface.co/BAAI/bge-small-en-v1.5
- spaCy en_core_web_sm: https://spacy.io/models/en#en_core_web_sm

**Main libraries:** PyTorch, Hugging Face Transformers, Sentence-Transformers, FAISS, spaCy, scikit-learn,
datasketch, NLTK (Porter stemmer), PyMuPDF, Beautiful Soup, Streamlit (versions in `requirements.txt`).

**Methods**

- Robertson, S. & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. _Foundations and Trends in Information Retrieval_, 3(4).
- Cormack, G. V., Clarke, C. L. A. & Büttcher, S. (2009). Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods. _SIGIR 2009_.
- Broder, A. Z. (1997). On the resemblance and containment of documents. _Compression and Complexity of Sequences_.
- Reimers, N. & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. _EMNLP-IJCNLP 2019_.
- Wang, W. et al. (2020). MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. _NeurIPS 2020_.
- He, P., Gao, J. & Chen, W. (2023). DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing. _ICLR 2023_.
- Johnson, J., Douze, M. & Jégou, H. (2019). Billion-scale similarity search with GPUs. _IEEE Transactions on Big Data_.
- Malkov, Y. A. & Yashunin, D. A. (2020). Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. _IEEE TPAMI_, 42(4).

**Data sources:** NHTSA Recalls API (https://api.nhtsa.gov), SEC EDGAR (https://www.sec.gov/edgar),
Wikipedia (https://en.wikipedia.org), BMW Group and Continental investor-relations websites
(exact URLs in `data/metadata/`).

---

## 13. Use of generative AI

Generative AI (Claude, Anthropic) was used during development as a mentor and coding assistant.
Which components were AI-assisted, the significant prompts, how each part was verified, and the
corrections made are documented in the AI usage declaration (`report/ai_usage_declaration.md`).
All results in this repository were produced by running the code; none were written by hand or generated.
