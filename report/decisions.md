# AutoTrace – Decision log

Each entry: what we decided, why, and the evidence (numbers we measured).

## D1. NHTSA recall source (dataset, Req A)

- **What:** 62 recall campaigns from the NHTSA Recalls API for 5 German makes
  (BMW 13, Mercedes 13, VW 13, Audi 13, Porsche 10). One JSON file per campaign.
  Provenance (source URL, retrieval date) in `data/metadata/nhtsa_catalogue.csv`.
- **Why:** public domain, structured, dated (supports temporal queries).
- **Evidence (`ingest/audit_nhtsa.py`):** 0 missing files, 0 duplicate campaigns.
  Summary/Consequence/Remedy filled in 100 % of records, Notes in 79 %.
  Length: 141.8 ± 33.7 words per record (median 134.5, max 260).
- **Consequences:**
  - Records are short, so one recall = one chunk (no splitting needed).
  - 0 of 62 records mention a supplier or semiconductors, so supplier links
    and the chip-shortage story must come from the reports, SEC filings and press.
- **Limitations:** no "units affected" field; one model stored per record although a
  campaign can cover many models; dates are dd/mm/yyyy and must be converted.

## D2. Corpus hygiene

- **What:** `data/raw/` contains only catalogued documents. 4 stray JSON files were
  moved to `data/scratch/` (including `automotive_recalls.json`: 37 records, no
  provenance). Exploratory scripts moved to `scratch/`.
- **Why:** stray files would be indexed as fake duplicates and cannot be cited.

## D3. PDF text extraction: content-stream order + de-hyphenation (method B)

- **What:** `page.get_text("text", flags=TEXT_DEHYPHENATE | TEXT_MEDIABOX_CLIP)`.
- **Why:** annual reports use multiple columns; sorting text by position mixes columns.
- **Evidence (4 semiconductor pages, `report/evidence/step4_extraction_comparison.txt`):**

  | Method                         | Glued-column lines | Split words | ms/page |
  | ------------------------------ | ------------------ | ----------- | ------- |
  | A: sort=True                   | 43.6 %             | 14          | 21      |
  | **B: stream + de-hyphenation** | **1.1 %**          | **0**       | **2**   |
  | C: pymupdf4llm (layout)        | 3.1 %              | 0           | 744     |

  C also dropped text ("Price increases for…") and ran OCR (not reproducible).

- **Checked on all 1,342 pages:** glued-column lines 0.0–0.6 % per report.
  De-hyphenation found 3 more "semiconductor" pages (32 → 35).
- **No OCR needed:** only 20 of 1,342 pages (1.5 %) have < 50 words (charts/images).

## D4. Header/footer removal: position + frequency

- **Rule:** a line is removed only if (1) the line itself lies in the top or bottom
  10 % of the page, and (2) it repeats on ≥ 10 % of the report's pages
  (numbers replaced by `#` so page numbers match).
- **How we got there:**
  - v1, frequency only: also deleted table numbers ("12.4" and "3.7" both become `#.#`),
    about 5,500 lines in BMW 2022.
  - v2, block position: missed BMW 2025's navigation bar on 316 of 434 pages,
    because PDF blocks grouped the header with the page title.
  - v3, line position: correct.
- **Evidence (`report/evidence/step7_pdf_extraction.txt`):** BMW 8.4–8.5 lines removed
  per page (= the navigation bar); 6,900–11,600 numeric lines kept per report.
- **Limitation:** Continental section headers of short sections (e.g. the 2-page
  Chairman's Letter) are not removed; about one line on some pages.

## D5. PDF page selection

- **What:** keep a page if it has >= 50 words and >= 2 hits of strong disruption terms
  (semiconductor, chip, shortage, bottleneck, disruption, recall, battery cell).
  "supplier"/"supply chain" are not used: they occur on most report pages (codes of conduct).
- **Evidence (`report/evidence/step9_page_selection.txt`):** 49 of 1,342 pages kept (3.7 %).
  Threshold sensitivity: >=1 -> 103 pages, >=2 -> 49, >=3 -> 27 (>=3 drops Continental 2025 entirely).
  PDF words 702,573 -> 35,111; PDF share of the corpus 98.8 % -> 80.0 %.
- **Eye-check (8 random kept pages, seed 42):** all 8 contain disruption terms in context,
  but only ~3 are mainly about disruptions. Relevance is passage-level, so retrieval
  works on chunks, not whole pages.
- **2025 reports:** kept (15 pages) to provide a later reporting period (Req E).
- **Provenance:** `data/metadata/pdf_catalogue.csv` (URL, fiscal year, publication date,
  retrieval date, licence).

## D6. SEC 10-K filings (supplier -> OEM links, chip-shortage detail)

- **What:** 10-K filings FY2021 and FY2022 of Aptiv, BorgWarner, Lear, Visteon (suppliers)
  and NXP (automotive chip maker): 10 filings, downloaded from SEC EDGAR with
  `ingest/collect_sec.py`. Provenance in `data/metadata/sec_catalogue.csv`
  (CIK, accession number, period end, filing date, URL, retrieval date).
- **Why:** German OEMs do not file 10-Ks. US suppliers do, and their 10-Ks name their
  customers (e.g. Visteon: BMW, Ford, GM, Mercedes-Benz, Volkswagen) and describe the
  semiconductor shortage, sometimes with figures. NHTSA has no supplier links (D1).
- **HTML -> text (`ingest/extract_sec.py`):** delete hidden XBRL data (`display:none`);
  line break after block elements (p, div, tr, li), so each paragraph = one line;
  keep paragraphs with >= 25 words.
- **Selection rule (paragraph level):** keep if
  (a) a D5 disruption term AND a supply context word (supply, supplier, production), or
  (b) "customer(s)" AND an OEM name.
- **Error analysis that shaped the rule:**
  - "NXP Semiconductors" counted as a topic hit -> company name ignored when counting
    (NXP kept paragraphs 90 -> 49 per year).
  - "disruption" in cybersecurity paragraphs and "semiconductor companies" (industry name)
    -> supply-context requirement (394 -> 280 paragraphs).
- **Evidence (`report/evidence/step14_sec_selection.txt`):** 280 of 5,830 paragraphs kept
  (38,887 of 476,221 words); 25 customer-link paragraphs.
- **Precision check:** 10 random kept paragraphs, new seed (7), so not the paragraphs used
  to design the rule: 8/10 relevant = 80 % (95 % Wilson CI 49-94 %). Both misses borderline.
- **Limitation:** recall not measured (dropped paragraphs not labelled). Keyword rules cannot
  separate word senses; the transformer components later address this.
- **Note for Req A:** FY2021 and FY2022 filings repeat many risk-factor paragraphs almost
  verbatim. These are real near-duplicates for the duplicate detector.

## D7. Wikipedia articles (independent background, cross-source facts)

- **What:** 23 English Wikipedia articles (chip shortage, supply chain crisis, chip makers,
  battery cell makers, suppliers, OEMs, NHTSA), downloaded with the MediaWiki API
  (`ingest/collect_wikipedia.py`). Provenance in `data/metadata/wikipedia_catalogue.csv`
  with the exact revision ID and permanent link (`index.php?oldid=...`). Licence CC BY-SA 4.0.
- **Why:** independent of company self-reporting, so facts can be compared across sources
  (Req E); contains links between companies for multi-hop questions (Req D).
- **HTML -> text (`ingest/extract_wikipedia.py`):** body paragraphs (<p>) only, so infoboxes,
  tables, lists and references are skipped; citation markers [1] removed; >= 25 words.
- **Selection:** the D6 rule, with two corrections found by error analysis:
  - the customer rule is not applied in OEM articles ("customers" there means car buyers);
  - capitalised "X Semiconductor(s)" is a company name, not a topic
    (regex `\b[A-Z][\w-]*\s+Semiconductors?\b`, case-sensitive).
- **Evidence (`report/evidence/step19_wikipedia_selection.txt`):** 61 paragraphs kept
  (5,866 of 58,422 words). 9 articles contribute nothing (short company histories).
- **Precision (final sample, seed 13, no tuning afterwards):** 4/10 = 40 %
  (95 % Wilson CI 17-69 %). Relevance judged by Claude (AI assistant); see AI usage declaration.
- **Limitation:** chip-maker articles mention chips and production everywhere, so keyword
  rules cannot separate company description from disruption content. Wikipedia is only
  6.6 % of the corpus. Battery disruptions are thinly covered in all sources, so the
  evaluation questions focus on the chip shortage.

## Corpus summary (end of data collection)

| Source         | Format    | Units          | Words  | Share  |
| -------------- | --------- | -------------- | ------ | ------ |
| NHTSA recalls  | JSON      | 62 records     | 8,792  | 9.9 %  |
| Annual reports | PDF       | 49 pages       | 35,111 | 39.6 % |
| SEC 10-K       | HTML      | 280 paragraphs | 38,887 | 43.9 % |
| Wikipedia      | HTML      | 61 paragraphs  | 5,866  | 6.6 %  |
| **Total**      | 3 formats | 452 units      | 88,656 |        |

## D8. Storage, chunking and duplicate detection (Req A)

- **Storage (`ingest/db.py`, `ingest/build_db.py`):** SQLite `data/autotrace.db` with
  `documents` (one row per citable unit: recall, report page, 10-K paragraph, Wikipedia
  paragraph; fields doc_id, source, title, company, period, published, url, licence, text)
  and `chunks`. Two dates: `period` = year the text is about, `published` = source date.
- **Incremental:** `add_document()` skips an existing doc_id; a second run added 0 documents.
  New uploads use the same function, with no rebuild.
- **Chunking:** 128-word windows, 32-word overlap (128 words ~ 170 tokens < MiniLM's 256 limit).
  Result: 452 documents -> 1,025 chunks (reports 374, SEC 465, NHTSA 113, Wikipedia 73).
  Correction to D1: 51 of 62 recalls now have 2 chunks. Chunk size is tested in Req G.
- **Near-duplicates (`ingest/dedup.py`):** Jaccard similarity of word 5-gram shingles;
  MinHash (128 hash functions) + LSH for candidates, each verified with the exact Jaccard;
  threshold 0.8. Pairs are recorded in table `duplicates`, not deleted.
- **Evidence:** brute force over all 101,926 pairs = ground truth: 60 pairs >= 0.8 (27 exact),
  all SEC FY2022 -> FY2021 repeats; none in NHTSA, PDF or Wikipedia.
  LSH found 57/60 (recall 95 %), 0 false pairs; misses are pairs near the threshold.
  Time 0.55 s (LSH) vs 0.96 s (brute force); brute force grows with n^2
  (~13 h at 100k documents), LSH grows linearly.
- **Why keep duplicates:** a repeated paragraph with updated figures shows a difference in
  reporting period (Req E), not a contradiction.

## D9. Document-type classifier (Req A)

- **What (`ingest/doctype.py`):** TF-IDF (words + word pairs, sublinear tf, min_df 2) +
  logistic regression (class_weight balanced). 4 classes: recall_notice, annual_report,
  regulatory_filing, encyclopedia. Saved model: `models/doctype.joblib` (rebuilt by the script).
- **Evaluation:** 5-fold cross-validation grouped by company/article (21 groups), so a company's
  near-duplicate paragraphs (D8) are never in both training and test. Baseline: majority class.

  | Model                               | Accuracy | Macro-F1 |
  | ----------------------------------- | -------- | -------- |
  | Baseline (always regulatory_filing) | 0.619    | 0.191    |
  | TF-IDF + LogReg, raw text           | 0.892    | 0.831    |
  | TF-IDF + LogReg, names masked       | 0.885    | 0.836    |

- **Finding: shortcut learning.** On raw text the top features of annual_report were company
  names ("bmw", "bmw group", "continental"); of encyclopedia, "tsmc", "renesas". With only
  2 companies in annual_report, grouped CV showed the model could not recognise a report of an
  unseen company (recall 0.510).
- **Fix:** `mask_names()` (`ingest/textprep.py`) replaces capitalised words with NAME.
  Scores barely change (+0.005 macro-F1, a few documents, within noise), but top features become
  genre cues ("year", "in 2022", "sector"; "was", "announced"; "our", "customers", "suppliers").
  Chosen for that reason: the same accuracy, with features that should generalise.
- **Limitations:** annual_report vs regulatory_filing confusion remains (15/49 reports predicted
  as 10-K): both are corporate prose, and annual_report has only 2 companies. Masking also hides
  sentence-initial words. The classifier knows only 4 types; the app will report "unknown type"
  when the top probability is low.
- **Recommendation:** add annual reports from more companies (e.g. Mercedes-Benz, ZF).

## D10. Named entity recognition (Req A)

- **What (`ingest/ner.py`):** spaCy `en_core_web_sm` + an EntityRuler (gazetteer) placed BEFORE
  the statistical NER. The ruler holds 26 companies with name variants and maps each variant to
  one canonical ID ("BMW Group" -> BMW, "GM" -> General Motors, "MBUSA" -> Mercedes-Benz).
  Kept labels: ORG, GPE, DATE, MONEY, PERCENT, PRODUCT, CARDINAL, QUANTITY (PERSON left out:
  not needed, and keeps personal data minimal). Year extracted from DATE entities by regex.
  Table `entities` (chunk_id, text, label, canonical, year).
- **Incremental:** `extract_entities()` only processes chunks without entities (used by the app);
  running the script rebuilds all (7 s for 1,025 chunks).
- **Evidence (`report/evidence/step28_ner.txt`):** 6,777 entities; DATE years peak in
  2020-2022 (225 / 267 / 321), matching the corpus scope.
- **Finding: domain shift.** Of the 15 most frequent ORG strings spaCy found outside our list,
  only 4 were real organisations (124 of 708 mentions, 18 %). Errors: "Company" (216),
  "COVID-19" (162), "Group", "OEM", "LLC", "Automotive", "›" (PDF symbol). The model was trained
  on general news/web text, not recall notices and filings.
- **Fixes:** aliases MBUSA and ContiTech added (Mercedes-Benz 20 -> 29 chunks, Continental
  69 -> 82); stop-list of the 7 most frequent false ORG strings (-513 entities exactly).
- **Remaining limitations:** long-tail errors (xDrive, MCU, FMVSS labelled ORG); they get no
  canonical ID, so they do not affect entity retrieval. 10-Ks call their own company "the
  Company"/"we" (Lear: 0 named mentions), so no coreference -> the entity retriever will also
  use `documents.company`.

## D11. Relation extraction (Req A)

- **What (`ingest/relations.py`):** two rules on spaCy's dependency parse, between companies
  from the gazetteer (D10). Table `relations` (chunk_id, subject, relation, object, method,
  evidence sentence).
  - Customer rule: "<X>'s customers include <OEM>..." -> (X, supply, OEM). Possessor (`poss`)
    gives the supplier; without one, the document's company (10-K "our/the Company's customers").
  - SVO rule: company A as subject (`nsubj`) of a verb, company B as object (`dobj`, `dative`,
    or `prep`+`pobj`) -> (A, verb lemma, B). "we"/"the Company" = the document's company.
- **Error analysis:** the most frequent fact, "Volkswagen --supply--> Audi" (22 chunks, ~24 % of all
  relations), came from NHTSA's "Owners may contact Audi customer service". A random sample of 10
  (8/10 correct) did not reveal the size of this error; counting the most frequent facts did.
  Fix: skip "customer" when its dependency is `compound` (a modifier, as in "customer service").
- **Result (`report/evidence/relations.txt`):** 91 -> 65 relations (customer rule 41, SVO 24).
  Random sample of 10: 10/10 correct (95 % Wilson CI 72-100 %). Relevance judged by Claude
  (AI assistant); see AI usage declaration.
- **Recall cost of the fix:** Lear -> General Motors (3 chunks) and BMW -> Toyota (2) were also
  removed (precision/recall trade-off).
- **Limitations:** active voice only ("supplied by X" is missed); verb direction kept as written
  ("GM sources chips from TSMC" = (GM, source, TSMC)); only gazetteer companies (e.g. Honda missed);
  some SVO verbs are uninformative ("announce", "rank").

## D12. BM25 lexical retrieval, implemented from scratch (Req B)

- **What (`retrieval/bm25.py`):** inverted index (term -> {chunk: tf}); BM25 with k1 = 1.5, b = 0.75;
  IDF = ln(1 + (N - n + 0.5)/(n + 0.5)). `add()` indexes one chunk at a time; IDF and avgdl are
  computed at query time, so new documents need no rebuild.
- **Why "1 +":** the textbook IDF ln((N - n + 0.5)/(n + 0.5)) is negative for terms in more than half
  of the chunks. Toy example (term in 3 of 4 chunks): textbook -0.847, ours 0.357.
  Hand-checked toy score for "chip fire" on chunk B: 1.617 (code gives 1.617).
- **Preprocessing (BM25 only):** lower case; words, numbers and IDs kept; short hand-made stop list
  (sklearn's list contains content words such as "fire", "system", "amount", and the negations
  "no"/"not"); Porter stemming ("shortages" -> "shortag").
- **Index:** 1,025 chunks, 4,104 terms, 71.1 terms per chunk.
- **Observed (`report/evidence/bm25.txt`):** exact IDs ("20V601000") and rare names ("Renesas fire")
  rank first. Weaknesses: near-duplicate chunks fill top ranks; vocabulary mismatch
  ("airbag" vs "air bag") -> motivates dense retrieval.
- **Vocabulary mismatch, measured:** 13 chunks mention airbags, 4 as "airbag" and 9 as "air bag(s)";
  a BM25 query "airbag" cannot reach 9 of 13 (69 %).

## D13. Dense retrieval (Req B)

- **What (`retrieval/dense.py`):** all-MiniLM-L6-v2 sentence embeddings (384 dims), L2-normalised,
  FAISS IndexFlatIP (exact search; inner product = cosine). Saved in `models/`; only chunks missing
  from the saved index are encoded (incremental). Encode 1,025 chunks: 6.0 s; reload: 1.2 s.
- **BM25 vs dense (`report/evidence/dense_vs_bm25.txt`):**
  - "airbag recall": top-10 chunks mentioning airbags: BM25 4/10, dense 9/10 (vocabulary mismatch solved).
  - "20V601000": BM25 finds the exact recall at rank 1; dense does not (an ID has no meaning).
  - "Renesas fire microcontroller": BM25 ranks the fire paragraph 1st, dense 3rd.
- **Conclusion:** complementary strengths -> the router combines retrievers (D14).

## D14. Entity / date retrieval (Req B)

- **What (`retrieval/entity.py`):** the query is parsed by rules for companies (NER gazetteer, D10),
  years (regex) and relation words. Score per chunk: +1 per company mentioned or owning the document
  ("the Company" fix), +1 per year mentioned or reported on (`period`), +2 per stored supply relation
  of that company when the query is relational. `facts()` returns stored triples (used for multi-hop).
- **Observed (`report/evidence/entity.txt`):** "Renesas in 2021" -> fire paragraph rank 1; "Visteon's
  customers" -> top 5 all Visteon customer paragraphs, facts list 7 OEMs. A recall relation
  ("BMW recalls Toyota") scored for a supplier question -> fixed: only `supply` relations count.
- **Limitation:** coarse integer scores -> many ties (e.g. all BMW 2022 pages score 2); topic words
  are ignored. Strong for filtering, weak for ranking -> combined with BM25/dense by the router.

## D15. Router + Reciprocal Rank Fusion (Req B)

- **What (`retrieval/router.py`):** rule-based router -> query type (exact / relational / temporal /
  semantic) -> weights per retriever; RRF: score = sum w_r / (60 + rank_r), top 50 per retriever.
  Strategy toggle: auto, hybrid (BM25 + dense, equal weights = baseline), or one retriever.
- **Why RRF:** uses ranks only, so BM25 scores, cosine similarities and entity points need no rescaling.
- **Observed (`report/evidence/router.txt`):** "20V601000" rank 1 (exact route); chip-crisis and
  airbag queries combine BM25 and dense hits.
- **Failure found:** "Which suppliers serve BMW?" -> rank 1 was a BMW report page scoring 0.0319 from
  three mediocre ranks (bm25#37, dense#30, entity#4), beating the entity retriever's #1 (0.0164).
  RRF rewards agreement, even agreement at low ranks. Fix: relational weight for entity 1.0 -> 2.0.
- **Limitation:** weights set by hand on demo queries; to be checked on a dev split, never on the
  test queries. The intent classifier (Req C) will replace the routing rules.

## D16. Query-intent classifier, fine-tuned transformer (Req C)

- **Task:** 6 intents (exact, semantic, temporal, relational, multi_hop, contradiction) for routing.
- **Data (`training/make_intent_data.py`):** 251 queries = 191 from 48 templates (filled with our
  companies, years, real recall IDs) + 60 hand-written. Split by template: 185 train / 66 test
  (11 per intent); test wording never seen in training. No overlap with the 60 evaluation queries.
- **Model (`training/intent_train.py`):** all-MiniLM-L6-v2 + linear classification head, all weights
  fine-tuned; cross-entropy, AdamW, lr 5e-5, batch 16, 10 epochs, seed 42. Chosen because it is small
  (22M parameters, trains on CPU), pretrained for sentence similarity, and already used for retrieval.
- **Results (`report/evidence/intent.txt`):**

  | Model               | Accuracy | Macro-F1 |
  | ------------------- | -------- | -------- |
  | Rules (router, D15) | 0.606    | 0.505    |
  | TF-IDF + LogReg     | 0.864    | 0.862    |
  | MiniLM fine-tuned   | 0.985    | 0.985    |

  95 % Wilson CI for accuracy: TF-IDF 76-93 %, MiniLM 92-100 %. Fine-tuning 10 s; inference 0.6 ms/query.

- **Error:** "Trace how a microcontroller shortage at Renesas affects German carmakers" -> semantic
  (true multi_hop): templates always name an OEM; this query says "German carmakers".
- **Limitation:** test queries are template-like; the 60-query evaluation measures real performance.

## D17. Intent model in the router (Req B/C)

- `retrieval/router.py`: the fine-tuned intent classifier (D16) predicts the query type (softmax
  probability shown); regex rules kept as fallback and as baseline (strategy="rules"). New weights:
  multi_hop all retrievers 1.0; contradiction BM25/dense 1.0, entity 0.5.
- Observed (`report/evidence/router_intent.txt`): agrees with the rules on exact, relational,
  temporal and semantic queries (prob. 0.86-0.91; "airbag recall" 0.52); recognises multi_hop (0.81)
  and contradiction (0.88), where the rules answer semantic / temporal.
- Gaps shown: the multi-hop query retrieves only Aptiv paragraphs (needs decomposition, Req D);
  the contradiction query retrieves only BMW pages, no Wikipedia (needs per-source evidence, Req E).

## D18. NLI / contradiction detection (Req C)

- **What (`reasoning/nli.py`):** pretrained cross-encoder `nli-deberta-v3-small` (premise and
  hypothesis read together), no fine-tuning; vs lexical baseline (word overlap + new number /
  negation mismatch; rules fixed before seeing results). Test set: 55 hand-labelled pairs
  (`data/nli/pairs.csv`: 37 neutral, 10 entailment, 8 contradiction).
- **Results (`report/evidence/nli.txt`):**

  | Method  | Accuracy | Macro-F1 | Contradiction F1 |
  | ------- | -------- | -------- | ---------------- |
  | Lexical | 0.582    | 0.560    | 0.444            |
  | DeBERTa | 0.818    | 0.795    | 0.667            |

  22 ms per pair. Entailment recall 10/10; contradiction recall 7/8; entity pairs 10/10 neutral.

- **Finding:** 5 of 15 "period" pairs (same company, FY2021 vs FY2022 figures) predicted contradiction
  with probability 0.88-1.00 -> contradiction precision 0.538. Confident errors: a threshold cannot
  remove them. Consequence for Req E: check reporting period before calling a conflict genuine.
- **Limitations:** only 8 contradictions, all constructed; 3 period pairs predicted entailment
  (time span ignored); one sign-flip contradiction missed (P57).

## D19. Multi-hop retrieval by query decomposition (Req D)

- **What (`reasoning/decomposer.py`):** rule-based patterns. A (supplier named): hop 1 = its OEM
  customers from stored relations; hop 2 = per OEM, hybrid search "<OEM> <topic>". B (OEM named):
  hop 1 = its suppliers; hop 2 per supplier. C (other): one sub-question per company.
  Hop-2 chunks must mention the company AND come from a different document than the hop-1 link;
  an entity is answered only if both hops have evidence. The plan (sub-questions + evidence) is kept
  as a reasoning trace.
- **Observed (`report/evidence/multihop.txt`):** "Which carmakers could be hit if Aptiv runs short of
  chips?" -> GM, Stellantis, Ford, each with an Aptiv 10-K link + Wikipedia exposure evidence
  (5 documents combined). Volkswagen found in hop 1 but no exposure evidence -> not answered
  (missing information). BMW's suppliers: only Visteon (relation coverage limit, D11).
- **Limitation:** a single search also mentions the answer entities (3/3) but gives no link/exposure
  pairing; the benefit of decomposition is measured in the "no decomposition" ablation.

## D20. Evidence builder with five sections and conflict reasons (Req E)

- **What (`reasoning/evidence.py`):** extractive; retrieved chunks -> sentences.
  Supported = most similar sentences to the question (MiniLM cosine >= 0.35, max 5), ranked first by how
  many asked-about companies they cover (text + document company), then similarity; each cited.
  Conflicting = NLI on similar sentence pairs from different documents (cosine >= 0.6); each
  "contradiction" gets a reason: entity (different document companies or no shared company) ->
  period (different reporting periods; years in text if a period is unknown) -> scope (percent vs money)
  -> otherwise genuine. Inferred = multi-hop conclusions with link + exposure citations (D19).
  Missing = asked-about companies/years without support, multi-hop partners without evidence.
  Uncertainty = weak best match (< 0.5), single document, genuine conflict.
- **Evaluation on the 55 NLI pairs (`report/evidence/evidence_builder.txt`):** genuine-contradiction
  detection, NLI only: 13 flagged, precision 0.538, recall 0.875, F1 0.667. NLI + reason check: 7 flagged,
  precision 1.000, recall 0.875, F1 0.933. Optimistic: the rule was designed after seeing these errors (D18);
  the 8 contradiction queries of the evaluation set are the independent test.
- **Demo:** "What share of BorgWarner's sales came from Ford?" -> FY2021 (10%) vs FY2022 (13%) flagged by NLI
  (0.97) and correctly shown as "different period"; BorgWarner vs Visteon Ford shares shown as "different entity".
- **Bugs found and fixed:** sentence vectors were matched to candidates after sorting (wrong pair
  similarities); missing-company check ignored the document's company ("the Company"); pattern C of the
  decomposer searched a fixed topic instead of the question and kept too few chunks (now 4).
- **Failure noted:** the intent model routes "What share of BorgWarner's sales came from Ford?" to multi_hop.

## D21. Verifier (Req F)

- **What (`reasoning/verifier.py`):** per claim, three independent checks (no LLM self-grading):
  NLI entailment of the claim by its cited chunk (max over the whole chunk and each of its sentences),
  number match (all claim numbers in the chunk), entity match (all claim companies in the chunk text or
  its document's company). Score = entailment if both rule checks pass, else 0; unsupported if score < 0.5.
  Answer level: coverage of asked companies / years / multi-hop sub-questions; abstain if no verified
  claim or coverage < 0.5.
- **Evaluation set (`data/claims/claims.csv`, `evaluation/make_claims.py`):** 80 claims by controlled
  perturbation: 20 verbatim (supported), 20 number_changed, 20 entity_swapped, 20 wrong_citation
  (unsupported); 2 wrong citations relabelled supported after manual review. Split dev 41 / test 39
  (stable crc32 hash); threshold chosen on dev.
- **Findings:** (1) trimmed claims (first 75 % of a sentence) were fragments NLI could not entail ->
  replaced by whole sentences. (2) Even verbatim claims got entailment ~0 with the whole chunk as premise
  (7/9 rejected): the NLI model is trained on short premises -> sentence-level max entailment.
- **Results on TEST (`report/evidence/verifier.txt`):**

  | Method                    | Precision | Recall | F1    |
  | ------------------------- | --------- | ------ | ----- |
  | NLI only (threshold 0.95) | 0.938     | 1.000  | 0.968 |
  | Numbers + entities only   | 1.000     | 0.900  | 0.947 |
  | Combined                  | 1.000     | 1.000  | 1.000 |

  Dev F1 0.98 for all thresholds 0.05-0.95 (bimodal scores); 0.5 used in the system.

- **Limitation:** 39/39 has a 95 % CI of 91-100 %; perturbations are easy (impossible years, verbatim
  supported claims); paraphrased claims are not tested. Abstention is evaluated on the unanswerable
  queries of the evaluation set.

## D22. End-to-end pipeline

- **What (`reasoning/pipeline.py`):** question -> intent (D16) -> multi-hop plan (D19) or routed retrieval
  (D15/D17, top 8 chunks) -> evidence builder (D20) -> verifier on every supported fact, threshold 0.5 (D21)
  -> coverage -> answer or abstain. One NLI model shared. Switches for ablations: strategy, decompose, verify.
  Time per stage recorded.
- **Demo (`report/evidence/pipeline.txt`):** semantic question answered with 5 verified facts; BorgWarner/Ford
  shares with 2 period and 3 entity differences correctly not reported as contradictions; Aptiv multi-hop
  answered (3 inferences, VW missing, coverage 0.80); "Tesla buying CATL cells in 2019" -> ABSTAIN
  (coverage 0.33, Tesla and 2019 missing). 1-2.3 s per question on a laptop CPU.
- **Observations:** the verifier rejected no fact in the demo: facts are verbatim sentences of their cited
  chunks, so in this extractive design the verifier mainly drives coverage and abstention. Near-duplicate
  FY2021/FY2022 facts are shown twice; all facts of one question can come from a single company.

## D23. Official evaluation on the frozen 60-question set (Evaluation)

- **Retrieval (54 answerable):** hybrid R@10 0.870 / MRR 0.705 / nDCG 0.720 (best); BM25 0.852 / 0.682 / 0.695;
  dense 0.833 / 0.571 / 0.612; entity 0.361; router 0.833 / 0.630 / 0.669; full system 0.657 / 0.476 / 0.527
  (passes only 8 chunks; decomposer path replaces ranked results). Bias: gold chunks were found with a
  BM25 + dense search tool.
- **Answers (`report/evidence/eval_results.txt`):** full: answered 0.870, unanswerable abstained 3/6,
  ref recall 0.540, cite hit 0.685 (0.667 after the metric correction in D26), false genuine conflict 2/8, 0.97 s/question.
  Ablations: no router ~ unchanged (cite 0.685); no decomposition better (answered 1.000, ref recall 0.732,
  cite 0.833); no verifier: abstention 1/6, 0.19 s/question (verifier = 72 % of runtime).
- **Failure analysis (`report/evidence/eval_per_question.csv`):**
  - All 7 false abstentions and 10 of 17 citation misses are on the decomposition path; 8 of these 10
    questions are not multi-hop but were routed there by the intent model (template shortcut, cf. D16).
    The decomposer has no fallback when its plan finds nothing.
  - True multi-hop questions with other shapes (e.g. "customer of X that partnered with Y") are not covered
    by the rule patterns; hop 2 searches a fixed topic instead of the question.
  - Recall-ID questions: the right recall, but facts drawn from another chunk of it (Q01, Q02).
  - Abstention: coverage checks only companies and years; companies outside the gazetteer (Honda) and the
    asked attribute (aerospace, fuel pumps) are invisible -> 3/6 unanswerable questions answered.
  - Conflict tagger: no "different object" reason; two different recalls of one company/year -> "genuine".
- **Statistics:** 54 questions -> roughly +/-12 points 95 % interval; abstention rests on 6 questions.
- **Metric caveat:** token F1 (0.30) is depressed by long source sentences vs short references.

## D24. Post-hoc fixes after the official evaluation (clearly NOT the frozen result)

Changes made after seeing the D23 test results, each targeting one diagnosed failure cause.
They are tuned on the test set, so these numbers are optimistic and are reported next to D23, not instead.

- **Fix 1 (`reasoning/pipeline.py`):** decomposition adds chunks to the routed search instead of replacing it
  (D23: all 7 false abstentions and 10/17 citation misses were on the decomposition path).
- **Fix 2 (`reasoning/decomposer.py`):** hop 2 searches "<partner> <question>" instead of a fixed topic.
- **Fix 3 (`reasoning/verifier.py`):** coverage also requires the question's topic terms (stemmed, minus generic
  question words) in the verified facts (catches Honda, "aerospace").
- **Reproducibility bug:** the entity retriever returned tied scores in set order, which Python randomises per run
  (entity R@10 0.361 vs 0.333 between runs). Fixed: ties broken by chunk_id (`retrieval/entity.py`).
  The frozen D23 numbers contain this small variance.
- **Results, full system (`report/evidence/eval_results_posthoc.txt`):**

  | Metric                     | Frozen (D23)  | Post-hoc      |
  | -------------------------- | ------------- | ------------- |
  | Answered (54 answerable)   | 0.870         | 0.963         |
  | Unanswerable abstained     | 3/6           | 4/6           |
  | Ref recall                 | 0.540         | 0.672         |
  | Cite hit (corrected, D26)  | 0.667         | 0.759         |
  | System R@10 / nDCG@10      | 0.657 / 0.527 | 0.778 / 0.608 |
  | False genuine conflict (8) | 2/8           | 2/8           |

- **Ablations after the fixes:** no decomposition = full (decomposition adds plan, inferences and missing items,
  not better facts); no router slightly better (cite hit 0.796, corrected in D26) -> the simple hybrid remains the strongest
  retriever; no verifier: 0/6 abstentions, 0.24 s vs 0.95 s per question (verifier = ~72 % of runtime).
- **Still open:** 2/6 unanswerable answered; semantic cite hit 0.60; conflict tagger lacks a "different object"
  reason (2/8 false genuine).

## D25 — Resource-constrained optimisation and final configuration (Req G)

Evidence: report/evidence/grid_chunks.txt, grid_depth.txt, grid_ann.txt, grid_context.txt
(54 answerable + 6 unanswerable frozen questions; retrieval quality at document level.)

| Setting         | Options tested                           | Chosen               | Why                                                                                                                                                                                                                                                                                         |
| --------------- | ---------------------------------------- | -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Chunk size      | 128 / 256 / 512 words                    | **128 (overlap 32)** | MiniLM truncates 38% of 256-word and 33% of 512-word chunks (256-token limit); R@10 falls 0.889 → 0.880 → 0.870. Larger chunks are ~30% faster per query but lose recall.                                                                                                                   |
| Embedding model | MiniLM (22M) vs bge-small (33M)          | **MiniLM**           | bge-small R@10 0.935 vs 0.889 (+0.046), but SE ≈ 0.041 at n=54 (~1 SE, not significant); 1.7× encoding time; switching would invalidate the frozen evaluation. Noted as future work.                                                                                                        |
| Retrieval depth | k = 3 / 5 / 10 / 20                      | **10**               | R@k 0.769 / 0.843 / 0.889 / 0.944; diminishing gain per extra chunk (0.037 → 0.006).                                                                                                                                                                                                        |
| Context length  | 1 / 3 / 5 / 8 / 10 chunks                | **8**                | Cite hit (corrected, D26) 0.481 → 0.759 → 0.815; time 0.72 → 1.29 → 1.33 s (single thread). k=3 loses 6 cite hits (~1.9 SE); k=10 gains 3 (~1 SE) for +3% time. k=8 was fixed before this test, so not tuned on the test set. Abstention 5/6 → 4/6 as context grows (n=6, indicative only). |
| Index           | Flat (exact) vs HNSW (M=32, efSearch=64) | **Flat**             | 1,025 vectors: both <0.1 ms/query, identical results. 100k synthetic: HNSW 20× faster (0.10 vs 2.08 ms) but recall@10 0.863. Flat scales linearly (~20 ms at 1M vectors), so HNSW only pays off at around 1M vectors.                                                                       |

**Bottleneck:** verification (NLI on every sentence) is 77–90% of query time; retrieval is ~8 ms.
Optimising the index is irrelevant at this scale; context length is the setting that matters.
**Reproducibility:** on macOS, import torch before faiss and run with OMP_NUM_THREADS=1
(otherwise the two OpenMP runtimes can segfault).

## D26. Final review: metric correction, intent model on real questions, final recommendation

Changes made during the final review, after D25. None of them changes the system's behaviour except the app's
default strategy.

- **Metric correction (`evaluation/run_eval.py`, `optimisation/grid.py`):** "cite hit" counted a question as a hit
  even when the system abstained, although an abstention shows no facts. It now requires an answer.
  Re-scored from the saved per-question files (`evaluation/recheck_saved.py`, `report/evidence/eval_recheck.txt`):

  | Configuration    | Frozen, reported -> corrected | Post-hoc, reported -> corrected |
  | ---------------- | ----------------------------- | ------------------------------- |
  | full             | 0.685 -> 0.667                | 0.796 -> 0.759                  |
  | no_router        | 0.685 -> 0.667                | 0.833 -> 0.796                  |
  | no_decomposition | 0.833 -> 0.833                | 0.796 -> 0.759                  |
  | no_verifier      | 0.685 -> 0.685                | 0.796 -> 0.796                  |

  The post-hoc evaluation and the context experiment were re-run with the corrected metric
  (`eval_results_posthoc.txt`, `grid_context.txt`); all other metrics are unchanged.

- **Intent model on the real evaluation questions:** 25/54 correct (0.463), against 0.985 on its own held-out
  test set (D16). Main confusions: semantic -> temporal (6/10), multi-hop -> temporal (5/10),
  relational -> multi-hop (5/8), lexical -> temporal (4/10). Cause: the training and test queries came from the
  same templates and short hand-written queries, so the held-out test measured template wording, not real
  questions (distribution shift). This explains why the intent router is below the simple hybrid
  (R@10 0.833 vs 0.870) and why decomposition was triggered on non-multi-hop questions (D23).
- **Final recommendation:** use the **hybrid** retriever (BM25 + dense, equal weights, RRF) as the default; it is
  the best retriever in every measurement (D23, D24) and the "no router" configuration also gives the best answers
  (post-hoc cite hit 0.796 vs 0.759, ref recall 0.706 vs 0.672). The app now starts with hybrid; the intent router
  stays available as an option. Not re-tuned further, to avoid more tuning on the test set.
- **Timing note:** the re-runs used `OMP_NUM_THREADS=1` (single thread, D25), so seconds per question are higher
  (1.40 vs 0.95 s); quality metrics are identical.
- **Smaller fixes:** Wikipedia collection now downloads the pinned revisions from the catalogue
  (`ingest/collect_wikipedia.py`); uploads keep their predicted document type in the title (`app/upload.py`);
  the app shows the numbered evidence sections (1-5), the actual retriever weights, and every passage passed to
  the evidence builder with its origin (fused ranking or multi-hop plan).

## D27. Answer focus option (post-hoc, after the final review)

- **Problem seen in the app:** "Which suppliers serve BMW?" returned true but non-answering sentences from BMW's own
  report, and "When did BMW's recall 21V096000 begin?" mixed sentences from other BMW recalls. The verifier checks
  faithfulness (the source says it), not relevance (it answers the question).
- **Option `focus` in `AutoTrace.answer()` (`reasoning/pipeline.py`):** (1) an ID in the question (router `EXACT`
  pattern) keeps only passages of that document; (2) relational questions put the stored supply relations (D11) first
  (`supply_links()`), still checked by the verifier.
- **First attempt, links always first:** relational cite hit fell 0.88 -> 0.62 and full cite hit 0.759 -> 0.741
  (`report/evidence/eval_results_d27.txt`, first run): the links pushed the gold sentences out of the 5 slots.
  Reverted to an option, off by default.
- **Measured as an extra configuration (`hybrid_focus`, second run of `eval_results_d27.txt`):**

  | Configuration      | Answered | Abstain ok | Ref recall | Cite hit | s/question |
  | ------------------ | -------- | ---------- | ---------- | -------- | ---------- |
  | full (auto)        | 0.963    | 4/6        | 0.672      | 0.759    | 1.41       |
  | hybrid (no router) | 0.963    | 4/6        | 0.706      | 0.796    | 1.42       |
  | hybrid + focus     | 0.944    | 4/6        | 0.666      | 0.778    | 1.21       |

- **Decision:** focus does not improve on plain hybrid (cite hit -0.018 = one question, within noise; ref recall
  -0.040), so it stays **off by default** in the pipeline and the app. It remains a switch in the app for questions that
  name a recall ID or ask for suppliers/customers, where it shows the targeted evidence. The other configurations
  reproduce D26 exactly. Final recommended configuration unchanged: hybrid retrieval, focus off.
