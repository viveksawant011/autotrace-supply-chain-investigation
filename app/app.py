"""AutoTrace app: upload documents, ask questions, inspect evidence, compare strategies.
Run from the repository root:   streamlit run app/app.py
Logic only; the look (colours, fonts, HTML pieces) lives in app/style.py.
"""
import functools
import sqlite3
import sys

import torch  # noqa: F401  -- load PyTorch before faiss (macOS OpenMP segfault, D25)
import pandas as pd
import streamlit as st

# Streamlit runs every interaction in a new thread; our modules keep one SQLite connection each.
sqlite3.connect = functools.partial(sqlite3.connect, check_same_thread=False)
for folder in ("ingest", "retrieval", "reasoning", "app"):
    sys.path.insert(0, folder)
import style as ui                   # noqa: E402
import upload                        # noqa: E402
from db import connect               # noqa: E402
from ner import COMPANIES, load_nlp  # noqa: E402
from pipeline import THRESHOLD, AutoTrace   # noqa: E402
from router import WEIGHTS, route_rules   # noqa: E402

st.set_page_config(page_title="AutoTrace", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)
STRATEGIES = ["auto", "rules", "hybrid", "bm25", "dense", "entity"]
EXAMPLES = ["What share of BorgWarner's sales came from Ford?",
            "Which carmakers could be hit if Aptiv runs short of chips?",
            "Why did the semiconductor shortage reduce car production?",
            "When did BMW's recall 21V096000 begin?"]


@st.cache_resource(show_spinner="Loading models (first start takes about 30 s)")
def load():
    """Loaded once per server, shared by every page refresh."""
    return AutoTrace(), load_nlp(), connect()


system, nlp, conn = load()


def info(chunk_id):
    """(title with passage number, url, source) of a chunk."""
    title, url, source = conn.execute("""SELECT d.title, d.url, d.source FROM chunks c JOIN documents d
                                         ON d.doc_id = c.doc_id WHERE c.chunk_id = ?""", (chunk_id,)).fetchone()
    part = int(chunk_id.rsplit("_c", 1)[1])
    return (f"{title} (passage {part + 1})" if part else title), url, source


# ---------------------------------------------------------------- sidebar: upload
with st.sidebar:
    st.header("Add a document")
    st.caption("PDF pages and text files are classified, checked for duplicates, "
               "tagged with entities and relations, and indexed right away.")
    file = st.file_uploader("PDF or text file", type=["pdf", "txt"])
    company = st.selectbox("Company the document is about", ["Not specified"] + sorted(COMPANIES))
    period = st.text_input("Reporting year", placeholder="Optional, e.g. 2022")
    if file and st.button("Add to knowledge base", type="primary", width="stretch"):
        with st.spinner("Reading, classifying and indexing"):
            report, n_new, n_ent, n_rel = upload.ingest(
                conn, nlp, system.router, file.name, file.getvalue(),
                None if company == "Not specified" else company, period.strip() or None)
        st.success(f"Added {n_new} passages with {n_ent} entities and {n_rel} relations.")
        st.dataframe(pd.DataFrame(report), hide_index=True)
        if any(r["type"] == "unknown" for r in report):
            st.info("Type 'unknown' means the classifier was less than 50% sure: "
                    "the document looks unlike anything in the corpus.")

n_docs, n_chunks = conn.execute("SELECT (SELECT COUNT(*) FROM documents), (SELECT COUNT(*) FROM chunks)").fetchone()
st.markdown(ui.brand(n_docs, n_chunks), unsafe_allow_html=True)
ask, compare = st.tabs(["Investigate", "Compare strategies"])

# ---------------------------------------------------------------- tab 1: question -> evidence
with ask:
    query = st.text_input("Ask a question about recalls, suppliers or disruptions", key="q",
                          placeholder="e.g. Which carmakers could be hit if Aptiv runs short of chips?")
    cols = st.columns(len(EXAMPLES))
    for col, example in zip(cols, EXAMPLES):
        col.button(example, key=example, width="stretch",
                   on_click=lambda e=example: st.session_state.update(q=e))   # fill the box, then rerun
    with st.expander("Settings"):
        c1, c2, c3, c4 = st.columns(4)
        strategy = c1.selectbox("Retrieval strategy", STRATEGIES, index=STRATEGIES.index("hybrid"),
                                help="hybrid is the recommended default (D26); auto lets the intent model choose the weights")
        decompose = c2.toggle("Multi-hop decomposition", True)
        verify = c3.toggle("Verify facts (NLI)", True)
        k = c4.slider("Passages used", 1, 10, 8, help="8 is the final configuration (D25)")
        focus = st.toggle("Answer focus (D27)", False,
                          help="An ID in the question limits the evidence to that document; supplier/customer "
                               "questions show the extracted supply links first")

    if query:
        r = system.answer(query, strategy=strategy, decompose=decompose, verify=verify, k=k, focus=focus)
        s = r["sections"]
        st.markdown(ui.lamp(r["abstain"], r["coverage"], len(r["verified"]), len(s["supported"]),
                            r["intent"], sum(r["timing"].values())), unsafe_allow_html=True)

        sources = list(dict.fromkeys(f["chunk_id"] for f in r["verified"]))    # unique, in order of use
        if not r["abstain"]:
            left, right = st.columns([3, 2], gap="large")
            with left:
                st.subheader("Answer")
                for f in r["verified"]:
                    st.markdown(ui.fact(f["text"], sources.index(f["chunk_id"]) + 1, True), unsafe_allow_html=True)
            with right:
                st.subheader("Sources")
                for i, cid in enumerate(sources, 1):
                    title, url, source = info(cid)
                    published = conn.execute("""SELECT d.published FROM chunks c JOIN documents d
                                                ON d.doc_id = c.doc_id WHERE c.chunk_id = ?""", (cid,)).fetchone()[0]
                    st.markdown(f'<div class="source"><span class="ref">{i}</span> {ui.tag(source)}'
                                f'{ui.link(title, url)} <small class="muted">published {ui.esc(published or "n/a")}'
                                f'</small></div>', unsafe_allow_html=True)

        st.subheader("Evidence")
        tabs = st.tabs([f"1 Supported ({len(s['supported'])})", f"2 Conflicts ({len(s['conflicting'])})",
                        f"3 Inferred ({len(s['inferred'])})", f"4 Missing ({len(s['missing'])})",
                        f"5 Uncertainty ({len(s['uncertainty'])})"])
        with tabs[0]:
            for f in s["supported"]:
                title, url, source = info(f["chunk_id"])
                check = (f", verifier {f['verifier_score']:.2f}" + (" (rejected)" if not f["verified"] else "")
                         if "verifier_score" in f else "")
                st.markdown(ui.fact(f["text"], verified=f.get("verified"),
                                    detail=f"{ui.tag(source)}{ui.link(title, url)}, similarity {f['score']:.2f}{check}"),
                            unsafe_allow_html=True)
        with tabs[1]:
            if not s["conflicting"]:
                st.caption("No retrieved statements contradict each other.")
            for x in s["conflicting"]:
                st.markdown(ui.conflict(x), unsafe_allow_html=True)
        with tabs[2]:
            if not s["inferred"]:
                st.caption("Nothing inferred: this question did not need a multi-hop chain.")
            for x in s["inferred"]:
                st.markdown(ui.fact(x["text"], detail="cites " + ", ".join(info(c)[0] for c in x["cites"])),
                            unsafe_allow_html=True)
        with tabs[3]:
            if not s["missing"]:
                st.caption("Every company and year in the question is covered by evidence.")
            for x in s["missing"]:
                st.markdown(f"- {x}")
        with tabs[4]:
            if not s["uncertainty"]:
                st.caption("No warnings.")
            for x in s["uncertainty"]:
                st.markdown(f"- {x}")

        with st.expander("How this answer was produced"):
            weights = {"auto": WEIGHTS.get(r["intent"]), "rules": route_rules(query)[1],
                       "hybrid": {"bm25": 1.0, "dense": 1.0}}.get(strategy, {strategy: 1.0})   # as in Router.search
            t = r["timing"]
            st.markdown(ui.steps([
                ("Route and retrieve", f"{r['intent']} ({r['intent_prob']:.2f}), {len(r['chunks'])} passages", t["retrieval"]),
                ("Build evidence", f"{len(s['supported'])} facts, {len(s['conflicting'])} conflicts", t["evidence"]),
                ("Verify facts", f"{len(r['verified'])} passed, threshold {THRESHOLD}", t["verification"]),
            ]), unsafe_allow_html=True)
            st.write(f"Retriever weights: {weights}. Abstain if coverage is below 0.5 (here {r['coverage']:.2f}).")
            if r["plan"]:
                st.write(f"Multi-hop plan, pattern {r['plan']['pattern']}:")
                for hop in r["plan"]["hops"]:
                    st.markdown(f"- {hop['sub_question']}: {hop['found'] or 'nothing found'}")
            _, ranked = system.router.search(query, k=k, strategy=strategy)       # same call as the pipeline
            routed = {cid: (sc, src) for cid, sc, src in ranked}
            st.write("Passages passed to the evidence builder (multi-hop passages first, then the fused ranking):")
            st.dataframe(
                pd.DataFrame([{"#": i + 1, "passage": info(cid)[0],
                               "origin": "fused ranking" if cid in routed else "multi-hop plan",
                               "RRF score": routed.get(cid, (0.0, []))[0],
                               "found by": ", ".join(routed.get(cid, (0.0, ["decomposer"]))[1])}
                              for i, cid in enumerate(r["chunks"])]),
                hide_index=True, width="stretch",
                column_config={"RRF score": st.column_config.ProgressColumn(
                    format="%.4f", min_value=0.0, max_value=max((sc for _, sc, _ in ranked), default=1))})

# ---------------------------------------------------------------- tab 2: strategy comparison
with compare:
    cq = st.text_input("Question to compare", key="cq",
                       placeholder="e.g. Which carmakers could be hit if Aptiv runs short of chips?")
    chosen = st.multiselect("Retrieval strategies", STRATEGIES, default=["auto", "rules", "hybrid", "bm25", "dense"])
    full = st.toggle("Also run the full pipeline for each configuration (1 to 2 s each)")
    if cq and chosen:
        results = {strat: system.router.search(cq, k=5, strategy=strat) for strat in chosen}
        tops = {strat: [cid for cid, _, _ in ranked] for strat, (_, ranked) in results.items()}
        st.subheader("Top 5 passages per strategy")
        st.caption("Highlighted passages were found by this strategy only.")
        for col, strat in zip(st.columns(len(chosen)), chosen):
            col.markdown(f"**{strat}**  \n<span class='muted'>routed as {results[strat][0]}</span>", unsafe_allow_html=True)
            others = set().union(*(set(tops[o]) for o in chosen if o != strat))
            for i, cid in enumerate(tops[strat], 1):
                only = " only" if cid not in others else ""
                col.markdown(f'<div class="rank{only}">{i}. {ui.esc(info(cid)[0])}</div>', unsafe_allow_html=True)

        if len(chosen) > 1:
            st.subheader("Shared passages in the top 5")
            st.markdown(ui.heatmap(chosen, [[len(set(tops[a]) & set(tops[b])) for b in chosen] for a in chosen]),
                        unsafe_allow_html=True)

        if full:
            configs = [(f"{strat} retrieval", dict(strategy=strat)) for strat in chosen] + [
                ("auto, no decomposition", dict(decompose=False)), ("auto, no verifier", dict(verify=False))]
            rows = []
            with st.spinner("Running the full pipeline"):
                for label, kwargs in configs:
                    r = system.answer(cq, **kwargs)
                    rows.append({"configuration": label, "result": "abstain" if r["abstain"] else "answer",
                                 "verified facts": len(r["verified"]), "coverage": r["coverage"],
                                 "conflicts": len(r["sections"]["conflicting"]),
                                 "cited documents": len({f["doc_id"] for f in r["verified"]}),
                                 "time (s)": sum(r["timing"].values())})
            st.subheader("Full pipeline per configuration")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
                "coverage": st.column_config.ProgressColumn(format="%.2f", min_value=0.0, max_value=1.0),
                "time (s)": st.column_config.NumberColumn(format="%.2f")})