"""Look of the app: colours, fonts and small HTML helpers. No NLP logic in this file."""
import html

INK, STEEL, LINE = "#14213D", "#5B6B82", "#D5DCE4"
GREEN, RED, AMBER = "#2E7D5B", "#C0392B", "#E09A1A"
SOURCE_COLOUR = {"nhtsa": ("Recall notice", RED), "sec_10k": ("SEC 10-K", INK),
                 "annual_report": ("Annual report", "#1F7A7A"), "wikipedia": ("Wikipedia", STEEL),
                 "upload": ("Uploaded", AMBER)}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stTextInput input, button {{ font-family: 'Barlow', sans-serif; }}
h1, h2, h3, .cond {{ font-family: 'Barlow Condensed', 'Arial Narrow', sans-serif !important; letter-spacing: .01em; }}
.block-container {{ max-width: 1180px; padding-top: 2rem; }}
.brand {{ display:flex; align-items:baseline; gap:1rem; border-bottom:3px solid {INK}; padding-bottom:.6rem; margin-bottom:1.2rem; }}
.brand h1 {{ font-size:3rem; font-weight:700; color:{INK}; margin:0; line-height:1; }}
.brand p {{ color:{STEEL}; margin:0; font-size:1.05rem; }}
.lamp {{ display:flex; gap:1.2rem; align-items:center; padding:1rem 1.3rem; border-radius:6px; margin:.6rem 0 1.2rem;
        background:{INK}; color:#fff; }}
.lamp .dot {{ width:22px; height:22px; border-radius:50%; flex:none; }}
.lamp .verdict {{ font-family:'Barlow Condensed','Arial Narrow',sans-serif; font-size:1.9rem; font-weight:700; line-height:1; }}
.lamp .why {{ color:#C9D2DE; font-size:.95rem; }}
.lamp .stats {{ margin-left:auto; display:flex; gap:1.6rem; }}
.lamp .stat b {{ display:block; font-family:'Barlow Condensed','Arial Narrow',sans-serif; font-size:1.5rem; line-height:1; }}
.lamp .stat span {{ color:#C9D2DE; font-size:.8rem; }}
.fact {{ border-left:4px solid {LINE}; padding:.45rem .8rem; margin:.45rem 0; background:#fff; border-radius:0 4px 4px 0; }}
.fact.ok {{ border-color:{GREEN}; }} .fact.no {{ border-color:{RED}; opacity:.75; }}
.fact small {{ color:{STEEL}; }}
.ref {{ display:inline-block; min-width:1.4rem; text-align:center; background:{INK}; color:#fff; border-radius:3px;
       font-size:.75rem; font-weight:600; padding:0 .3rem; margin-left:.3rem; vertical-align:2px; }}
.tag {{ display:inline-block; font-size:.75rem; font-weight:600; padding:.05rem .45rem; border-radius:3px; color:#fff; margin-right:.4rem; }}
.source {{ padding:.35rem 0; border-bottom:1px solid {LINE}; }}
.source a {{ color:{INK}; font-weight:500; }}
.conflict {{ background:#fff; border:1px solid {LINE}; border-radius:4px; padding:.6rem .8rem; margin:.5rem 0; }}
.conflict.genuine {{ border-color:{RED}; }}
.steps {{ display:flex; gap:.4rem; margin:.4rem 0 1rem; }}
.step {{ flex:1; background:#fff; border:1px solid {LINE}; border-radius:4px; padding:.5rem .6rem; }}
.step b {{ font-family:'Barlow Condensed','Arial Narrow',sans-serif; font-size:1.05rem; color:{INK}; }}
.step .bar {{ height:5px; background:{INK}; border-radius:2px; margin-top:.35rem; }}
.step small {{ color:{STEEL}; display:block; }}
.rank {{ padding:.35rem 0; border-bottom:1px solid {LINE}; font-size:.92rem; }}
.rank.only {{ border-left:4px solid {AMBER}; padding-left:.5rem; font-weight:500; }}
.heat td, .heat th {{ padding:.45rem .8rem; text-align:center; font-size:.9rem; }}
.heat th {{ color:{STEEL}; font-weight:500; }}
.muted {{ color:{STEEL}; }}
</style>
"""


def esc(text):
    return html.escape(str(text))


def brand(n_docs, n_chunks):
    return (f'<div class="brand"><h1>AutoTrace</h1><p>Investigating automotive recalls and supplier '
            f'disruptions across {n_docs} documents and {n_chunks} passages</p></div>')


def lamp(abstain, coverage, n_verified, n_supported, intent, seconds):
    colour, verdict = (AMBER, "Not enough evidence") if abstain else (GREEN, "Answer found")
    why = ("Fewer verified facts or lower coverage than the 0.5 needed to answer."
           if abstain else "Every fact below was checked against its source by the verifier.")
    stats = [(f"{n_verified}/{n_supported}", "facts verified"), (f"{coverage:.2f}", "coverage"),
             (esc(intent.replace("_", " ")), "question type"), (f"{seconds:.2f} s", "time")]
    return (f'<div class="lamp"><div class="dot" style="background:{colour};box-shadow:0 0 14px {colour}"></div>'
            f'<div><div class="verdict">{verdict}</div><div class="why">{why}</div></div><div class="stats">'
            + "".join(f'<div class="stat"><b>{v}</b><span>{label}</span></div>' for v, label in stats)
            + "</div></div>")


def tag(source):
    label, colour = SOURCE_COLOUR.get(source, (source, STEEL))
    return f'<span class="tag" style="background:{colour}">{esc(label)}</span>'


def link(title, url):
    return f'<a href="{esc(url)}" target="_blank">{esc(title)}</a>' if url else esc(title)


def fact(text, ref=None, verified=None, detail=""):
    cls = {True: "ok", False: "no"}.get(verified, "")
    badge = f'<span class="ref">{ref}</span>' if ref else ""
    return f'<div class="fact {cls}">{esc(text)}{badge}<br><small>{detail}</small></div>'


def conflict(x):
    genuine = x["reason"] == "genuine"
    head = (f'<b style="color:{RED}">Genuine conflict</b>' if genuine else
            f'<b>Not a contradiction</b> <span class="muted">the statements are about a different {esc(x["reason"])}</span>')
    return (f'<div class="conflict {"genuine" if genuine else ""}">{head} <span class="muted">(NLI {x["prob"]:.2f})</span>'
            f'<br>A: {esc(x["a"]["text"])} <small class="muted">{esc(x["a"]["title"])}</small>'
            f'<br>B: {esc(x["b"]["text"])} <small class="muted">{esc(x["b"]["title"])}</small></div>')


def steps(items):
    """items: [(name, detail, seconds)]. The pipeline is a real sequence, so the steps are numbered."""
    longest = max(s for _, _, s in items) or 1
    return '<div class="steps">' + "".join(
        f'<div class="step"><b>{i}. {esc(name)}</b><small>{esc(detail)}</small>'
        f'<div class="bar" style="width:{max(s / longest * 100, 3):.0f}%"></div><small>{s:.2f} s</small></div>'
        for i, (name, detail, s) in enumerate(items, 1)) + "</div>"


def heatmap(names, matrix):
    """Overlap table, darker = more shared chunks (out of 5)."""
    head = "<tr><th></th>" + "".join(f"<th>{esc(n)}</th>" for n in names) + "</tr>"
    rows = "".join(
        f"<tr><th>{esc(a)}</th>" + "".join(
            f'<td style="background:rgba(20,33,61,{v / 5 * .85:.2f});color:{"#fff" if v >= 3 else INK}">{v}</td>'
            for v in row) + "</tr>" for a, row in zip(names, matrix))
    return f'<table class="heat">{head}{rows}</table>'