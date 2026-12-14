"""Create the training data for the query-intent classifier (Req C).

6 intents = the query types the router needs:
  exact          look up an ID, code or quoted term           "Show recall 20V601000"
  semantic       open question about a topic                  "Why were cars delayed during the chip crisis?"
  temporal       question bound to a time                     "What did BMW report about chips in 2022?"
  relational     who supplies / buys from whom                "Which suppliers serve Volkswagen?"
  multi_hop      needs a chain of facts from several sources  "Which OEMs depend on a supplier hit by the shortage?"
  contradiction  do sources agree?                            "Do BMW and Wikipedia agree on 2021 production losses?"

Queries come from templates filled with our companies, years and recall IDs, plus a
hand-written file (data/intent/handwritten.csv). Each row keeps its TEMPLATE id, so the
train/test split can be made by template: test queries then use wording never seen in training.
None of these queries may appear in the 60 evaluation queries.
Run from the repository root:  python training/make_intent_data.py
"""
import csv
import pathlib
import random

random.seed(42)
OUT = pathlib.Path("data/intent/train_pool.csv")
HANDWRITTEN = pathlib.Path("data/intent/handwritten.csv")

OEMS = ["BMW", "Volkswagen", "Mercedes-Benz", "Audi", "Porsche", "Ford", "General Motors", "Stellantis"]
SUPPLIERS = ["Aptiv", "Visteon", "BorgWarner", "Lear", "Continental", "Bosch", "NXP", "Renesas", "TSMC", "CATL"]
YEARS = ["2020", "2021", "2022", "2023"]
TOPICS = ["the chip shortage", "semiconductor supply", "battery cells", "production losses", "supply bottlenecks"]
COMPONENTS = ["airbags", "seat belts", "brakes", "the high-voltage battery", "the rearview camera", "fuel pumps"]
IDS = [row["campaign"] for row in csv.DictReader(open("data/metadata/nhtsa_catalogue.csv", encoding="utf-8"))]

TEMPLATES = {
    "exact": [
        "Show recall {id}", "What is NHTSA campaign {id} about?", "Find {id}",
        "Details of recall number {id}", 'Find documents containing "{topic}"', "{id} remedy",
        "Which vehicles are covered by {id}?", 'Search for the exact phrase "{component} recall"',
    ],
    "semantic": [
        "Why did carmakers struggle with {topic}?", "How did {topic} affect car production?",
        "Explain the causes of {topic}", "What risks do automotive suppliers see in {topic}?",
        "What problems can occur with {component}?", "How do recalls of {component} usually get fixed?",
        "What are the consequences of defective {component}?", "Summarise the impact of {topic} on the industry",
    ],
    "temporal": [
        "What happened to {supplier} in {year}?", "What did {oem} report about {topic} in {year}?",
        "Which recalls did {oem} issue in {year}?", "How did {topic} develop between {year} and 2023?",
        "What was the situation with {topic} before {year}?", "In {year}, how did {supplier} describe {topic}?",
        "Which {oem} recalls were filed after {year}?", "What changed for {oem} during {year}?",
    ],
    "relational": [
        "Which suppliers serve {oem}?", "Who are {supplier}'s customers?", "Does {supplier} supply {oem}?",
        "Who supplies {oem} with {component}?", "Which carmakers buy from {supplier}?",
        "List the OEM customers of {supplier}", "Who provides battery cells to {oem}?",
        "What is the relationship between {supplier} and {oem}?",
    ],
    "multi_hop": [
        "Which OEMs could be affected by problems at {supplier}?",
        "Which customers of {supplier} also reported {topic}?",
        "Did a supplier of {oem} mention {topic} in its annual filing?",
        "Which carmakers depend on suppliers that were hit by {topic}?",
        "If {supplier} has a disruption, which {oem} recalls or reports mention it?",
        "Which suppliers of {oem} were affected by {topic} in {year}?",
        "Trace how {topic} at {supplier} reached carmakers like {oem}",
        "Compare how {supplier} and its customer {oem} described {topic}",
    ],
    "contradiction": [
        "Do {oem} and Wikipedia agree on {topic} in {year}?", "Are there conflicting figures about {topic}?",
        "Does {supplier} report the same numbers as other sources for {year}?",
        "Is there a contradiction between {oem}'s report and NHTSA about {component}?",
        "Do the sources disagree about when {topic} ended?", "Which statements about {topic} conflict?",
        "Is {supplier}'s {year} statement consistent with its later filing?",
        "Do different documents give different numbers for {oem} in {year}?",
    ],
}


def fill(template):
    return template.format(
        id=random.choice(IDS),
        oem=random.choice(OEMS),
        supplier=random.choice(SUPPLIERS),
        year=random.choice(YEARS),
        topic=random.choice(TOPICS),
        component=random.choice(COMPONENTS),
    )


rows = []
for intent, templates in TEMPLATES.items():
    for t_index, template in enumerate(templates):
        queries = {fill(template) for _ in range(10)}            # up to 4 distinct fillings per template
        for q in sorted(queries)[:4]:
            rows.append({"query": q, "intent": intent, "template": f"{intent}_t{t_index}", "origin": "template"})

if HANDWRITTEN.exists():                                          # your own queries: query,intent
    for i, row in enumerate(csv.DictReader(open(HANDWRITTEN, encoding="utf-8"))):
        rows.append({"query": row["query"], "intent": row["intent"], "template": f"hand_{i}", "origin": "hand"})

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["query", "intent", "template", "origin"])
    writer.writeheader()
    writer.writerows(rows)

counts = {}
for r in rows:
    counts[(r["intent"], r["origin"])] = counts.get((r["intent"], r["origin"]), 0) + 1
print(f"{len(rows)} queries -> {OUT}")
for (intent, origin), n in sorted(counts.items()):
    print(f"   {intent:<14}{origin:<9}{n:>4}")
print("examples:", *random.sample([r["query"] for r in rows], 5), sep="\n")