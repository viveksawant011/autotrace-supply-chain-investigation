"""Small text helpers shared by several scripts."""
import re

CAPITALISED = re.compile(r"\b[A-Z][\w&.-]*")


def mask_names(text):
    """Replace every capitalised word (company names, places, acronyms) with NAME.
    A classifier should recognise a document's GENRE from its wording, not from
    which company it mentions."""
    return CAPITALISED.sub("NAME", text)