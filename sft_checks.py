"""Detect synthesis artifacts, dangling references and unsafe markup."""

import re

SYNTH_LEAK_RE = re.compile(
    r"\bpre-?written\b|\bworking backwards?\b"
    r"|\bpre-?write\b|\b(?:answer|response|output) already exists\b"
    r"|\bonly (?:see|have) (?:an? )?excerpt\b"
    r"|\bCONTENT TO COVER\b|\bREPRESENTATIVE CONTENT NOTES\b|\bWHAT YOU WILL WRITE\b"
    r"|\b(?:the|these|those|provided|given) substantive points\b"
    r"|\bsubstantive points (?:give|provide|show|reveal|include|contain|list|map|state|say)\b"
    r"|\bsystem instructions?\b"
    r"|\bexpected (?:outputs?|answer)\b|\btarget (?:content|output|answer|response|text)\b"
    r"|\bintended (?:output|answer|response)\b|\bsimulated (?:here|answer|response|output)\b"
    r"|\bthe preview\b|\bI recall (?:finding|seeing|reading)\b"
    r"|\binside this JSON\b|\breverse-?engineer"
    r"|\b(?:example|target) (?:output|response|answer|json|array)\b"
    r"|\bthe (?:answer|response|output) (?:says|includes|contains|lists|shows)\b"
    r"|\binternaliz(?:e|ed|ing) (?:the )?details(?: below)?\b"
    r"|\bdetails (?:provided|supplied) (?:below|above)\b"
    r"|\b(?:I will|I'll) (?:present|use|deliver|output) (?:this|the) (?:exact )?(?:sentence|wording|version)\b"
    r"|\b(?:I will|I'll) stick with (?:this|that) (?:sentence|version|wording)\b"
    r"|\b(?:I am|I'm) instructed to\b|\bat training time\b"
    r"|\bin this thinking block\b|\bthe thinking process must\b"
    r"|\bfinal (?:answer|response|output) sentences?\b",
    re.I,
)

# Check for direct references to the private answer-derived guide.
HIDDEN_GUIDANCE_CONTAINER_RE = re.compile(
    r"\bsubject[- ]matter (?:knowledge|notes?|facts?|block|base)\b"
    r"|\b(?:attached|provided|given|supplied|structured|pre-mapped)?\s*"
    r"(?:knowledge|facts?) (?:block|base|list|set)\b"
    r"|\bpre-mapped knowledge\b",
    re.I,
)
PRIVATE_GUIDANCE_RE = re.compile(
    r"\b(?:private|hidden)\s+(?:wording|goal|target|guide|guidance|alignment)\b"
    r"|\bsemantic\s+(?:guide|guidance|alignment)\b"
    r"|\bprivate\s+chain[- ]of[- ]thought\b"
    r"|\bhidden\s+or\s+attached\s+material\b",
    re.I,
)
FACT_SHEET_RE = re.compile(r"\bfact\s*sheet\b", re.I)
PROVIDED_FACTS_RE = re.compile(
    r"\b(?:provided|given|supplied|attached) "
    r"(?:technical |structured |core |paper-specific )?facts\b"
    r"|\bfacts (?:provided|given|supplied|attached)\b",
    re.I,
)
PROVIDED_NOTES_RE = re.compile(
    r"\b(?:provided|given|supplied|attached) (?:technical |structured )?notes\b",
    re.I,
)
PREWRITTEN_RESPONSE_RE = re.compile(
    r"\b(?:i will|i'll|i shall|i can now|i(?:'m| am) ready to)\s+"
    r"(?:now\s+)?(?:output|present|deliver|finalize|commit to|proceed with)\s+"
    r"(?:just\s+|exactly\s+)?(?:this|the|that|my)?\s*"
    r"(?:exact|refined|drafted|final|chosen|tighter)?\s*"
    r"(?:sentences?|lines?|string|formulation|wording|version|text|response|answer|arrangement)\b"
    r"|\b(?:output|present|deliver)\s+(?:the|this)\s+"
    r"(?:refined|drafted|final)\s+sentence\s+exactly\s+as\s+drafted\b"
    r"|\bword\s+count\s+is\s+\d+\b"
    r"|\b(?:the|my)\s+planned\s+sentence\s+will\s+directly\s+state\b"
    r"|\ba\s+rough\s+skeleton\s+for\s+the\s+final\s+paragraph\s+is\b"
    r"|\bsketch(?:ing)?\s+(?:the\s+)?(?:structural\s+)?skeleton[\s\S]{0,800}"
    r"\bline\s+1\s*(?:\([^\n:]{0,80}\))?\s*:"
    r"|\bsketching\s+the\s+structural\s+skeleton\s+mentally\s*:\s*\{"
    r"|\bdraft\s+the\s+paragraphs?\s+mentally[\s\S]{0,800}"
    r"\bpara(?:graph)?\s*1\s*:\s*(?:we|the|our|this)\b",
    re.I,
)


def has_synthesis_leak(think: str, query: str) -> bool:
    """High-precision reverse-construction leak check.

    Generic references to facts/notes are only legitimate when the visible query
    itself names facts/notes. The attached paper is called material/passages by the
    visible request; inventing a second "provided facts" source exposes the hidden
    answer-derived guide.
    """
    if (
        SYNTH_LEAK_RE.search(think)
        or HIDDEN_GUIDANCE_CONTAINER_RE.search(think)
        or PRIVATE_GUIDANCE_RE.search(think)
        or PREWRITTEN_RESPONSE_RE.search(think)
    ):
        return True
    if FACT_SHEET_RE.search(think) and not FACT_SHEET_RE.search(query):
        return True
    if PROVIDED_FACTS_RE.search(think) and not re.search(r"\bfacts?\b", query, re.I):
        return True
    if PROVIDED_NOTES_RE.search(think) and not re.search(r"\bnotes?\b", query, re.I):
        return True
    return False


LATEX_RE = re.compile(
    r"\\(?:section|subsection|paragraph|cite\w*|label|ref|eqref|autoref|cref"
    r"|href|url|footnote|includegraphics|caption)\b"
    r"|\\begin\{(?:figure|wrapfigure|algorithm|algorithmic"
    r"|thebibliography|center|flushleft|flushright|itemize|enumerate|description|minipage)"
)
# No web addresses in an academic-writing answer (URLs, hrefs, DOIs, emails).
URL_RE = re.compile(r"https?://|www\.\w|\\href|\\url|\bdoi:\s*\S|[\w.+-]+@[\w-]+\.[a-z]{2,}", re.I)
# Dangling intra-document references have no referent in a self-contained answer:
# "Figure 3", "Fig.~3", "Tables 2 and 4", "Appendix A", "Eq. 4", "Algorithm 1".
# (\ref/\label/\begin are covered by LATEX_RE.) Word-anchored + number-anchored so
# "figure it out" / "3 tables" / "figures were promising" don't match; "section N" is
# left out so a structured answer's own "Section 1:" heading is never flagged. This is
# a HARD gate (very low false-positive rate).
FIGREF_RE = re.compile(
    r"\b(?:fig(?:ures?|s)?|tab(?:les?)?|algorithms?|equations?|eqn?s?)\.?~?\s*\d"
    r"|\bappendix(?:\s+|~)[A-Za-z0-9]\b|\bappendices\b",
    re.I,
)
