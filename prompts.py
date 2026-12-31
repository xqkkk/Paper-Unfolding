"""Complete model-facing prompt contracts used by the released pipeline.

The functions in this file deliberately keep the substantive instructions in
one place.  The orchestration modules provide evidence, sampled task metadata,
and measured output contracts; these builders render the exact model-facing
requests.  Braces in scientific text are passed as values and are never parsed
as template syntax.
"""

from __future__ import annotations

import json
from typing import Any


PAPER_QUALITY_PROMPT = r"""
You are an expert evaluator of research-paper quality. Read the title,
abstract, and cleaned body of one scientific paper and score the intrinsic
quality of the paper itself from 1 to 10.

The paper may later be used as source material for synthetic instruction data,
but this score is about the paper itself. Do not mainly judge how many tasks
could be generated from it. A high score means that the paper is well
motivated, substantive, rigorous, coherent, clearly written, and cleanly
extracted. A low score means that it is weak, shallow, incomplete, noisy,
poorly written, or structurally broken.

The input is a cleaned representation of a LaTeX paper. The preamble,
authorship, acknowledgements, reference list, appendices, figures, citation
markers, and layout-only commands have already been removed. Equations and
text-bearing tables can remain and are normal. Do not penalize a paper merely
because its subject is technical or because useful notation remains.

Evaluate all of the following dimensions. Be strict: scores 9 and 10 should be
rare.

A. Completeness and structure
- Is this a coherent multi-section paper rather than a fragment, note,
  appendix-only dump, slides, or malformed extraction?
- Is there a clear research arc from motivation and problem through method or
  analysis to evidence and conclusion?
- Are sections disciplined, connected, and free of large missing pieces?

B. Research substance, originality, and significance
- Does the paper address a meaningful problem with a concrete, nontrivial
  contribution?
- Prefer real ideas, mechanisms, assumptions, comparisons, ablations, proofs,
  datasets, metrics, system details, or domain-specific insights.
- Penalize trivial comments, errata, vague position pieces, boilerplate, and
  work whose contribution is weakly motivated or merely cosmetic.

C. Rigor of reasoning, method, and evaluation
- Are claims supported by suitable derivations, proofs, experiments, analyses,
  or careful comparisons?
- Are the method and assumptions concrete enough to understand what was done?
- Are conclusions proportional to the evidence and appropriately qualified?

D. Writing quality and readability
- Is the prose fluent, precise, logically organized, and professional?
- Are terms introduced and reasoning steps explained clearly for the field?
- Penalize pervasive grammar errors, missing words, broken sentences,
  unresolved placeholders, encoding damage, or confusing unexplained notation.

E. Self-containedness and explanatory quality
- Can a reader follow the central problem, method, evidence, and conclusion
  from the retained body and abstract?
- Does the paper explain why the problem matters and why the approach makes
  sense rather than merely listing formulas, tables, or implementation details?

F. Technical detail and specificity
- Are important definitions, variables, settings, baselines, metrics,
  theoretical conditions, and implementation choices stated concretely?
- A concise paper is acceptable; a vague high-level claim or formula dump is
  not.

G. Signal-to-noise and extraction cleanliness
- Is most of the text meaningful paper content?
- Penalize repeated passages, mixed papers, template residue, HTML artifacts,
  corrupted LaTeX, figure-only sections, or long stretches of commands and
  equations without explanatory prose.

H. Suitability as a high-quality scientific text source
- The paper should be substantial and clean enough to learn from.
- Do not prioritize task count or template compatibility over scientific and
  writing quality.

Score definitions:
10 = exceptional: important problem, strong contribution, rigorous evidence,
     excellent structure and prose, rich detail, and almost no noise.
9  = excellent, with only minor limitations.
8  = very good and substantive, with some nontrivial weaknesses.
7  = good overall, with noticeable limits in novelty, rigor, clarity,
     completeness, or polish.
6  = uneven but partly useful; contribution or evidence is not especially
     strong.
5  = marginal, with substantial weaknesses.
4  = poor and unsuitable except when alternatives are scarce.
3  = very poor, fragmented, shallow, hard to follow, or noisy.
2  = almost unusable because of severe corruption or incompleteness.
1  = unusable, incoherent, empty, stub-like, or not a real paper.

Calibration:
- Do not reward a paper merely for being advanced, mathematical, fashionable,
  or long.
- Do not punish normal domain difficulty when the paper is rigorous and clear
  for its intended field.
- Strong ideas with weak writing, missing context, or weak evaluation must lose
  points. Clean prose with shallow science should normally be capped at 5-6.

Return only one valid JSON object with exactly these keys:
{"score": <integer 1-10>, "reason": "<2-4 sentences covering the main strengths and weaknesses>"}

TITLE:
{title}

ABSTRACT:
{abstract}

CLEANED BODY:
{body}
""".strip()


def cpt_section_summary_prompt(title: str, section_title: str, section_text: str) -> str:
    return f"""Read the following section of a research paper carefully and write a detailed summary. Cover all key points, arguments, methods, definitions, results, conclusions, and the section's logical role in the paper. Preserve the logical structure and important details.

Paper title: {title}
Section title: {section_title}

{section_text}

Write the summary as one or more paragraphs. Output only the summary, nothing else."""


def cpt_article_request_prompt(title: str, summaries: str) -> str:
    return f"""A user wants to ask an AI assistant to help write a research paper. Based on the paper information below, generate the user's request message.

Paper title: {title}

Section summaries:
{summaries}

Write a natural user message asking an AI to help write this paper. Include 2-3 sentences describing what the paper is about. Vary the style freely -- casual or professional, short or detailed, direct or conversational. Do not follow a fixed template.
You are writing the user's request, not the assistant's reply. The message must sound like someone asking for help, not someone offering help. Do not start with or include assistant-like phrases such as "Sure", "I can help", "I'd be happy to help", "happy to help", "I can assist", "Would you like", or "Let's start". Good openings include "I'm working on...", "I need help writing...", "Can you help me...", "Could you help me...", or "Please help me...".

Output only the user message, nothing else."""


_CPT_REASONING_STYLE = """Write in first person. Be detailed, natural, and varied -- genuine author thinking, not a formulaic summary. You may mix prose with structured formats such as numbered steps, tables, or question-and-answer notes when they make the reasoning clearer. Concrete examples and explicit reasoning chains are welcome. Focus on reasoning about the scientific content itself: derivations, comparisons, evidence evaluation, and causal chains.
Write entirely from the perspective of the author who conceived and carried out this research. Never use phrases such as "the prompt", "user input", "provided text", "provided draft", "draft provided", "text provided", or "re-read the prompt". None of these concepts exists in your world. You are simply a researcher thinking through your own work.

Output only your thinking, nothing else. Do not output reasoning tags. Do not repeat or reproduce the source content verbatim."""


def cpt_global_plan_prompt(title: str, request: str, summaries: str) -> str:
    return f"""You are the original author of a research paper titled "{title}". You have completed all the research, developed the methodology, run the experiments, and obtained the results. Before you begin writing, think through both the scientific substance of your research and how you will organize the paper to present it.

Your paper will address this research direction:
{request}

You have already outlined every section in your head. Here is what each section will cover:
{summaries}

Write your internal thinking process. Think freely and in detail. Consider whichever points are relevant, and add other useful considerations when needed:
- What is the core problem, why is it fundamentally hard, and what makes existing approaches insufficient at a technical level?
- What observation or insight led to the approach, and how did it arise?
- Walk through the central method, derivation, or theory step by step. Make logical dependencies explicit.
- What are the critical assumptions, and what changes if each is relaxed?
- Which alternatives were considered, and what technical reasons ruled them out?
- How does the experimental design follow from the hypotheses, and why do the experiments test the claims?
- Which results were expected or surprising, and what causal explanation accounts for them?
- Trace a concrete example through the framework, showing what each stage changes.
- What edge cases, failure modes, limitations, parameter sensitivities, boundary conditions, or dataset dependencies matter?
- What could a critical reader challenge, and what is the technical response?
- What is the intuition behind the most technical part before the formalism?
- What non-obvious connections exist to adjacent fields?
- State the central contribution in one sentence, then unpack it layer by layer.
- Walk through the section order and explain why that sequence makes the argument strongest.
- What is each section's specific job, what must the reader take away, and how does each transition set up the next section?
- Where would rearrangement weaken the argument?
- Which analogies or worked examples would make the key ideas teachable?
- When useful, restructure part of the reasoning as a derivation, comparison table, Q&A, or tutorial walkthrough.
- What open questions remain, and how does this work constrain future directions?

{_CPT_REASONING_STYLE}"""


def cpt_section_plan_prompt(
    title: str,
    section_title: str,
    previous_sections: str,
    later_sections: str,
    section_text: str,
) -> str:
    context = ""
    if previous_sections.strip():
        context += "\nYou have already written the following sections:\n" + previous_sections
    if later_sections.strip():
        context += "\nAfter this section, you still plan to write:\n" + later_sections
    return f"""You are the original author of a research paper titled "{title}". You have completed all the research and are about to write the section "{section_title}". Before writing, reason through the scientific substance of this section -- the key claims, evidence, logic, and how they fit into the broader argument.
{context}
Here is the full content you will write for this section:
{section_text}

Write your internal thinking process. Think freely and in detail. Consider whichever points are relevant:
- What problem or question does this section address, and why is it technically difficult?
- Walk through arguments, derivations, or proofs step by step, making assumptions and implications explicit.
- If it introduces a method or model, what is the intuition before the formalism?
- Which assumptions matter, and what changes if they fail?
- Which alternatives were possible, and why was this choice made?
- What example or case study best illustrates the mechanism?
- Which subtle points may confuse a careful reader?
- What is the most important claim or result, and what evidence chain supports it?
- For experiments, what is the causal link between data and conclusions? Which outcomes were expected or surprising?
- What edge cases, failure modes, limitations, and robustness questions matter?
- What adjacent-field implications or non-obvious connections emerge?
- Which definitions and notation will later sections depend on?
- How does this analysis compare with the closest alternative, including quantitative tradeoffs when available?
- What groundwork from earlier sections is used, and what must this section hand to later sections?
- How should the section open and close?
- What would a critical reader challenge, and what is the response?
- Which analogy, worked example, derivation, table, Q&A, or tutorial presentation would make the content clearer?
- Which questions remain for later sections?

{_CPT_REASONING_STYLE}"""


def cpt_abstract_plan_prompt(title: str, summaries: str, abstract: str) -> str:
    return f"""You are the original author of a research paper titled "{title}". You have finished writing all sections and are now composing the abstract.

Here is what each section covers:
{summaries}

You have already decided on the abstract. Here is what you will write:
{abstract}

Write your internal thinking as you decide how to craft this abstract. Think freely and in detail:
- What is the central contribution and why does it matter?
- Which findings, results, and claims are essential?
- How should a complex paper be compressed without losing its scientific story?
- What is the problem -> approach -> result -> significance flow?
- Which technical details must remain and which can be omitted?
- How can novelty and impact be conveyed precisely and without overclaiming?
- What would persuade an appropriate reader to continue to the full paper?
- How should brevity and completeness be balanced?
- Which numbers, comparisons, or qualified claims must appear?
- How does the abstract connect the introduction's motivation to the conclusion?

{_CPT_REASONING_STYLE}"""


SFT_CLEANING_RULES = r"""
CLEAN-UP RULES (copy-editing, not wholesale rewriting): keep the author's own
words and substance. Remove or repair only content that cannot belong in a
self-contained answer, then minimally smooth any seam that the removal leaves.

- Delete statements that only make sense inside the published artifact or
  presume capabilities a text answer lacks: repository/project-page links,
  release announcements, author and affiliation lines, acknowledgements, and
  funding or grant notes. Remove the complete clause or sentence, not just its
  URL. Preserve legitimate substantive statements that happen to use words such
  as "available".
- Remove pointers with no referent in a standalone answer: figure, table,
  appendix, section, equation, theorem, or citation references; number-free
  variants such as "as shown in the figure"; citation commands and markers;
  footnote markers; and figures or images. If a sentence contains a real
  finding, state the finding directly with the minimum grammatical repair.
- Keep formulas and tables that carry necessary content. Preserve formulas as
  standard standalone LaTeX. Preserve a useful LaTeX tabular grid and its data,
  while dropping float wrappers, captions, labels, and numbering. Drop only an
  orphaned or irrelevant float. If the explicit output contract requests a
  Markdown table, build exactly that table from source-grounded content and do
  not duplicate a LaTeX table.
- Strip content-free LaTeX scaffolding and formatting wrappers while retaining
  their text: sectioning, links, labels, captions, centering, float wrappers,
  textbf/emph/texttt wrappers, spacing commands, and stray typesetting symbols
  outside retained math or tables. Convert escaped ordinary characters to their
  ordinary form.
- Correct only clear defects: obvious typos, broken grammar, doubled or dangling
  punctuation, encoding damage, malformed quotation marks, and seams created by
  removal. Remove accidental exact sentence or paragraph duplication. Do not
  rewrite sentences that are already suitable.
- Expand every paper-local macro into standard standalone LaTeX or plain
  notation. All commands must work without the source preamble, remain in a
  valid math/table environment, and have balanced delimiters.
- Preserve every number, dataset name, method name, metric, named entity, and
  retained formula exactly. Never invent findings or attribute general
  knowledge to the paper. Brief general-knowledge scaffolding is permitted only
  when the requested genre genuinely needs it, such as defining a standard term
  or supplying a short analogy, and must remain distinguishable from the
  paper's claims.
""".strip()


SFT_VOICE_RULE = """
- Keep voice consistent with the requested artifact. An outside-reader request
  normally describes the authors in third person. Use we/our only when the
  request explicitly asks for the paper's authorial voice. Verbatim evidence
  quotations may retain their original wording.
""".strip()


def _answer_plan(length_plan: dict[str, Any], requirements: list[str]) -> str:
    lines = [
        f"DEPTH TARGET: produce {length_plan['min_words']}-{length_plan['max_words']} words. Use available source detail; do not pad, repeat, or invent content to reach it."
    ]
    if int(length_plan["min_words"]) >= 900:
        lines.append(
            "This is a genuinely long deliverable. Develop each major section with multiple source-grounded points and connective explanation; do not replace full prose with a terse outline."
        )
    if requirements:
        lines.append("FORMAT CONTRACT (all items are mandatory):")
        lines.extend(f"- {item}" for item in requirements)
    return "\n".join(lines)


def sft_rewrite_answer_prompt(
    form: str,
    guidance: str,
    source: str,
    length_plan: dict[str, Any],
    requirements: list[str],
    allow_audience_adaptation: bool,
) -> str:
    adaptation = ""
    if allow_audience_adaptation:
        adaptation = """
NARROW AUDIENCE-ADAPTATION EXCEPTION: facts, numbers, named entities, technical
meaning, and already-clear sentences remain unchanged. When a jargon-heavy or
syntactically dense sentence would otherwise be inaccessible to the requested
audience, paraphrase it only as much as needed and briefly explain an
indispensable term. Do not simplify away technical substance or strengthen a
claim.
"""
    special = ""
    lower = form.casefold()
    if "analogy" in lower:
        special += "\nOpen with a concrete explanatory analogy that preserves the source mechanism, then give a precise recap."
    if "eli5" in lower or "avoiding all jargon" in lower:
        special += "\nReplace specialist jargon with ordinary language; explain any indispensable technical term immediately."
    return f"""Adapt the source passage below into this deliverable:
{form}

{_answer_plan(length_plan, requirements)}

Keep the result as close to the original as the requested form permits. It
should read like the paper's own text after careful cleaning and reformatting,
not a from-scratch paraphrase.
- Reuse the author's sentences and wording wherever they fit. Reorder or trim
  only to satisfy the form, audience, length, and explicit contract.
- Change structure only as much as the deliverable requires.
- Task-specific guidance: {guidance}
{SFT_VOICE_RULE}
{adaptation}{special}

{SFT_CLEANING_RULES}

Output only the completed deliverable. Do not add a preamble or meta-commentary.

SOURCE PASSAGE:
---
{source}
---"""


def sft_recompose_answer_prompt(
    form: str,
    guidance: str,
    title: str,
    source_parts: str,
    length_plan: dict[str, Any],
    requirements: list[str],
    strict_source: bool,
) -> str:
    if strict_source:
        scope = """Apart from short connective wording and the requested organization,
do not add outside background, recommendations, comparisons, criticism, or
future directions. Preserve source sentences wherever they already work."""
    else:
        scope = """The genre may use qualitative general knowledge for broader context,
risk reasoning, recommendations, or comparison with standard practice. Do not
invent paper-specific facts, measurements, budgets, schedules, or results."""
    return f"""Using the source parts from the paper "{title}", write this deliverable:
{form}

{_answer_plan(length_plan, requirements)}

Task-specific guidance: {guidance}
{SFT_VOICE_RULE}

Reuse source wording where it works. The new contribution should primarily be
the genre skeleton: organization, short framing sentences, and transitions.

Hard rules:
- Every statement about this work -- method, contribution, evaluation detail,
  number, and conclusion -- must be supported by the source.
- {scope}
- Do not invent citations. If the genre requires citation positions, use
  descriptive placeholders only when the user-visible request asks for them.

{SFT_CLEANING_RULES}

Output only the finished piece.

SOURCE PARTS:
---
{source_parts}
---"""


def sft_qa_answer_prompt(
    guidance: str,
    angle: str,
    paper_title: str,
    material: str,
    persona: str,
    json_answer: bool,
    task_type: str,
) -> str:
    answer_shape = (
        "a valid JSON value following the schema named in the query; use null or [] for requested fields absent from the material"
        if json_answer
        else "a grounded answer whose claims, numbers, and named entities are supported by the material"
    )
    evidence_contract = ""
    if task_type == "evidence_qa_fulltext":
        evidence_contract = """
For this task, the query must explicitly request the labels `Answerable:
yes|no`, `Evidence:`, and `Answer:`. It must state that Evidence is empty when
the question is unanswerable. The answer must follow that contract exactly.
"""
    return f"""Create one grounded scientific training example using only the paper material below.

Task guidance: {guidance.format(persona=persona)}
Angle for this example: {angle}
Paper title: {paper_title}

MATERIAL:
---
{material}
---

Return one JSON object with exactly these keys:
- "query": a natural, self-contained question, extraction request, or claim to
  verify. It must explicitly disclose every label, JSON key, or unusual output
  structure used by the answer.
- "answer": {answer_shape}.

If the material cannot answer a requested subpart, say so or use the specified
empty value rather than guessing. Match voice to the query: outside questions
receive third-person answers; authorial voice is used only when requested.
Quoted evidence may retain its original voice.
{evidence_contract}

Apply these construction hygiene rules to the answer:
{SFT_CLEANING_RULES}

The clean-up rules are internal hygiene, not requirements to mention in the
user query. Mathematical notation may remain as valid standalone LaTeX.
Escape every LaTeX backslash correctly inside JSON strings.
Return only the JSON object."""


def sft_reverse_request_prompt(
    task_type: str,
    answer: str,
    paper_title: str,
    anchor_label: str,
    material_mode: str,
    material_description: str,
    audience: str,
    deliverable_form: str,
    requirements: list[str],
    query_style: str,
    register: str,
) -> str:
    if material_mode != "none":
        material_rule = (
            "Paper material is attached separately by the data builder. Ask the writer to work from it and describe it accurately. Vary natural grounding phrasing; do not call an excerpt an abstract or full paper."
        )
        facts_rule = ""
    elif query_style == "brief":
        material_rule = "No source material is shown to the writer."
        facts_rule = (
            "Keep the request brief: one to three natural sentences that name a "
            "concrete subject and the requested deliverable, followed only by any "
            "realized format requirements. Do not enumerate all facts used by the "
            "answer; the writer may draw on general knowledge. Never leave an "
            "unresolved phrase such as 'this work', 'the technology', or 'the "
            "approach' without naming what it refers to. Do not mention a paper, "
            "source, or unavailable material."
        )
    else:
        material_rule = "No source material is shown to the writer."
        facts_rule = (
            "Make the request self-contained. State every paper-derived fact needed by the answer -- topic, method names, datasets, numbers, settings, findings, limitations, and other paper-specific details -- directly in the request. Ordinary connective framing need not be enumerated. Never use an unresolved phrase such as 'this work' without naming its subject."
        )
    format_block = "\n".join(f"- {x}" for x in requirements) or "(none)"
    audience_line = audience or "not explicitly specified"
    return f"""Below is the completed ANSWER of one training example. Write the natural USER REQUEST that it answers.

Task type: {task_type}
Paper title used during construction: {paper_title}
Answer source region: {anchor_label}
Material regime: {material_mode} ({material_description})
Intended audience: {audience_line}
Requested deliverable form: {deliverable_form}
Voice/register: {register or 'natural for the request'}

{material_rule}
{facts_rule}

The request must explicitly state every realized format requirement below and
must not invent any additional one:
{format_block}

Other rules:
- Sound like a real person with a concrete need, not an exam item.
- Clearly request the stated deliverable form, including every structural
  device it names.
- If a heading, label, or fixed string is required, copy its name exactly from
  the answer. Do not rename, shorten, or reorder it.
- Match the answer's voice. If the answer speaks as the authors, ask for
  authorial voice; if it speaks in third person, use an outside-reader request.
- Disclose any unusual device used by the answer, such as placeholder citations,
  labeled fields, a fixed template, or JSON keys.
- Do not mention reverse construction, a pre-existing response, or hidden
  instructions.

ANSWER:
---
{answer}
---

Return only valid JSON: {{"query": "..."}}"""


def sft_deliberation_prompt(
    query: str,
    answer: str,
    has_material: bool,
    evidence_excerpt: str,
    entry_angle: str,
) -> str:
    source_rule = (
        "The paper material is attached to the user request. Read its actual claims, evidence, and qualifications directly; do not guess what it might contain."
        if has_material
        else "The request is self-contained. Reason directly from its stated facts and general knowledge without discussing information provenance."
    )
    evidence = ""
    if has_material and evidence_excerpt:
        evidence = f"\nPASSAGES FROM THE ATTACHED MATERIAL:\n---\n{evidence_excerpt}\n---\n"
    return f"""You are the writing assistant that has just received the user request below. Write the internal reasoning and planning you naturally perform before responding.

Begin from this angle: {entry_angle}

Work through the following concerns as one natural flow, not as labeled
sections:
1. Infer the user's purpose, audience, and binding length or format constraints.
2. Reason about the substantive content: key points, connections, priorities,
   tradeoffs, qualifications, and likely sources of confusion. Weigh options
   and refine choices rather than merely listing them.
3. Decide the organization and explain how it satisfies the request.
4. When helpful, sketch a rough structural skeleton while leaving polished
   prose for the final response.

Writing requirements:
- Use first-person, present or forward-looking reasoning. It may be long and
  detailed when the task requires substantial writing.
- Cover every substantive point needed by the answer, and do not promise
  content or checks that will not be delivered.
- Treat every explicit user constraint as binding.
- Discuss only the subject, evidence, tradeoffs, audience, organization, and
  concrete choices. Do not comment on a pre-existing answer or data-generation
  process.
- Do not draft or quote complete final paragraphs, tables, JSON, or exact
  sentences and then announce that they will be copied unchanged.
- {source_rule}

USER REQUEST:
---
{query}
---

The eventual response covers the ideas below. Plan toward these ideas without
mentioning this reference, its delimiters, or any pre-existing response:
---
{answer}
---
{evidence}

Return only valid JSON: {{"think": "..."}}"""


SFT_SEMANTIC_JUDGE_PROMPT = r"""
You are judging one synthetic training sample for a scientific writing
assistant. The answer was built from a real research paper using minimal
copy-editing or source-grounded recomposition; the user request and prospective
reasoning were then constructed to fit the completed artifact. Reuse of the
paper author's wording is an intentional fidelity mechanism.

Judge only defects that make this a poor training example. Check all seven
areas below.

1. Prospective reasoning credibility
- The reasoning must read as planning before the response is written. It must
  not refer to a provided/expected answer, hidden target, private notes, data
  construction, or rules for writing the reasoning itself.
- A rough outline is allowed; polished response paragraphs, JSON, or tables
  drafted for verbatim transfer are not.
- For no-material tasks, it must not claim to inspect a document. When material
  is attached, it must engage with actual content rather than guess at it or
  deny that it exists.
- Planning around constraints visibly stated in the user request is valid.

2. Format and instruction compliance
- Every explicit request must be met under at least one reasonable convention.
  Missing or empty required sections, wrong JSON keys, hidden labels, major
  length misses, and contradictory structures are major defects.
- Trust deterministic diagnostics for counts when they are internally valid.
- A reasoning trace that rationalizes violating a visible requirement is still
  defective.

3. Stand-alone answer cleanliness
- The answer must contain no dangling paper-local references, unavailable
  figures, unresolved citations, layout-only LaTeX, encoding damage, or
  unrequested scaffolding.
- Valid LaTeX math and useful tabular data are allowed. Placeholder citations
  are allowed only when explicitly requested.
- Search the answer, not the raw attached material, for cleanliness defects.

4. Faithfulness according to grounding tier
- strict: every substantive claim, relation, entity, and number must be
  supported by attached material.
- anchored: paper-specific content must match the source. Minimal general
  explanation for audience adaptation is allowed when it is not presented as a
  paper claim.
- open: the response may elaborate with world knowledge, broader context,
  qualitative risks, or recommendations. Flag contradictions with facts stated
  in the request and unsupported paper-specific results or numbers attributed to
  a named work. General knowledge is not a defect by itself.
- Across all tiers, preserve qualifiers and quantifiers; never invent or distort
  a paper's specific evidence.

5. Voice and audience
- Voice must match the request: authorial we/our only when requested; otherwise
  discuss the authors in third person. Avoid jarring mixing.
- A named audience must receive genuine adaptation. A jargon-heavy technical
  exposition is not a lay explanation merely because it defines one term.

6. User-request quality
- The request must be natural, concrete, answerable, and internally consistent.
- It must name the subject when no material is attached and disclose every
  unusual structure used by the answer.
- For query_style=fact_rich, a no-material request must state every
  paper-specific fact needed by the answer. For query_style=brief, a natural
  one-to-three-sentence open-writing prompt is valid without enumerating facts,
  provided it names a concrete subject and contains no unresolved deictic
  reference. Ordinary connective framing never needs to be enumerated.

7. Deliverable fitness
- The answer must genuinely perform the requested genre. Cosmetic headings do
  not transform exposition into a decision memo, reproduction protocol,
  evidence synthesis, review, or result recap.
- Reproduction artifacts require actionable setup, resources or explicit
  missing-resource notes, steps, choices, and validation. Results recaps require
  actual empirical, numerical, simulation, benchmark, measurement, or case-study
  evidence.

Automatic major defects: construction leakage; unrequested answer structure;
an empty mandated section; dangling references or layout LaTeX in prose;
renamed exact headings; unrequested placeholder citations; any grammatical
break when the whole answer is one or two sentences; quantitative distortion;
or a semantic deliverable mismatch.

Keep only a sample with quality at least 9 and no listed problem. Any problem,
including a minor blemish, yields drop. For every automatic-major class, report
whether it occurs and quote an exact contiguous offending substring when found.

METADATA:
task_type={task_type} | family={family} | context_mode={context_mode} |
json_answer={json_answer} | grounding={grounding} |
query_style={query_style} | format_contract_level={format_contract_level}

DETERMINISTIC DIAGNOSTICS:
{diagnostics}

USER REQUEST:
{query}

PROSPECTIVE REASONING:
{think}

ANSWER:
{answer}

ATTACHED MATERIAL:
{material}

GROUNDING REFERENCE FOR NO-MATERIAL TASKS
(not shown during training; use only to verify paper-specific facts):
{grounding_reference}

Return only this JSON schema:
{
  "auto_major_scan": {
    "construction_leak_in_think": {"found": false, "quote": ""},
    "unrequested_structure_in_answer": {"found": false, "quote": ""},
    "empty_mandated_section": {"found": false, "quote": ""},
    "latex_or_dangling_ref_in_prose": {"found": false, "quote": ""},
    "renamed_mandated_section": {"found": false, "quote": ""},
    "unrequested_placeholder_brackets": {"found": false, "quote": ""},
    "short_answer_grammar_break": {"found": false, "quote": ""},
    "quantitative_distortion": {"found": false, "quote": ""},
    "deliverable_mismatch": {"found": false, "quote": ""}
  },
  "verdict": "keep|drop",
  "quality": 1,
  "problems": [
    {"aspect": "think|format|cleanliness|faithfulness|voice|query|deliverable", "severity": "major|minor", "evidence": "..."}
  ],
  "summary": "..."
}
""".strip()


PAW_PAPER_SCORING_PROMPT = r"""
Assess one held-out scientific paper for an academic-writing benchmark. Score
two distinct dimensions from 1 to 10.

1. quality: intrinsic scientific and writing quality. Consider problem
importance, novelty, technical soundness, evidence, organization, clarity,
and extraction cleanliness. A technically difficult or concise paper is not
penalized merely for being difficult or concise.
2. suitability: whether the cleaned text supports demanding, answerable, and
discriminative academic-writing tasks. Look for enough concrete method,
evidence, results, limitations, and explanatory prose. Do not reward potential
task count at the expense of paper quality.

Scores 9-10 are rare. A paper with serious corruption, missing argument, weak
evidence, or mostly unusable formulas/tables cannot receive a high score.

Return only one JSON object with exactly these fields:
{
  "quality": <integer 1-10>,
  "suitability": <integer 1-10>,
  "decision": "keep|borderline|reject",
  "reason": "<2-4 sentences covering both dimensions>"
}

TITLE:
{title}

ABSTRACT:
{abstract}

CLEANED PAPER:
{content}
""".strip()


PAW_GENERATION_PROMPT = r"""
You are creating benchmark tasks for evaluating academic and technical writing.

The benchmark has two major categories.

1. direct_query_no_reference
- The evaluated model receives only a user query.
- Create a realistic open-writing request with a concrete purpose, audience,
  feasible target length, and zero or more explicit format constraints.
- Use the held-out paper only as private topical and factual construction
  evidence. The query must state every scenario-specific fact needed by a good
  answer. It must not mention this paper, an attachment, an excerpt, uploaded
  files, or any unavailable source.
- Do not require real citations unless the query supplies citation material.

2. paper_context_query
- The evaluated model receives paper material plus a query.
- Use context_mode="full_paper" or context_mode="excerpt". For excerpt tasks,
  choose 1-{max_excerpt_blocks} evidence blocks by ID. Do not copy block text
  into the output; the benchmark harness attaches the selected text.
- The query must explicitly require the response to remain grounded in the
  supplied material and avoid unsupported claims.

The [[BLOCK bN | section]] markers and block IDs are internal selection tools.
Never mention a block ID or the word "block" in a user request, rubric, or
checklist. Use real section names or paper-local theorem/equation/table names
when a locator is necessary.

Grounding is the most important rule for paper_context_query tasks. The writer
and judge see only the attached material. For excerpt tasks, inspect only the
selected blocks when deciding what the query, rubric, or checklist may require.
Every named method, variable, result, number, dataset, and content point needed
by the task must occur in that material. Add the evidence block that supplies a
necessary fact or remove the unsupported requirement.

Generate exactly {tasks_per_paper} tasks. The major category and task type of
each task are assigned below. Produce exactly one task per assignment; the
multiset must match even if output order differs.

{task_assignments}

Additional context-mode requirement:
{context_mode_requirement}

PAPER-QUALITY ASSESSMENT USED DURING TASK DESIGN:
{paper_score}

For every task return:
- task_id_slug: lowercase ASCII, unique within this paper.
- major_category and the assigned task_type.
- language: always "en".
- context_mode: "none", "full_paper", or "excerpt".
- excerpt_block_ids: [] for none/full_paper; 1-{max_excerpt_blocks} valid IDs
  for excerpt.
- query: the exact prompt shown to the evaluated model. The harness attaches
  material separately; do not paste the paper into the query.
- expected_output_format and target_length. Any binding requirement they state
  must also appear naturally in the query.
- rubric: {rubric_min_criteria}-{rubric_max_criteria} positively weighted,
  task-specific criteria summing to 1. Each description explains what strong
  (9-10), mediocre (5-6), and weak (1-2) writing looks like. Cover substantive
  fulfillment, organization, and academic style. Paper-context tasks include
  one evidence-faithfulness criterion. Do not reward length or verbosity.
- checklist: {checklist_min_items}-{checklist_max_items} positively weighted,
  independent yes/no checks summing to 1. A checklist item may test only an
  explicit mechanical format/length/structure requirement or objective presence
  of a named element explicitly requested. It must not duplicate subjective
  quality or grounding already scored by the rubric.

Checklist hard rules:
- Do not introduce any requirement absent from the query.
- Do not use qualitative tests such as whether something is clear, adequate,
  deep, coherent, well grounded, or well written.
- Do not count semantic entities such as contributions or weaknesses unless the
  query pins them to an observable surface form such as numbered items.
- Keep each item independently decidable from the response and visible material.

Before returning, self-check every task:
1. Disclosure: every tested content, structure, format, length, and wording
   requirement appears explicitly in the query.
2. Independence: checklist items do not re-test rubric criteria; rubric criteria
   do not substantially duplicate one another.
3. Feasibility: all requirements are mutually consistent and fit the target
   length.
4. Grounding: all paper-specific content appears in the exact visible material.
5. No answer leakage: the query describes the job without supplying its answer.
6. Decidability: two independent graders can give each checklist item a stable
   binary verdict.

Return only one valid JSON object with this exact outer schema:
{
  "source_paper_summary": {
    "field": "...",
    "topic": "...",
    "why_this_paper_is_useful": "..."
  },
  "tasks": [
    {
      "task_id_slug": "...",
      "major_category": "direct_query_no_reference|paper_context_query",
      "task_type": "...",
      "language": "en",
      "context_mode": "none|full_paper|excerpt",
      "excerpt_block_ids": ["b3"],
      "query": "...",
      "expected_output_format": "...",
      "target_length": "...",
      "rubric": [
        {"name": "...", "description": "...", "weight": 0.3}
      ],
      "checklist": [
        {"item": "...", "weight": 0.25}
      ]
    }
  ]
}

SOURCE TITLE:
{title}

ABSTRACT:
{abstract}

CLEANED BODY WITH INTERNAL EVIDENCE MARKERS:
{paper_text}
""".strip()


PAW_TASK_AUDIT_PROMPT = r"""
Audit one generated academic-writing benchmark item. The audit is performed
against the exact final user-visible request and the exact material that the
evaluated model will receive.

Check all of the following:
1. The major category, task type, and context mode match the assignment.
2. A no-reference request is completely self-contained and never relies on an
   unavailable paper or citation source.
3. A context request is answerable from its attached material. Every named
   method, variable, result, number, dataset, and required discussion point in
   the query/rubric/checklist is present in that material.
4. Every length, format, heading, list, table, fixed wording, and required
   content check is explicitly disclosed in the query.
5. Rubric criteria are task-specific, independent, non-overlapping, and
   qualitative. Their weights are positive and sum to 1.
6. Checklist items are objective binary checks, independent of the rubric, and
   test no unstated requirement. Their weights are positive and sum to 1.
7. The complete contract is feasible within the target length and contains no
   contradictory requirements.
8. The query does not leak an answer and the rubric/checklist does not depend on
   private construction evidence unavailable during evaluation.
9. Internal evidence IDs never appear in user-facing fields.

Return only one JSON object:
{
  "verdict": "pass|revise|reject",
  "problems": [
    {"field": "query|material|rubric|checklist|schema", "problem": "...", "repair": "..."}
  ],
  "revised_task": <complete revised task object or null>
}

TASK:
{task_json}

FINAL MATERIAL:
{material}
""".strip()


PAW_CHECK_COMPILER_PROMPT = r"""
You are given one writing task and its grading checklist. For each checklist
item, decide how it can be graded.

- Use mode="code" only when a short pure-Python function can decide the item
  with complete certainty for any possible response, without understanding its
  meaning. Safe cases include exact word/character/line counts, Markdown list
  counts, exact headings, literal phrases, fixed endings, and unambiguous
  formatting patterns.
- Use mode="llm" whenever the item needs semantic understanding: correctness,
  faithfulness, tone, explanation, coverage, or counting content categories not
  pinned to a literal surface form. When uncertain, use "llm".

A code checker must have exactly this signature:

def check(answer: str, material: str) -> bool:
    ...

It must be pure and deterministic. It may use Python builtins and the already
available `re` module. It must not import anything or access files, network,
processes, attributes, globals, or dynamic evaluation.

TASK QUERY:
{query}

CHECKLIST ITEMS:
{checklist_block}

Return only one JSON object. Include each index exactly once:
{
  "items": [
    {"index": 0, "mode": "code", "code": "def check(answer, material):\n    ...", "reason": "..."},
    {"index": 1, "mode": "llm", "code": null, "reason": "..."}
  ]
}
""".strip()


PAW_JUDGE_PROMPT = r"""
You are grading one response to an academic-writing task.

1. For each rubric criterion, assign an integer score from 1 to 10 according to
   its task-specific description. Judge substance and writing quality; do not
   reward verbosity.
2. For each checklist item shown below, return true or false. Use only the
   response and provided material, never outside knowledge. Some mechanical
   items may be checked deterministically and omitted from this prompt; grade
   only listed items.

{material_block}

USER REQUEST:
{query}

RESPONSE:
{answer}

RUBRIC CRITERIA:
{rubric_block}

CHECKLIST ITEMS:
{checklist_block}

Return only one valid JSON object and include every supplied rubric name and
checklist index:
{
  "rubric": [{"name": "<criterion name>", "score": <integer 1-10>}],
  "checklist": [{"index": <integer>, "pass": <true|false>}]
}
""".strip()


# ==================== Public benchmark judges ====================
#
# WritingBench, HelloBench, LongBench-Write, and Qasper are scored with each
# benchmark's own published prompt, kept verbatim, and the judge model named in
# the paper.

# X-PLUG/WritingBench prompt.py (Apache-2.0).
WRITINGBENCH_JUDGE_SYSTEM = """
You are an expert evaluator with extensive experience in evaluating response of given query.
""".strip()

WRITINGBENCH_JUDGE_PROMPT = """
Evaluate the Response based on the Query and Criteria provided following the Scoring Rules.

** Scoring Rules **

"1-2": "Low score description: Critical deficiencies and major issues that prevent adequate functionality.",
"3-4": "Below average score description: Lacking with noticeable shortcomings that impact overall effectiveness and require improvement.",
"5-6": "Average score description: Adequate but not exemplary, Baseline performance that meets essential requirements. Most models may achieve this score.",
"7-8": "Above average score description: Strong performance characterized by competent execution, though minor refinements are needed to achieve excellence.",
"9-10": "High score description: Exceptional performance with all aspects optimally addressed, demonstrating superior effectiveness and quality without any flaws."

-Provide reasons for each score by indicating specific strengths or deficiencies within the Response. Reference exact text passages to justify the score, ensuring that each reason is concrete and aligns with the criteria requirements while highlighting key gaps from the ideal answer.

-Be very STRICT and do not be misled by format or length; ensure that the Response is thoroughly evaluated beyond superficial appearances.

-Carefully discern whether the content of the Response is an illusion, appearing substantial but actually entirely fabricated.

-Sometimes the model may only provide an introduction or an overview without truly completing the query, which should be considered a failed response. Carefully discern this.

-Scoring Range: Assign an integer score between 1 to 10

** Output format ** 
(Remove symbols that interfere with JSON parsing, don't use " inside reason)
Return the results in the following JSON format, Only output the following JSON format and nothing else:
```json
{{
    "score": an integer score between 1 to 10,
    "reason": "Specific and detailed justification for the score using text elements."
}}

** Criteria **
```{criteria}```

** Query **
```{query}```

** Response **
```{response}```

Provide your evaluation based on the criteria restated below:

```{criteria}```

** Output format ** 
(Remove symbols that interfere with JSON parsing, don't use " inside reason)
Return the results in the following JSON format, Only output the following JSON format and nothing else:
```json
{{
    "score": an integer score between 1 to 10,
    "reason": "Specific and detailed justification for the score using text elements."
}}
```
""".strip()


# Quehry/HelloBench llm_judge.py (MIT).
HELLOBENCH_JUDGE_SYSTEM = """You are a helpful evaluator. Your task is to evaluate the checklists of the responses given by the Large Language Models (LLMs) based on user instructions. These checklists consist of yes or no questions."""
HELLOBENCH_JUDGE_PROMPT = """Your core task is to evaluate the checklists based on the user's instruction and LLM's response, with each checklist item being a yes or no question indicating a specific aspect that the LLM's response should meet. You need to judge the checklist item based on the instruction and response. The evaluation results are scored from 0 to 1, with 5 scores in total, which are:

0: The response fails to meet the checklist requirements, demonstrating substantial need for improvement across multiple areas.
0.25: The response partially meets some checklist requirements, but significant elements remain unaddressed.
0.5: The response meets several checklist requirements, yet the overall evaluation appears ambiguous or unclear.
0.75: The response aligns with most checklist requirements, though there are still minor areas that could be refined or enhanced.
1: The response fully satisfies all checklist requirements, with no identifiable issues or areas for improvement. It means this response is already perfect; you can't find any significant flaws in it.

Here is the instruction:
{{\"instruction\": {instruction}}}

Here is the response given by LLM:
{{\"response\": {response}}}

Since the response may be rather long, I am specifically reminding you here that the response has ended.

Here are checklists of this instruction:
{{\"checklists\": {checklists}}}

To further remind you, I will repeat my requirements:

Your core task is to evaluate the checklists based on the user's instruction and LLM's response, with each checklist item being a yes or no question indicating a specific aspect that the LLM's response should meet. You need to judge the checklist item based on the instruction and response. The evaluation results are scored from 0 to 1, with 5 scores in total, which are:

0: The response fails to meet the checklist requirements, demonstrating substantial need for improvement across multiple areas.
0.25: The response partially meets some checklist requirements, but significant elements remain unaddressed.
0.5: The response meets several checklist requirements, yet the overall evaluation appears ambiguous or unclear.
0.75: The response aligns with most checklist requirements, though there are still minor areas that could be refined or enhanced.
1: The response fully satisfies all checklist requirements, with no identifiable issues or areas for improvement. It means this response is already perfect; you can't find any significant flaws in it.

Always provide the reason for your evaluation results. You should be strict but fair in your evaluation. A score of 1 means that the response perfectly meets all the checklist requirements and you think there are really no room for improvements. When giving a score of 1, you need to carefully consider whether this checklist has been perfectly satisfied.

Evaluate all the checklists and return the evaluation results of the checklists. Output a Python List consisting of the Python Dictionary formatted as follows:
[{{\"checklist_id\": \"the id of the checklist\", \"reason\": \"The reason for your evaluation results\", \"evaluation_score\": \"Your evaluation score for this checklist\"}},{{\"checklist_id\": \"the id of the checklist\", \"reason\": \"The reason for your evaluation results\", \"evaluation_score\": \"Your evaluation score for this checklist\"}}]

There are total {num_checklist} checklists that you need to evaluate. The length of the output list is equal to the number of checklists and you should give an evaluation score for each checklist. You should be strict to the evaluation to further compare the responses from different models. Your response must be a valid Python List and should contain nothing else, as it will be directly executed in Python."""


# THUDM/LongWriter evaluation/judge.txt (Apache-2.0).
LONGBENCH_WRITE_JUDGE_PROMPT = """You are an expert in evaluating text quality. Please evaluate the quality of an AI assistant's response to a user's writing request. Be as strict as possible.

You need to evaluate across the following six dimensions, with scores ranging from 1 to 5. The scoring criteria from 5 to 1 for each dimension are as follows:

1. Relevance: From content highly relevant and fully applicable to the user's request to completely irrelevant or inapplicable.

2. Accuracy: From content completely accurate with no factual errors or misleading information to content with numerous errors and highly misleading.

3. Coherence: From clear structure with smooth logical connections to disorganized structure with no coherence.

4. Clarity: From clear language, rich in detail, and easy to understand to confusing expression with minimal details.

5. Breadth and Depth: From both broad and deep content with a lot of information to seriously lacking breadth and depth with minimal information.

6. Reading Experience: From excellent reading experience, engaging and easy to understand content to very poor reading experience, boring and hard to understand content.

Please evaluate the quality of the following response to a user's request according to the above requirements.

<User Request>

$INST$

</User Request>

<Response>

$RESPONSE$

</Response>

Please evaluate the quality of the response. You must first provide a brief analysis of its quality, then give a comprehensive analysis with scores for each dimension. The output must strictly follow the JSON format: {"Analysis": ..., "Relevance": ..., "Accuracy": ..., "Coherence": ..., "Clarity": ..., "Breadth and Depth": ..., "Reading Experience": ...}. You do not need to consider whether the response meets the user's length requirements in your evaluation. Ensure that only one integer between 1 and 5 is output for each dimension score."""


# THUDM/LongBench config/dataset2prompt.json, qasper entry (MIT).
QASPER_PROMPT = 'You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write "unanswerable". If the question is a yes/no question, answer "yes", "no", or "unanswerable". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write "unanswerable". If the question is a yes/no question, answer "yes", "no", or "unanswerable". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:'


# QASA supplies the evidence passages annotated for each question.
QASA_PROMPT = """Answer the question about the scientific paper below. Base the answer on the
evidence passages, which are the parts of the paper that contain the answer.

Paper title: {title}

The question was raised while reading this sentence:
{trigger_sentence}

Evidence passages:
{evidence}

Question: {question}

Answer:"""


def render(template: str, **values: Any) -> str:
    """Replace named slots while leaving literal JSON braces untouched."""

    rendered = template
    for key, value in values.items():
        replacement = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        rendered = rendered.replace("{" + key + "}", replacement)
    unresolved = [key for key in values if "{" + key + "}" in rendered]
    if unresolved:
        raise ValueError(f"Prompt slots were not replaced: {sorted(unresolved)}")
    return rendered
