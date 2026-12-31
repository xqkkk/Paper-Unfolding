"""Complete catalog for the 29 SFT construction tasks reported in the paper."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskSpec:
    family: str
    relation: str
    anchor: str | None
    material_spec: str
    guidance: str
    variants: tuple[str, ...]
    weight: float
    base_deliverable: str
    section_hints: tuple[str, ...] = ()
    length_bands: tuple[tuple[int, int], tuple[int, int]] = ((180, 350), (450, 750))
    extended_length_band: tuple[int, int] | None = None
    needs_experiment: bool = False
    json_answer: bool = False
    strict_source: bool = False
    length_ratio_exempt: bool = False
    length_ratio_exempt_variants: tuple[str, ...] = ()

    @property
    def deliverable(self) -> str:
        return self.base_deliverable

    @property
    def context_modes(self) -> tuple[str, ...]:
        if self.material_spec == "none":
            return ("none",)
        if self.material_spec == "full_paper":
            return ("full_paper",)
        if self.material_spec.startswith("excerpt:"):
            return ("excerpt",)
        raise ValueError(f"Unsupported material specification: {self.material_spec}")


def task(
    family: str,
    relation: str,
    anchor: str | None,
    material: str,
    guidance: str,
    variants: tuple[str, ...],
    weight: float,
    deliverable: str,
    hints: tuple[str, ...] = (),
    bands: tuple[tuple[int, int], tuple[int, int]] = ((180, 350), (450, 750)),
    extended: tuple[int, int] | None = None,
    **flags: object,
) -> TaskSpec:
    return TaskSpec(
        family=family,
        relation=relation,
        anchor=anchor,
        material_spec=material,
        guidance=guidance,
        variants=variants,
        weight=weight,
        base_deliverable=deliverable,
        section_hints=hints,
        length_bands=bands,
        extended_length_band=extended,
        **flags,
    )


# Preserve catalog order. The planner shuffles eligible tasks before drawing
# weighted samples, so alphabetizing this mapping would change the draws.
TASKS: dict[str, TaskSpec] = {
    "abstract_condense": task(
        "A", "compress", "abstract", "full_paper",
        "Condense the paper's own abstract passage. Preserve every number and named entity exactly; change only shape and framing. Do not add findings the source does not state.",
        (
            "a two-sentence takeaway (problem in one sentence, result in the other)",
            "a Question / Approach / Finding three-line digest",
            "a 40-60 word micro-abstract for a conference app",
            "a spoken one-paragraph elevator summary for {audience}",
            "an at-a-glance card: one headline line plus two supporting lines",
            "a structured abstract with labeled Background / Method / Results / Significance",
        ),
        2.582480, "a concise summary of the paper",
        ("abstract", "introduction", "result", "conclusion"),
        ((60, 140), (180, 300)),
    ),
    "contribution_digest": task(
        "A", "compress", "abstract_intro", "full_paper",
        "Distill the paper's stated contributions into a compact ranked form. Every item must trace to a source claim; keep numbers exact and do not invent contributions.",
        (
            "a numbered list of the main claims, strongest first",
            "a Problem / Idea / Evidence three-line card",
            "a 'so what' paragraph for {audience} spelling out why the contributions matter",
            "a slide-title outline: 5-7 punchy section titles that tell the story",
            "a single-tweet summary under 280 characters",
            "a one-sentence TL;DR followed by 3-6 contribution bullet points",
        ),
        2.558814, "a digest of the paper's main contributions",
        ("abstract", "introduction", "contribution", "conclusion"),
        ((120, 260), (280, 480)),
    ),
    "motivation_recast": task(
        "A", "transform", "intro", "excerpt:intro",
        "Recast the paper's motivation for a new audience or channel. Keep the actual problem, stakes, and claims; change tone and framing, not facts.",
        (
            "an opening hook paragraph for a talk to {audience}",
            "a 'why should you care' explainer for {audience}",
            "a sharpened problem-statement paragraph covering only the gap and why it matters",
            "a blog-post lede for {audience}, engaging but faithful",
            "a rewritten introduction/motivation aimed at {audience}",
        ),
        2.715639, "a recast explanation of the paper's motivation",
        ("introduction", "motivation", "background"),
        ((300, 550), (750, 1100)), (1200, 1800),
    ),
    "method_walkthrough": task(
        "A", "transform", "method", "excerpt:method",
        "Turn the method passage into a walkthrough for {audience}. Define introduced symbols and operations in source order; add no steps or claims.",
        (
            "a numbered step-by-step recipe of the procedure",
            "an FAQ of 3-5 question-answer pairs about how the method works",
            "an analogy-driven explanation for {audience}, followed by a precise recap",
            "a common-pitfalls note explaining the fiddly points and why they matter",
            "a symbols-and-definitions glossary followed by a narrative of the flow",
            "an explanation of the method for {audience}: define symbols, walk through steps, and explain each design choice",
        ),
        3.033170, "a walkthrough of the paper's method",
        ("method", "approach", "model", "algorithm"),
        ((550, 850), (900, 1300)), (1500, 2200),
    ),
    "results_recap": task(
        "A", "compress", "experiment", "excerpt:experiment",
        "Recap the experimental evidence. Report only source numbers and state what was compared and by how much; invent no metrics.",
        (
            "a results brief for {audience}: what was compared, what won, and by how much",
            "a headline sentence plus three supporting numbers",
            "a bottom-line paragraph answering whether the method works, grounded in the numbers",
            "a compact comparison list pairing the method with each baseline and delta",
            "a concise summary of the experimental setup and main quantitative results",
        ),
        2.739085, "a recap of the paper's experimental results",
        ("result", "experiment", "evaluation"), ((350, 550), (600, 850)),
        needs_experiment=True,
        length_ratio_exempt_variants=("a headline sentence plus three supporting numbers",),
    ),
    "limitations_note": task(
        "A", "compress", "limitation", "excerpt:limitation",
        "Surface caveats that the material states or directly implies. Stay evidence-bounded and frame them constructively; invent no weaknesses.",
        (
            "an honest 'what this does NOT show' note",
            "a reviewer-style caveats list, most consequential first",
            "a 'when not to rely on this' advisory for {audience}",
            "three open questions the work leaves unanswered",
            "a standalone Limitations and Future Work section",
        ),
        2.500000, "an evidence-bounded account of the paper's limitations",
        ("limitation", "discussion", "conclusion"), ((250, 450), (500, 750)),
    ),
    "layperson_explainer": task(
        "A", "transform", "paper_summary", "full_paper",
        "Explain the work to non-specialists. Explain or avoid jargon, remain accurate, and do not exceed the source claims.",
        (
            "a news-style paragraph a journalist could publish",
            "an ELI5 explanation avoiding all jargon",
            "a why-it-matters-in-everyday-life explanation for {audience}",
            "an 80-word museum-placard blurb",
            "an accurate plain-language summary for non-specialists, explaining or avoiding jargon",
        ),
        2.926550, "a plain-language explanation of the paper",
        ("introduction", "method", "result", "conclusion"), ((450, 700), (800, 1100)),
    ),
    "repro_checklist": task(
        "A", "transform", "method_experiment", "excerpt:method_experiment",
        "Convert method and experiment material into an actionable artifact. Include only stated setup, resources, parameters, and validation; flag omissions instead of guessing.",
        (
            "a staged engineering checklist to reproduce the work",
            "a prerequisites list explaining what is needed before starting",
            "an implementation note flagging fiddly or under-specified steps",
            "a hyperparameter and configuration rundown in prose",
            "an implementation-oriented reproducibility report covering setup, resources, parameters, and validation",
        ),
        3.545338, "a practitioner-oriented account of how to reproduce the work",
        ("method", "experiment", "implementation", "data"), ((650, 950), (1000, 1400)),
        needs_experiment=True,
    ),
    "abstract_condense_closedbook": task(
        "A", "generate", "abstract", "none",
        "The request contains all facts. Produce the requested short form from those facts and add no new specifics.",
        (
            "a two-sentence takeaway",
            "a Question / Approach / Finding digest",
            "a 50-word micro-abstract",
            "a structured academic abstract",
        ),
        2.500000, "a concise academic summary",
        ("abstract", "introduction", "result", "conclusion"), ((140, 240), (240, 360)),
    ),
    "results_reading_closedbook": task(
        "A", "generate", "discussion", "none",
        "Interpret the results supplied in the request, including mechanisms, tradeoffs, and threats to validity, without introducing new results.",
        (
            "a short interpretation section explaining what the given results mean and why",
            "a what-these-numbers-imply explainer for {audience}",
            "a mechanisms-and-caveats reading of the given outcomes",
            "a Discussion section interpreting mechanisms, tradeoffs, and threats to validity",
        ),
        2.622373, "an interpretation of the supplied results",
        ("result", "experiment", "discussion"), ((450, 700), (700, 1000)),
    ),
    "limitations_note_longform": task(
        "A", "compress", "limitations_full", "full_paper",
        "Read the full paper and surface its caveats without inventing weaknesses.",
        (
            "an honest assessment of what the work does not establish",
            "a reviewer-style caveats list grounded in the full paper, most consequential first",
            "three open questions, each tied to source evidence",
            "a standalone Limitations and Future Work section grounded in the whole paper",
        ),
        2.799433, "a full-paper assessment of limitations and open questions",
        ("limitation", "discussion", "conclusion"), ((650, 900), (900, 1250)), (1300, 1900),
    ),
    "results_recap_longform": task(
        "A", "compress", "results_full", "full_paper",
        "Read the full paper and synthesize its experimental evidence using only numbers it reports.",
        (
            "a full results brief for {audience}: comparisons, winners, and margins",
            "a headline plus the three most important supporting numbers",
            "a does-it-work-and-where-does-it-fail narrative grounded in the paper",
            "a full-paper summary of experimental setup and main quantitative results",
        ),
        3.018750, "a full-paper synthesis of the experimental evidence",
        ("result", "experiment", "evaluation", "discussion"), ((650, 950), (950, 1300)), (1400, 2200),
        needs_experiment=True,
    ),
    "repro_checklist_longform": task(
        "A", "transform", "repro_full", "full_paper",
        "Produce a full-paper reproduction artifact using stated information only and flagging under-specified parts.",
        (
            "a staged engineering checklist to reproduce the work",
            "a prerequisites-and-pitfalls note for an implementation team",
            "a configuration rundown with validation checks for each stage",
            "an implementation-oriented full-paper reproducibility report",
        ),
        3.504884, "a full-paper reproducibility guide",
        ("method", "experiment", "implementation", "data"), ((950, 1350), (1350, 1800)), (1800, 2600),
        needs_experiment=True,
    ),
    "evidence_qa": task(
        "B", "qa", None, "excerpt:any",
        "Create one specific question a {persona} would ask that is answerable only from the material. Explicitly mark an unanswerable subpart instead of guessing.",
        (
            "a why question about a design choice or finding",
            "a how question about a mechanism or procedure",
            "a what-exactly question about a setting, definition, or condition",
            "a quantitative question asking for a stated number or margin",
            "a comparison with a named baseline or alternative",
            "a scope or applicability question",
        ),
        1.034576, "a focused evidence-grounded answer",
        ("method", "result", "discussion"),
    ),
    "field_extraction": task(
        "B", "qa", None, "excerpt:method_experiment",
        "Ask for the fields named by the sampled angle and answer as one valid JSON object. Use null or [] for absent fields and never guess.",
        (
            "extract methods or components and what each does",
            "extract datasets and their stated sizes, splits, or domains",
            "extract metrics and each reported method score",
            "extract baselines and numerical comparisons",
            "extract stated training and implementation configuration",
            "extract ablations and the measured cost of removing each component",
        ),
        1.022942, "a structured extraction of requested scientific fields",
        ("method", "experiment", "result"), json_answer=True,
    ),
    "claim_check": task(
        "B", "qa", None, "excerpt:any",
        "Write one supported, contradicted, or uncheckable claim, then return a Verdict line and a justification quoting decisive evidence.",
        (
            "a claim about a headline result or margin",
            "a claim about a design decision",
            "a superiority claim over a baseline",
            "a generalization claim beyond the tested setting",
            "an ablation claim about the most important component",
            "a claim about the motivation or research gap",
        ),
        1.000000, "a supported, contradicted, or insufficient-evidence claim assessment",
        ("result", "method", "discussion"),
    ),
    "followup_research_plan": task(
        "C", "recompose", "proposal_full", "none",
        "Recompose contributions, method, and evaluation into a future study. Describe existing work in third person and proposed work in future tense; keep schedules qualitative.",
        (
            "a follow-up research plan covering foundations, open questions, and proposed experiments",
            "a project pitch for a review panel: problem, prior approach, next work, and risks",
            "an experiment plan for a follow-up study: hypotheses, setup, and success criteria",
            "a research proposal framework: aims, approach, work plan, evaluation, and risks",
        ),
        3.851937, "a forward-looking research plan grounded in the described work",
        ("limitation", "discussion", "conclusion", "result"), ((1000, 1400), (1450, 1900)),
    ),
    "decision_memo": task(
        "C", "recompose", "decision_full", "none",
        "Recompose the technique and evidence into decision support for {audience}. Source facts only; qualitative memo framing and recommendation may be new.",
        (
            "an engineering decision memo: context, technique, evidence, and recommendation",
            "a build-vs-adopt memo for {audience}",
            "a tech-radar entry covering the method, maturity evidence, and appropriate use",
            "a technical report for {audience}: context, approach, evidence, and recommendation",
        ),
        3.559644, "a decision-support memo about the described technique",
        ("method", "result", "limitation"), ((900, 1300), (1350, 1800)),
    ),
    "reading_map": task(
        "C", "recompose", "reading_full", "none",
        "Recompose the paper's field framing into a reading map. Use descriptive citation placeholders rather than real or invented references.",
        (
            "an annotated reading map of themes, directions, and open ends",
            "a related-work paragraph skeleton with placeholder citations",
            "a guide for {audience} with a suggested reading order and placeholders",
            "a survey outline with descriptive citation placeholders",
        ),
        3.066017, "a navigational reading map of the research area",
        ("introduction", "method", "result", "discussion"), ((1000, 1400), (1450, 1900)),
    ),
    "adoption_brief": task(
        "C", "recompose", "adoption_full", "none",
        "Recompose motivation, capabilities, and stated impact for a non-academic reader. Paper-specific facts come from the source; adoption framing stays qualitative.",
        (
            "an adoption brief for {audience}: capability, maturity, and what to watch",
            "a risk-and-opportunity register covering what is enabled, what could fail, and what is unproven",
            "a one-page briefing for non-technical decision makers",
            "an analysis for policymakers: capability, importance, risks, and recommendations",
        ),
        3.505338, "an adoption brief about the described technology",
        ("method", "result", "limitation"), ((850, 1200), (1250, 1650)),
    ),
    "one_sentence_tldr": task(
        "A", "compress", "abstract", "full_paper",
        "Compress the paper into one sentence naming the core contribution in roughly 15-25 words. No second sentence and no list.",
        (
            "a single roughly 20-word TL;DR sentence of the paper's core contribution",
            "a one-sentence plain-English takeaway a colleague could repeat",
            "one sentence stating what the paper proposes or shows and its main result",
        ),
        2.299596, "a very concise statement of the paper's core contribution",
        ("abstract", "introduction", "conclusion"), ((15, 30), (20, 40)),
        length_ratio_exempt=True,
    ),
    "related_work_paragraph": task(
        "A", "transform", "related", "excerpt:related",
        "Rewrite the paper's related-work material into coherent survey prose. Preserve its comparisons and groupings; use descriptive placeholders rather than invented references.",
        (
            "a flowing related-work paragraph grouping approaches by theme with placeholder citations",
            "a short narrative of how the line of work evolved with placeholder citations",
            "a related-work synthesis contrasting the described directions",
        ),
        2.120000, "a related-work synthesis based on the supplied material",
        ("related", "background", "literature"), ((300, 500), (500, 750)),
    ),
    "evidence_qa_fulltext": task(
        "B", "qa", None, "full_paper",
        "Write one reviewer-style question, sometimes unanswerable. Return Answerable: yes|no, verbatim Evidence, and a concise Answer; use no outside facts.",
        (
            "a motivation or why question",
            "a method or how question about one component",
            "an experimental-setup question",
            "a quantitative-results question",
            "a comparison-to-prior-work question",
            "a reproducibility-details question",
            "a limitations or threats-to-validity question",
        ),
        1.000000, "a question answered from the complete paper",
        ("introduction", "method", "result", "conclusion"),
    ),
    "entity_relation_extraction": task(
        "B", "qa", None, "excerpt:any",
        "Ask for explicit scientific entity types or relations and answer as one JSON object keyed by type. Copy surface strings verbatim and use [] when absent.",
        (
            "entities of types Method, Model, and Technique",
            "entities of types Dataset, Task, and Metric",
            "entities of types Material, Tool, and Resource when applicable",
            "relations such as method evaluated-on dataset and method outperforms baseline",
            "relations such as model uses component and approach proposes contribution",
            "a mixed type set drawn from Method, Dataset, Task, Metric, Model, and Baseline",
        ),
        1.019670, "a structured scientific entity-relation extraction",
        ("method", "result", "experiment"), json_answer=True,
    ),
    "cross_section_evidence_qa": task(
        "B", "qa", None, "full_paper",
        "Create one question requiring facts from at least two sections. Select and minimally clean source statements, preserving numbers and qualifications without new interpretation.",
        (
            "connect the problem to the method and its evidence",
            "connect a design choice to the experiment supporting it",
            "connect a contribution claim to evidence and scope",
            "reconstruct setup-to-result details across sections",
            "explain how later discussion qualifies an earlier result",
        ),
        1.000000, "an answer synthesized from several sections",
        ("introduction", "method", "result", "discussion"),
    ),
    "full_paper_structured_extraction": task(
        "B", "qa", None, "full_paper",
        "Create a realistic structured-extraction request with the exact keys named by the sampled angle. Copy or minimally clean values; use null or [] rather than inference.",
        (
            "extract contribution_claims and supporting_evidence",
            "extract datasets, evaluation_metrics, compared_methods, and reported_results",
            "extract method_components, component_roles, inputs, and outputs",
            "extract assumptions, tested_scope, stated_limitations, and future_directions",
            "extract experimental_settings, baselines, ablations, and main_findings",
        ),
        1.000000, "a structured record covering the complete paper",
        ("introduction", "method", "result", "conclusion"), json_answer=True,
    ),
    "claim_evidence_set_extraction": task(
        "B", "qa", None, "excerpt:wide",
        "Ask for several explicit claim-evidence pairs. Return one JSON object with items, each containing exactly claim and evidence_text copied or minimally cleaned from the source.",
        (
            "contribution claims and supporting evidence sentences",
            "quantitative result claims and reported measurements",
            "method-design claims and stated rationale",
            "scope or limitation claims and source sentences establishing their boundary",
        ),
        1.000000, "claims paired with their supporting evidence",
        ("result", "method", "discussion"), json_answer=True,
    ),
    "paper_outline_reconstruction": task(
        "C", "recompose", "outline_full", "full_paper",
        "Recompose the paper into a detailed publication-ready outline. Preserve actual argument order, technical content, and evidence; invent no sections or claims.",
        (
            "a detailed outline with each section's purpose and required evidence",
            "a hierarchical manuscript blueprint preserving problem-to-method-to-results logic",
            "an editor-facing structural outline highlighting claim and evidence flow",
            "a working outline for {audience} with concise source-derived notes",
        ),
        2.444648, "a detailed outline of the paper's argument and evidence",
        ("introduction", "method", "result", "discussion", "conclusion"),
        ((800, 1200), (1300, 1900)), (1700, 2400), strict_source=True,
    ),
    "conclusion_section_edit": task(
        "A", "transform", "conclusion", "full_paper",
        "Use the existing conclusion as the answer source. Preserve wording, argument order, numbers, qualifications, limitations, and future directions; do not synthesize a new conclusion.",
        (
            "a clean standalone conclusion preserving the source argument and wording",
            "an editor-ready conclusion retaining every stated finding, limitation, and future direction",
            "a concise journal conclusion preserving original qualifications and order",
            "a lightly adapted conclusion for {audience}, changing only inaccessible wording",
        ),
        2.000000, "a standalone edited conclusion based on the source section",
        ("conclusion", "discussion", "result"), ((350, 650), (650, 1000)),
    ),
}

if len(TASKS) != 29:
    raise RuntimeError(f"Expected 29 task types, found {len(TASKS)}")
if {spec.family for spec in TASKS.values()} != {"A", "B", "C"}:
    raise RuntimeError("Task families are incomplete")
