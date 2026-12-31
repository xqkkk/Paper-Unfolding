"""Recover, clean, filter, deduplicate, and decontaminate arXiv papers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from common import DATA_ROOT, RESULTS_ROOT, normalize_for_matching, read_jsonl, run_logged, token_ngrams

# ==================== Configuration ====================

INPUT_JSONL = DATA_ROOT / "arxiv_source.jsonl"
QASPER_PAPERS_JSONL = DATA_ROOT / "decontamination/qasper_source_papers.jsonl"
QASA_PAPERS_JSONL = DATA_ROOT / "decontamination/qasa_source_papers.jsonl"
OTHER_BENCHMARK_QUESTIONS_JSONL = DATA_ROOT / "decontamination/other_questions.jsonl"
SOURCE_POLICY = os.environ.get("SOURCE_POLICY", "sft")  # "cpt", "sft", or "paw"
OUTPUT_JSONL = RESULTS_ROOT / f"papers.{SOURCE_POLICY}.jsonl"
REJECTED_JSONL = RESULTS_ROOT / f"papers.{SOURCE_POLICY}.rejected.jsonl"
TOKEN_NGRAM_SIZE = 13
TOKEN_NGRAM_CONTAINMENT = 0.80
SOURCE_TITLE_PREFIX_SIZE = 5
SOURCE_WINDOWS = {
    "cpt": ((2006, 1), (2026, 1)),
    "sft": ((2006, 1), (2026, 1)),
    "paw": ((2026, 2), (2026, 6)),
}


SECTION_RE = re.compile(
    r"\\(?P<level>section|subsection|subsubsection)\*?\s*\{(?P<title>[^{}]*)\}",
    flags=re.IGNORECASE,
)
STOP_SECTION_RE = re.compile(
    r"^(references|bibliography|acknowledg(?:e)?ments?|funding|appendix|appendices)\b",
    flags=re.IGNORECASE,
)
TAIL_COMMAND_RE = re.compile(
    r"\\appendix\b|\\begin\s*\{(?:thebibliography|references|thereferences|"
    r"acknowledg(?:e)?ments?)\}|\\(?:bibliography|printbibliography|acknowledg(?:e)?ments?)\b",
    flags=re.IGNORECASE,
)
FIGURE_ENV_RE = re.compile(
    r"\\begin\s*\{(?:figure\*?|wrapfigure|subfigure|picture)\}.*?"
    r"\\end\s*\{(?:figure\*?|wrapfigure|subfigure|picture)\}",
    flags=re.IGNORECASE | re.DOTALL,
)
CITATION_RE = re.compile(
    r"\\(?:cite|citep|citet|citealp|citeauthor|citeyear|nocite)\*?"
    r"(?:\s*\[[^\]]*\]){0,2}\s*\{[^{}]*\}",
    flags=re.IGNORECASE,
)
NUMERIC_CITATION_RE = re.compile(r"(?<!\w)\[(?:\d+(?:\s*[-,]\s*\d+)*)\]")
REFERENCE_RE = re.compile(r"\\(?:eqref|ref|pageref|autoref)\*?\s*\{[^{}]*\}")
LABEL_RE = re.compile(r"\\label\s*\{[^{}]*\}")
IMAGE_RE = re.compile(r"\\(?:includegraphics|graphicspath)\*?(?:\[[^\]]*\])?\s*\{[^{}]*\}")
LAYOUT_COMMAND_RE = re.compile(
    r"\\(?:vspace|hspace|smallskip|medskip|bigskip|noindent|newpage|clearpage|pagebreak|"
    r"linebreak|centering|raggedright|raggedleft|maketitle|tableofcontents|thispagestyle|"
    r"pagestyle|bibliographystyle|bibliography|vfill|eject|hfill|hline|toprule|midrule|"
    r"bottomrule|small|footnotesize|scriptsize|tiny|large|huge|bfseries|itshape|rmfamily|"
    r"bf|it|rm)(?![A-Za-z@])\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})?",
    flags=re.IGNORECASE,
)
RESIDUAL_UNSAFE_RE = re.compile(
    r"\\(?:includegraphics|graphicspath|cite|citep|citet|bibitem|bibliography)\b|"
    r"\\begin\s*\{(?:figure|thebibliography|acknowledg(?:e)?ments?)\}",
    flags=re.IGNORECASE,
)
TEXT_WRAPPER_RE = re.compile(
    r"\\(?:textbf|textit|texttt|textrm|textsf|textsc|emph|underline|mbox)\s*\{([^{}]*)\}",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class FilterPolicy:
    min_chars: int
    max_chars: int
    min_words: int
    min_sections: int
    strict_surface_checks: bool


POLICIES = {
    "cpt": FilterPolicy(4_000, 260_000, 500, 3, False),
    "sft": FilterPolicy(8_000, 180_000, 1_000, 3, True),
}


class SourceRecoveryError(ValueError):
    pass


def strip_comments(text: str) -> str:
    lines = []
    for line in text.splitlines():
        match = re.search(r"(?<!\\)%", line)
        lines.append(line[: match.start()] if match else line)
    return "\n".join(lines)


def choose_main_file(files: dict[str, str]) -> str:
    candidates: list[tuple[int, str]] = []
    for name, text in files.items():
        if not name.lower().endswith(".tex"):
            continue
        score = 0
        score += 8 if re.search(r"\\documentclass\b", text) else 0
        score += 5 if re.search(r"\\begin\s*\{document\}", text) else 0
        score += 2 if re.search(r"\\title\s*\{", text) else 0
        score += len(SECTION_RE.findall(text))
        candidates.append((score, name))
    if not candidates:
        raise SourceRecoveryError("archive contains no TeX source")
    candidates.sort(key=lambda item: (-item[0], len(item[1]), item[1]))
    if candidates[0][0] < 5:
        raise SourceRecoveryError("no unambiguous primary TeX file")
    if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
        raise SourceRecoveryError(
            f"ambiguous primary TeX files: {candidates[0][1]!r} and {candidates[1][1]!r}"
        )
    return candidates[0][1]


def _resolve_include_name(current: str, requested: str, files: dict[str, str]) -> str:
    requested = requested.strip()
    base = PurePosixPath(current).parent
    options = [base / requested]
    if not requested.lower().endswith(".tex"):
        options.append(base / f"{requested}.tex")
    for option in options:
        key = option.as_posix()
        if key in files:
            return key
    raise SourceRecoveryError(f"missing included source {requested!r} from {current!r}")


def expand_includes(main_file: str, files: dict[str, str]) -> str:
    include_re = re.compile(r"\\(?:input|include)\s*\{([^{}]+)\}")

    def visit(name: str, stack: tuple[str, ...]) -> str:
        if name in stack:
            raise SourceRecoveryError(f"cyclic include: {' -> '.join(stack + (name,))}")
        text = strip_comments(files[name])

        def replace(match: re.Match[str]) -> str:
            child = _resolve_include_name(name, match.group(1), files)
            return visit(child, stack + (name,))

        return include_re.sub(replace, text)

    return visit(main_file, ())


def extract_braced_argument(text: str, command: str) -> str:
    match = re.search(rf"\\{re.escape(command)}\s*\{{", text)
    if not match:
        return ""
    start = match.end()
    depth = 1
    for index in range(start, len(text)):
        if text[index] == "{" and text[index - 1] != "\\":
            depth += 1
        elif text[index] == "}" and text[index - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[start:index].strip()
    raise SourceRecoveryError(f"unclosed \\{command} argument")


def expand_simple_macros(text: str) -> str:
    """Expand deterministic zero- and one-argument newcommands."""

    definitions: dict[str, tuple[int, str]] = {}
    pattern = re.compile(
        r"\\(?:re)?newcommand\s*\{\\([A-Za-z@]+)\}\s*(?:\[(0|1)\])?\s*\{([^{}]*)\}"
    )
    for match in pattern.finditer(text):
        definitions[match.group(1)] = (int(match.group(2) or 0), match.group(3))
    text = pattern.sub("", text)
    for _ in range(4):
        previous = text
        for name, (arity, replacement) in definitions.items():
            if arity == 0:
                text = re.sub(
                    rf"\\{re.escape(name)}\b",
                    lambda _, replacement=replacement: replacement,
                    text,
                )
            else:
                text = re.sub(
                    rf"\\{re.escape(name)}\s*\{{([^{{}}]*)\}}",
                    lambda match, template=replacement: template.replace("#1", match.group(1)),
                    text,
                )
        if text == previous:
            break
    return text


def recover_source(row: dict[str, Any]) -> tuple[str, str, str]:
    source_files = row.get("source_files")
    if isinstance(source_files, dict) and source_files:
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in source_files.items()):
            raise SourceRecoveryError("source_files must map paths to text")
        expanded = expand_simple_macros(expand_includes(choose_main_file(source_files), source_files))
        title = extract_braced_argument(expanded, "title")
        abstract_match = re.search(
            r"\\begin\s*\{abstract\}(.*?)\\end\s*\{abstract\}",
            expanded,
            flags=re.IGNORECASE | re.DOTALL,
        )
        abstract = abstract_match.group(1).strip() if abstract_match else ""
        body_match = re.search(
            r"\\begin\s*\{document\}(.*?)\\end\s*\{document\}",
            expanded,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if not body_match:
            raise SourceRecoveryError("primary source lacks a document body")
        body = body_match.group(1)
        if abstract_match:
            body = body.replace(abstract_match.group(0), "", 1)
        return title, abstract, body

    required = ("title", "abstract", "content")
    if not all(isinstance(row.get(key), str) for key in required):
        raise SourceRecoveryError("row must contain source_files or title/abstract/content")
    return row["title"], row["abstract"], row["content"]


def _truncate_tail_sections(text: str) -> str:
    cut_positions: list[int] = []
    for match in SECTION_RE.finditer(text):
        if STOP_SECTION_RE.match(match.group("title").strip()):
            cut_positions.append(match.start())
    marker = TAIL_COMMAND_RE.search(text)
    if marker:
        cut_positions.append(marker.start())
    return text[: min(cut_positions)] if cut_positions else text


def unwrap_text_commands(text: str) -> str:
    for _ in range(6):
        updated = TEXT_WRAPPER_RE.sub(r"\1", text)
        if updated == text:
            break
        text = updated
    return text


def clean_latex_body(text: str) -> str:
    text = strip_comments(text)
    text = _truncate_tail_sections(text)
    text = FIGURE_ENV_RE.sub("\n", text)
    text = IMAGE_RE.sub("", text)
    text = CITATION_RE.sub("", text)
    text = NUMERIC_CITATION_RE.sub("", text)
    text = REFERENCE_RE.sub("", text)
    text = LABEL_RE.sub("", text)
    text = re.sub(r"\\caption\*?\s*\{[^{}]*\}", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\\begin\s*\{(?:table\*?|tabular\*?)\}(?:\[[^\]]*\])?(?:\{[^{}]*\})?",
        "\n",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\\end\s*\{(?:table\*?|tabular\*?)\}", "\n", text)
    text = LAYOUT_COMMAND_RE.sub("", text)
    text = re.sub(r"\\\\(?:\[[^\]]*\])?", "\n", text)
    text = text.replace("~", " ")
    text = unwrap_text_commands(text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def recover_paw_source(row: dict[str, Any]) -> tuple[str, str, str]:
    """Keep references, labels and tables in the text supplied as evidence."""
    if "latex_source" in row:
        body = row["latex_source"]
        if not isinstance(body, str) or not body.strip():
            raise SourceRecoveryError("empty latex_source")
        return row["title"], row["abstract"], body
    title, abstract, body = recover_source(row)
    body = strip_comments(body)
    match = SECTION_RE.search(body)
    if match is None:
        raise SourceRecoveryError("missing section headings")
    return title, abstract, _truncate_tail_sections(body[match.start():])


def paw_filter(row: dict[str, Any], title: str, abstract: str, body: str) -> list[str]:
    """Apply benchmark pool checks separately from the training text policy."""
    reasons = []
    metrics = row.get("parse_metrics", {})
    if not 12_000 <= int(row.get("content_chars", len(body))) <= 900_000:
        reasons.append("body_length")
    if len(abstract) < 500:
        reasons.append("abstract_too_short")
    if int(metrics.get("section_count", len(SECTION_RE.findall(body)))) < 3:
        reasons.append("section_count")
    keywords = (
        ("method", "approach", "model", "algorithm", "framework"),
        ("experiment", "evaluation", "result", "analysis", "benchmark"),
        ("conclusion", "discussion", "limitation", "future work"),
        ("introduction", "background"),
    )
    lowered = body.lower()
    coverage = row.get("section_keyword_coverage")
    hits = (sum(coverage.values()) if coverage is not None
            else sum(any(k in lowered for k in group) for group in keywords))
    if hits < 2:
        reasons.append("section_keyword_coverage")
    refs = row.get("references") or ""
    if row.get("source_files"):
        refs += "\n".join(v for k, v in row["source_files"].items() if k.endswith((".bib", ".bbl")))
    if int(row.get("references_chars", len(refs))) < 1000 and int(metrics.get("num_bib_entries", 0)) < 8:
        reasons.append("few_references")
    sample = body[:200_000]
    if sample.count("\\") / max(len(sample), 1) > 0.08:
        reasons.append("high_noise_ratio")
    if "supplement" in (title + " " + str(row.get("comment") or "")).lower():
        reasons.append("supplement_like")
    return reasons


def clean_inline_text(text: str) -> str:
    text = CITATION_RE.sub("", strip_comments(text))
    text = REFERENCE_RE.sub("", text)
    text = LABEL_RE.sub("", text)
    text = unwrap_text_commands(text)
    return re.sub(r"\s+", " ", text).strip()


def split_sections(body: str) -> list[dict[str, Any]]:
    matches = list(SECTION_RE.finditer(body))
    sections: list[dict[str, Any]] = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        text = body[start:end].strip()
        sections.append(
            {
                "index": index,
                "level": match.group("level").lower(),
                "title": clean_inline_text(match.group("title")),
                "text": text,
                "source_text": body[match.start():end].strip(),
            }
        )
    return sections


def detect_language(text: str) -> str:
    sample = text[:20_000]
    chinese = len(re.findall(r"[\u4e00-\u9fff]", sample))
    latin = len(re.findall(r"[A-Za-z]", sample))
    letters = chinese + latin
    if letters == 0:
        return "unknown"
    if chinese / letters >= 0.20:
        return "zh"
    if latin / letters >= 0.75:
        return "en"
    return "unknown"


def paper_month(row: dict[str, Any], paper_id: str) -> tuple[int, int] | None:
    published = str(row.get("published") or row.get("update_date") or "")
    match = re.search(r"(20\d{2})[-/]([01]\d)", published)
    if match:
        month = int(match.group(2))
        return (int(match.group(1)), month) if 1 <= month <= 12 else None
    match = re.search(r"(?:^|[/:\s])(\d{2})(\d{2})(?:\.|\d)", paper_id)
    if match:
        year = int(match.group(1))
        month = int(match.group(2))
        return (2000 + year, month) if 1 <= month <= 12 else None
    return None


def canonical_paper_id(value: str) -> str:
    """Normalize common arXiv URL, prefix, and version variants."""

    normalized = value.strip().casefold()
    normalized = re.sub(r"^https?://arxiv\.org/(?:abs|pdf)/", "", normalized)
    normalized = re.sub(r"^arxiv:\s*", "", normalized)
    normalized = normalized.removesuffix(".pdf")
    normalized = re.sub(r"v\d+$", "", normalized)
    return normalized


def _paragraph_repetition(body: str) -> tuple[float, int]:
    paragraphs = [normalize_for_matching(x) for x in re.split(r"\n\s*\n", body)]
    paragraphs = [x for x in paragraphs if len(x) >= 80]
    if not paragraphs:
        return 0.0, 0
    counts: dict[str, int] = {}
    for paragraph in paragraphs:
        counts[paragraph] = counts.get(paragraph, 0) + 1
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(paragraphs), max(counts.values())


def _has_unbalanced_environment(body: str) -> bool:
    begins: dict[str, int] = {}
    ends: dict[str, int] = {}
    for name in re.findall(r"\\begin\s*\{([^{}]+)\}", body):
        key = name.strip().casefold()
        begins[key] = begins.get(key, 0) + 1
    for name in re.findall(r"\\end\s*\{([^{}]+)\}", body):
        key = name.strip().casefold()
        ends[key] = ends.get(key, 0) + 1
    return begins != ends


def hard_filter(
    title: str,
    abstract: str,
    body: str,
    sections: list[dict[str, Any]],
    policy: FilterPolicy,
) -> list[str]:
    reasons: list[str] = []
    normalized_title = normalize_for_matching(title)
    if re.search(r"\b(erratum|corrigendum|supplement(?:ary)?)\b", normalized_title):
        reasons.append("non_independent_document")
    if policy.strict_surface_checks and len(abstract.strip()) < 150:
        reasons.append("abstract_too_short")
    if not policy.min_chars <= len(body) <= policy.max_chars:
        reasons.append("body_length")
    words = re.findall(r"\b\w+\b", body, flags=re.UNICODE)
    if len(words) < policy.min_words:
        reasons.append("word_count")
    substantive_sections = [section for section in sections if len(section["text"].strip()) >= 30]
    if len(substantive_sections) < policy.min_sections:
        reasons.append("section_count")
    if detect_language(body) not in {"en", "zh"}:
        reasons.append("unsupported_language")
    alpha_ratio = sum(ch.isalpha() for ch in body) / max(1, len(body))
    if alpha_ratio < 0.25:
        reasons.append("alphabetic_ratio")
    if sections:
        intro = next((x for x in sections if "intro" in x["title"].casefold()), sections[0])
        if not intro["text"].strip():
            reasons.append("empty_introduction")
        if len(body) < 15_000 and len(intro["text"].strip()) < 100:
            reasons.append("short_introduction")
        if len(sections[-1]["text"].strip()) < 30:
            reasons.append("empty_final_section")
        empty_ratio = 1.0 - len(substantive_sections) / len(sections)
        if policy.strict_surface_checks and empty_ratio > 0.50:
            reasons.append("empty_section_ratio")
    repeated_ratio, max_repeat = _paragraph_repetition(body)
    if repeated_ratio > 0.10 or max_repeat > 3:
        reasons.append("paragraph_repetition")
    if policy.strict_surface_checks:
        commands = len(re.findall(r"\\[A-Za-z@]+", body))
        dollars = body.count("$")
        per_thousand = max(1.0, len(words) / 1000)
        if commands / per_thousand > 400:
            reasons.append("latex_command_density")
        if dollars / per_thousand > 250:
            reasons.append("math_delimiter_density")
        if RESIDUAL_UNSAFE_RE.search(body):
            reasons.append("residual_citation_or_image")
        if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]|<\/?(?:html|body|script)\b", body):
            reasons.append("control_or_html")
        if _has_unbalanced_environment(body):
            reasons.append("unbalanced_latex_environment")
    return sorted(set(reasons))


class BenchmarkDecontaminator:
    def __init__(self, qasper_path: Path, qasa_path: Path, question_path: Path) -> None:
        self.paper_ids: set[str] = set()
        self.paper_titles: set[str] = set()
        for path in (qasper_path, qasa_path):
            for row in read_jsonl(path):
                paper_id = row.get("paper_id") or row.get("arxiv_id") or row.get("id")
                title = row.get("title") or row.get("paper_title")
                if isinstance(paper_id, str) and paper_id.strip():
                    self.paper_ids.add(canonical_paper_id(paper_id))
                if isinstance(title, str) and title.strip():
                    self.paper_titles.add(normalize_for_matching(title))
        if not self.paper_ids and not self.paper_titles:
            raise ValueError("Qasper/QASA source-paper lists are empty")

        self.paper_title_prefixes: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
        for title in self.paper_titles:
            tokens = tuple(title.split())
            if len(tokens) < SOURCE_TITLE_PREFIX_SIZE:
                continue
            prefix = tokens[:SOURCE_TITLE_PREFIX_SIZE]
            self.paper_title_prefixes.setdefault(prefix, []).append(tokens)

        self.questions: list[tuple[str, int]] = []
        self.ngram_index: dict[tuple[str, ...], list[int]] = {}
        self.short_questions: dict[int, set[tuple[str, ...]]] = {}
        for row in read_jsonl(question_path):
            question = row.get("question") or row.get("query") or row.get("prompt")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"Benchmark question row lacks question text: {row}")
            normalized = normalize_for_matching(question)
            tokens = tuple(normalized.split())
            if not tokens:
                raise ValueError(f"Benchmark question normalizes to empty text: {row}")
            if len(tokens) < TOKEN_NGRAM_SIZE:
                self.short_questions.setdefault(len(tokens), set()).add(tokens)
                continue
            ngrams = token_ngrams(normalized, TOKEN_NGRAM_SIZE)
            question_index = len(self.questions)
            self.questions.append((normalized, len(ngrams)))
            for ngram in ngrams:
                self.ngram_index.setdefault(ngram, []).append(question_index)
        if not self.questions and not self.short_questions:
            raise ValueError("Other benchmark question list is empty")

    def match(self, paper_id: str, title: str, body: str) -> str | None:
        if canonical_paper_id(paper_id) in self.paper_ids:
            return "qasper_qasa_source_paper_id"
        if normalize_for_matching(title) in self.paper_titles:
            return "qasper_qasa_source_paper_title"
        normalized_body = normalize_for_matching(body)
        body_tokens = normalized_body.split()
        if len(body_tokens) >= SOURCE_TITLE_PREFIX_SIZE:
            for index in range(len(body_tokens) - SOURCE_TITLE_PREFIX_SIZE + 1):
                prefix = tuple(body_tokens[index : index + SOURCE_TITLE_PREFIX_SIZE])
                for title_tokens in self.paper_title_prefixes.get(prefix, ()):
                    if tuple(body_tokens[index : index + len(title_tokens)]) == title_tokens:
                        return "qasper_qasa_source_paper_title_in_text"
        for size, questions in self.short_questions.items():
            if len(body_tokens) < size:
                continue
            for index in range(len(body_tokens) - size + 1):
                if tuple(body_tokens[index : index + size]) in questions:
                    return "benchmark_question_exact"

        overlap_counts: dict[int, int] = {}
        for ngram in token_ngrams(normalized_body, TOKEN_NGRAM_SIZE):
            for question_index in self.ngram_index.get(ngram, ()):
                overlap_counts[question_index] = overlap_counts.get(question_index, 0) + 1
        for question_index, overlap in overlap_counts.items():
            question, total = self.questions[question_index]
            required = math.ceil(total * TOKEN_NGRAM_CONTAINMENT)
            if overlap < required:
                continue
            if overlap == total and question in normalized_body:
                return "benchmark_question_exact"
            return "benchmark_question_ngram"
        return None


def process() -> None:
    if SOURCE_POLICY not in SOURCE_WINDOWS:
        raise ValueError(f"Unknown SOURCE_POLICY={SOURCE_POLICY!r}")
    for path in (
        INPUT_JSONL,
        QASPER_PAPERS_JSONL,
        QASA_PAPERS_JSONL,
        OTHER_BENCHMARK_QUESTIONS_JSONL,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    decontaminator = BenchmarkDecontaminator(
        QASPER_PAPERS_JSONL,
        QASA_PAPERS_JSONL,
        OTHER_BENCHMARK_QUESTIONS_JSONL,
    )
    seen_bodies: set[bytes] = set()
    OUTPUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    REJECTED_JSONL.parent.mkdir(parents=True, exist_ok=True)
    accepted_tmp = OUTPUT_JSONL.with_suffix(OUTPUT_JSONL.suffix + ".tmp")
    rejected_tmp = REJECTED_JSONL.with_suffix(REJECTED_JSONL.suffix + ".tmp")
    accepted_count = 0
    rejected_count = 0
    seen_ids: set[str] = set()
    start_month, end_month = SOURCE_WINDOWS[SOURCE_POLICY]
    with accepted_tmp.open("w", encoding="utf-8") as accepted_handle, rejected_tmp.open(
        "w", encoding="utf-8"
    ) as rejected_handle:
        for line_index, row in enumerate(read_jsonl(INPUT_JSONL)):
            paper_id = str(row.get("id") or row.get("paper_id") or "").strip()
            if not paper_id:
                raise ValueError(f"Input line {line_index + 1} lacks a unique paper ID")
            canonical_id = canonical_paper_id(paper_id)
            if canonical_id in seen_ids:
                raise ValueError(f"Duplicate paper ID at input line {line_index + 1}: {paper_id}")
            seen_ids.add(canonical_id)
            try:
                if SOURCE_POLICY == "paw":
                    title, abstract, body = recover_paw_source(row)
                    all_sections = split_sections(body)
                    reasons = paw_filter(row, title, abstract, body)
                else:
                    title, abstract, body = recover_source(row)
                    title = clean_inline_text(title)
                    abstract = clean_inline_text(abstract)
                    body = clean_latex_body(body)
                    all_sections = split_sections(body)
                    reasons = hard_filter(title, abstract, body, all_sections, POLICIES[SOURCE_POLICY])
                sections = [
                    {**section, "index": index}
                    for index, section in enumerate(
                        section for section in all_sections if len(section["text"].strip()) >= 30
                    )
                ]
                month = paper_month(row, paper_id)
                if month is None:
                    reasons.append("missing_publication_month")
                elif not start_month <= month <= end_month:
                    reasons.append("outside_source_window")
                body_key = hashlib.blake2b(
                    normalize_for_matching(body).encode("utf-8"), digest_size=16
                ).digest()
                if body_key in seen_bodies:
                    reasons.append("duplicate_body")
                contamination = decontaminator.match(paper_id, title, body)
                if contamination:
                    reasons.append(contamination)
                if reasons:
                    output_row = {"id": paper_id, "reasons": sorted(set(reasons))}
                    rejected_handle.write(json.dumps(output_row, ensure_ascii=False) + "\n")
                    rejected_count += 1
                    continue
                seen_bodies.add(body_key)
                categories = row.get("categories") or ""
                output_row = {
                    "id": paper_id,
                    "title": title,
                    "abstract": abstract,
                    "categories": " ".join(categories) if isinstance(categories, list) else str(categories),
                    "published": row.get("published") or row.get("update_date") or "",
                    "updated": row.get("updated") or row.get("published")
                    or row.get("update_date") or "",
                    "version": str(row.get("version") or ""),
                    "content": body,
                    "sections": sections,
                }
                accepted_handle.write(json.dumps(output_row, ensure_ascii=False) + "\n")
                accepted_count += 1
            except SourceRecoveryError as exc:
                output_row = {"id": paper_id, "reasons": [f"source_recovery:{exc}"]}
                rejected_handle.write(json.dumps(output_row, ensure_ascii=False) + "\n")
                rejected_count += 1
        for handle in (accepted_handle, rejected_handle):
            handle.flush()
            os.fsync(handle.fileno())
    accepted_tmp.replace(OUTPUT_JSONL)
    rejected_tmp.replace(REJECTED_JSONL)
    print(json.dumps({"accepted": accepted_count, "rejected": rejected_count}, indent=2))


if __name__ == "__main__":
    run_logged(Path("logs/preprocess.log"), "preprocess", process)
