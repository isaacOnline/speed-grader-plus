"""Splits submitted notebooks into problems, collecting each student's response to each problem.

The template (instructions, problem statements, starter code) is the blank assignment in the course's course-files/
folder whose first cell names the assignment: a notebook, or Markdown or LaTeX (see documents.py). Without one, it's
inferred: any cell that appears unchanged in nearly every submission is template. Each student's notebook is aligned
to the template, and the cells they added or changed are their responses. A changed cell is matched to the template cell it's a version of by content (it keeps most of its words,
e.g. a question they typed their answer into), wherever it ended up.

A problem starts at a template markdown cell that looks like a problem header ("### Problem 1", "**Problem A2.**",
or just "**A2.**") and runs until the next problem header or markdown heading. Student cells that land in that span
are their response to the problem, except that a cell of their own that starts by naming a problem (e.g. "**Problem
B2**", "# TODO 2") moves it and the cells after it to that problem. A heading for part of a problem (e.g. "#### (a) Data types") starts a problem of its own, labelled
after the one it's part of ("1a"). Each problem also comes with its `intro`: the template cells outside any problem
since the last heading before it, e.g. a section's introduction saying which data to use and what question it's for.

A problem whose statement numbers its parts ("1. (4pt) ... 2. (6pt) ...") becomes a problem per part ("B2.1", ...).
Where each part starts a cell of its own, students' cells are placed in them by the layout, as for any problem.
Where the parts share one cell, students' cells are split into the parts they answer: a cell that repeats the parts'
questions, or labels its answers ("Response B2.6"), is cut into pieces at those; the rest are placed by the local
model (see ai.py), or until it has, by matching words.

Problems go two levels deep at most: a problem, and the subproblems (parts) it's split into. A part's own numbered
items stay in it.
"""

import hashlib
import html
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import pairwise
from pathlib import Path

import config
import documents
import storage

# Share of submissions a cell must appear in, unchanged, to count as part of an inferred template. High, so that
# short answers many students write identically (e.g. `df.shape`) aren't mistaken for template.
TEMPLATE_SHARE = 0.75

# Extra credit, as a problem's header (or its parent problem's) says, e.g. "(10 points = 10 EC points)" or "Bonus."
EXTRA_CREDIT = re.compile(r"\b(EC|extra[- ]credit|bonus)\b", re.IGNORECASE)
# A problem's header in a template cell: starting a line, after any markup, so not a mention of one in a sentence
# (e.g. "the values computed in question 1", or "door-to-door")
PROBLEM_HEADER = re.compile(
    r"^(?:[\s#>*_-]|<[^>\n]*>)*(?:TO-?DO\b|(?:Problem|Question|Exercise)\s+([A-Z]?\d+))", re.IGNORECASE | re.MULTILINE
)
# A bold label starting a template cell, as a problem's header without the word "Problem", e.g. "**A1.**", "**A1.2**"
# (part 2 of problem A1) or "**Bonus.**"
LABEL_HEADER = re.compile(r"^(?:\s|-{3,})*\*\*\s*([A-Z]\d+(?:\.\d+)?|(?i:bonus))[.:]?\s*\*\*")
# A markdown cell's heading line, after any horizontal rule above it
HEADING_LINE = re.compile(r"^(?:\s|-{3,})*#[^\n]*")
# A problem's worth, e.g. "(5 points)", as written in its header
POINTS = re.compile(r"\((\d+(?:\.\d+)?)\s*(?:pts?|points?)\)", re.IGNORECASE)
# The start of a heading for part of a problem, e.g. "(a)" or "b)"
SUBPART = re.compile(r"\(?([a-z]|[ivx]+)\)", re.IGNORECASE)
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
# A student's own cell that starts by naming a problem, e.g. "**Problem B2:**", "## Question 3" or "# TODO 2": their
# header for their answer to it, wherever it is
NAMES_PROBLEM = re.compile(
    r"^[\s#>*_\-]*(?:(?:Problem|Question|Exercise)\s*([A-Z]?\d+)\b|TO-?DO\s*#?\s*(\d+)\b)", re.IGNORECASE
)
# A problem named in a student's own cell, e.g. "# TODO 2:" or "Problem A1"
PROBLEM_MARKER = re.compile(r"TO-?DO\s*#?\s*(\d+)|\b(?:Problem|Question|Exercise)\s+([A-Z]?\d+)", re.IGNORECASE)
# A numbered item at the start of a line of a problem statement, e.g. "1. (4pt) How many...", not indented under
# another item
PART_ITEM = re.compile(r"^ {0,3}(\d{1,2})\.\s", re.MULTILINE)
# A numbered item starting a cell (after any horizontal rule), as a problem's part: e.g. "2. **(3 pts)** Load the
# data", "### 2. (3 points) Load the data" or "**2.** Load the data"
CELL_ITEM = re.compile(r"\A(?:\s*-{3,}[ \t]*\n)*\s*(?:#{1,6}[ \t]+)?(?:\*\*|__)?(\d{1,2})[.)](?:\*\*|__)?\s")
# A part number at the start of a student's cell, e.g. "1.", "**2.**", "### 3)", "Q4:", "(5)", "Part 6", "B2.7"
PART_MARKER = re.compile(r"^[\s#>*_\-]*(?:(?:part|question|q|[a-z]\d+)[\s.:-]*)?\(?(\d{1,2})[.):\s*]", re.IGNORECASE)
# Most problems the model checks the placing of students' cells among at once (see ai.py)
MAX_SECTION = 16
# A part number starting a line of a student's answer, e.g. "1.", "**2.**", "(3)", "Q4:" (not "3 countries")
LINE_MARKER = re.compile(
    r"^[ \t>*_#-]*(?:(?:part|question|q)\s*)?\(?(\d{1,2})(?:[.):]|\*\*)", re.IGNORECASE | re.MULTILINE
)
# A line of a student's answer starting with a part of a problem by the problem's label, e.g. "B2.6", "**Response
# B2.6:**", "Answer 2.6" (with a word before it, when the label has no letter)
LINE_PART = re.compile(
    r"^[ \t>*_#-]*((?:response|answer|part|question|q|problem)\s*)?([A-Z]?\d+)\.(\d{1,2})\b",
    re.IGNORECASE | re.MULTILINE,
)
# How strongly, for a student who didn't number their answers, cells are spread evenly over a problem's parts when
# their words don't say which part they answer. Tested on students who did number theirs, with the numbers hidden:
# 88% of cells land in the right part (76% by position alone), and 99% in it or the one next to it.
SPREAD = 4.0
# Words too common in code and instructions to say which problem a cell is about
COMMON_WORDS = {
    "and", "are", "as", "for", "from", "if", "import", "in", "is", "not", "of", "or", "print", "return", "the", "this",
    "that", "to", "with", "you", "your", "code", "here", "def", "else", "none", "true", "false", "list", "use",
}  # fmt: skip


def _source(cell: dict) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


def _key(cell: dict) -> tuple[str, str]:
    """Identifies a cell by type and whitespace-normalized source, for matching cells across notebooks."""
    return cell["cell_type"], " ".join(_source(cell).split())


def _is_heading(cell: dict) -> bool:
    """Whether a cell is a markdown heading (ignoring any horizontal rule above it)."""
    lines = [line for line in _source(cell).splitlines() if line.strip() and not re.fullmatch(r"\s*-{3,}\s*", line)]
    return cell["cell_type"] == "markdown" and bool(lines) and lines[0].lstrip().startswith("#")


def _title(source: str) -> str:
    """Plain-text summary of a problem header."""
    text = re.sub(r"<[^>]+>", "", source)
    text = re.sub(r"^\s*-{3,}\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*#+\s*|\*\*|__|`|(?<!\w)_|_(?!\w)", "", text, flags=re.MULTILINE)
    text = " ".join(text.split())
    return text if len(text) <= 100 else text[:100].rsplit(" ", 1)[0] + "…"


def _join(text: str | list[str]) -> str:
    return "".join(text) if isinstance(text, list) else text


def _outputs(cell: dict) -> list[dict]:
    """Simplifies a code cell's outputs to {kind: text | error | html | image, data, plain}.

    `plain` is the output's text/plain form, if it has one, for reading rich outputs (e.g. tables) as text.
    """
    outputs = []
    for output in cell.get("outputs", []):
        output_type = output.get("output_type")
        if output_type == "stream":
            outputs.append({"kind": "text", "data": _join(output.get("text", ""))})
        elif output_type == "error":
            outputs.append({"kind": "error", "data": ANSI_ESCAPE.sub("", "\n".join(output.get("traceback", [])))})
        elif output_type in ("execute_result", "display_data"):
            data = output.get("data", {})
            for mime, kind in [
                ("image/png", "image"),
                ("image/jpeg", "image"),
                ("text/html", "html"),
                ("text/plain", "text"),
            ]:
                if mime in data:
                    value = _join(data[mime])
                    if kind == "image":
                        value = f"data:{mime};base64,{''.join(value.split())}"
                    outputs.append({"kind": kind, "data": value, "plain": _join(data.get("text/plain", ""))})
                    break
    return outputs


def _simplify(cell: dict) -> dict:
    """Reduces a notebook cell to what the UI renders. Cells from a student's .html export (see `_with_html`) say so:
    `from_html` if the cell is only in their .html, or `html_version` if their .html has a different version of it."""
    simple = {"type": cell["cell_type"], "source": _source(cell)}
    if cell.get("rendered"):  # Markdown from an .html export: its rendered HTML
        simple["rendered"] = True
    if cell["cell_type"] == "code":
        simple["outputs"] = cell["html_outputs"] if "html_outputs" in cell else _outputs(cell)
    if cell.get("from_html"):
        simple["from_html"] = True
    if "html_version" in cell:
        simple["html_version"] = cell["html_version"]
    return simple


# ---- A student's .html export, which can have work their .ipynb doesn't (e.g. if they exported before saving) ----

_HTML_CELL = re.compile(r'<div[^>]*class="(?:jp-Cell |cell border-box-sizing )')
_HTML_SOURCE = re.compile(r'<div class="[^"]*\bhighlight\b[^"]*">\s*<pre>(.*?)</pre>', re.DOTALL)
_HTML_OUTPUT = re.compile(r'<img[^>]+src="(data:image/[^"]+)"|<pre[^>]*>(.*?)</pre>|(<table.*?</table>)', re.DOTALL)


def _text(fragment: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", fragment))


_HTML_MARKDOWN = re.compile(r'<div[^>]*class="[^"]*(?:jp-RenderedMarkdown|text_cell_render)[^"]*"[^>]*>')


def _html_cells(page: str) -> list[dict]:
    """Every cell of an nbconvert HTML export, in order, as notebook cells: markdown as its rendered HTML (marked
    `rendered`), and code with its outputs as `html_outputs` (simplified as for `_outputs`)."""
    cells = []
    for block in _HTML_CELL.split(page)[1:]:
        if block.startswith(("jp-CodeCell", "code_cell")):
            source = _HTML_SOURCE.search(block)
            rest = block[source.end() :] if source else block
            outputs = []
            for image, text, table in _HTML_OUTPUT.findall(rest):
                if image:
                    outputs.append({"kind": "image", "data": html.unescape(image), "plain": ""})
                elif table:
                    outputs.append({"kind": "html", "data": table, "plain": _text(table)})
                elif _text(text).strip():
                    outputs.append({"kind": "text", "data": _text(text)})
            code = _text(source.group(1)) if source else ""
            cells.append({"cell_type": "code", "source": code, "html_outputs": outputs})
        elif block.startswith(("jp-MarkdownCell", "text_cell")) and (start := _HTML_MARKDOWN.search(block)):
            content = re.split(r"</(?:main|body)>", block[start.end() :])[0]
            content = re.sub(r"(\s*</div>)+\s*$", "", content)
            content = re.sub(r'<a class="anchor-link"[^>]*>.*?</a>', "", content, flags=re.DOTALL)
            cells.append({"cell_type": "markdown", "source": content.strip(), "rendered": True})
    return cells


def _html_code_cells(page: str) -> list[dict]:
    """The code cells of an nbconvert HTML export, in order, each {source, outputs} (outputs simplified as for
    `_outputs`)."""
    return [
        {"source": c["source"], "outputs": c["html_outputs"]} for c in _html_cells(page) if c["cell_type"] == "code"
    ]


def _plain_words(cell: dict) -> str:
    """What a cell says, as lowercase words: for markdown, without its formatting, links' targets, images or list
    numbers, so a cell from an .ipynb and its rendering in an .html export say the same."""
    text = _source(cell)
    if cell["cell_type"] == "markdown" and not cell.get("rendered"):
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
        text = re.sub(r"\]\([^)]*\)", "] ", text)
        text = re.sub(r"^\s*\d+[.)]\s", " ", text, flags=re.MULTILINE)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _html_version(cells: list[dict], exported: list[dict]) -> list[dict]:
    """A student's notebook as their .html export has it: its cells, outputs and order. A cell that says the same as
    in their .ipynb is the .ipynb's (so it still matches the template), with the .html's outputs."""

    def keys(found: list[dict]) -> list[tuple[str, str]]:
        return [
            (c["cell_type"], _plain_words(c) if c["cell_type"] == "markdown" else " ".join(_source(c).split()))
            for c in found
        ]

    matcher = SequenceMatcher(None, keys(cells), keys(exported), autojunk=False)
    version = []
    for tag, i1, _, j1, j2 in matcher.get_opcodes():
        for k, theirs in enumerate(exported[j1:j2]):
            if tag != "equal":
                version.append(theirs)
            elif theirs["cell_type"] == "code":
                version.append(
                    {"cell_type": "code", "source": _source(cells[i1 + k]), "html_outputs": theirs["html_outputs"]}
                )
            else:
                version.append(cells[i1 + k])
    return version


def _says(cells: list[dict]) -> list[tuple[str, str, bool]]:
    """What (simplified) cells show, to tell whether two versions of a response differ: each one's words (for
    markdown) or code, and whether it has any output. (Outputs read from an .html export differ in small ways from the
    same outputs in an .ipynb.)"""
    return [
        (
            c["type"],
            _plain_words({"cell_type": c["type"], "source": c["source"], "rendered": c.get("rendered")})
            if c["type"] == "markdown"
            else " ".join(c["source"].split()),
            bool(c.get("outputs")),
        )
        for c in cells
        if c["source"].strip() or c.get("outputs")
    ]


def _informative(by_problem: dict[int, list[tuple[dict, int | None]]]) -> int:
    """How much of a student's work a version of their notebook shows in its problems: their cells' text, and their
    outputs (an image counting as a few lines)."""
    total = 0
    for cells in by_problem.values():
        for cell, _ in cells:
            simple = _simplify(cell)
            total += len(_plain_words(cell)) if simple["type"] == "markdown" else len(simple["source"])
            for output in simple.get("outputs", []):
                total += 500 if output["kind"] == "image" else min(len(output.get("plain") or output["data"]), 2_000)
    return total


def _with_html(cells: list[dict], exported: list[dict]) -> list[dict]:
    """A student's .ipynb cells, with their .html export's code wherever the two differ. A code cell that's empty in
    the .ipynb but filled in in the .html takes the .html's version; one that's different in both keeps the .ipynb's,
    with the .html's attached; and one only in the .html is added where it was."""

    def norm(source: str) -> str:
        return " ".join(source.split())

    code = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
    matcher = SequenceMatcher(
        None, [norm(_source(cells[i])) for i in code], [norm(h["source"]) for h in exported], autojunk=False
    )
    merged = [dict(c) for c in cells]
    added: dict[int, list[dict]] = {}  # Cells only in the .html, by the .ipynb cell they follow (-1: the start)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("equal", "delete"):
            continue
        pairs = min(i2 - i1, j2 - j1) if tag == "replace" else 0
        for k in range(pairs):
            cell, theirs = merged[code[i1 + k]], exported[j1 + k]
            if not norm(theirs["source"]):
                continue
            if not norm(_source(cell)):
                cell.update(source=theirs["source"], html_outputs=theirs["outputs"], from_html=True)
            else:
                cell["html_version"] = {"type": "code", "source": theirs["source"], "outputs": theirs["outputs"]}
        after = code[i1 + pairs - 1] if i1 + pairs > 0 else -1
        for theirs in exported[j1 + pairs : j2]:
            if norm(theirs["source"]):
                new = {
                    "cell_type": "code",
                    "source": theirs["source"],
                    "html_outputs": theirs["outputs"],
                    "from_html": True,
                }
                added.setdefault(after, []).append(new)
    result = added.get(-1, [])
    for i, cell in enumerate(merged):
        result += [cell, *added.get(i, [])]
    return result


def template_path(assignment_name: str) -> Path | None:
    """The blank assignment whose first cell names it, if there is one."""
    found = _template_file(assignment_name)
    return found[0] if found else None


def template_files() -> list[Path]:
    """The course's blank assignments, and anything else in course-files/ they could be: notebooks, Markdown and
    LaTeX (see documents.py)."""
    folder = config.course().course_files
    return [p for p in folder.rglob("*") if p.is_file() and documents.is_document(p.relative_to(folder))]


def _template_file(assignment_name: str) -> tuple[Path, list[dict]] | None:
    """The blank assignment whose first cell names it, and its cells, if there is one."""
    name = " ".join(assignment_name.split())
    folder = config.course().course_files
    # Shallower ones first, and notebooks first (students' notebooks are made from them, so match them cell for cell)
    for path in sorted(template_files(), key=lambda p: (len(p.relative_to(folder).parts), p.suffix != ".ipynb", p)):
        cells = documents.cells(path)
        if cells and name in " ".join(_source(cells[0]).split()):
            return path, [c for c in cells if _source(c).strip()]
    return None


def _inferred_template(notebooks: list[list[dict]]) -> list[dict]:
    """Cells shared by enough notebooks, in the order of the notebook that contains the most of them."""
    counts = Counter(key for cells in notebooks for key in {_key(c) for c in cells})
    common = {key for key, n in counts.items() if key[1] and n >= TEMPLATE_SHARE * len(notebooks)}
    most_complete = max(notebooks, key=lambda cells: sum(_key(c) in common for c in cells))
    return [c for c in most_complete if _key(c) in common]


# How much of an assignment cell's text (its words, in order) a student's cell must keep to count as their edited
# version of it, e.g. a question they typed their answer into, rather than a cell of their own
KEPT = 0.5


def _kept(original: dict, edited: dict) -> float:
    """How much of a template cell's text a student's cell of the same type kept, as a share of its words (code's
    tokens, or markdown's words without formatting, so a cell rendered in an .html export still matches)."""
    if original["cell_type"] != edited["cell_type"]:
        return 0.0
    markdown = original["cell_type"] == "markdown"
    words = _plain_words(original).split() if markdown else _source(original).split()
    if not words:
        return 0.0
    theirs = _plain_words(edited).split() if markdown else _source(edited).split()
    matcher = SequenceMatcher(None, words, theirs, autojunk=False)
    return sum(block.size for block in matcher.get_matching_blocks()) / len(words)


def _pair(template: list[dict], cells: list[dict]) -> list[int | None]:
    """For each of a student's cells, where their notebook differs from the template, the template cell (by index)
    it's an edited version of, if any. Paired cells are in the same order as in the template, and each keeps most of
    its template cell's text; of the ways to pair them, the one that keeps the most."""
    n, m = len(template), len(cells)
    kept = [[_kept(t, c) for c in cells] for t in template]
    # best[a][b]: most text kept, pairing template[:a] with cells[:b]
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    for a in range(1, n + 1):
        for b in range(1, m + 1):
            best[a][b] = max(best[a - 1][b], best[a][b - 1])
            if kept[a - 1][b - 1] >= KEPT:
                best[a][b] = max(best[a][b], best[a - 1][b - 1] + kept[a - 1][b - 1])
    pairs: list[int | None] = [None] * m
    a, b = n, m
    while a and b:
        if kept[a - 1][b - 1] >= KEPT and best[a][b] == best[a - 1][b - 1] + kept[a - 1][b - 1]:
            pairs[b - 1] = a - 1
            a, b = a - 1, b - 1
        elif best[a][b] == best[a - 1][b]:
            a -= 1
        else:
            b -= 1
    return pairs


def _aligned(template: list[dict], cells: list[dict]) -> list[tuple[str, int, dict | int]]:
    """A student's notebook lined up with the template, in their order, as (kind, template index, cell):

    - ("template", i, cell): template cell i, which they left as it was
    - ("changed", i, cell): their edited version of template cell i (by content, so wherever it is)
    - ("student", i, cell): a cell they added, after template cell i (-1: before the template's first)
    - ("removed", i, i): template cell i, which they deleted (after the cells around where it was)
    """
    matcher = SequenceMatcher(None, [_key(c) for c in template], [_key(c) for c in cells], autojunk=False)
    lined = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            lined += [("template", i1 + k, cells[j1 + k]) for k in range(i2 - i1)]
            continue
        pairs = _pair(template[i1:i2], cells[j1:j2]) if tag == "replace" else [None] * (j2 - j1)
        previous = i1 - 1
        for pair, cell in zip(pairs, cells[j1:j2], strict=True):
            if pair is None:
                lined.append(("student", previous, cell))
            else:
                previous = i1 + pair
                lined.append(("changed", previous, cell))
        lined += [("removed", i1 + k, i1 + k) for k in range(i2 - i1) if k not in pairs]
    return lined


def _student_cells(template: list[dict], cells: list[dict]) -> list[tuple[list[int], dict, int | None]]:
    """A student's non-template cells, each with the template positions it could belong to, best first, and the
    template cell it's an edited version of, if it is one. A changed cell belongs where its template cell is; an
    added cell, after the cell before it (or failing that, with the template cell before where it was added)."""
    placed = []
    start = -1  # Where the current stretch of differences started
    for kind, i, cell in _aligned(template, cells):
        if kind == "template":
            start = i
        if kind in ("changed", "student") and _source(cell).strip():
            positions = [i] if kind == "changed" else [i, start]
            placed.append(([p for p in positions if p >= 0], cell, i if kind == "changed" else None))
    return placed


def _load_notebook(user_dir: Path) -> tuple[list[dict] | None, list[dict] | None]:
    """A student's submitted notebook (the largest, if they submitted several) two ways: their .ipynb's cells, with any
    code from their .html export that it doesn't have; and their notebook as their .html export has it (see
    `_html_version`), if they submitted one."""
    paths = list(user_dir.glob("*.ipynb"))
    if not paths:
        return None, None
    try:
        cells = json.loads(max(paths, key=lambda p: p.stat().st_size).read_text()).get("cells", [])
    except json.JSONDecodeError:
        return None, None
    exported = list(user_dir.glob("*.html"))
    if not exported:
        return cells, None
    page = _html_cells(max(exported, key=lambda p: p.stat().st_size).read_text(errors="ignore"))
    code = [{"source": c["source"], "outputs": c["html_outputs"]} for c in page if c["cell_type"] == "code"]
    return _with_html(cells, code), _html_version(cells, page)


def html_mismatches(cells: list[dict] | None) -> int:
    """How many code cells differ between a student's .ipynb and .html."""
    return sum(1 for c in cells or [] if c.get("from_html") or "html_version" in c)


@dataclass
class _Parsed:
    """An assignment's problems, plus what they were worked out from."""

    problems: list[dict]
    template: list[dict]
    # The label of the problem each template cell belongs to, if any
    labels: list[str | None]
    # Each submitter's notebook cells, by user ID (None if they didn't submit a notebook): the version shown
    notebooks: dict[int, list[dict] | None]
    # Cells placed in a problem only by `_guess_problem`, as {user ID: {cell key: problem label}}
    guessed: dict[int, dict[tuple[str, str], str]]
    # Cells placed in one part of a problem with numbered parts by `_assign_parts`, likewise
    in_part: dict[int, dict[tuple[str, str], str]] = field(default_factory=dict)
    # Which version of each notebook is shown, "ipynb" or "html" (their .html export, when it has more of their work)
    sources: dict[int, str] = field(default_factory=dict)
    # The other version, for those who submitted both: (its source, its cells)
    others: dict[int, tuple[str, list[dict]]] = field(default_factory=dict)


_cache: dict[int, tuple[tuple, _Parsed]] = {}


def _parsed(assignment_id: int) -> _Parsed:
    """Cached until a pull or a template changes it. Treat the result as read-only."""
    assignment_dir = storage.assignment_dir(assignment_id)
    paths = [assignment_dir / "submissions.json", assignment_dir / SPLITS_FILE, *template_files()]
    signature = tuple(p.stat().st_mtime_ns for p in paths if p.exists())
    if assignment_id in _cache and _cache[assignment_id][0] == signature:
        return _cache[assignment_id][1]
    _cache[assignment_id] = (signature, _parse(assignment_dir, assignment_id))
    return _cache[assignment_id][1]


def problems(assignment_id: int) -> list[dict]:
    """Every problem in an assignment, with its statement and each submitter's response. Treat as read-only."""
    return _parsed(assignment_id).problems


def sources(assignment_id: int, user_id: int) -> dict:
    """Which version of a student's notebook is shown ("ipynb", or "html" for their .html export), and the other
    version they submitted, if any."""
    parsed = _parsed(assignment_id)
    other = parsed.others.get(user_id)
    return {"shown": parsed.sources.get(user_id, "ipynb"), "other": other[0] if other else None}


def notebook(assignment_id: int, user_id: int, source: str | None = None) -> list[dict] | None:
    """A student's whole notebook: the version shown, or the given `source` ("ipynb" or "html"). Each cell is marked
    with the problem it's part of (if any), and its `kind`:

    - "template": an assignment cell they left as it was
    - "changed": an assignment cell they edited, with the `original`
    - "removed": an assignment cell they deleted (the cell is the original)
    - "student": a cell they added

    Changed and removed cells also have the `template_index` of the assignment cell.
    """
    parsed = _parsed(assignment_id)
    cells = parsed.notebooks.get(user_id)
    other = parsed.others.get(user_id)
    is_shown = source in (None, parsed.sources.get(user_id, "ipynb"))
    if not is_shown:
        if not other or other[0] != source:
            return None
        cells = other[1]
    if cells is None:
        return None

    def label(i: int) -> str | None:
        return parsed.labels[i] if 0 <= i < len(parsed.labels) else None

    marked = []
    start = -1  # Where the current stretch of differences from the template started
    for kind, i, cell in _aligned(parsed.template, cells):
        if kind == "template":
            start = i
            marked.append({**_simplify(cell), "kind": "template", "problem": label(i)})
        elif kind == "removed":
            original = _simplify(parsed.template[i])
            marked.append({**original, "kind": "removed", "template_index": i, "problem": label(i)})
        elif not _source(cell).strip():
            continue
        elif kind == "changed":
            original = _simplify(parsed.template[i])
            marked.append(
                {**_simplify(cell), "kind": "changed", "original": original, "template_index": i, "problem": label(i)}
            )
        else:
            marked.append({**_simplify(cell), "kind": "student", "problem": label(i) or label(start)})
    # Cells placed by guessing, because they deleted a problem's heading, and in the part of a problem they answer
    # (worked out for the version shown)
    guessed = parsed.guessed.get(user_id, {}) if is_shown else {}
    in_part = parsed.in_part.get(user_id, {}) if is_shown else {}
    for cell in marked:
        key = (cell["type"], " ".join(cell["source"].split()))
        if cell["kind"] in ("student", "changed") and cell["problem"] is None:
            cell["problem"] = guessed.get(key)
        if cell["kind"] in ("student", "changed"):
            cell["problem"] = in_part.get(key, cell["problem"])
    return marked


def changes(assignment_id: int) -> dict[int, list[dict]]:
    """The assignment cells each student changed or removed, for students who did. Always from their .ipynb: an
    .html export renders cells differently from how they're written."""
    found = {}
    for user_id in _parsed(assignment_id).notebooks:
        cells = [c for c in notebook(assignment_id, user_id, "ipynb") or [] if c["kind"] in ("changed", "removed")]
        if cells:
            found[user_id] = cells
    return found


def _parse(assignment_dir: Path, assignment_id: int) -> _Parsed:
    submissions = [s for s in storage.read_json(assignment_dir / "submissions.json", []) if s.get("submitted_at")]
    loaded = {s["user_id"]: _load_notebook(assignment_dir / "files" / str(s["user_id"])) for s in submissions}
    ipynbs = {user_id: ipynb for user_id, (ipynb, _) in loaded.items()}
    present = [cells for cells in ipynbs.values() if cells]
    if not present:
        return _Parsed([], [], [], ipynbs, {})

    assignment = storage.assignment(assignment_id)
    from_file = _template_file(assignment["name"])
    template = from_file[1] if from_file else _inferred_template(present)

    # Which problem (if any) each template position belongs to
    found: list[dict] = []
    region: list[int | None] = []
    current = parent = None  # The problem a cell is in, and the one whose parts it could be in
    parents: dict[int, int] = {}  # The problem each part is part of, by index in `found`
    headed: set[int] = set()  # Problems that start at a heading (e.g. "### Problem 1: ..."), by index in `found`
    # The cells outside any problem since the last heading, e.g. a section's introduction saying which data to use
    # and what question it's for, which the problems after it don't repeat
    intro: list[dict] = []
    # Problems whose numbered parts start cells of their own (see `_parts_in_cells`): the cells that start a part,
    # with its number, and the header cells that start part 1 partway through, with where, and their problem
    item_cells: dict[int, int] = {}
    cut: dict[int, tuple[int, int]] = {}
    # Problems you've graded already: splitting one into parts now would leave your grading of it out of sight
    graded = set(storage.read_json(assignment_dir / "grading.json", {}))
    for j, cell in enumerate(template):
        part = SUBPART.match(_title(_source(cell))) if parent is not None and _is_heading(cell) else None
        markdown = cell["cell_type"] == "markdown"
        match = (LABEL_HEADER.match(_source(cell)) or PROBLEM_HEADER.search(_source(cell))) if markdown else None
        if parent is not None and j in item_cells:
            # A numbered part that starts a cell of its own, e.g. "2. (3 pts) ..." or "### 2. ..."
            text = _source(cell)[CELL_ITEM.match(_source(cell)).end() :]
            parents[len(found)] = parent
            label = f"{found[parent]['label']}.{item_cells[j]}"
            found.append(
                {**_header(label, cell, text), "parent": found[parent]["label"], "intro": found[parent]["intro"]}
            )
            current = len(found) - 1
            region.append(current)
            continue
        # A labelled problem inside one that starts at a heading (e.g. "**Problem A1:**" after "### Problem 1: ..."),
        # or labelled as part of the one before it (e.g. "**A1.2**" after "**Problem A1**"), is part of that one
        inside = bool(
            parent is not None
            and match
            and match.group(1)
            and not _is_heading(cell)
            and (parent in headed or match.group(1).startswith(found[parent]["label"] + "."))
        )
        if part or inside:
            parents[len(found)] = parent
            found.append(
                {
                    **_header(match.group(1) if inside else found[parent]["label"] + part.group(1).lower(), cell),
                    "parent": found[parent]["label"],
                    "intro": found[parent]["intro"],
                }
            )
            current = len(found) - 1
        elif match:
            # (Its heading names it, not just a section it's the first problem of, e.g. "## Goal A" then "**Problem A1**")
            if (heading := HEADING_LINE.match(_source(cell))) and match.start() < heading.end():
                headed.add(len(found))
            # (Its points and title from where it's named, not from a section heading above it in the same cell)
            label = match.group(1) or str(len(found) - len(parents) + 1)
            found.append({**_header(label, cell, _source(cell)[match.start() :]), "intro": intro})
            current = parent = len(found) - 1
            spread = _parts_in_cells(template, j) if label not in graded else None
            if spread:
                offset, starts = spread
                item_cells.update(starts)
                if offset is not None:
                    # Part 1 starts in the header cell, e.g. "**Problem A1** (20 points) 1. (5 pts) ..."
                    text = _source(cell)[offset:]
                    parents[len(found)] = parent
                    found.append(
                        {
                            **_header(f"{label}.1", cell, PART_ITEM.sub("", text, count=1)),
                            "parent": label,
                            "intro": intro,
                        }
                    )
                    cut[j] = (offset, parent)
                    current = len(found) - 1
        elif _is_heading(cell):
            current = parent = None
            intro = []
        region.append(current)
        if current is None:
            intro.append(cell)

    statement_words = []
    # Problems with numbered parts: their context, their parts, and the cell that numbers them
    numbered: dict[int, tuple[list[dict], list[str], dict]] = {}
    # The section each problem is in (problems in one share its introduction)
    sections = {i: id(p["intro"]) for i, p in enumerate(found)}
    for i, problem in enumerate(found):
        statement = [
            {**c, "source": _source(c)[cut[j][0] :]} if j in cut else c
            for j, (c, r) in enumerate(zip(template, region, strict=True))
            if r == i
        ]
        # A problem whose part 1 starts partway through its header cell: what the cell says before it
        statement += [{**template[j], "source": _source(template[j])[:at]} for j, (at, p) in cut.items() if p == i]
        problem["statement"] = [_simplify(c) for c in statement]
        problem["intro"] = [_simplify(c) for c in problem["intro"]]
        problem["responses"] = []
        statement_words.append(_words(" ".join(_source(c) for c in statement)))
        # (Not a part's numbered items: problems go two levels deep at most)
        if i not in parents and (split := _split_statement(statement)):
            numbered[i] = split
    for i, p in parents.items():
        # What the problem it's part of says before its first part, e.g. which data to use
        found[i]["context"] = found[p]["statement"]
    for i, problem in enumerate(found):
        parent_title = found[parents[i]]["title"] if i in parents else ""
        problem["extra_credit"] = bool(EXTRA_CREDIT.search(problem["title"]) or EXTRA_CREDIT.search(parent_title))
    # A problem with parts (e.g. "**Problem A1**" then "**A1.1**", ...) is graded by its parts, so isn't one itself:
    # cells under it before its first part (e.g. a note on the parts) go with its first part
    first_part: dict[int, int] = {}
    for i, p in parents.items():
        first_part.setdefault(p, i)
    indexes = {p["label"]: i for i, p in enumerate(found)}

    def place(cells: list[dict], guesses: dict) -> dict[int, list[tuple[dict, int | None]]]:
        """Which problem (by index) each of a student's cells is in, with the template cell it edits, if it's an
        edited version of one. Cells placed only by guessing (as their problem's heading is gone) go in `guesses`,
        by cell key."""
        # Problems whose heading they deleted, so their answers to it can't be placed by position
        keys = {_key(c) for c in cells}
        headless = [i for i, p in enumerate(found) if p["header"] not in keys]
        by_problem: dict[int, list[tuple[dict, int | None]]] = {}
        previous = None  # The problem the last cell placed by guessing went to
        named, after = None, None  # The problem their own header named, and where in the template that was
        for positions, cell, edits in _student_cells(template, cells):
            problem_index = next((region[i] for i in positions if region[i] is not None), None)
            # A header of their own for a problem (e.g. "**Problem B2**", after they deleted or moved the problem's
            # statement) puts it and the cells after it in that problem, until the template's cells take over again
            if positions[:1] != after:
                named = None
            # (In code, only in a comment that starts it, e.g. "# TODO 2")
            commented = cell["cell_type"] == "markdown" or _source(cell).lstrip().startswith("#")
            header = NAMES_PROBLEM.match(_source(cell)) if edits is None and commented else None
            if header and (header.group(1) or header.group(2)).upper() in indexes:
                named, after = indexes[(header.group(1) or header.group(2)).upper()], positions[:1]
            if named is not None:
                problem_index = named
            problem_index = first_part.get(problem_index, problem_index)
            if problem_index is None and headless:
                problem_index = _guess_problem(_source(cell), headless, indexes, statement_words)
                problem_index = first_part.get(problem_index, problem_index)
                if problem_index is None:
                    problem_index = previous
                previous = problem_index
                if problem_index is not None:
                    guesses[_key(cell)] = found[problem_index]["label"]
            if problem_index is not None:
                by_problem.setdefault(problem_index, []).append((cell, edits))
        return by_problem

    guessed: dict[int, dict[tuple[str, str], str]] = {}
    in_part: dict[int, dict[tuple[str, str], str]] = {}
    splits = storage.read_json(assignment_dir / SPLITS_FILE, {}).get("splits", {})
    # The version of each student's notebook shown (and graded), and the other one, if they submitted both
    shown: dict[int, list[dict] | None] = {}
    sources: dict[int, str] = {}
    others: dict[int, tuple[str, list[dict]]] = {}
    for s in sorted(submissions, key=lambda s: s["user"]["name"]):
        cells, exported = loaded[s["user_id"]]
        guesses: dict = {}
        by_problem = place(cells or [], guesses)
        shown[s["user_id"]], sources[s["user_id"]], other = cells, "ipynb", None
        if exported is not None:
            # Their .html export, if it shows clearly more of their work (e.g. they submitted an .ipynb they hadn't
            # run, or saved before finishing)
            html_guesses: dict = {}
            by_html = place(exported, html_guesses)
            if _informative(by_html) > 1.1 * _informative(by_problem) + 100:
                by_problem, by_html, guesses = by_html, by_problem, html_guesses
                shown[s["user_id"]], sources[s["user_id"]] = exported, "html"
                others[s["user_id"]] = ("ipynb", cells or [])
            else:
                others[s["user_id"]] = ("html", exported)
            other = by_html
        if guesses:
            guessed[s["user_id"]] = guesses
        for i, problem in enumerate(found):
            raw = [cell for cell, _ in by_problem.get(i, [])]
            response = {
                "user_id": s["user_id"],
                "name": s["user"]["name"],
                "late": s.get("late", False),
                "has_notebook": cells is not None,
                # Code cells where their .html export and .ipynb differ, across the whole notebook
                "html_mismatches": html_mismatches(cells),
                "cells": [_simplify(c) for c in raw],
                # Which version of their notebook these cells are from: their .ipynb, or their .html export
                "source": sources[s["user_id"]],
            }
            # The other version's cells for the problem, where they say something different
            if other is not None:
                theirs = [_simplify(c) for c, _ in other.get(i, [])]
                if _says(theirs) != _says(response["cells"]):
                    response["other"] = {"source": others[s["user_id"]][0], "cells": theirs}
            if i in numbered:
                context, parts = numbered[i][0], numbered[i][1]
                context_text = " ".join(c["source"] for c in context)
                # A cell that repeats the parts' questions (e.g. the problem's statement, which they typed their
                # answers into) split where each question starts
                fixed: dict[int, int] = {}  # Cells' parts, by index in the response
                simple, keys = [], []
                # (Their text for it, besides a header of their own naming the problem, e.g. "**Problem B1**")
                prose = [
                    c
                    for c, _ in by_problem.get(i, [])
                    if c["cell_type"] == "markdown"
                    and not (NAMES_PROBLEM.match(_source(c)) and len(_words(_source(c))) <= 2)
                ]
                for cell, edits in by_problem.get(i, []):
                    whole = edits is not None or bool(NAMES_PROBLEM.match(_source(cell))) or prose == [cell]
                    split = _split_by_questions(problem["label"], parts, context_text, cell, whole)
                    if split:
                        for k, piece in split:
                            if k is not None:
                                fixed[len(simple)] = k
                            simple.append(piece)
                            keys.append(_key(cell))
                    else:
                        simple.append(_simplify(cell))
                        keys.append(_key(cell))
                response["cells"] = simple
                # The model's split (a cell can answer several parts), if it's split these very cells, or else one by
                # matching words
                saved = splits.get(problem["label"], {}).get(str(s["user_id"]), {})
                ids = [cell_id(c) for c in response["cells"]]
                if ids and all(cid in saved for cid in ids):
                    assigned = [_part_list(saved[cid], len(parts)) for cid in ids]
                    response["split_by"] = "model"
                else:
                    # (Cells not split from one repeating the questions, on their own: they may be the code for
                    # answers written into the questions, so come after all of them)
                    loose = [k for k in range(len(simple)) if k not in fixed]
                    guessed_parts = dict(zip(loose, _assign_parts([simple[k] for k in loose], parts), strict=True))
                    assigned = [[guessed_parts.get(k, 0)] for k in range(len(simple))]
                    response["split_by"] = "words"
                assigned = [[fixed[k]] if k in fixed else a for k, a in enumerate(assigned)]
                response["parts"] = [
                    [c for c, a in zip(response["cells"], assigned, strict=True) if k in a] for k in range(len(parts))
                ]
                for key, a in zip(keys, assigned, strict=True):
                    in_part.setdefault(s["user_id"], {}).setdefault(key, f"{problem['label']}.{a[0] + 1}")
            problem["responses"].append(response)

    # Headers no one answered under (e.g. a section intro that mentions a problem) aren't problems
    answered = {i for i, p in enumerate(found) if any(r["cells"] for r in p["responses"])}

    # In each section, which problem each student's cells answer: as the model placed them (see ai.py), where it
    # has, checking the notebook's layout, or else as the layout does. A section with one problem goes in with the
    # one after it (or before), so that problem is checked too. (Problems with numbered parts aren't in these.)
    groups: list[list[int]] = []
    for i in sorted(answered - set(numbered)):
        last = groups[-1] if groups else None
        if last and len(last) < MAX_SECTION and (sections[i] == sections[last[-1]] or len(last) < 2):
            last.append(i)
        else:
            groups.append([i])
    if len(groups) > 1 and len(groups[-1]) < 2:
        last = groups.pop()
        groups[-1] += last
    for members in (m for m in groups if len(m) > 1):
        key = f"section:{found[members[0]]['label']}"
        for m in members:
            found[m]["section"] = key
        for k, first in enumerate(found[members[0]]["responses"]):
            placed = [(m, c) for m in members for c in found[m]["responses"][k]["cells"]]
            saved = splits.get(key, {}).get(str(first["user_id"]), {})
            ids = [cell_id(c) for _, c in placed]
            by_model = bool(ids) and all(cid in saved for cid in ids)
            for m in members:
                found[m]["responses"][k]["placed_by"] = "model" if by_model else "layout"
                if by_model:
                    found[m]["responses"][k]["cells"] = []
            for (m, cell), cid in zip(placed, ids, strict=True) if by_model else ():
                targets = [members[t] for t in _part_list(saved[cid], len(members))]
                for t in targets:
                    found[t]["responses"][k]["cells"].append(
                        cell if t == m else {**cell, "moved_from": found[m]["label"]}
                    )
                key_of_cell = (cell["type"], " ".join(cell["source"].split()))
                in_part.setdefault(first["user_id"], {})[key_of_cell] = found[targets[0]]["label"]
    # A problem with numbered parts is a problem per part. Its statement goes with its first part.
    shown_in = [first_part.get(r, r) for r in region]
    labels = [
        None if r not in answered else f"{found[r]['label']}.1" if r in numbered else found[r]["label"]
        for r in shown_in
    ]
    for problem in found:
        problem.pop("header")
    problems = []
    for i in sorted(answered):
        problems += _part_problems(found[i], *numbered[i][:2]) if i in numbered else [found[i]]
    return _Parsed(problems, template, labels, shown, guessed, in_part, sources, others)


def _header(label: str, cell: dict, text: str | None = None) -> dict:
    """A problem, as found at its header cell: its title and points from the cell's `text` (by default, all of it)."""
    text = _source(cell) if text is None else text
    points = POINTS.search(text)
    return {
        "label": label,
        "title": _title(text),
        "points": float(points.group(1)) if points else None,
        "header": _key(cell),
    }


def _parts_in_cells(template: list[dict], start: int) -> tuple[int | None, dict[int, int]] | None:
    """Where the problem whose header is template cell `start` has its numbered parts, if they start cells of their
    own (e.g. "### 2. (3 points) ..." after "## Problem 1"), as (where in the header cell part 1 starts, if it starts
    there rather than in a cell of its own; the cells that start the other parts, by index, with their numbers). None
    if it has fewer than two such parts, or if they're all in its header cell (see `_split_statement`)."""
    in_header = []
    for match in PART_ITEM.finditer(_source(template[start])):
        if int(match.group(1)) == len(in_header) + 1:
            in_header.append(match)
    if len(in_header) > 1:
        return None
    starts: dict[int, int] = {}
    for j in range(start + 1, len(template)):
        cell = template[j]
        if cell["cell_type"] != "markdown":
            continue
        item = CELL_ITEM.match(_source(cell))
        if item and int(item.group(1)) == len(in_header) + len(starts) + 1:
            starts[j] = int(item.group(1))
        elif _is_heading(cell) or LABEL_HEADER.match(_source(cell)) or PROBLEM_HEADER.search(_source(cell)):
            break  # The next problem, or section
    if not starts or len(in_header) + len(starts) < 2:
        return None
    return (in_header[0].start() if in_header else None), starts


def neighbors(found: list[dict], index: int, user_id: int) -> list[dict]:
    """A student's responses to the problems just before and after `found[index]`, each {label, title, cells}, for
    context: they may have answered this problem (or part of it) under one of those. Leaves out ones they left blank."""
    near = []
    for problem in found[max(index - 1, 0) : index] + found[index + 1 : index + 2]:
        cells = next((r["cells"] for r in problem["responses"] if r["user_id"] == user_id), [])
        if cells:
            near.append({"label": problem["label"], "title": problem["title"], "cells": cells})
    return near


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z_][a-z0-9_]{2,}", text.lower()) if w not in COMMON_WORDS}


def _guess_problem(
    source: str, candidates: list[int], indexes: dict[str, int], statement_words: list[set]
) -> int | None:
    """Which of these problems a student's cell answers, when they deleted its heading: the one it names (e.g.
    "# TODO 2"), or else the one whose statement it shares the most words with, if it shares at least three."""
    for match in PROBLEM_MARKER.finditer(source):
        index = indexes.get(match.group(1) or match.group(2))
        if index in candidates:
            return index
    words = _words(source)
    shared = {i: len(words & statement_words[i]) for i in candidates}
    best = max(shared, key=shared.get, default=None)
    return best if best is not None and shared[best] >= 3 else None


# ---- Problems with numbered parts ("1. (4pt) How many...? 2. (6pt) ..."), split into a problem per part ----

# The model's placing of students' cells (see ai.py), per assignment: in the parts of a problem with numbered parts
# (by its label), and in the problems of a section ("section:" and its first problem's label), as
# {"splits": {key: {user ID: {cell ID: [indexes of the parts or problems it's in]}}}}
SPLITS_FILE = "parts.json"


def cell_id(cell: dict) -> str:
    """Identifies a (simplified) cell by its type and source, to remember which part it's in."""
    return hashlib.sha256(f"{cell['type']}\0{' '.join(cell['source'].split())}".encode()).hexdigest()[:16]


def _part_list(saved: int | list[int], n: int) -> list[int]:
    """The parts (by index, of n) a saved split puts a cell in: one, or (as the model can say) several."""
    parts = sorted({min(max(k, 0), n - 1) for k in (saved if isinstance(saved, list) else [saved])})
    return parts or [0]


def save_split(assignment_id: int, label: str, user_id: int, cells: list[dict], assigned: list[list[int]]) -> None:
    """Remembers which parts of a problem with numbered parts (by index), or which problems of a section (`label`
    "section:..."), each of a student's cells is in."""
    path = storage.assignment_dir(assignment_id) / SPLITS_FILE
    saved = storage.read_json(path, {})
    split = {cell_id(c): k for c, k in zip(cells, assigned, strict=True)}
    saved.setdefault("splits", {}).setdefault(label, {})[str(user_id)] = split
    storage.write_json(path, saved)


def _numbered_parts(text: str) -> tuple[str, list[str]] | None:
    """A statement's text before its numbered items, and each item's text, if it has items numbered 1, 2, 3, ... (at
    least two). Text after the last item goes with it."""
    run: list[re.Match] = []
    for match in PART_ITEM.finditer(text):
        if int(match.group(1)) == len(run) + 1:
            run.append(match)
    if len(run) < 2:
        return None
    bounds = [m.start() for m in run] + [len(text)]
    return text[: run[0].start()], [text[a:b].strip() for a, b in pairwise(bounds)]


def _split_statement(statement: list[dict]) -> tuple[list[dict], list[str], dict] | None:
    """A problem's statement (template cells) split into its numbered items and the rest (simplified cells), which
    every part shares as context, if one of its markdown cells numbers its parts; and that cell."""
    for i, cell in enumerate(statement):
        found = _numbered_parts(_source(cell)) if cell["cell_type"] == "markdown" else None
        if found:
            before, items = found
            context = [_simplify(c) for c in statement[:i]]
            if before.strip():
                context.append({"type": "markdown", "source": before.strip()})
            return context + [_simplify(c) for c in statement[i + 1 :]], items, cell
    return None


def _question(item: str) -> re.Pattern | None:
    """Matches the start of a numbered part's question, e.g. "How many different countries are listed" for
    "1. (4pt) How many different countries are listed here in data?", however it's numbered or formatted."""
    first = POINTS.sub("", PART_ITEM.sub("", item, count=1)).strip().split("\n")[0]
    words = re.findall(r"\w+", first)[:6]
    return re.compile(r"\W+".join(map(re.escape, words)), re.IGNORECASE) if len(words) >= 3 else None


def _split_by_questions(
    label: str, items: list[str], context: str, cell: dict, whole: bool
) -> list[tuple[int | None, dict]] | None:
    """A student's markdown cell for problem `label`, split into pieces each (its part's index, simplified cell):

    - where it repeats the numbered parts' questions (two or more), e.g. the problem's statement they typed their
      answers into, or copied
    - or else where its lines start with the problem's parts by label, e.g. "Response B2.6"
    - or else, if it's evidently all their answers to the `whole` problem (e.g. it starts "**Problem B1**", or it's
      their only text for it), where its lines start "1.", "**2.**", ...

    What comes before the first piece goes in one of its own (part None: unknown), unless it's mostly the problem's
    own text before its parts (`context`).
    """
    if cell["cell_type"] != "markdown":
        return None
    text = _source(cell)

    def increasing(marks: list[tuple[int, int]]) -> bool:
        return all(0 <= k < len(items) for k, _ in marks) and all(a < b for (a, _), (b, _) in pairwise(marks))

    starts: list[tuple[int, int]] = []  # Where each piece starts, with its part
    for k, item in enumerate(items):
        pattern = _question(item)
        match = pattern.search(text, starts[-1][1] + 1 if starts else 0) if pattern else None
        if match:
            starts.append((k, text.rfind("\n", 0, match.start()) + 1))
    if len(starts) < 2:
        starts = [
            (int(m.group(3)) - 1, m.start())
            for m in LINE_PART.finditer(text)
            if m.group(2).upper() == label.upper() or (m.group(1) and m.group(2) == re.sub(r"\D", "", label))
        ]
        starts = starts if increasing(starts) else []
    if not starts and whole:
        starts = [(int(m.group(1)) - 1, m.start()) for m in LINE_MARKER.finditer(text)]
        starts = starts if len(starts) >= 2 and starts[0][0] == 0 and increasing(starts) else []
    if not starts:
        return None
    pieces: list[tuple[int | None, dict]] = []
    before = _words(text[: starts[0][1]])
    if len(before - _words(context)) > len(before) / 5:
        pieces.append((None, {"type": "markdown", "source": text[: starts[0][1]].strip()}))
    for (k, a), (_, b) in pairwise([*starts, (None, len(text))]):
        pieces.append((k, {"type": "markdown", "source": text[a:b].strip()}))
    return pieces


def _part_marker(cell: dict) -> int | None:
    """The part number a student's (simplified) cell starts with, if any. In code, only in a comment, e.g. "# 2."."""
    if cell["type"] == "code" and not cell["source"].lstrip().startswith("#"):
        return None
    match = PART_MARKER.match(cell["source"])
    return int(match.group(1)) if match else None


def _cell_words(cell: dict) -> set[str]:
    """The words in a (simplified) cell and the start of each of its outputs."""
    outputs = [o.get("plain") or o["data"] for o in cell.get("outputs", []) if o["kind"] != "image"]
    return _words(" ".join([cell["source"], *(o[:500] for o in outputs)]))


def _assign_parts(cells: list[dict], parts: list[str], markers: bool = True) -> list[int]:
    """Which of a problem's numbered parts (by index) each of a student's (simplified) cells for it answers.

    A cell starting with a part's number (e.g. "**2.**" or "# Q2") is in that part, and parts only go forward. The
    other cells are each put in the part, of those possible, whose text they share the most words with (rarer words
    counting more), or else the earlier one. A student who numbered nothing has their cells spread evenly over the
    parts where words don't decide it. (`markers=False` ignores numbers, for testing how well words alone do.)
    """
    n, m = len(parts), len(cells)
    if not m:
        return []
    part_words = [_words(p) for p in parts]
    counts = Counter(w for words in part_words for w in words)
    sim = [[sum(1 / counts[w] for w in _cell_words(c) & words) for words in part_words] for c in cells]
    fixed: dict[int, int] = {}
    current = 0
    for i, cell in enumerate(cells):
        number = _part_marker(cell) if markers else None
        if number is not None and current <= number - 1 < n:
            fixed[i] = current = number - 1
    spread = 0.0 if fixed else SPREAD

    # Best total score with cell i in part k, over parts that never go back
    worst = float("-inf")
    best = [[worst] * n for _ in range(m)]
    back = [[0] * n for _ in range(m)]
    for i in range(m):
        for k in range(n):
            if fixed.get(i, k) != k:
                continue
            score = sim[i][k] - spread * abs((i + 0.5) / m - (k + 0.5) / n)
            if i == 0:
                best[i][k] = score
                continue
            j = max(range(k + 1), key=lambda j: best[i - 1][j])
            if best[i - 1][j] > worst:
                best[i][k], back[i][k] = best[i - 1][j] + score, j
    k = max(range(n), key=lambda k: best[m - 1][k])
    assigned = [k]
    for i in range(m - 1, 0, -1):
        k = back[i][k]
        assigned.append(k)
    return assigned[::-1]


def _part_problems(problem: dict, context: list[dict], items: list[str]) -> list[dict]:
    """A problem per numbered part of `problem`, labelled after it (e.g. "B2.1"), with each student's cells for that
    part as their response, and all their cells for `problem` as its `whole`."""
    return [
        {
            "label": f"{problem['label']}.{k + 1}",
            "title": _title(PART_ITEM.sub("", text, count=1)),
            "points": float(points.group(1)) if (points := POINTS.search(text)) else None,
            "statement": [{"type": "markdown", "source": text}],
            "intro": problem["intro"],
            "context": [*problem.get("context", []), *context],
            "parent": problem["label"],
            "extra_credit": problem["extra_credit"] or bool(EXTRA_CREDIT.search(_title(text))),
            "responses": [
                {
                    **{key: value for key, value in r.items() if key != "parts"},
                    "cells": r["parts"][k],
                    "whole": r["cells"],
                }
                for r in problem["responses"]
            ],
        }
        for k, text in enumerate(items)
    ]
