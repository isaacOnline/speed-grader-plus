"""Answer keys: one per assignment in the course's answer-keys/ folder, shown beside responses as you grade, and
which Process with AI compares responses with.

Each key copies its assignment's problem statements word for word, and follows each with the answer (code, its
output, and text) and a *Grading:* block saying what a correct response needs, what else is fine, and what isn't a
mistake (see docs/answer-keys.md). A key's first markdown line names its assignment, as Canvas does, e.g.
"# IMT 573 | Lab-4: Coin toss (solutions)" for the assignment "Lab-4: Coin toss".

A key can be a Jupyter notebook (.ipynb, saved with its outputs), Markdown (.md), LaTeX (.tex) (see documents.py), or
a marimo notebook (.py). marimo keys are run once and saved with their outputs (`uv run src/answer_keys.py`), to
answer-keys/exported/, which the app reads.
"""

import html
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import config
import documents

# Most of one output kept in a key's text
MAX_OUTPUT_CHARS = 1_500


def _words(text: str) -> str:
    """Text reduced to lowercase words, for finding a problem's statement in a key regardless of formatting."""
    return " ".join(re.findall(r"[a-z0-9]+", html.unescape(re.sub(r"<[^>]+>", " ", text)).lower()))


def _join(text: str | list[str]) -> str:
    return "".join(text) if isinstance(text, list) else text


def _table_text(fragment: str) -> str:
    """An HTML output (e.g. a data frame's table) as plain text, a row per line."""
    fragment = re.sub(r"</t[hd]>", " | ", fragment)
    fragment = re.sub(r"</tr>|<br\s*/?>|</p>|</caption>", "\n", fragment)
    text = html.unescape(re.sub(r"<[^>]+>", "", fragment))
    return "\n".join(line.strip(" |") for line in text.splitlines() if line.strip(" |"))


def _cell_text(cell: dict) -> str:
    """A key's cell as markdown for the model: text as it reads, code with its outputs (plots as a note)."""
    source = _join(cell.get("source", ""))
    if cell["cell_type"] == "markdown":
        return source.strip()
    shown = []
    for output in cell.get("outputs", []):
        data = output.get("data") or {}
        if output.get("output_type") == "stream":
            shown.append(("text", _join(output.get("text", ""))))
        elif "text/markdown" in data:
            shown.append(("markdown", _join(data["text/markdown"])))
        elif "image/png" in data or "image/svg+xml" in data:
            shown.append(("text", "[a plot]"))
        elif "text/html" in data:
            shown.append(("text", _table_text(_join(data["text/html"]))))
        elif "text/plain" in data:
            shown.append(("text", _join(data["text/plain"])))
    if source.lstrip().startswith("mo.md("):  # Text computed from the results: just what it says
        return "\n\n".join(text.strip() for _, text in shown).strip()
    parts = [f"```python\n{source.strip()}\n```"]
    for kind, text in shown:
        text = text.strip()
        if len(text) > MAX_OUTPUT_CHARS:
            text = text[:MAX_OUTPUT_CHARS] + "\n[... truncated]"
        parts.append(text if kind == "markdown" else f"Output:\n```\n{text}\n```")
    return "\n\n".join(parts)


# ---- marimo's outputs, which it exports as its own HTML elements (shown by its front end), as plain HTML ----

_ATTRIBUTE = re.compile(r"""([\w-]+)=(?:'([^']*)'|"([^"]*)")""")
_TABS = re.compile(r"<marimo-tabs\b([^>]*)>")
_TAB = re.compile(r"""<div data-kind=['"]tab['"]>""")
_MIME = re.compile(r"<marimo-mime-renderer\b([^>]*)>\s*</marimo-mime-renderer>")
_CALLOUT = re.compile(r"<marimo-callout-output\b([^>]*)>\s*</marimo-callout-output>")
# Any other of its elements' tags (e.g. a UI element's wrapper, or a button), dropped, keeping what's in them
_OTHER = re.compile(r"</?marimo-[\w-]+\b[^>]*>")


def _attributes(tag: str) -> dict:
    """A marimo element's attributes, by name: each a value in JSON, HTML-escaped."""
    found = {}
    for name, single, double in _ATTRIBUTE.findall(tag):
        value = html.unescape(single or double)
        try:
            found[name] = json.loads(value)
        except json.JSONDecodeError:
            found[name] = value
    return found


def _mime_html(attributes: dict) -> str:
    """What a `marimo-mime-renderer` shows (e.g. a plot in `mo.vstack`), as HTML."""
    return _data_html(str(attributes.get("data-mime", "")), attributes.get("data-data", ""))


def _data_html(mime: str, data: object) -> str:
    """Some data of a MIME type as HTML."""
    if mime == "application/vnd.marimo+mimebundle":
        bundle = json.loads(data) if isinstance(data, str) else data
        for preferred in ("image/png", "image/svg+xml", "image/jpeg", "text/html", "text/markdown", "text/plain"):
            if preferred in bundle:
                return _data_html(preferred, bundle[preferred])
        return ""
    if mime.startswith("image/"):
        source = str(data) if str(data).startswith("data:") else f"data:{mime};base64,{data}"
        return f'<img src="{html.escape(source)}" alt="Plot">'
    if mime == "text/plain":
        return f"<pre>{html.escape(str(data))}</pre>"
    return plain_html(str(data))


def plain_html(page: str) -> str:
    """HTML marimo exported, with its own elements turned into plain HTML: tabs (`mo.ui.tabs`) one after another
    under their names, plots and other outputs it renders itself as themselves, callouts as quotes, and controls
    (e.g. buttons) left out."""
    while match := _TABS.search(page):
        rest = page[match.end() :]
        for name in _attributes(match.group(1)).get("data-tabs") or []:
            rest = _TAB.sub(f"<p><strong>{plain_html(str(name))}</strong></p><div>", rest, count=1)
        page = page[: match.start()] + rest
    page = _MIME.sub(lambda m: _mime_html(_attributes(m.group(1))), page)
    page = _CALLOUT.sub(
        lambda m: f"<blockquote>{plain_html(str(_attributes(m.group(1)).get('data-html') or ''))}</blockquote>", page
    )
    return _OTHER.sub("", page)


def _plain_outputs(cell: dict) -> dict:
    """A key's cell with marimo's elements in its outputs as plain HTML (see `plain_html`). Some it exports as
    text/markdown, HTML-escaped (e.g. tabs), which it turns into HTML."""
    outputs = []
    for output in cell.get("outputs", []):
        data = output.get("data") or {}
        if "&lt;marimo-" in (text := _join(data.get("text/markdown", ""))):
            data = {"text/html": plain_html(html.unescape(text))}
        elif "<marimo-" in (text := _join(data.get("text/html", ""))):
            data = {**data, "text/html": plain_html(text)}
        outputs.append({**output, "data": data} if "data" in output else output)
    return {**cell, "outputs": outputs} if "outputs" in cell else cell


# Each run key's cells, with when the file was last changed, by path
_loaded: dict[Path, tuple[int, list[dict]]] = {}


def _cells(path: Path) -> list[dict]:
    """A key's cells (read again only once it's changed), with marimo's outputs as plain HTML."""
    changed = path.stat().st_mtime_ns
    if path not in _loaded or _loaded[path][0] != changed:
        _loaded[path] = (changed, [_plain_outputs(c) for c in documents.cells(path)])
    return _loaded[path][1]


def _exported_dir() -> Path:
    return config.course().answer_keys / "exported"


# Folders in answer-keys/ that aren't keys as you wrote them
_NOT_KEYS = {"exported", "__marimo__", ".ipynb_checkpoints"}


def sources() -> list[Path]:
    """Every marimo key in the course's answer-keys/ folder (and folders in it, e.g. labs/), as written: the keys that
    need running."""
    folder = config.course().answer_keys
    return sorted(path for path in folder.rglob("*.py") if not _NOT_KEYS & set(path.relative_to(folder).parts))


def _keys() -> list[Path]:
    """Every key the app reads: marimo keys as run (in exported/), and keys written as notebooks, Markdown or LaTeX."""
    folder = config.course().answer_keys
    written = [
        path
        for path in folder.rglob("*")
        if path.is_file()
        and documents.is_document(relative := path.relative_to(folder))
        and not _NOT_KEYS & set(relative.parts)
    ]
    return sorted(_exported_dir().glob("*.ipynb")) + sorted(written)


def _target(source: Path) -> Path:
    return _exported_dir() / f"{source.stem}.ipynb"


def stale() -> list[Path]:
    """Keys changed since they were last run (or never run), so the app doesn't see those changes yet."""
    return [s for s in sources() if not _target(s).exists() or _target(s).stat().st_mtime < s.stat().st_mtime]


def _exported(assignment_name: str) -> tuple[Path, list[dict]] | None:
    """The key for an assignment (a marimo key's run copy), and its cells, if there is one."""
    name = _words(assignment_name)
    for path in _keys():
        cells = _cells(path)
        # Its title, e.g. "# IMT 573 | Lab-4: Coin toss (solutions)", in the first markdown cell
        title = next((_join(c["source"]).strip().split("\n")[0] for c in cells if c["cell_type"] == "markdown"), "")
        if name and name in _words(title):
            return path, cells
    return None


def status(assignment_name: str, problems: list[dict]) -> dict:
    """What there is of an assignment's key: {path (as you wrote it, or a marimo key's run copy without its source;
    None if there's no key), stale (whether a marimo key changed since it was run), missing (the labels of the problems
    it doesn't cover, whose statements it doesn't copy)}."""
    found = _exported(assignment_name)
    if found is None:
        return {"path": None, "stale": False, "missing": []}
    exported, cells = found
    source = next((s for s in sources() if _target(s) == exported), None)
    covered = _ranges([_cell_text(c) for c in cells], problems)
    return {
        "path": str((source or exported).relative_to(config.ROOT)),
        "stale": source in stale(),
        "missing": [p["label"] for p in problems if p["label"] not in covered],
    }


def _find(words: list[str], cells: list[dict], start: int, end: int) -> int | None:
    """The first of a key's cells (given as words), from `start` up to `end`, that has the start of these cells' text
    (e.g. a problem's statement), or failing that (e.g. if the key words its heading differently) some a little
    later in it."""
    text = _words(" ".join(c["source"] for c in cells if c["type"] == "markdown")).split()
    probes = [text[skip : skip + length] for skip in (0, 4) for length in (30, 15, 8)]
    for probe in (" ".join(p) for p in probes if len(p) >= 6):
        found = next((i for i in range(start, end) if probe in words[i]), None)
        if found is not None:
            return found
    return None


def _ranges(texts: list[str], problems: list[dict]) -> dict[str, tuple[int, int]]:
    """Which of a key's cells (given as text) are each problem's, by label, as (start, end) indexes: from the one
    with its statement up to the next problem's. The first part of a problem starts with what that problem says
    before its parts (e.g. "**Problem A2** (40 points) ..." before A2.1), and any code with it."""
    words = [_words(t) for t in texts]
    starts: dict[str, int] = {}
    # Where each problem's key begins, if it's the first part of a problem: what that problem says before its parts
    begins: dict[str, int] = {}
    position = 0
    for problem in problems:
        found = _find(words, problem["statement"], position, len(texts))
        if found is None:
            continue
        before = _find(words, problem["context"], position + 1, found + 1) if problem.get("context") else None
        starts[problem["label"]] = found
        begins[problem["label"]] = found if before is None else before
        position = found
    ordered = sorted(starts.items(), key=lambda item: item[1])
    # (Problems that share a cell, e.g. parts listed together, share it and the cells up to the next problem's)
    ranges = {}
    for k, (label, start) in enumerate(ordered):
        after = [(begins[other], s) for other, s in ordered[k + 1 :] if s > start]
        end = (after[0][0] if after[0][0] > start else after[0][1]) if after else len(texts)
        ranges[label] = (begins[label], end)
    return ranges


def needed(key: str) -> list[str]:
    """What a problem's key says a correct response needs, one checkable thing each: the items under "Needed:" in its
    grading notes (all of them, if it has several, e.g. for a problem whose parts the key grades one by one), e.g.
    "Calculates a 95% CI, which should be around [−0.6 cm, 0.6 cm]."."""
    items: list[str] = []
    inside = code = False
    for line in key.splitlines():
        # (Not in a code cell, whose source can include the notes it shows, e.g. `mo.md(f"...")` after some code)
        if line.startswith("```"):
            code = not code
            inside = False
        elif code:
            continue
        elif line.startswith("- **Needed:**"):
            inside = True
            if rest := line.removeprefix("- **Needed:**").strip():  # (Written as one item, after the label)
                items.append(rest)
        elif inside and line.startswith("  - "):
            items.append(line[4:].strip())
        elif inside and line.startswith("  ") and items:  # An item's next line
            items[-1] += " " + line.strip()
        else:
            inside = False
    return items


def problem_keys(assignment_name: str, problems: list[dict]) -> dict[str, str]:
    """The key's text for each problem, by label (see `_ranges`). Problems the key doesn't cover (or every problem,
    without a key) are left out."""
    found = _exported(assignment_name)
    if not found:
        return {}
    texts = [_cell_text(c) for c in found[1]]
    return {
        label: "\n\n".join(t for t in texts[start:end] if t).strip()
        for label, (start, end) in _ranges(texts, problems).items()
    }


def problem_key_cells(assignment_name: str, problems: list[dict]) -> dict[str, list[dict]]:
    """Like `problem_keys`, but each problem's key as its notebook cells (with their outputs), to show."""
    found = _exported(assignment_name)
    if not found:
        return {}
    cells = found[1]
    ranges = _ranges([_cell_text(c) for c in cells], problems)
    return {label: cells[start:end] for label, (start, end) in ranges.items()}


def _blocks(markdown: str) -> list[str]:
    """A markdown cell's paragraphs (split at blank lines, keeping fenced code whole)."""
    blocks: list[str] = []
    current: list[str] = []
    fenced = False
    for line in markdown.strip().splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if line.strip() or fenced:
            current.append(line)
        elif current:
            blocks.append("\n".join(current))
            current = []
    return [*blocks, "\n".join(current)] if current else blocks


def split_question(cells: list[dict], problem: dict) -> tuple[list[str], list[dict]]:
    """A problem's key cells, split into the problem as the key copies it, as markdown paragraphs, and the rest (the
    answer). The problem is the key's paragraphs, from the start, that copy what the problem says before its parts
    (if it's the first part of one) or its statement, up to the first thing after its statement that isn't from it.
    Anything else before then (e.g. a note on grading the whole assignment) stays with the answer, in its place."""

    def copied(of: list[dict] | None) -> Callable[[str], bool]:
        """Whether a paragraph (as words, with a space on each side) copies one of these cells': all of one of their
        paragraphs, or, if it's a few words long, part of one (a short one can be a word that's in the problem
        too, e.g. an answer like "`quote`")."""
        markdown = [c["source"] for c in of or [] if c["type"] == "markdown"]
        paragraphs = {f" {_words(b)} " for m in markdown for b in _blocks(m)}
        joined = f" {_words(' '.join(markdown))} "
        return lambda text: text in paragraphs or (len(text.split()) >= 4 and text in joined)

    in_statement_text, in_context_text = copied(problem["statement"]), copied(problem.get("context"))
    question: list[str] = []
    answer: list[dict] = []
    in_statement = done = last_in_question = False
    for cell in cells:
        if done or cell["cell_type"] != "markdown":
            done = done or in_statement
            last_in_question = False
            answer.append(cell)
            continue
        kept = []
        for block in _blocks(_join(cell["source"])):
            text = f" {_words(block)} "
            if done:
                kept.append(block)
            elif not text.strip():  # (E.g. an image, or a rule: with what it's next to, but no rule to start)
                if last_in_question:
                    question.append(block)
                elif kept or answer or not re.fullmatch(r"[-*_\s]+", block):
                    kept.append(block)
            elif in_statement_text(text) or (in_context_text(text) and not in_statement):
                question.append(block)
                in_statement = in_statement or in_statement_text(text)
                last_in_question = True
            else:
                kept.append(block)
                done = in_statement
                last_in_question = False
        if kept:
            answer.append({**cell, "source": "\n\n".join(kept)})
    # (Without a rule above or below it, e.g. "---" between problems)
    while question and re.fullmatch(r"[-*_\s]+", question[-1]):
        question.pop()
    if question:
        question[0] = re.sub(r"\A(\s*[-*_]{3,}[ \t]*\n)+", "", question[0])
    return question, answer


def split_grading(cells: list[dict]) -> tuple[list[str], list[dict]]:
    """A problem's key (after its problem, as cells of {type, source}), split into its grading notes, as markdown
    paragraphs, and the rest. A note is the rest of its cell from "*Grading:*" (or "*Grading, throughout:*", for the
    whole assignment) on. A key that grades a problem's parts one by one, with more than one "*Grading:*", keeps
    them in place, by the parts they're for (but its notes for the whole assignment still move)."""
    own = [c for c in cells if c["type"] == "markdown" and re.search(r"^\*Grading:\*", c["source"], re.MULTILINE)]
    grading: list[str] = []
    rest = []
    for cell in cells:
        blocks = _blocks(cell["source"]) if cell["type"] == "markdown" else []
        start = next((i for i, b in enumerate(blocks) if b.startswith("*Grading")), None)
        if start is None or (blocks[start].startswith("*Grading:*") and len(own) > 1):
            rest.append(cell)
            continue
        # (Its label shows above them)
        note = [re.sub(r"\A\*Grading:\*\s*", "", blocks[start]), *blocks[start + 1 :]]
        grading.extend(b for b in note if b.strip())
        if blocks[:start]:
            rest.append({**cell, "source": "\n\n".join(blocks[:start])})
    return grading, rest


def _dependencies(path: Path) -> list[str]:
    """The packages a key's script header lists."""
    header = re.search(r"# dependencies = \[(.*?)# \]", path.read_text(), re.DOTALL)
    return re.findall(r'"([^"]+)"', header.group(1)) if header else []


def export(force: bool = False) -> None:
    """Runs every key that changed since it was last run (or with `force`, every key), saving it with its outputs to
    answer-keys/exported/, where the app reads it."""
    course = config.course()
    todo = sources() if force else stale()
    print(
        f"{course.name}: {len(sources())} answer keys in {course.answer_keys.relative_to(config.ROOT)}, "
        f"{len(todo)} to run."
    )
    _exported_dir().mkdir(parents=True, exist_ok=True)
    for path in todo:
        print(f"Running {path.relative_to(config.ROOT)}…", flush=True)
        extra = [arg for dep in _dependencies(path) if dep != "marimo" for arg in ("--with", dep)]
        command = ["uvx", "--with", "nbformat", *extra, "marimo", "export", "ipynb", "--include-outputs"]
        arguments = [*command, str(path), "-o", str(_target(path)), "-f"]
        result = subprocess.run(arguments, cwd=config.ROOT, capture_output=True, text=True, check=False)
        if result.returncode:
            print(f"  failed:\n{result.stdout[-2000:]}{result.stderr[-2000:]}", file=sys.stderr)


if __name__ == "__main__":
    export(force="--force" in sys.argv)
