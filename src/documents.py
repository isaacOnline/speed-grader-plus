"""Assignments and answer keys as notebook cells, whichever format they're written in: a Jupyter notebook (.ipynb),
Markdown (.md) or LaTeX (.tex).

Markdown and LaTeX are cut into cells as a notebook would have them: a markdown cell at each heading, and at each line
that starts a problem in bold (e.g. "**Problem A2**" or "**A2.1**"), and a code cell for each fenced code block. LaTeX
is turned into Markdown first (see `latex_to_markdown`), keeping its math as it is. They have no outputs.
"""

import json
import re
from pathlib import Path

# The formats an assignment or answer key can be written in
SUFFIXES = (".ipynb", ".md", ".tex")

# A line that starts a cell of its own: a heading, or a problem's label in bold, e.g. "**Problem A2**", "**A2.1**"
_CELL_START = re.compile(
    r"^(?:#{1,6}\s|\*\*\s*(?:(?:Problem|Question|Exercise)\s+)?[A-Z]?\d+(?:\.\d+)?\b)", re.IGNORECASE
)
_FENCE = re.compile(r"^(`{3,}|~{3,})\s*([\w+-]*)")


def is_document(path: Path) -> bool:
    """Whether a file is an assignment or key in one of the formats read here (not a copy Jupyter keeps aside)."""
    return path.suffix in SUFFIXES and not any(part.startswith(".") for part in path.parts)


def cells(path: Path) -> list[dict]:
    """A document's cells, as a notebook's: {cell_type, source, and for code, outputs}. An unreadable notebook has
    none."""
    if path.suffix == ".ipynb":
        try:
            return json.loads(path.read_text()).get("cells", [])
        except json.JSONDecodeError:
            return []
    text = path.read_text(errors="replace")
    return markdown_cells(latex_to_markdown(text) if path.suffix == ".tex" else text)


def markdown_cells(text: str) -> list[dict]:
    """Markdown cut into notebook cells (see the module's docstring)."""
    found: list[dict] = []
    lines: list[str] = []

    def close(kind: str = "markdown") -> None:
        source = "\n".join(lines).strip("\n")
        if source.strip():
            cell = {"cell_type": kind, "metadata": {}, "source": source}
            if kind == "code":
                cell |= {"outputs": [], "execution_count": None}
            found.append(cell)
        lines.clear()

    fence = None  # The fence of the code block we're in, and whether it's code to run (not, e.g., a block of output)
    for line in text.splitlines():
        if fence:
            if line.strip().startswith(fence[0]) and not line.strip().strip(fence[0][0]):
                if fence[1]:
                    close("code")
                else:
                    lines.append(line)
                fence = None
            else:
                lines.append(line)
            continue
        if match := _FENCE.match(line.strip()):
            runs = match.group(2).lower() in ("", "python", "py", "python3", "ipython", "r")
            fence = (match.group(1), runs)
            if runs:
                close()
            else:
                lines.append(line)
            continue
        if _CELL_START.match(line):
            close()
        lines.append(line)
    close("code" if fence and fence[1] else "markdown")
    return found


# ---- LaTeX, as Markdown ----

# Commands that take one argument, and how each shows its argument in Markdown
_FORMAT = {
    "textbf": "**{}**",
    "textit": "*{}*",
    "emph": "*{}*",
    "texttt": "`{}`",
    "underline": "{}",
    "textrm": "{}",
    "textsf": "{}",
    "mbox": "{}",
    "url": "{}",
}
_HEADINGS = {"section": "##", "subsection": "###", "subsubsection": "####", "paragraph": "**{}**"}
_CODE_ENVIRONMENTS = ("verbatim", "lstlisting", "minted", "Verbatim")


def _argument(text: str, start: int) -> tuple[str, int] | None:
    """The braced argument starting at text[start] ("{...}", nesting allowed), and where it ends, if there is one."""
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{" and text[i - 1] != "\\":
            depth += 1
        elif text[i] == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i], i + 1
    return None


def _replace_command(text: str, name: str, render) -> str:
    """Every `\\name{...}` (optionally starred, or with an [option]), as `render` shows its argument."""
    pattern = re.compile(rf"\\{name}\*?(?:\[[^\]]*\])?\s*(?=\{{)")
    out, position = [], 0
    while match := pattern.search(text, position):
        found = _argument(text, match.end())
        if not found:
            out.append(text[position : match.end()])
            position = match.end()
            continue
        argument, end = found
        out += [text[position : match.start()], render(argument)]
        position = end
    return "".join(out) + text[position:]


def _lists(text: str) -> str:
    """enumerate and itemize as Markdown lists: numbered ("1. ") and bulleted ("- "), nested lists indented under
    their item."""
    out: list[str] = []
    stack: list[dict] = []  # Each open list: its kind, items so far, indent, and its last item's marker's width
    for line in text.splitlines():
        stripped = line.strip()
        if match := re.match(r"\\begin\{(enumerate|itemize|description)\}", stripped):
            indent = stack[-1]["indent"] + stack[-1]["width"] if stack else 0
            stack.append({"kind": match.group(1), "count": 0, "indent": indent, "width": 0})
            out.append("" if len(stack) == 1 else None)
            continue
        if re.match(r"\\end\{(enumerate|itemize|description)\}", stripped):
            if stack:
                stack.pop()
            out.append("" if not stack else None)
            continue
        if stack and (match := re.match(r"\\item(?:\[([^\]]*)\])?\s*(.*)", stripped)):
            current = stack[-1]
            current["count"] += 1
            label, rest = match.group(1), match.group(2)
            marker = f"{current['count']}." if current["kind"] == "enumerate" and label is None else "-"
            current["width"] = len(marker) + 1
            if label is not None:
                rest = f"**{label}** {rest}"
            out.append(f"{' ' * current['indent']}{marker} {rest}".rstrip())
            continue
        if stack and stripped:
            out.append(" " * (stack[-1]["indent"] + stack[-1]["width"]) + stripped)
        else:
            out.append(line)
    return "\n".join(line for line in out if line is not None)


def latex_to_markdown(text: str) -> str:
    """A LaTeX document as Markdown: its title as the top heading, sections as headings, lists, bold, italics, code,
    links and verbatim blocks (as Python code) turned into Markdown's, and math kept as it is. Other commands are
    dropped, keeping what they enclose. Enough for an assignment or answer key, not a typesetting engine."""
    # Comments (a % not escaped), then the title, from the preamble
    text = re.sub(r"(?<!\\)%.*", "", text)
    title = _argument(text, match.end() - 1) if (match := re.search(r"\\title\s*\{", text)) else None
    if match := re.search(r"\\begin\{document\}(.*?)(?:\\end\{document\}|\Z)", text, re.DOTALL):
        text = match.group(1)
    # Code, kept apart while the rest changes
    blocks: list[str] = []

    def keep(code: str) -> str:
        blocks.append(code.strip("\n"))
        return f"\n\n\x00{len(blocks) - 1}\x00\n\n"

    environments = "|".join(_CODE_ENVIRONMENTS)
    text = re.sub(
        rf"\\begin\{{({environments})\}}(?:\[[^\]]*\])?(?:\{{[^}}]*\}})?(.*?)\\end\{{\1\}}",
        lambda m: keep(m.group(2)),
        text,
        flags=re.DOTALL,
    )
    text = re.sub(r"\\maketitle", f"\n# {title[0].strip()}\n" if title else "", text)
    for name, heading in _HEADINGS.items():
        shown = heading if "{}" in heading else heading + " {}"
        text = _replace_command(text, name, lambda a, shown=shown: "\n\n" + shown.format(a.strip()) + "\n\n")
    text = _replace_command(text, "href", lambda a: f"\x01{a}\x01")  # (Its link text follows)
    text = re.sub(r"\x01([^\x01]*)\x01\s*\{([^}]*)\}", r"[\2](\1)", text)
    for name, shown in _FORMAT.items():
        text = _replace_command(text, name, lambda a, shown=shown: shown.format(a))
    text = _lists(text)
    # Display math as $$...$$, line breaks and spacing, escaped characters
    text = re.sub(r"\\\[(.*?)\\\]", r"$$\1$$", text, flags=re.DOTALL)
    text = re.sub(r"\\begin\{(equation|align)\*?\}(.*?)\\end\{\1\*?\}", r"$$\2$$", text, flags=re.DOTALL)
    text = re.sub(r"\\\\(?:\[[^\]]*\])?", "  \n", text)
    text = re.sub(r"\\(?:par|newline|noindent|bigskip|medskip|smallskip|newpage|clearpage|hline)\b", "\n", text)
    text = re.sub(r"\\(?:vspace|hspace)\*?\{[^}]*\}", "", text)
    text = re.sub(r"\\begin\{[^}]*\}|\\end\{[^}]*\}", "", text)
    # Other commands outside math: dropped, keeping their argument
    pieces = re.split(r"(\$\$.*?\$\$|\$[^$]*\$)", text, flags=re.DOTALL)
    for i in range(0, len(pieces), 2):
        piece = re.sub(r"\\([%&_#${}])", r"\1", pieces[i]).replace("~", " ").replace("``", "“").replace("''", "”")
        piece = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?\{([^{}]*)\}", r"\1", piece)
        pieces[i] = re.sub(r"\\[a-zA-Z]+\*?\s?", "", piece)
    text = "".join(pieces)
    text = re.sub(r"\x00(\d+)\x00", lambda m: f"```python\n{blocks[int(m.group(1))]}\n```", text)
    text = re.sub(r"[ \t]+\n", lambda m: "  \n" if m.group(0).startswith("  ") else "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
