"""Process with AI: a local Ollama model works through a whole assignment in the background, doing any of three
steps you choose, in this order:

1. **Splitting**: a problem with numbered parts ("1. (4pt) ... 2. (6pt) ...") is graded as a problem per part (see
   notebooks.py), so each student's cells for it have to be split into the parts they answer. Students format their
   answers every which way, so the model does that; until it has, they're split by matching words. It also checks, in
   each section of the assignment, that each cell is under the problem it answers, moving the few that aren't. And it
   flags students who changed a problem itself (its instructions, or data or code they were given), in flags.json.
2. **Tagging answers**: going by the assignment's answer key (see answer_keys.py), the model takes the things a
   correct response to each problem needs from the key's "Needed:" notes (without a key, from its own solution), and
   says which of them each response does, quoting the response where it does (quotes it didn't really copy are
   dropped), so the page can tick them off and highlight where. The student's plots are sent along as images.
3. **Checking for mistakes**: for each deduction you've applied to a response, the model checks the other responses
   to the problem for the same mistake, with the ones you applied it to as examples, and suggests it where it finds
   it. You approve or dismiss each suggestion. (The ✦ beside a deduction does this for just that one.)

It doesn't suggest deductions of its own: tried on graded assignments, the local model's were wrong more often than
right. Results are saved to ai.json, separate from your grading, as each problem is done. Each step only does what it
hasn't done yet: running it again picks up where it stopped, new students' responses and resubmissions, and
deductions you've added or changed since.
"""

import hashlib
import html
import json
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import requests
from pydantic import BaseModel

import answer_keys
import config
import grading
import notebooks
import push_grades
import storage
from grading import Deduction, ProblemGrading

NUM_CTX = 16_384
# Most tokens a reply can use, including any thinking. Thinking can otherwise run on for many minutes.
NUM_PREDICT = 4_096
# Limits that keep a prompt within the model's context
MAX_CHARS = 12_000
MAX_OUTPUT_CHARS = 1_500
# Tries for the model to reply in the right form
ATTEMPTS = 3
# Most of a problem's answer key in a prompt
MAX_KEY_CHARS = 6_000
# Most things a correct response needs, per problem
MAX_REQUIREMENTS = 6
# Most images (e.g. plots) of a student's sent with one response
MAX_IMAGES = 4

SYSTEM = """You are a careful, fair teaching assistant grading student responses to one problem from a university \
data science course taught in Python.

Only count real mistakes: parts of the problem that are missing or unanswered, code that errors or gives wrong \
results, and explanations that are wrong or don't address the question. Don't penalize style, naming, or a different \
approach that is still correct. If a response is correct and complete, it has no mistakes.

A response is one part of a student's notebook, which runs from top to bottom: imports, data and variables from \
earlier in it are available, so don't count them as missing. Where a cell's output is shown, trust it over your own \
idea of what the code does: don't say code errors or misbehaves unless its output shows that. A problem may name \
things like columns or files loosely: a name in the student's code that works, as its output shows, isn't a \
mistake."""


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "\n[... truncated]"


# An image embedded in markdown, e.g. an example plot in a problem: tens of thousands of characters that mean nothing
# to the model, and would push the rest of the problem out of its prompt
DATA_URI = re.compile(r"data:[\w/+.-]+;base64,[A-Za-z0-9+/=\s]+")


def _as_text(cells: list[dict], images: list[str] | None = None) -> str:
    """Renders notebook cells (as simplified by notebooks.py) as markdown for the model. With `images`, image outputs
    (e.g. plots) are added to it (as base64, up to MAX_IMAGES) to send along, and the text says which is which."""
    parts = []
    for cell in cells:
        if cell["type"] == "markdown":
            text = DATA_URI.sub("(an image)", cell["source"])
            if cell.get("rendered"):  # Rendered HTML, from their .html export
                text = html.unescape(re.sub(r"<[^>]+>", " ", text))
                text = re.sub(r"[ \t]+", " ", text).strip()
            parts.append(text)
            continue
        if cell.get("from_html"):
            parts.append("(This cell is from their .html export; their .ipynb doesn't have it.)")
        parts.append(f"```python\n{cell['source']}\n```")
        for output in cell.get("outputs", []):
            if output["kind"] == "image":
                if images is not None and len(images) < MAX_IMAGES and "base64," in output["data"]:
                    images.append(output["data"].split("base64,", 1)[1])
                    parts.append(f"[Output: image {len(images)}, attached]")
                else:
                    parts.append("[Output: an image, such as a plot]")
            else:
                text = output.get("plain") or re.sub(r"<[^>]+>", " ", output["data"])
                label = "Error" if output["kind"] == "error" else "Output"
                parts.append(f"{label}:\n```\n{_clip(text.strip(), MAX_OUTPUT_CHARS)}\n```")
        if cell.get("html_version"):
            parts.append("Their .html export has this version of that cell instead:")
            parts.append(_as_text([cell["html_version"]], images))
    return _clip("\n\n".join(parts), MAX_CHARS)


# The model's answers. MLX models in Ollama can't be constrained to a JSON schema, so the prompt shows the form to
# reply in, and replies are validated against these (and retried if they don't fit).


class _Requirements(BaseModel):
    requirements: list[str] = []


class _Met(BaseModel):
    met: bool = False
    quote: str = ""


class _Tags(BaseModel):
    requirements: list[_Met]


class _Check(BaseModel):
    applies: bool
    evidence: str = ""


class _Flag(BaseModel):
    change: int
    explanation: str


class _Flags(BaseModel):
    flags: list[_Flag] = []


def _post(messages: list[dict], think: bool | None = None) -> str:
    """Sends a conversation to the model, returning its reply.

    With thinking on, a reply that runs out of tokens before answering is asked again with thinking off.
    """
    think = config.ollama_think() if think is None else think
    try:
        response = requests.post(
            f"{config.ollama_url()}/api/chat",
            json={
                "model": config.ollama_model(),
                "messages": messages,
                "stream": False,
                "think": think,
                "options": {"temperature": 0, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT},
            },
            timeout=600,
        )
    except requests.ConnectionError as exc:
        raise RuntimeError(ollama_problem() or f"Can't reach Ollama at {config.ollama_url()}.") from exc
    if not response.ok:
        try:
            error = response.json().get("error", response.text)
        except ValueError:
            error = response.text
        raise RuntimeError(ollama_problem() or f"Ollama (HTTP {response.status_code}): {error}")
    body = response.json()
    if think and body.get("done_reason") == "length":
        return _post(messages, think=False)
    return body["message"]["content"]


def _chat[T: BaseModel](
    prompt: str, answer: type[T], form: str, system: str = SYSTEM, images: list[str] | None = None
) -> T:
    """Asks the model one question, returning its JSON reply parsed as `answer`. `form` shows the JSON to reply with.
    `images` (base64) are sent along with the question."""
    question = {"role": "user", "content": f"{prompt}\n\nReply with only JSON, in this form:\n\n{form}"}
    messages = [{"role": "system", "content": system}, question | ({"images": images} if images else {})]
    for _ in range(ATTEMPTS):
        reply = _post(messages)
        try:
            return answer.model_validate_json(reply[reply.index("{") : reply.rindex("}") + 1])
        except ValueError as exc:  # Includes pydantic's ValidationError
            error = str(exc)[:500]
            messages += [
                {"role": "assistant", "content": reply},
                {
                    "role": "user",
                    "content": f"That isn't JSON in the form asked for ({error}). Reply with only the JSON.",
                },
            ]
    raise RuntimeError(f"The model didn't reply with valid JSON in {ATTEMPTS} tries: {error}")


def _problem_text(problem: dict, scale: str) -> str:
    """The problem statement and what it's worth, after the introduction to its section of the assignment (which
    can say what data to use and what question it's for), and for part of a problem, what the problem says before
    its parts."""
    worth = f" (worth {problem['points']:g} points)" if problem["points"] is not None else ""
    intro = ""
    if problem.get("intro"):
        intro = "# The introduction to this section of the assignment\n\n"
        intro += f"{_clip(_as_text(problem['intro']), MAX_CHARS // 4)}\n\n"
    if problem.get("context"):
        intro += f"# Problem {problem['parent']}, which this is part of\n\n"
        intro += f"{_clip(_as_text(problem['context']), MAX_CHARS // 4)}\n\n"
    return f"{intro}# Problem {problem['label']}{worth}\n\n{_as_text(problem['statement'])}\n\n{scale}"


def _context(problem: dict, grading: ProblemGrading, scale: str, key: str | None = None) -> str:
    """The problem statement (and its answer key, if there is one) and its existing deductions."""
    existing = "\n".join(f"- [{d.id}] −{d.points:g}: {d.text}" for d in grading.deductions) or "None yet."
    return f"{_problem_text(problem, scale)}{_key_section(key)}\n\n# Existing deductions\n\n{existing}"


def _key_section(key: str | None) -> str:
    """A problem's answer key, with its grading notes, as a prompt section, or nothing without one."""
    return f"\n\n# Answer key, with grading notes\n\n{_clip(key, MAX_KEY_CHARS)}" if key else ""


def _assignment_keys(assignment_id: int, problems: list[dict]) -> dict[str, str]:
    """Each problem's answer key, by label (see answer_keys.py)."""
    assignment = storage.assignment(assignment_id)
    return answer_keys.problem_keys(assignment["name"], problems) if assignment else {}


def _neighbors(neighbors: list[dict]) -> str:
    """The student's responses to the problems just before and after, as the end of a prompt section."""
    shown = "".join(
        f"\n\n## Problem {n['label']}: {n['title']}\n\n{_clip(_as_text(n['cells']), MAX_CHARS // 4)}" for n in neighbors
    )
    return (
        "\n\n# The same student's responses to the problems just before and after this one\n\nOnly for context, in "
        f"case they answered this problem under one of those. Don't grade them.{shown}"
        if neighbors
        else ""
    )


SOLVE_SYSTEM = """You are an expert data scientist and teaching assistant for a university data science course \
taught in Python. You write correct, concise model answers that graders compare students' responses against."""


def _solve(text: str) -> str:
    """The model's own answer to a problem, in markdown, ending with what a correct response needs. (Asked also to
    list the choices a problem leaves open, it lists a few, and the rest are then taken as required.)"""
    prompt = f"""{text}

Solve this problem yourself, as a model answer for grading students' responses: the code, and any explanation the \
problem asks for. You can't run the code, so where the answer depends on the data, say what the output should show \
instead of guessing values.

Then, under a heading "What a correct response needs", list the few things the problem actually requires, as short \
points, in the problem's own terms rather than your code's (e.g. not the names of the columns or arguments you \
chose). Leave out choices the problem leaves open, like styling, names, or which of several equivalent methods to use.

Reply in markdown."""
    return _post([{"role": "system", "content": SOLVE_SYSTEM}, {"role": "user", "content": prompt}]).strip()


def _order(responses: list[dict], reviews: dict[str, dict]) -> list[int]:
    """User IDs with similar responses next to each other: those that do everything a correct response needs first,
    then the rest by which things they don't do, then blank ones."""

    def key(response: dict) -> tuple:
        if not response["cells"]:
            return (2,)
        missing = [k for k, q in enumerate(reviews[str(response["user_id"])]["requirements"]) if not q["met"]]
        return (1, missing) if missing else (0,)

    return [r["user_id"] for r in sorted(responses, key=key)]


def _key_or_solution(text: str, key: str | None) -> tuple[str, bool]:
    """What responses are compared with: the problem's answer key, or without one, the model's own solution. And
    whether it's a key."""
    return (key, True) if key else (_solve(text), False)


def _requirements(text: str, reference: str) -> list[str]:
    """The separate things a correct response needs, as short labels, from the key (or solution)."""
    prompt = f"""{text}

# Answer key

{_clip(reference, MAX_KEY_CHARS)}

List the separate things the answer key says a correct response to this problem needs (its "Needed" note, or \
failing that, what the problem asks for), as short labels of 2 to 6 words each, e.g. "mean heads per trial" or \
"explains the taller middle bar". At most {MAX_REQUIREMENTS}. Leave out things the key says are optional or fine \
either way. Reply in `requirements`."""
    found = _chat(prompt, _Requirements, '{"requirements": ["...", "..."]}').requirements
    return [r.strip() for r in found if r.strip()][:MAX_REQUIREMENTS]


def _response_text(cells: list[dict]) -> str:
    """All of a response's text (code, outputs, markdown), whitespace collapsed, for checking quotes."""
    parts = []
    for cell in cells:
        parts.append(cell["source"])
        parts += [o.get("plain") or o["data"] for o in cell.get("outputs", []) if o["kind"] != "image"]
    return " ".join(" ".join(parts).split())


def _quoted(quote: str, texts: str) -> bool:
    """Whether a quote the model gave is really in the response (ignoring spacing), and long enough to mean
    something."""
    quote = " ".join(quote.split())
    return len(quote) >= 2 and quote in texts


TAG_SYSTEM = """You are a careful teaching assistant for a university data science course taught in Python, reading a student's response to one problem to find where it does each thing a correct response needs, so the grader can see it at a glance. You don't grade: you find. Something counts as done if the response shows it, in text the student wrote or in an output (a printed value, a table, a plot), whether or not it's right. Where a cell's output is shown, trust it over your own idea of what the code does."""


def _tag(text: str, reference: str, requirements: list[str], response: dict) -> list[dict]:
    """Which of the things a correct response needs (`requirements`) a response does, each {point, met, quote}, with
    a short quote from the response that shows it (quotes it didn't really copy are dropped)."""
    images: list[str] = []
    needs = "\n".join(f"{k}. {r}" for k, r in enumerate(requirements, start=1))
    prompt = f"""{text}

# Answer key

{_clip(reference, MAX_KEY_CHARS)}

# What a correct response needs

{needs}

# The student's response

{_as_text(response["cells"], images)}

For each numbered thing a correct response needs, does the student's response do it? Reply in `requirements` with one entry per numbered thing, in order, {len(requirements)} in all: `met` is true if the response does it (right or not), and `quote` copies, exactly, a short piece of the response (a few words) that shows it: their text or output if that shows it, else their code. If it doesn't do it, `met` is false and `quote` is ""."""
    form = '{"requirements": [{"met": true, "quote": "..."}, {"met": false, "quote": ""}]}'
    found = _chat(prompt, _Tags, form, system=TAG_SYSTEM, images=images).requirements
    found += [_Met()] * (len(requirements) - len(found))
    texts = _response_text(response["cells"])
    return [
        {"point": point, "met": m.met, "quote": m.quote.strip() if m.met and _quoted(m.quote, texts) else ""}
        for point, m in zip(requirements, found, strict=False)
    ]


def grade(
    problems: list[dict], scale: str, keys_by_label: dict[str, str], todo: dict[str, list[dict] | None]
) -> Iterator[dict]:
    """Tags the responses in `todo` (by label: those to tag, or None for every response to a problem it hasn't
    graded), yielding {"progress": message} as it works, and {"label", "result"} as each problem is done:

    1. The things a correct response to each problem needs: its answer key's "Needed:" items (`keys_by_label`, by
       label), or failing those, a few the model lists from the key (or for a problem without one, its own solution).
       For a problem it's graded before, those it found then.
    2. For each response, the model says which of them it does, quoting where.

    A result is as described in this module's docstring. A problem graded before keeps its results for the others.
    """
    problems = [p for p in problems if p["label"] in todo]
    for i, problem in enumerate(problems, start=1):
        label = problem["label"]
        where = f"problem {label} ({i} of {len(problems)})"
        responses = [r for r in problem["responses"] if r["has_notebook"]]
        text = _problem_text(problem, scale)
        if (previous := todo[label]) is not None:
            old = previous["result"]
            solution, requirements = old["solutions"][0], old["requirements"]
            reference, is_key, reviews = solution["text"], solution["key"], dict(old["reviews"])
            to_tag = previous["responses"]
        else:
            yield {"progress": f"{where}: reading the answer key"}
            reference, is_key = _key_or_solution(text, keys_by_label.get(label))
            # (The key's "Needed:" items, or failing those, as the model reads the key or its own solution)
            requirements = answer_keys.needed(reference) if is_key else []
            try:
                requirements = requirements or _requirements(text, reference)
            except RuntimeError:
                requirements = []
            reviews, to_tag = {}, responses
        for k, response in enumerate(to_tag, start=1):
            tags = [{"point": point, "met": False, "quote": ""} for point in requirements]
            if requirements and response["cells"]:
                yield {"progress": f"{where}: finding what response {k} of {len(to_tag)} does"}
                try:
                    tags = _tag(text, reference, requirements, response)
                except RuntimeError:  # It didn't reply in the right form: leave it to you
                    pass
            reviews[str(response["user_id"])] = {"requirements": tags, "correct": all(q["met"] for q in tags)}
        yield {
            "label": label,
            "users": [r["user_id"] for r in to_tag],
            "result": {
                "solutions": [{"text": reference, "user_id": None, "key": is_key}],
                "requirements": requirements,
                "reviews": reviews,
                "order": _order(responses, reviews),
            },
        }


def ungraded(assignment_id: int, problems: list[dict]) -> dict[str, dict | None]:
    """What the model has yet to grade in an assignment, by problem label: None for a problem it hasn't graded, or
    for one it has, its result and the responses it hasn't seen: those of students it didn't grade, or who
    resubmitted since it did. Problems with nothing to grade are left out."""
    results = load_results(assignment_id)
    submissions = storage.submissions(assignment_id)
    submitted = {s["user_id"]: s["submitted_at"] for s in submissions if s.get("submitted_at")}
    todo = {}
    for problem in problems:
        result = results.get(problem["label"])
        if not result or "requirements" not in result:
            todo[problem["label"]] = None
            continue
        since = datetime.fromisoformat(result["created_at"])
        new = [
            r
            for r in problem["responses"]
            if r["has_notebook"]
            and (
                str(r["user_id"]) not in result["reviews"]
                or (r["user_id"] in submitted and datetime.fromisoformat(submitted[r["user_id"]]) > since)
            )
        ]
        if new:
            todo[problem["label"]] = {"result": result, "responses": new}
    return todo


# How many responses a deduction was applied to are shown as examples when finding candidates for it
MAX_EXAMPLES = 2


def _check(context: str, deduction: Deduction, examples: list[dict], response: dict, neighbors: list[dict]) -> _Check:
    """Whether a deduction applies to one response."""
    shown = "".join(
        f"\n\n## Example {i}\n\n{_clip(_as_text(r['cells']), MAX_CHARS // 4)}" for i, r in enumerate(examples, 1)
    )
    examples_section = f"\n\n# Responses this deduction was applied to{shown}" if examples else ""
    prompt = f"""{context}

# The deduction to check for

[{deduction.id}] −{deduction.points:g}: {deduction.text}{examples_section}

# Student response to check

{_as_text(response["cells"]) or "(The student wrote nothing under this problem.)"}{_neighbors(neighbors)}

Does this deduction apply to this response, i.e. does it make the same mistake? If they answered some of this \
problem under a neighboring problem instead, count that answer. Set `applies` to true or false, and \
in `evidence` say briefly where the mistake shows up, or why it doesn't apply."""
    return _chat(prompt, _Check, '{"applies": true, "evidence": "..."}')


def _signature(cells: list[dict]) -> str:
    """Identifies what a response (or a student's edits) says, to tell whether it's changed since the model saw it."""
    text = json.dumps([(c.get("template_index"), c.get("kind"), c["type"], c["source"]) for c in cells])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _as_checked(d: Deduction) -> dict:
    """A deduction as the model looked for it. Once it changes, it's looked for again."""
    return {"text": d.text, "points": d.points}


def mistakes_todo(
    problems: list[dict], gradings: dict[str, ProblemGrading], results: dict[str, dict], only: tuple | None = None
) -> list[tuple[int, Deduction, list[dict]]]:
    """The checks for mistakes left to do, each (problem index, deduction, responses to check it on): every deduction
    you've applied to a response, on each other response to its problem with a notebook, that you haven't applied or
    dismissed it for, and the model hasn't checked since the deduction or response last changed. With `only` (a
    problem label and deduction ID), just that deduction, on every such response, checked before or not."""
    todo = []
    for i, problem in enumerate(problems):
        label = problem["label"]
        g = gradings.get(label)
        for d in g.deductions if g else []:
            if only and only != (label, d.id):
                continue
            if not any(d.id in ids for ids in g.applied.values()):
                continue
            seen = results.get(label, {}).get("checked", {}).get(d.id, {})
            done = seen.get("users", {}) if seen.get("as") == _as_checked(d) and not only else {}
            targets = [
                r
                for r in problem["responses"]
                if r["has_notebook"]
                and d.id not in g.applied.get(r["user_id"], [])
                and d.id not in g.dismissed.get(r["user_id"], [])
                and done.get(str(r["user_id"])) != _signature(r["cells"])
            ]
            if targets:
                todo.append((i, d, targets))
    return todo


def _check_mistakes(assignment_id: int, job: Job, scale: str, only: tuple | None = None) -> None:
    """Checks responses for the mistakes you've marked on others (see `mistakes_todo`), saving what it finds as each
    deduction is done."""
    problems = notebooks.problems(assignment_id)
    todo = mistakes_todo(problems, grading.load(assignment_id), load_results(assignment_id), only)
    keys_by_label = _assignment_keys(assignment_id, [problems[i] for i in sorted({i for i, _, _ in todo})])
    total, n_checked, n_found = sum(len(targets) for _, _, targets in todo), 0, 0
    for i, d, targets in todo:
        problem = problems[i]
        label = problem["label"]
        # (Reloaded for each, since you may keep grading while it runs)
        g = grading.load(assignment_id).get(label, ProblemGrading())
        if d.id not in {x.id for x in g.deductions}:
            continue
        context = _context(problem, g, scale, keys_by_label.get(label))
        examples = [r for r in problem["responses"] if d.id in g.applied.get(r["user_id"], []) and r["cells"]]
        found, checked = {}, {}
        for response in targets:
            if job.cancelled:
                raise _Cancelled
            n_checked += 1
            job.message = f"Checking for mistakes: problem {label}, {n_checked} of {total}, {n_found} found so far…"
            neighbors = notebooks.neighbors(problems, i, response["user_id"])
            verdict = _check(context, d, examples[:MAX_EXAMPLES], response, neighbors)
            if verdict.applies:
                found[str(response["user_id"])] = verdict.evidence
                n_found += 1
            checked[str(response["user_id"])] = _signature(response["cells"])
        _save_mistakes(assignment_id, label, d, found, checked)
        job.done.append(f"mistakes:{label}")
    job.message = f"Checked for mistakes: found {n_found} in {n_checked} responses."


FLAG_SYSTEM = """You are checking a student's Jupyter notebook for changes they made to the assignment itself: its \
instructions and questions, and the data and code they were given. Students are expected to fill in starter code and \
add their own cells and answers; that isn't a change to the assignment."""


# A markdown cell that's only a place for an answer, e.g. "*Your answer here*"
PLACEHOLDER = re.compile(
    r"[\W_]*(?:type |write )?your (?:own )?(?:code|answer|response|solution)s?(?: goes)? here[\W_]*", re.IGNORECASE
)


def _placeholder(cell: dict) -> bool:
    """Whether an assignment cell is only a place for an answer: a code cell of comments (e.g. "# Your code here"),
    or a markdown one like "*Your answer here*". Replacing or removing one can't change the problem."""
    text = cell["source"].strip()
    if cell["type"] == "code":
        return all(line.strip().startswith("#") for line in text.splitlines() if line.strip())
    return bool(PLACEHOLDER.fullmatch(text))


def _worth_checking(change: dict) -> bool:
    """Whether a change to an assignment cell could change the problem. Replacing or removing a placeholder can't,
    nor can filling in a code cell while keeping all the code it was given, so only those that drop given code
    count."""
    original = change["original"] if change["kind"] == "changed" else change
    if _placeholder({"type": change["type"], **original}):
        return False
    if change["kind"] == "removed" or change["type"] != "code":
        return True
    given = [line.strip() for line in change["original"]["source"].splitlines()]
    theirs = {line.strip() for line in change["source"].splitlines()}
    return any(line not in theirs for line in given if line and not line.startswith("#"))


def _flag(changes: list[dict]) -> list[dict]:
    """Which of a student's edits to assignment cells change a problem itself, each {template_index, problem,
    explanation}."""
    listed = []
    for i, change in enumerate(changes):
        original = change["original"] if change["kind"] == "changed" else change
        theirs = _as_text([change]) if change["kind"] == "changed" else "(They removed this cell.)"
        listed.append(
            f"## Change {i} (problem {change['problem']})\n\nOriginal:\n\n{_clip(_as_text([original]), 3000)}"
            f"\n\nStudent's version:\n\n{_clip(theirs, 3000)}"
        )
    prompt = f"""# Assignment cells the student changed or removed

{chr(10).join(listed)}

For each change, decide whether the student changed the assignment itself: reworded or removed a question or \
instructions, or altered data, values, or code they were given (for example a different random seed, array, file, or \
parameters) in a way that could change the answer. Writing their answer into a starter cell, below the code they \
were given, or in place of a placeholder like "Your code here", isn't a change to the assignment. List only the changes to the assignment, by number, each with a \
one-sentence explanation."""
    flags = _chat(prompt, _Flags, '{"flags": [{"change": 0, "explanation": "..."}]}', system=FLAG_SYSTEM).flags
    return [
        {"template_index": changes[f.change]["template_index"], "problem": changes[f.change]["problem"]}
        | {"explanation": f.explanation}
        for f in flags
        if 0 <= f.change < len(changes)
    ]


SPLIT_SYSTEM = """You are a teaching assistant sorting the cells of a student's Jupyter notebook by which part of a \
homework problem each one answers. Students format their answers in all sorts of ways: some number them, some \
don't, some put the code first and the explanation after, some answer several parts in one cell."""

# Most of each cell the model sees when splitting a response into parts
MAX_SPLIT_CELL_CHARS = 1_500


class _Split(BaseModel):
    parts: list[int | str | list[int | str]]


def _split(problem: dict, parts: list[str], cells: list[dict]) -> list[list[int]] | None:
    """Which parts (by index) each of a student's cells for a problem with numbered parts answers (usually one, but
    e.g. a code cell can work out several answers), or None if the model doesn't say for every part. `problem` is any
    of its parts, for what the problem says before them.

    It's asked part by part which cells answer it, not cell by cell which part: asked for a part per cell, it put a
    cell in one part even when its output also answered another (e.g. a loop for one part that prints the count the
    next part asks for)."""
    listed = "\n\n".join(f"## Part {k}\n\n{text}" for k, text in enumerate(parts, start=1))
    shown = "\n\n".join(
        f"## Cell {i} ({cell['type']})\n\n{_clip(_as_text([cell]), MAX_SPLIT_CELL_CHARS)}"
        for i, cell in enumerate(cells, start=1)
    )
    prompt = f"""# Problem {problem["parent"]}

{_clip(_as_text(problem.get("context", [])), MAX_CHARS // 4)}

{listed}

# The student's cells for this problem, in order

{shown}

For each of the {len(parts)} parts, which of the student's cells answer it? A cell answers a part if its code works \
out what the part asks for, or its text or output gives it (e.g. an explanation, or a printed value, table or plot \
the part asks for), whether or not the student numbered it, and even if the cell is mostly for another part. So a \
cell can answer several parts. Students mostly answer the parts in order. Reply in `parts` with one entry per part, \
in order, {len(parts)} in all: the numbers of the cells that answer it, or [] if none do."""
    for attempt in range(2):
        try:
            answer = _chat(
                prompt if not attempt else f"{prompt}\n\nThere are exactly {len(parts)} parts: give exactly that many.",
                _Split,
                '{"parts": [[1, 2], [3], [3, 4], []]}',
                system=SPLIT_SYSTEM,
            )
        except RuntimeError:  # It didn't reply in the right form
            continue
        if len(answer.parts) == len(parts):
            split: list[set[int]] = [set() for _ in cells]
            for k, entry in enumerate(answer.parts):
                # Numbers, however it gives them (e.g. "2, 3")
                for n in re.findall(r"\d+", json.dumps(entry)):
                    if 1 <= int(n) <= len(cells):
                        split[int(n) - 1].add(k)
            # A cell that answers no part (e.g. imports, or a note) goes with the part of the cell after it (or, at
            # the end, before it)
            for i in reversed(range(len(cells))):
                if not split[i] and i + 1 < len(cells):
                    split[i] = {min(split[i + 1])} if split[i + 1] else set()
            for i in range(len(cells)):
                if not split[i]:
                    split[i] = {max(split[i - 1])} if i and split[i - 1] else {0}
            return [sorted(s) for s in split]
    return None


class _Placement(BaseModel):
    problems: list[str | list[str]]


def _place(problems: list[dict], cells: list[dict], placed: list[int]) -> list[list[int]] | None:
    """Which of a section's problems (by index) each of a student's cells there answers, given the one the notebook's
    layout puts it under, or None if the model doesn't say for every cell. Tried on Lab-1 and PS-2, it moves few
    cells (2% and none), nearly all to a problem whose wording they fit better, or to two problems they both answer."""
    listed = "\n\n".join(f"## Problem {p['label']}\n\n{_clip(_as_text(p['statement']), 600)}" for p in problems)
    limit = max(300, min(MAX_SPLIT_CELL_CHARS, 20_000 // len(cells)))
    shown = "\n\n".join(
        f"## Cell {i} ({cell['type']}, placed under problem {problems[at]['label']})\n\n"
        f"{_clip(_as_text([cell]), limit)}"
        for i, (cell, at) in enumerate(zip(cells, placed, strict=True), start=1)
    )
    prompt = f"""# Problems in this section of the assignment

{listed}

# The student's cells in this section, in order, and the problem the notebook's layout puts each under

{shown}

For each of the {len(cells)} cells, which problem does it answer? The layout is usually right: keep a cell's \
problem unless the cell clearly answers a different one (e.g. the student wrote their answer under the wrong \
heading), or answers two problems at once, in which case give both. Reply in `problems` with one entry per cell, in \
order, {len(cells)} in all: a problem label, or a list of labels."""
    indexes = {p["label"]: i for i, p in enumerate(problems)}
    for _ in range(2):
        try:
            answer = _chat(prompt, _Placement, '{"problems": ["1a", "1a", ["1b", "1c"]]}', system=SPLIT_SYSTEM)
        except RuntimeError:  # It didn't reply in the right form
            continue
        if len(answer.problems) == len(cells):
            entries = [entry if isinstance(entry, list) else [entry] for entry in answer.problems]
            return [
                sorted({indexes[label] for label in entry if label in indexes}) or [at]
                for entry, at in zip(entries, placed, strict=True)
            ]
    return None


def unsplit(problems: list[dict]) -> list[dict]:
    """Students' cells the model hasn't sorted yet, each a job {key, members (the problems), user_id, cells, placed}:

    - in a problem with numbered parts, which part each of their cells for it answers (`placed` None; until the
      model does, they're split by matching words)
    - in a section of two or more problems, which problem each of their cells there answers, checking the notebook's
      layout (`placed`: the index of the problem the layout puts each cell under)
    """
    groups: dict[str, list[dict]] = {}
    for p in problems:
        if p["responses"] and "whole" in p["responses"][0]:
            groups.setdefault(p["parent"], []).append(p)
        elif p.get("section"):
            groups.setdefault(p["section"], []).append(p)
    jobs = []
    for key, members in groups.items():
        for k, r in enumerate(members[0]["responses"]):
            if "whole" in r:
                if r["whole"] and r.get("split_by") != "model":
                    job = {"key": key, "members": members, "user_id": r["user_id"], "cells": r["whole"], "placed": None}
                    jobs.append(job)
            elif r.get("placed_by") != "model":
                placed = [(j, c) for j, m in enumerate(members) for c in m["responses"][k]["cells"]]
                if placed:
                    jobs.append(
                        {
                            "key": key,
                            "members": members,
                            "user_id": r["user_id"],
                            "cells": [c for _, c in placed],
                            "placed": [j for j, _ in placed],
                        }
                    )
    return jobs


def _split_all(assignment_id: int, job: Job) -> None:
    """Has the model sort each student's cells into problems and parts, where it hasn't yet (see `unsplit`)."""
    todo = unsplit(notebooks.problems(assignment_id))
    for k, item in enumerate(todo, start=1):
        if job.cancelled:
            raise _Cancelled
        job.message = f"Working out which problem each answer is for: {k} of {len(todo)}…"
        members, cells = item["members"], item["cells"]
        if item["placed"] is None:
            assigned = _split(members[0], [m["statement"][0]["source"] for m in members], cells)
        else:
            assigned = _place(members, cells, item["placed"])
        if assigned is not None:
            notebooks.save_split(assignment_id, item["key"], item["user_id"], cells, assigned)


def _changes_to_check(assignment_id: int) -> dict[int, list[dict]]:
    """Each student's edits to the assignment's problems that could change a problem itself, for students with any.
    Changes outside the problems (e.g. to a tutorial) are still marked in their notebook, but aren't checked."""
    changed = {
        u: [c for c in cells if c["problem"] and _worth_checking(c)]
        for u, cells in notebooks.changes(assignment_id).items()
    }
    return {u: cells for u, cells in changed.items() if cells}


def _flags_path(assignment_id: int):
    return storage.assignment_dir(assignment_id) / "flags.json"


def unflagged(assignment_id: int) -> dict[int, list[dict]]:
    """The students whose edits to the problems the model hasn't checked, or who've changed them since it did."""
    checked = storage.read_json(_flags_path(assignment_id), {}).get("checked", {})
    return {u: c for u, c in _changes_to_check(assignment_id).items() if checked.get(str(u)) != _signature(c)}


def _flag_all(assignment_id: int, job: Job) -> None:
    """Flags the students who changed a problem itself, of those the model hasn't checked (see `unflagged`)."""
    record = storage.read_json(_flags_path(assignment_id), {})
    current = _changes_to_check(assignment_id)
    # (Those who no longer change anything, e.g. after resubmitting, aren't flagged any more)
    flags = {u: found for u, found in record.get("flags", {}).items() if int(u) in current}
    checked = {u: sig for u, sig in record.get("checked", {}).items() if int(u) in current}
    todo = {u: c for u, c in current.items() if checked.get(str(u)) != _signature(c)}
    for k, (user_id, cells) in enumerate(todo.items(), start=1):
        if job.cancelled:
            raise _Cancelled
        job.message = f"Checking for changes to the problems: student {k} of {len(todo)}…"
        if found := _flag(cells):
            flags[str(user_id)] = found
        else:
            flags.pop(str(user_id), None)
        checked[str(user_id)] = _signature(cells)
        record = {"flags": flags, "checked": checked, "model": config.ollama_model(), "created_at": _now()}
        storage.write_json(_flags_path(assignment_id), record)
    storage.write_json(_flags_path(assignment_id), {**record, "flags": flags, "checked": checked})


def load_flags(assignment_id: int) -> dict[str, list[dict]]:
    """Students' changes to the assignment's problems, by user ID."""
    return storage.read_json(_flags_path(assignment_id), {}).get("flags", {})


# ---- Results, saved per assignment in ai.json, by problem label ----


def _results_path(assignment_id: int):
    return storage.assignment_dir(assignment_id) / "ai.json"


def load_results(assignment_id: int) -> dict[str, dict]:
    """What the model found for each problem in an assignment: {requirements, reviews, order, solutions} from tagging,
    and {candidates: {deduction ID: {user ID: why}}, checked: {deduction ID: {as, users}}} from checking for
    mistakes."""
    return storage.read_json(_results_path(assignment_id), {})


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _save_result(assignment_id: int, label: str, result: dict) -> None:
    """Replaces a problem's results from tagging, keeping what checking for mistakes found."""
    results = load_results(assignment_id)
    kept = {k: v for k, v in results.get(label, {}).items() if k in ("candidates", "checked", "checked_at")}
    results[label] = {**result, **kept, "model": config.ollama_model(), "created_at": _now()}
    storage.write_json(_results_path(assignment_id), results)


def _save_mistakes(
    assignment_id: int, label: str, d: Deduction, found: dict[str, str], checked: dict[str, str]
) -> None:
    """Saves a check of some responses (`checked`: user ID -> signature) for one deduction, and where the model found
    its mistake (`found`: user ID -> why)."""
    results = load_results(assignment_id)
    entry = results.setdefault(label, {})
    candidates = entry.setdefault("candidates", {}).setdefault(d.id, {})
    for user_id in checked:
        if user_id in found:
            candidates[user_id] = found[user_id]
        else:
            candidates.pop(user_id, None)
    seen = entry.setdefault("checked", {}).get(d.id, {})
    if seen.get("as") != _as_checked(d):
        seen = {"as": _as_checked(d), "users": {}}
    seen["users"].update(checked)
    entry["checked"][d.id] = seen
    entry["checked_at"] = _now()
    storage.write_json(_results_path(assignment_id), results)


def processed_at(assignment_id: int) -> str | None:
    """When the model last finished anything for an assignment."""
    results = load_results(assignment_id).values()
    times = [t for r in results for t in (r.get("created_at"), r.get("checked_at")) if t]
    return max(times, default=None)


# ---- What's left to do ----


def ollama_status() -> dict:
    """How far setting up Ollama has got on this computer: {installed, running, model (the one the app uses),
    has_model, models (the ones it has)}."""
    url, model = config.ollama_url(), config.ollama_model()
    installed = bool(shutil.which("ollama")) or Path("/Applications/Ollama.app").exists()
    try:
        response = requests.get(f"{url}/api/tags", timeout=3)
        names = {m["name"] for m in response.json().get("models", [])}
    except requests.RequestException, ValueError:
        return {"installed": installed, "running": False, "model": model, "has_model": False, "models": []}
    has_model = model in names or f"{model}:latest" in names
    return {"installed": True, "running": True, "model": model, "has_model": has_model, "models": sorted(names)}


def ollama_problem() -> str | None:
    """What's stopping the model from running, in words, or None if it's ready."""
    status = ollama_status()
    if not status["running"]:
        return "Ollama, which runs the AI on this computer, isn't running. Click Set up AI to get it going."
    if not status["has_model"]:
        return f"Ollama doesn't have the model {status['model']} yet. Click Set up AI to download it."
    return None


def start_ollama() -> None:
    """Starts Ollama in the background: its app, on a Mac that has it, or else `ollama serve`."""
    if Path("/Applications/Ollama.app").exists():
        subprocess.run(["open", "-a", "Ollama"], check=False)
    elif shutil.which("ollama"):
        subprocess.Popen(
            ["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
        )
    else:
        raise RuntimeError("Ollama isn't installed yet. Install it from ollama.com/download first.")


def pull_model() -> Iterator[str]:
    """Downloads the model the app uses into Ollama, yielding progress lines."""
    model = config.ollama_model()
    yield f"Downloading {model}…"
    with requests.post(
        f"{config.ollama_url()}/api/pull", json={"model": model, "stream": True}, stream=True, timeout=60
    ) as response:
        response.raise_for_status()
        shown = None
        for line in response.iter_lines():
            if not line:
                continue
            event = json.loads(line)
            if event.get("error"):
                raise RuntimeError(event["error"])
            status = event.get("status", "")
            if event.get("total") and event.get("completed") is not None:
                status = f"{status}: {event['completed'] / event['total']:.0%} of {event['total'] / 1e9:.1f} GB"
            if status != shown:
                shown = status
                yield status
    yield "Done."


def pending(assignment_id: int) -> dict:
    """What each step has left to do in an assignment, with the assignment's answer key (see answer_keys.status) and
    anything stopping the model from running."""
    problems = notebooks.problems(assignment_id)
    n_split = len(unsplit(problems))
    n_flag = len(unflagged(assignment_id))
    todo = ungraded(assignment_id, problems)
    untagged = sum(1 for t in todo.values() if t is None)
    new = sum(len(t["responses"]) for t in todo.values() if t)
    checks = mistakes_todo(problems, grading.load(assignment_id), load_results(assignment_id))
    assignment = storage.assignment(assignment_id)
    return {
        "split": {"count": n_split + n_flag, "answers": n_split, "students": n_flag},
        "tag": {"count": untagged + new, "problems": untagged, "responses": new},
        "mistakes": {"count": sum(len(t) for _, _, t in checks), "deductions": len(checks)},
        "key": answer_keys.status(assignment["name"], problems),
        "n_problems": len(problems),
        "features": config.ai_features(),
        "ollama": ollama_problem(),
    }


# ---- Jobs: the model works on one thing at a time, in a background thread ----

STEPS = config.AI_STEPS


@dataclass
class Job:
    """The job that's running, or last ran: processing an assignment ("process", with the `steps` chosen), or checking
    responses for one deduction ("candidates"). `done` lists what's finished, as "<step>:<problem label>"."""

    assignment_id: int
    steps: list[str]
    kind: str = "process"
    deduction_id: str | None = None
    step: str | None = None
    message: str = "Starting…"
    done: list[str] = field(default_factory=list)
    error: str | None = None
    cancelled: bool = False
    finished: bool = False
    started: float = field(default_factory=time.monotonic)


class _Cancelled(Exception):
    pass


job: Job | None = None
_lock = threading.Lock()


def running() -> bool:
    """Whether the model is working on something."""
    return bool(job and not job.finished)


def _start(new_job: Job, work: Callable[[], None]) -> Job:
    """Runs `work` for a new job in the background, unless another job is running."""
    global job
    with _lock:
        if job and not job.finished:
            raise RuntimeError(f"The AI is busy: {job.message}")
        job = new_job

    def run() -> None:
        try:
            work()
        except _Cancelled:
            new_job.message = "Stopped. What it finished is kept."
        except Exception as exc:  # noqa: BLE001 - shown on the page
            new_job.error = str(exc)
            new_job.message = f"Failed: {exc}"
        finally:
            new_job.finished = True

    threading.Thread(target=run, daemon=True).start()
    return new_job


def _events(job: Job, events: Iterator[dict]) -> Iterator[dict]:
    """Passes events through, stopping if the job's been cancelled."""
    for event in events:
        if job.cancelled:
            raise _Cancelled
        yield event


def _scale(assignment_id: int, n_problems: int) -> str:
    """What the assignment is worth, for the model to judge mistakes by."""
    if push_grades.scoring(assignment_id)["percent"]:
        return f"Points are percentages of the grade: the whole assignment is worth 100 across {n_problems} problems."
    points = storage.assignment(assignment_id)["points_possible"]
    return f"The whole assignment is worth {points:g} points across {n_problems} problems."


def start(assignment_id: int, steps: list[str]) -> Job:
    """Starts the chosen steps (see this module's docstring) on an assignment, in order. Raises ValueError if there's
    nothing to do, or RuntimeError if the model can't run."""
    if off := [s for s in steps if not config.ai_features().get(s)]:
        raise ValueError(f"{', '.join(off)} is turned off in Settings.")
    steps = [s for s in STEPS if s in steps]
    if not steps:
        raise ValueError("Choose at least one thing for the AI to do.")
    left = pending(assignment_id)
    if not any(left[s]["count"] for s in steps):
        raise ValueError("Nothing left to do: the AI has already done that for every response.")
    if left["ollama"]:
        raise RuntimeError(left["ollama"])
    new_job = Job(assignment_id, steps)

    def work() -> None:
        problems = notebooks.problems(assignment_id)
        scale = _scale(assignment_id, len(problems))
        if "split" in steps:
            new_job.step = "split"
            _split_all(assignment_id, new_job)
            _flag_all(assignment_id, new_job)
            new_job.done.append("split:*")
        if "tag" in steps:
            new_job.step = "tag"
            # (Splitting can't add problems, but it can move answers, so this goes by the split just made)
            problems = notebooks.problems(assignment_id)
            todo = ungraded(assignment_id, problems)
            keys_by_label = _assignment_keys(assignment_id, [p for p in problems if p["label"] in todo])
            for event in _events(new_job, grade(problems, scale, keys_by_label, todo)):
                if "progress" in event:
                    new_job.message = f"Tagging answers: {event['progress']}…"
                else:
                    _save_result(assignment_id, event["label"], event["result"])
                    new_job.done.append(f"tag:{event['label']}")
        if "mistakes" in steps:
            new_job.step = "mistakes"
            _check_mistakes(assignment_id, new_job, scale)
        new_job.message = f"Done in {(time.monotonic() - new_job.started) / 60:.0f} min."

    return _start(new_job, work)


def start_candidates(assignment_id: int, label: str, deduction_id: str) -> Job:
    """Starts checking every other response to a problem for one deduction's mistake. Raises KeyError if there's no
    such deduction, ValueError if it isn't applied to any response yet, or RuntimeError if the model can't run."""
    problems = notebooks.problems(assignment_id)
    g = grading.load(assignment_id).get(label, ProblemGrading())
    if not any(p["label"] == label for p in problems) or deduction_id not in {d.id for d in g.deductions}:
        raise KeyError(deduction_id)
    if not config.ai_features()["mistakes"]:
        raise ValueError("Checking for mistakes is turned off in Settings.")
    if not any(deduction_id in ids for ids in g.applied.values()):
        raise ValueError("Apply this deduction to a response first, so the AI has an example of the mistake.")
    if problem := ollama_problem():
        raise RuntimeError(problem)
    new_job = Job(assignment_id, ["mistakes"], kind="candidates", deduction_id=deduction_id, step="mistakes")
    scale = _scale(assignment_id, len(problems))
    return _start(new_job, lambda: _check_mistakes(assignment_id, new_job, scale, only=(label, deduction_id)))
