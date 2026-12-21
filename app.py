"""Web app for grading Canvas assignments. Run with `uv run app.py`, then open http://localhost:8000."""

import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

import uvicorn
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

# The app's modules are in src/
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import ai
import answer_keys
import canvas
import config
import course_files
import grading
import notebooks
import pull as pulling
import push_grades
import storage
import students

app = FastAPI()


@app.exception_handler(config.ConfigError)
def config_error(request: Request, exc: config.ConfigError) -> JSONResponse:
    """Settings that need fixing (e.g. no Canvas token yet), with a message saying how."""
    return JSONResponse({"detail": str(exc)}, status_code=409)


@app.exception_handler(canvas.CanvasError)
def canvas_error(request: Request, exc: canvas.CanvasError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=502)


def _stream(lines: Iterator[str], failed: str = "ERROR") -> StreamingResponse:
    """Streams progress lines as plain text, ending with any failure in words."""

    def stream() -> Iterator[str]:
        try:
            for line in lines:
                yield line + "\n"
        except Exception as exc:  # noqa: BLE001 - surface any failure on the page
            yield f"{failed}: {exc}\n"

    return StreamingResponse(stream(), media_type="text/plain")


@app.get("/")
def index() -> FileResponse:
    # Always check for a newer page, so changes show up on a normal reload
    return FileResponse(config.SRC / "static" / "index.html", headers={"Cache-Control": "no-cache"})


# ---- Setup: your Canvas token, and the course you're grading ----


@app.get("/api/setup")
def setup() -> dict:
    """What's set up: your Canvas address and token, your courses and the one open, and anything to fix."""
    try:
        canvas_url = config.canvas_url()
    except config.ConfigError as exc:
        return {"error": str(exc)}
    try:
        course = config.course()
    except config.ConfigError as exc:
        course, course_error = None, str(exc) if config.settings().get("course") else None
    else:
        course_error = None
    return {
        "canvas_url": canvas_url,
        "has_token": config.has_canvas_token(),
        "onepassword": bool(config.onepassword_item()),
        "courses": [{"slug": c.slug, "name": c.name, "id": c.id} for c in config.courses()],
        "course": course
        and {
            "slug": course.slug,
            "name": course.name,
            "id": course.id,
            "url": f"{canvas_url}/courses/{course.id}",
            "folder": str(course.dir.relative_to(config.ROOT)),
            "late_policies": [p.summary for p in course.late_policies],
        },
        "course_error": course_error,
        "warnings": _course_warnings() if course else [],
        "busy": ai.running(),
        "ai_features": course.ai_features if course else {},
        # Whether the AI can run, if the course uses it
        "ai_ready": ai.ollama_problem() is None if course and any(course.ai_features.values()) else None,
    }


def _course_warnings() -> list[str]:
    """Things about the open course that stop parts of the app working as well as they could."""
    course = config.course()
    found = []
    pulled = storage.assignments()
    if not pulled:
        found.append("Nothing pulled yet: click Pull from Canvas to get the course's assignments and submissions.")
    elif not notebooks.template_files():
        found.append(
            f"{course_files.shown(course.course_files)} has no assignments, so grading can't tell each assignment's "
            "problems from students' work as well. Pull to download its notebooks from the course's Files, or put each "
            "assignment's blank notebook (or its Markdown or LaTeX) there (see the README)."
        )
    if stale := answer_keys.stale():
        names = ", ".join(p.name for p in stale[:5]) + ("…" if len(stale) > 5 else "")
        found.append(
            f"{len(stale)} answer key{'' if len(stale) == 1 else 's'} changed since last run ({names}), so the app "
            "doesn't see the changes yet. Run `uv run src/answer_keys.py`."
        )
    return found


class Token(BaseModel):
    token: str


@app.put("/api/setup/token")
def save_token(body: Token) -> dict:
    """Checks a Canvas token with Canvas, then saves it in secrets.json. Returns who it belongs to."""
    token = body.token.strip()
    if len(token) < 20 or " " in token:
        raise HTTPException(422, "That doesn't look like a Canvas token: copy the whole token Canvas showed you.")
    me = canvas.Canvas(token).get_one("users/self")
    config.save_canvas_token(token)
    return {"name": me.get("name")}


@app.get("/api/canvas-courses")
def canvas_courses() -> list[dict]:
    """Your current Canvas courses that you teach or TA, to add one."""
    found = canvas.client().get_all("courses", {"enrollment_state": "active", "include[]": ["term"]})
    teaching = {"teacher", "ta", "designer"}
    added = {c.id: c.slug for c in config.courses()}
    return [
        {
            "id": c["id"],
            "name": c.get("name") or str(c["id"]),
            "code": c.get("course_code"),
            "term": (c.get("term") or {}).get("name"),
            "added": added.get(c["id"]),
        }
        for c in found
        if c.get("name")
        and any(e.get("type", "").removesuffix("enrollment") in teaching for e in c.get("enrollments", []))
    ]


# ---- Setting up Ollama, which runs Process with AI ----


@app.get("/api/ollama")
def ollama() -> dict:
    """How far setting up Ollama has got on this computer (see ai.ollama_status)."""
    return ai.ollama_status()


@app.post("/api/ollama/start")
def start_ollama() -> dict:
    """Starts Ollama in the background."""
    try:
        ai.start_ollama()
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"started": True}


@app.post("/api/ollama/pull")
def pull_model() -> StreamingResponse:
    """Downloads the model Process with AI uses, streaming progress lines."""
    return _stream(ai.pull_model())


@app.get("/api/settings")
def get_settings() -> dict:
    """The open course's settings (its name, late policies and AI features, from its course.json), and the Ollama
    model this computer uses."""
    course = config.course()
    return {
        "course": {
            "name": course.name,
            "id": course.id,
            "folder": str(course.dir.relative_to(config.ROOT)),
            "late_policies": [p.as_json() for p in course.late_policies],
        },
        "ai": {"features": config.ai_features(), "model": config.ollama_model()},
        "groups": list(storage.group_names().values()),
    }


class CourseSettings(BaseModel):
    name: str
    late_policies: list[dict]


class AISettings(BaseModel):
    features: dict[str, bool]
    model: str


class Settings(BaseModel):
    course: CourseSettings
    ai: AISettings


@app.put("/api/settings")
def save_settings(body: Settings) -> dict:
    """Saves the open course's name, late policies and AI features (in its course.json), and the Ollama model (in
    config.json, since it depends on the computer). Checks the late policies first, saving nothing if one's wrong."""
    config.save_model(body.ai.model)
    config.save_course(body.course.name, body.course.late_policies, body.ai.features)
    return get_settings()


class NewCourse(BaseModel):
    course_id: int


def _not_busy() -> None:
    if ai.running() or push_grades._lock.locked():
        raise HTTPException(409, "Wait for the AI (or a push) to finish, or stop it, before switching courses.")


@app.post("/api/courses")
def add_course(body: NewCourse) -> dict:
    """Adds one of your Canvas courses, making its folder under courses/, and opens it."""
    _not_busy()
    found = canvas.client().get_one(f"courses/{body.course_id}")
    course = config.add_course(found)
    return {"slug": course.slug}


class OpenCourse(BaseModel):
    slug: str


@app.put("/api/course")
def open_course(body: OpenCourse) -> dict:
    """Opens another of your courses."""
    _not_busy()
    return {"slug": config.set_course(body.slug).slug}


# ---- Pulling, and pushing course files ----


@app.post("/api/pull")
def pull() -> StreamingResponse:
    """Pulls everything from Canvas, streaming progress as plain text lines."""
    return _stream(pulling.pull())


@app.get("/api/course-files/push")
def course_files_check() -> dict:
    """The course notebooks you've edited since pulling them, which pushing would upload over their files in Canvas,
    and any it wouldn't, with why. Only reads from Canvas."""
    return course_files.check(canvas.client())


class CourseFilesPushRequest(BaseModel):
    files: list[dict]  # {path, sha256} of each notebook the check showed


@app.post("/api/course-files/push")
def course_files_push(request: CourseFilesPushRequest) -> StreamingResponse:
    """Uploads the notebooks a check showed over their files in Canvas, streaming progress lines."""
    return _stream(course_files.push(canvas.client(), request.files), "ERROR, stopped")


# ---- Assignments ----


@app.get("/api/assignments")
def assignments() -> dict:
    """Lists pulled assignments, in their Canvas groups: how many students have submitted each, how many of its
    responses you've reviewed and pushed, when the AI last processed it, and how many of the students' comments on it
    you haven't reviewed. Also the students with a late penalty, and where."""
    groups = list(storage.group_names().items())
    rows = []
    for a in storage.assignments():
        submissions = storage.submissions(a["id"])
        n_submitted = sum(1 for s in submissions if s.get("submitted_at"))
        found = notebooks.problems(a["id"]) if n_submitted else []
        gradings = grading.load(a["id"])
        position = next((k for k, (gid, _) in enumerate(groups) if gid == a.get("assignment_group_id")), len(groups))
        rows.append(
            {
                "id": a["id"],
                "name": a["name"],
                "group": storage.group_of(a),
                "group_position": position,
                "due_at": a["due_at"],
                "points_possible": a["points_possible"],
                "html_url": a["html_url"],
                "n_students": sum(1 for s in submissions if not s["user"].get("test_student")),
                "n_submitted": n_submitted,
                "n_problems": len(found),
                "n_reviewed": sum(1 for p in found if _reviewed(gradings, p)),
                # Every submitted response to every problem, and how many of those you've reviewed
                "n_responses": sum(len(p["responses"]) for p in found),
                "n_responses_reviewed": sum(_n_reviewed(gradings, p) for p in found),
                "ai_processed_at": ai.processed_at(a["id"]),
                "n_pushed": len(push_grades.load_record(a["id"])),
                "n_unreviewed_comments": students.n_unreviewed(a["id"]),
            }
        )
    return {"assignments": rows, "late_penalties": students.penalized()}


def _assignment_or_404(assignment_id: int) -> dict:
    found = storage.assignment(assignment_id)
    if found is None:
        raise HTTPException(404, "No such assignment in this course. Pull from Canvas to get new ones.")
    return found


@app.get("/api/assignments/{assignment_id}")
def assignment(assignment_id: int) -> dict:
    """Returns one pulled assignment, its submissions, and anything about it to fix."""
    a = _assignment_or_404(assignment_id)
    submissions = storage.submissions(assignment_id)
    gradings = grading.load(assignment_id)
    comments = grading.load_comments(assignment_id)
    # The score pushing would send each student
    scores = {r["user_id"]: r["score"] for r in push_grades.grades(assignment_id)[1]}
    late_days = students.late_days()
    their_comments = students.comments(assignment_id)
    # Everyone on the assignment (but Canvas's Test Student), including those who didn't submit, who pushing gives 0
    rows = [
        {
            "user_id": s["user_id"],
            "name": s["user"]["name"],
            "submitted_at": s.get("submitted_at"),
            "late": s.get("late", False),
            "attempt": s.get("attempt"),
            "score": s.get("score"),
            "files": [f["display_name"] for f in s.get("attachments", [])],
            # How you replaced their submission, if you did: "comment" or "upload" (see pull.replaced)
            "replaced": s.get("replaced"),
            "deducted": sum(g.deducted(s["user_id"]) for g in gradings.values()),
            "score_after": scores.get(s["user_id"]),
            # Private tag -> labels of the problems it's on
            "tags": _tags_by_problem(gradings, s["user_id"]),
            "general_comment": comments.get(str(s["user_id"]), ""),
            # How late they were here, the days of that counted, any penalty, and their late days across the course
            "late_days": students.late_summary(a, s, late_days),
            # Comments they left on their submission, for you to review
            "comments": their_comments.get(s["user_id"], []),
        }
        for s in submissions
        if s.get("submitted_at") or not s["user"].get("test_student")
    ]
    return {
        "assignment": {
            "id": a["id"],
            "name": a["name"],
            "due_at": a["due_at"],
            "points_possible": a["points_possible"],
            "html_url": a["html_url"],
            # How deductions count against the grade in Canvas (see push_grades.scoring)
            "scoring": push_grades.scoring(assignment_id),
            "speed_grader_url": canvas.speed_grader_url(a["id"]),
            "gradebook_url": f"{config.canvas_url()}/courses/{config.course().id}/gradebook",
        },
        "n_students": sum(1 for s in submissions if not s["user"].get("test_student")),
        "n_submitted": sum(1 for s in submissions if s.get("submitted_at")),
        "submissions": sorted(rows, key=lambda s: (not s["submitted_at"], s["name"])),
        "warnings": _assignment_warnings(a, submissions),
    }


def _assignment_warnings(a: dict, submissions: list[dict]) -> list[str]:
    """Things about an assignment's materials that make grading it less reliable, and how to fix them."""
    found = []
    submitted = [s for s in submissions if s.get("submitted_at")]
    if not submitted:
        return found
    problems = notebooks.problems(a["id"])
    folder = course_files.shown(config.course().course_files)
    with_notebook = [
        s for s in submitted if any(f["display_name"].endswith(".ipynb") for f in s.get("attachments", []))
    ]
    if with_notebook and not notebooks.template_path(a["name"]):
        found.append(
            f"There's no blank notebook for “{a['name']}” in {folder}, so its problems and starter code are guessed "
            "from what most students' notebooks share. Pull, or put its blank notebook (or its Markdown or LaTeX) "
            "there, with the assignment's name, as in Canvas, at the top."
        )
    if with_notebook and not problems:
        found.append(
            "No problems found in this assignment's notebook. A problem starts at a markdown cell headed like "
            "“### Problem 1”, “**Problem A2**” or “**A2.**” (see the README)."
        )
    if missing := len(submitted) - len(with_notebook):
        found.append(
            f"{missing} student{' who' if missing == 1 else 's who'} submitted no notebook (.ipynb) get 0 unless you "
            "upload one for them on the Submissions page (their files are listed there)."
        )
    if problems:
        key = answer_keys.status(a["name"], problems)
        if key["path"] and key["stale"]:
            found.append(
                f"The answer key {key['path']} changed since it was last run. Run `uv run src/answer_keys.py`."
            )
        if key["path"] and key["missing"]:
            found.append(
                f"The answer key {key['path']} doesn't cover problem {', '.join(key['missing'])}: it should copy "
                "each problem's statement word for word, so the app can find its answer."
            )
    return found


def _n_reviewed(gradings: dict[str, grading.ProblemGrading], problem: dict) -> int:
    """How many of a problem's responses you've reviewed."""
    g = gradings.get(problem["label"])
    return 0 if g is None else len({r["user_id"] for r in problem["responses"]} & set(g.reviewed_users))


def _reviewed(gradings: dict[str, grading.ProblemGrading], problem: dict) -> bool:
    """Whether you've reviewed every response to a problem."""
    g = gradings.get(problem["label"])
    return g is not None and g.reviewed([r["user_id"] for r in problem["responses"]])


def _tags_by_problem(gradings: dict[str, grading.ProblemGrading], user_id: int) -> dict[str, list[str]]:
    tags: dict[str, list[str]] = {}
    for label, g in gradings.items():
        for tag in g.tags.get(user_id, []):
            tags.setdefault(tag, []).append(label)
    return tags


@app.get("/api/assignments/{assignment_id}/problems")
def problems(assignment_id: int) -> list[dict]:
    """Lists an assignment's problems."""
    gradings = grading.load(assignment_id)
    return [
        {
            "label": p["label"],
            "title": p["title"],
            "points": p["points"],
            "n_answered": sum(1 for r in p["responses"] if r["cells"]),
            "reviewed": _reviewed(gradings, p),
        }
        for p in notebooks.problems(assignment_id)
    ]


@app.get("/api/assignments/{assignment_id}/problems/{index}")
def problem(assignment_id: int, index: int) -> dict:
    """Returns one problem's statement, every student's response to it, its deductions, what the AI found, and the
    private tags used anywhere in the assignment. Blank responses come with the student's responses to the problems
    around it, in case they answered it there."""
    found = notebooks.problems(assignment_id)
    if not 0 <= index < len(found):
        raise HTTPException(404, "No such problem. The assignment may have changed: go back and open it again.")
    gradings = grading.load(assignment_id)
    label = found[index]["label"]
    return {
        **found[index],
        "responses": [
            # (A part of a problem shows all their cells for the problem instead)
            r if r["cells"] or r.get("whole") else {**r, "neighbors": notebooks.neighbors(found, index, r["user_id"])}
            for r in found[index]["responses"]
        ],
        "grading": gradings.get(label, grading.ProblemGrading()),
        "ai": ai_result(assignment_id, label),
        "key": _key(assignment_id, found, label),
        "tag_names": sorted({t for g in gradings.values() for tags in g.tags.values() for t in tags}),
        # Students the AI found had changed this problem itself: user ID -> explanations
        "flags": {
            u: [f["explanation"] for f in flags if f["problem"] == label]
            for u, flags in ai.load_flags(assignment_id).items()
            if any(f["problem"] == label for f in flags)
        },
    }


def _key(assignment_id: int, found: list[dict], label: str) -> dict | None:
    """A problem's answer key (see answer_keys.py), or None without one: {question, grading, answer}, the problem as
    the key copies it and its grading notes (each as markdown paragraphs), and the rest of the key, as cells to show.
    A key's text cells written in code (marimo's `mo.md(...)`, which can show results) show as what they say."""
    a = storage.assignment(assignment_id)
    cells = answer_keys.problem_key_cells(a["name"], found).get(label) if a else None
    if not cells:
        return None
    question, cells = answer_keys.split_question(cells, next(p for p in found if p["label"] == label))
    shown = []
    for cell in cells:
        source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        source = source.strip()
        if cell["cell_type"] == "markdown":
            shown.append({"type": "markdown", "source": source})
            continue
        if source == "import marimo as mo":
            continue
        if not source.startswith("mo.md("):
            shown.append(notebooks._simplify(cell))
        for output in cell.get("outputs", []):
            if "text/markdown" in (data := output.get("data") or {}):
                text = data["text/markdown"]
                shown.append({"type": "markdown", "source": "".join(text) if isinstance(text, list) else text})
    notes, shown = answer_keys.split_grading(shown)
    return {"question": question, "grading": notes, "answer": shown}


@app.get("/api/assignments/{assignment_id}/notebooks/{user_id}")
def student_notebook(assignment_id: int, user_id: int, source: str | None = None) -> dict:
    """A student's whole notebook, each cell marked as the assignment's, changed, removed, or theirs; the AI's flags
    for changes to the problems; the feedback pushing would send them; and their private tags. It's the version shown
    (their .ipynb, or their .html export if that has more of their work), or the `source` asked for; `sources` says
    which is which."""
    cells = notebooks.notebook(assignment_id, user_id, source)
    submission = next((s for s in storage.submissions(assignment_id) if s["user_id"] == user_id), {})
    return {
        # No cells if they didn't submit a notebook; their files, so you can look at whatever they did submit
        "cells": cells or [],
        "sources": {
            **notebooks.sources(assignment_id, user_id),
            "showing": source or notebooks.sources(assignment_id, user_id)["shown"],
        },
        "files": [f["display_name"] for f in submission.get("attachments", [])],
        "flags": ai.load_flags(assignment_id).get(str(user_id), []),
        **student_feedback(assignment_id, user_id),
    }


@app.get("/api/assignments/{assignment_id}/feedback/{user_id}")
def student_feedback(assignment_id: int, user_id: int) -> dict:
    """The score and comment pushing would send a student, their private tags (tag -> problem labels), the comments
    they left on their submission, and the late days they've used here and across the course."""
    assignment, rows = push_grades.grades(assignment_id)
    row = next((r for r in rows if r["user_id"] == user_id), None)
    submission = next((s for s in storage.submissions(assignment_id) if s["user_id"] == user_id), {})
    return {
        "feedback": row and {**row, "points_possible": assignment["points_possible"]},
        "tags": _tags_by_problem(grading.load(assignment_id), user_id),
        "comments": students.comments(assignment_id).get(user_id, []),
        "late_days": students.late_summary(assignment, {"user_id": user_id, **submission}, students.late_days()),
        "speed_grader_url": canvas.speed_grader_url(assignment_id, user_id),
    }


@app.get("/api/assignments/{assignment_id}/grading/{label}")
def get_grading(assignment_id: int, label: str) -> grading.ProblemGrading:
    """Returns a problem's deductions and which students they're applied to."""
    return grading.load(assignment_id).get(label, grading.ProblemGrading())


@app.put("/api/assignments/{assignment_id}/grading/{label}")
def save_grading(assignment_id: int, label: str, problem: grading.ProblemGrading) -> grading.ProblemGrading:
    """Saves a problem's deductions and which students they're applied to."""
    grading.save(assignment_id, label, problem)
    return problem


# ---- Process with AI ----


@app.get("/api/assignments/{assignment_id}/ai/{label}")
def ai_result(assignment_id: int, label: str) -> dict:
    """What the AI found for a problem: what each response does, and responses that may make your deductions'
    mistakes."""
    return ai.load_results(assignment_id).get(label, {"candidates": {}})


@app.get("/api/assignments/{assignment_id}/ai")
def ai_pending(assignment_id: int) -> dict:
    """What Process with AI has left to do in an assignment, by step, and anything stopping it."""
    _assignment_or_404(assignment_id)
    return ai.pending(assignment_id)


class Steps(BaseModel):
    steps: list[Literal["split", "tag", "mistakes"]]


@app.post("/api/assignments/{assignment_id}/ai")
def start_ai(assignment_id: int, body: Steps) -> dict:
    """Starts the AI on the steps chosen, for what it hasn't done yet in an assignment, in the background."""
    _assignment_or_404(assignment_id)
    try:
        ai.start(assignment_id, body.steps)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    return ai_status()


@app.post("/api/assignments/{assignment_id}/grading/{label}/deductions/{deduction_id}/candidates")
def find_candidates(assignment_id: int, label: str, deduction_id: str) -> dict:
    """Starts the AI checking every other response for a deduction's mistake, in the background."""
    try:
        ai.start_candidates(assignment_id, label, deduction_id)
    except KeyError as exc:
        raise HTTPException(404, "No such deduction. Is it saved?") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    return ai_status()


@app.get("/api/ai")
def ai_status() -> dict:
    """How the AI's job that's running (or last ran) is going."""
    job = ai.job
    if job is None:
        return {"running": False}
    return {
        "running": not job.finished,
        "assignment_id": job.assignment_id,
        "kind": job.kind,
        "steps": job.steps,
        "step": job.step,
        "deduction_id": job.deduction_id,
        "message": job.message,
        "done": job.done,
        "error": job.error,
    }


@app.delete("/api/ai")
def cancel_ai() -> dict:
    """Stops the running job after the AI's current answer. What it finished is kept."""
    if ai.job:
        ai.job.cancelled = True
    return ai_status()


# ---- Students ----


class Comment(BaseModel):
    text: str


@app.put("/api/assignments/{assignment_id}/comments/{user_id}")
def save_comment(assignment_id: int, user_id: int, comment: Comment) -> dict:
    """Saves your general comment for a student, which pushing adds to the end of their Canvas comment."""
    grading.save_comment(assignment_id, user_id, comment.text)
    return student_feedback(assignment_id, user_id)


@app.get("/api/students/{user_id}")
def student(user_id: int) -> dict:
    """A student's lateness on every assignment, and where their late days went (see students.history), with a link
    to each of their submissions in Canvas's SpeedGrader."""
    found = students.history(user_id)
    if found is None:
        raise HTTPException(404, "No such student in this course's pulled assignments.")
    for a in found["assignments"]:
        a["speed_grader_url"] = canvas.speed_grader_url(a["id"], user_id)
    return found


class Allowed(BaseModel):
    policy: int  # Its place in the course's late policies
    days: int | None  # None gives them what the policy gives everyone


@app.put("/api/students/{user_id}/late-days")
def set_allowed(user_id: int, setting: Allowed) -> dict:
    """Gives a student a number of late days under one of the course's late policies. Returns their page's data."""
    try:
        students.set_allowed(user_id, setting.policy, setting.days)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return student(user_id)


class DaysCounted(BaseModel):
    # None counts every day they were late
    days: int | None


@app.put("/api/assignments/{assignment_id}/late-days/{user_id}")
def set_days_counted(assignment_id: int, user_id: int, setting: DaysCounted) -> dict:
    """Sets how many of the days a student's submission was late count against them (spending their late days, then
    a penalty), e.g. 0 for one a minute late. Returns their feedback, with the score and comment that now follow."""
    students.set_days_counted(assignment_id, user_id, setting.days)
    return student_feedback(assignment_id, user_id)


class Reviewed(BaseModel):
    reviewed: bool


@app.put("/api/student-comments/{comment_id}")
def review_student_comment(comment_id: int, setting: Reviewed) -> dict:
    """Marks a comment a student left on their submission reviewed, or not."""
    students.set_reviewed(comment_id, setting.reviewed)
    return {"id": comment_id, "reviewed": setting.reviewed}


class FromComment(BaseModel):
    comment_id: int


@app.put("/api/assignments/{assignment_id}/replaced/{user_id}")
def use_comment_files(assignment_id: int, user_id: int, setting: FromComment) -> dict:
    """Makes the files a student attached to one of their comments their submission (e.g. they sent their notebook as
    a comment by mistake), submitted when they left the comment. Pulls the assignment again from Canvas, so it takes
    effect now, and keeps taking effect on every later pull."""
    return {"pulled": pulling.replace_submission(assignment_id, user_id, {"comment_id": setting.comment_id})}


@app.post("/api/assignments/{assignment_id}/replaced/{user_id}")
def upload_submission(
    assignment_id: int, user_id: int, files: list[UploadFile], submitted_at: Annotated[str, Form()]
) -> dict:
    """Makes files you upload a student's submission (e.g. ones they emailed you), submitted at `submitted_at` (ISO
    8601, with a time zone). Pulls the assignment again from Canvas, which scrubs names from them as it saves them."""
    try:
        when = datetime.fromisoformat(submitted_at)
    except ValueError:
        raise HTTPException(422, "submitted_at isn't an ISO 8601 time") from None
    if when.tzinfo is None:
        raise HTTPException(422, "submitted_at needs a time zone")
    if not files:
        raise HTTPException(422, "No files")
    uploads = {f"upload{i}{Path(f.filename or '').suffix.lower()}": f.file.read() for i, f in enumerate(files, 1)}
    replacement = {"files": list(uploads), "submitted_at": when.astimezone(UTC).isoformat().replace("+00:00", "Z")}
    return {"pulled": pulling.replace_submission(assignment_id, user_id, replacement, uploads)}


@app.delete("/api/assignments/{assignment_id}/replaced/{user_id}")
def undo_replaced(assignment_id: int, user_id: int) -> dict:
    """Makes the submission a student made in Canvas theirs again, in place of the one you replaced it with."""
    return {"pulled": pulling.replace_submission(assignment_id, user_id, None)}


# ---- Pushing grades ----


class Scoring(BaseModel):
    percent: bool | None


@app.put("/api/assignments/{assignment_id}/scoring")
def set_scoring(assignment_id: int, setting: Scoring) -> dict:
    """Sets whether deductions are percentages of the grade (None: the default, see push_grades.scoring)."""
    grading.save_settings(assignment_id, percent=setting.percent)
    return push_grades.scoring(assignment_id)


@app.get("/api/assignments/{assignment_id}/push")
def push_check(assignment_id: int, force: bool = False) -> dict:
    """What pushing would send to Canvas, and anything that makes it unsafe. Only reads from Canvas. With `force`,
    every grade and comment would be sent again, replacing the comments pushed before."""
    return push_grades.check(assignment_id, canvas.client(), force)


class Choice(BaseModel):
    """What to do for a student already graded in Canvas (see push_grades.push)."""

    grade: Literal["none", "update"] = "none"
    comment: Literal["none", "replace", "add"] = "none"


class PushRequest(BaseModel):
    token: str
    force: bool = False
    # For students the check listed as already graded in Canvas, by user ID: those left out get nothing
    choices: dict[int, Choice] = {}
    # Students whose grades to post once pushed
    post: list[int] = []


@app.post("/api/assignments/{assignment_id}/push")
def push(assignment_id: int, request: PushRequest) -> StreamingResponse:
    """Pushes the grades and comments a check showed (identified by its token), streaming progress lines."""
    choices = {user_id: choice.model_dump() for user_id, choice in request.choices.items()}
    lines = push_grades.push(assignment_id, request.token, request.force, choices, request.post)
    return _stream(lines, "ERROR, stopped")


@app.get("/files/{assignment_id}/{user_id}/{name}")
def submission_file(assignment_id: int, user_id: int, name: str) -> FileResponse:
    """Serves a submitted file. Sandboxed so scripts in student HTML can't call this app."""
    path = storage.assignment_dir(assignment_id) / "files" / str(user_id) / Path(name).name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, headers={"Content-Security-Policy": "sandbox"})


if __name__ == "__main__":
    print("Speed Grader Plus: open http://localhost:8000 in your browser.")
    uvicorn.run("app:app", port=8000, reload=True, reload_includes=["*.py"], reload_excludes=["courses/*"])
