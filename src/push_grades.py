"""Pushes grades and feedback to Canvas, making sure students can't see them yet.

Every push checks Canvas itself again, not the pulled copy:

- The assignment must use manual posting, so grades and comments stay hidden from students until you post them in
  Canvas. Otherwise nothing is pushed.
- Students already graded in Canvas, other than by the app (e.g. in SpeedGrader), and students whose grade is posted,
  are listed apart, and nothing is sent for them unless you choose, for each: whether to update their score, and
  whether to replace your comments on their submission with this one, or add it to them. A change to a posted grade
  shows right away.
- Each submission Canvas sends back after grading must still be unposted (unless it was posted already), or pushing
  stops there.
- Afterwards, every pushed submission is checked again.

Nothing is posted unless you tick it: after pushing, a push posts the grades of the students you chose (see `push`),
and only those. It never changes an assignment's posting policy.

A student is pushed once you've reviewed their response to every problem. Their score is the assignment's points
minus all their deductions, and any late penalty (see students.late_penalty), and their comment lists each deduction's
feedback, then the late penalty's, then your general comment for them, if any. In a problem set whose notebook gives problems points as percentages of the grade, deductions are percentages
too: see `scoring`. A student who didn't submit a notebook (or anything) gets 0, without waiting on review, and your general comment
for them as their whole comment: "No submission" if you haven't written one. Someone who didn't submit anything is
only pushed once their due date (with any extension) has passed.

Comments go to Canvas as HTML, through its GraphQL API (its REST API strips formatting), with each problem's label in
bold; Canvas keeps a plain-text copy too. Comments are matched against Canvas each time, not by remembered IDs, and
ignoring formatting and spacing: a push posts a student's comment only if it isn't
already there, and removes your older comments on their submission that the app pushed before (or duplicates of the
current one), so an interrupted push or a comment deleted in Canvas can't leave them with two. pushed.json records
each student's last pushed score and comment, and every comment text pushed for them. What was pushed is recorded in
pushed.json, so pushing again only sends what changed.
"""

import hashlib
import html
import json
import re
import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime

import requests

import canvas
import config
import grading
import notebooks
import storage
import students

_lock = threading.Lock()

# The whole comment for a student who didn't submit a notebook
NO_SUBMISSION = "No submission"


def _record_path(assignment_id: int):
    return storage.assignment_dir(assignment_id) / "pushed.json"


def load_record(assignment_id: int) -> dict[str, dict]:
    """What was last pushed for each student, by user ID: score, comment, every comment text pushed, pushed_at."""
    return storage.read_json(_record_path(assignment_id), {})


def _html(text: str) -> str:
    """Plain text as HTML for a Canvas comment: escaped, with its line breaks (as <br> followed by a newline, which is
    what shows as a new line in Canvas)."""
    return html.escape(text, quote=False).replace("\n", "<br>\n")


def _comment(deductions: list[tuple[str, str]], general: str) -> tuple[str, str]:
    """A student's whole comment, as plain text and as HTML: each deduction's feedback after its problem's label
    (in bold, in the HTML), then a blank line, then your general comment."""
    plain = "\n".join(f"{label}: {text}" for label, text in deductions)
    formatted = "<br>\n".join(f"<strong>{_html(label)}:</strong> {_html(text)}" for label, text in deductions)
    return (
        "\n\n".join(part for part in [plain, general] if part),
        "<br>\n<br>\n".join(part for part in [formatted, _html(general)] if part),
    )


def _assignment(assignment_id: int) -> dict:
    return storage.assignment(assignment_id)


def scoring(assignment_id: int) -> dict:
    """How deductions count against the grade in Canvas: {percent, scale (Canvas points per point off), default}.

    A problem set's notebook gives its problems points as percentages of the grade, e.g. "(35 points)" in an
    assignment worth 7 in Canvas, so there a deduction of 1 takes off 1% of the Canvas points. That's the default when
    every problem has points and they don't add up to the assignment's points in Canvas (`default`); a part with no
    points of its own (e.g. "**A7.1**" under "**Problem A7** (15 points)"), and an extra-credit problem, don't count
    towards that. You can set it either way for each assignment (`percent`). Otherwise a deduction of 1 takes off 1
    point in Canvas.
    """
    assignment = _assignment(assignment_id)
    points = [
        p["points"]
        for p in notebooks.problems(assignment_id)
        if (p["points"] is not None or not p.get("parent")) and not p.get("extra_credit")
    ]
    default = bool(points) and None not in points and abs(sum(points) - assignment["points_possible"]) > 1
    setting = grading.load_settings(assignment_id).get("percent")
    percent = default if setting is None else setting
    return {"percent": percent, "scale": assignment["points_possible"] / 100 if percent else 1.0, "default": default}


def grades(assignment_id: int) -> tuple[dict, list[dict]]:
    """The assignment (with its `scoring`), and each student's score and feedback from your grading."""
    assignment = {**_assignment(assignment_id), "scoring": scoring(assignment_id)}
    percent, scale = assignment["scoring"]["percent"], assignment["scoring"]["scale"]
    problems = notebooks.problems(assignment_id)
    gradings = grading.load(assignment_id)
    labels = [p["label"] for p in problems]
    labels += [label for label in gradings if label not in labels]
    # Extra-credit problems, whose points are added for what a student does, rather than taken off
    extra_credit = {p["label"]: p for p in problems if p.get("extra_credit")}
    submissions = storage.submissions(assignment_id)
    comments = grading.load_comments(assignment_id)
    late_days = students.late_days()
    rows = []
    for s in sorted((s for s in submissions if not s["user"].get("test_student")), key=lambda s: s["user"]["name"]):
        user_id = s["user_id"]
        general = comments.get(str(user_id), "")
        row = {
            "user_id": user_id,
            "name": s["user"]["name"],
            "general_comment": general,
            "submitted": bool(s.get("submitted_at")),
        }
        if not any(f["display_name"].endswith(".ipynb") for f in s.get("attachments", [])):
            comment = general or NO_SUBMISSION
            rows.append(
                {
                    **row,
                    "score": 0.0,
                    "comment": comment,
                    "html": _html(comment),
                    "unreviewed": [],
                    "no_submission": True,
                }
            )
            continue
        lines, total = [], 0.0
        # Extra credit earned, by problem, and your feedback on it (not as points off; nothing for one they skipped)
        earned, feedback = {}, []
        for label in labels:
            g = gradings.get(label)
            if label in extra_credit:
                if points := _extra_credit(extra_credit[label], g, user_id):
                    earned[label] = points
                    feedback += [
                        (f"Extra credit {label}", d.text) for d in g.deductions if d.id in g.applied.get(user_id, [])
                    ]
                continue
            for d in g.deductions if g else []:
                if d.id in g.applied.get(user_id, []):
                    total += d.points
                    off = f" (−{d.points:g}{'%' if percent else ''})" if d.points else ""
                    lines.append((f"Problem {label}{off}", d.text))
        extra = sum(earned.values())
        if earned:
            lines.append((f"Extra credit (+{extra:g}{'%' if percent else ''})", ", ".join(earned)))
            lines += feedback
        late_share = 0.0
        if late := students.late_penalty(assignment_id, late_days.get(user_id, {})):
            late_share, explanation = late
            lines.append((f"Late (−{late_share:.0%})", explanation))
        unreviewed = [
            p["label"]
            for p in problems
            if user_id not in gradings.get(p["label"], grading.ProblemGrading()).reviewed_users
        ]
        comment, formatted = _comment(lines, general)
        rows.append(
            {
                **row,
                "score": round(
                    max(0.0, (assignment["points_possible"] + extra * scale) * (1 - late_share) - total * scale), 2
                ),
                "comment": comment,
                "html": formatted,
                "unreviewed": unreviewed,
                "no_submission": False,
            }
        )
    return assignment, rows


def _extra_credit(problem: dict, g: grading.ProblemGrading | None, user_id: int) -> float:
    """The extra credit a student earns on an extra-credit problem: its points, less the deductions you applied, once
    you've reviewed their response. Nothing for a blank response, or one you haven't reviewed."""
    response = next((r for r in problem["responses"] if r["user_id"] == user_id), None)
    if not g or not response or not response["cells"] or user_id not in g.reviewed_users:
        return 0.0
    return max(0.0, (problem["points"] or 0.0) - g.deducted(user_id))


def check(assignment_id: int, client: canvas.Canvas, force: bool = False) -> dict:
    """What a push would send, and anything that makes it unsafe, checked against Canvas. Only reads from Canvas.

    With `force`, every student's grade and comment are sent again, even if they're already in Canvas, and the
    comments the app pushed before are replaced (e.g. to update their formatting, or attach them to the latest
    attempt).

    Students whose grade is posted, or who have a hidden grade in Canvas the app didn't push (e.g. one entered in
    SpeedGrader, or changed there since), are listed as `already_graded` instead, unless both their score and comment
    are already there: a push sends nothing for them unless you choose (see `push`). `to_post` lists the students
    whose grades in Canvas are hidden now, whom a push can post, as well as those it pushes."""
    assignment, rows = grades(assignment_id)
    live = client.get_one(f"courses/{config.course().id}/assignments/{assignment_id}")
    blockers = []
    if live.get("post_manually") is not True:
        blockers.append(
            "This assignment posts grades automatically, so students would see pushed grades right away. Set its "
            "grade posting policy to Manual in the Canvas gradebook, then try again."
        )
    if live.get("moderated_grading"):
        blockers.append("This assignment uses moderated grading, which pushing doesn't support.")
    if live.get("grading_type") != "points":
        blockers.append(f"This assignment is graded as {live.get('grading_type')}, not points.")

    me = client.get_one("users/self")["id"]
    submissions = client.get_all(
        f"courses/{config.course().id}/assignments/{assignment_id}/submissions", {"include[]": ["submission_comments"]}
    )
    live_submissions = {s["user_id"]: s for s in submissions}
    record = load_record(assignment_id)
    to_push, skipped, already_graded = [], [], []
    for row in rows:
        live_submission = live_submissions.get(row["user_id"], {})
        last = record.get(str(row["user_id"]), {})
        if live_submission.get("excused"):
            skipped.append({**row, "reason": "Excused in Canvas"})
            continue
        if not row["submitted"] and live_submission.get("submitted_at"):
            skipped.append({**row, "reason": "Submitted since your last pull. Pull again to grade it."})
            continue
        if not row["submitted"] and not _past(live_submission.get("cached_due_date")):
            skipped.append({**row, "reason": "Didn't submit, but isn't due yet (or has no due date)"})
            continue
        if row["unreviewed"]:
            skipped.append({**row, "reason": f"Not reviewed yet: problem {', '.join(row['unreviewed'])}"})
            continue

        current = _normalized(row["comment"])
        ours = {_normalized(t) for t in [*last.get("texts", []), last.get("comment", ""), row["comment"]]} - {""}
        # The grade in Canvas, before any late policy of Canvas's
        canvas_score = live_submission.get("entered_score", live_submission.get("score"))
        posted = bool(live_submission.get("posted_at"))
        pushed_by_app = last.get("score") is not None and _same(last["score"], canvas_score)
        if posted or (canvas_score is not None and not pushed_by_app):
            # All your comments on their submission, whether the app pushed them or not
            yours = [c for c in live_submission.get("submission_comments", []) if c.get("author_id") == me]
            in_canvas = bool(current) and any(_normalized(c.get("comment")) == current for c in yours)
            same_score = _same(row["score"], canvas_score)
            if same_score and (in_canvas or not current):
                where = "posted" if posted else "hidden"
                skipped.append({**row, "reason": f"Already in Canvas ({where}), with the same score and comment"})
                continue
            already_graded.append(
                {
                    **row,
                    "submission_id": live_submission.get("id"),
                    "attempt": live_submission.get("attempt"),
                    "canvas_score": canvas_score,
                    "posted": posted,
                    "same_score": same_score,
                    "comment_in_canvas": in_canvas,
                    "your_comments": [{"id": c["id"], "text": c.get("comment", "")} for c in yours],
                    "texts": sorted(ours),
                }
            )
            continue

        # Your comments on their submission that the app pushed, before or now
        mine = [
            c
            for c in live_submission.get("submission_comments", [])
            if c.get("author_id") == me and _normalized(c.get("comment")) in ours
        ]
        keep = None if force else max((c["id"] for c in mine if _normalized(c.get("comment")) == current), default=None)
        remove = sorted(c["id"] for c in mine if c["id"] != keep)
        send_comment = bool(current) and keep is None
        if not force and last.get("score") == row["score"] and not send_comment and not remove:
            skipped.append({**row, "reason": "Already pushed, and unchanged"})
            continue
        to_push.append(
            {
                **row,
                # Where the comment goes: their submission, and its latest attempt
                "submission_id": live_submission.get("id"),
                "attempt": live_submission.get("attempt"),
                "send_comment": send_comment,
                # The comment's already in Canvas (e.g. from a push that was cut off)
                "comment_in_canvas": bool(current) and not send_comment,
                "remove_comment_ids": remove,
                "texts": sorted(ours),
            }
        )
    names = {row["user_id"]: row["name"] for row in rows}
    to_post = [
        {
            "user_id": s["user_id"],
            "name": names[s["user_id"]],
            "score": s.get("entered_score", s.get("score")),
            "excused": bool(s.get("excused")),
        }
        for s in submissions
        if s["user_id"] in names
        and not s.get("posted_at")
        and (s.get("excused") or s.get("entered_score", s.get("score")) is not None)
    ]
    return {
        "points_possible": assignment["points_possible"],
        "scoring": assignment["scoring"],
        "manual_posting": live.get("post_manually") is True,
        "blockers": blockers,
        "to_push": to_push,
        "skipped": skipped,
        "already_graded": already_graded,
        "to_post": sorted(to_post, key=lambda s: s["name"]),
        # Identifies exactly what would be pushed, so a push only goes ahead if nothing's changed since you looked
        "token": _token([to_push, already_graded]),
    }


def _token(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def _same(score: float | None, other: float | None) -> bool:
    """Whether two scores are the same (to the cent), neither missing."""
    return score is not None and other is not None and abs(score - other) <= 0.005


def _past(due: str | None) -> bool:
    """Whether a Canvas due date has passed."""
    return bool(due) and datetime.fromisoformat(due) < datetime.now(UTC)


# Adds a (formatted) comment to a submission's attempt, as SpeedGrader does
COMMENT = """
mutation($id: ID!, $comment: String!, $attempt: Int) {
  createSubmissionComment(input: {submissionId: $id, comment: $comment, attempt: $attempt}) {
    submissionComment { _id }
    errors { attribute message }
  }
}"""


def _normalized(comment: str | None) -> str:
    """A comment's words, for comparing what's in Canvas with what we'd push: its text without any formatting, or
    spacing (Canvas keeps a plain-text copy of a formatted comment, and its line breaks can differ)."""
    text = re.sub(r"<[^>]+>", "", html.unescape(comment or ""))
    return re.sub(r"\s+", "", text)


def push(
    assignment_id: int,
    token: str,
    force: bool = False,
    choices: dict[int, dict] | None = None,
    post: list[int] | None = None,
) -> Iterator[str]:
    """Pushes what `check` showed (identified by its `token`), then posts the grades of the students in `post`,
    yielding progress lines.

    `choices` says what to do for each of its `already_graded` students, by user ID: {"grade": "none" or "update",
    "comment": "none", "replace" (your comments on their submission with this one) or "add" (this one to them)}.
    Students it leaves out get nothing. For a posted grade, students see the change right away.

    `post` can name students it pushes, already graded students whose grade is hidden, and those in its `to_post`.
    Their grades and comments are posted only once everything's pushed, and the rest checked to be still hidden."""
    if not _lock.acquire(blocking=False):
        yield "Not pushing: another push is already running."
        return
    try:
        yield from _push(assignment_id, token, force, choices or {}, post or [])
    finally:
        _lock.release()


def _push(assignment_id: int, token: str, force: bool, choices: dict[int, dict], post: list[int]) -> Iterator[str]:
    client = canvas.client()
    yield "Checking Canvas again before pushing…"
    plan = check(assignment_id, client, force)
    if plan["blockers"]:
        yield "Not pushing: " + " ".join(plan["blockers"])
        return
    if plan["token"] != token:
        yield "Not pushing: the grades changed since you looked them over. Close this and look again."
        return
    already = {row["user_id"]: row for row in plan["already_graded"]}
    if unknown := set(choices) - set(already):
        yield f"Not pushing: {len(unknown)} of your choices are for students who aren't listed as already graded."
        return
    chosen = [
        (already[user_id], choice)
        for user_id, choice in choices.items()
        if choice.get("grade") == "update" or choice.get("comment") in ("replace", "add")
    ]
    postable = (
        {row["user_id"] for row in plan["to_push"]}
        | {row["user_id"] for row in plan["already_graded"] if not row["posted"]}
        | {s["user_id"] for s in plan["to_post"]}
    )
    if unknown := set(post) - postable:
        yield f"Not pushing: {len(unknown)} of the students to post don't have a hidden grade to post."
        return
    if not plan["to_push"] and not chosen and not post:
        yield "Nothing to push."
        return

    record = load_record(assignment_id)
    base = f"courses/{config.course().id}/assignments/{assignment_id}/submissions"
    n, possible = len(plan["to_push"]), plan["points_possible"]
    pushed = []  # Students whose grades were hidden when pushed, to check they still are
    for i, row in enumerate(plan["to_push"], start=1):
        user_id = row["user_id"]
        returned = client.put(f"{base}/{user_id}", {"submission[posted_grade]": f"{row['score']:g}"})
        pushed.append(user_id)
        if returned.get("posted_at"):
            yield (
                f"STOPPED after {i} of {n}: Canvas says {row['name']}'s grade is posted, so they may be able to see "
                "it. Its comment wasn't sent. Check the assignment's posting policy in Canvas before pushing again."
            )
            return
        if row["send_comment"]:
            variables = {"id": str(row["submission_id"]), "comment": row["html"], "attempt": row["attempt"]}
            client.graphql(COMMENT, variables)
        # Recorded once the grade and comment are both in, so an interrupted push sends them again
        record[str(user_id)] = {
            "score": row["score"],
            "comment": row["comment"],
            "texts": row["texts"],
            "pushed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        storage.write_json(_record_path(assignment_id), record)
        _delete_comments(client, base, user_id, row["remove_comment_ids"])
        removed = len(row["remove_comment_ids"])
        note = f", removed {removed} older comment{'' if removed == 1 else 's'}" if removed else ""
        yield f"Pushed {i} of {n}: {row['name']} ({row['score']:g} / {possible:g}{note})"

    # Already graded in Canvas: only what you chose for each
    for i, (row, choice) in enumerate(chosen, start=1):
        user_id, done = row["user_id"], []
        entry = dict(record.get(str(user_id), {}))
        if choice.get("grade") == "update" and not row["same_score"]:
            returned = client.put(f"{base}/{user_id}", {"submission[posted_grade]": f"{row['score']:g}"})
            if not row["posted"]:
                pushed.append(user_id)
                if returned.get("posted_at"):
                    yield (
                        f"STOPPED at already graded {i} of {len(chosen)}: Canvas says {row['name']}'s grade is "
                        "posted, so they may be able to see it. Check the assignment's posting policy in Canvas."
                    )
                    return
            entry["score"] = row["score"]
            done.append(f"score {row['canvas_score'] if row['canvas_score'] is not None else '—'} → {row['score']:g}")
        remove = []
        current = _normalized(row["comment"])
        if choice.get("comment") in ("replace", "add") and current:
            keep = next((c["id"] for c in row["your_comments"] if _normalized(c["text"]) == current), None)
            if keep is None:
                variables = {"id": str(row["submission_id"]), "comment": row["html"], "attempt": row["attempt"]}
                client.graphql(COMMENT, variables)
            if choice["comment"] == "replace":
                remove = [c["id"] for c in row["your_comments"] if c["id"] != keep]
            entry |= {"comment": row["comment"], "texts": row["texts"]}
            done.append("comment already there" if keep is not None else "comment added")
        record[str(user_id)] = {**entry, "pushed_at": datetime.now(UTC).isoformat(timespec="seconds")}
        storage.write_json(_record_path(assignment_id), record)
        _delete_comments(client, base, user_id, remove)
        if remove:
            done.append(f"removed {len(remove)} older comment{'' if len(remove) == 1 else 's'} of yours")
        shown = ", students see it now" if row["posted"] else ""
        yield f"Updated already graded {i} of {len(chosen)}: {row['name']} ({', '.join(done) or 'nothing to do'}{shown})"

    hidden = [user_id for user_id in pushed if user_id not in post]
    if hidden:
        yield "Checking that every grade pushed while hidden, and not to post, is still hidden…"
        live = {s["user_id"]: s for s in client.get_all(base)}
        if visible := [user_id for user_id in hidden if live.get(user_id, {}).get("posted_at")]:
            yield f"WARNING: Canvas shows {len(visible)} pushed grade(s) as posted. Check the assignment in Canvas now."
            return
        yield f"Pushed {len(hidden)} grade{'' if len(hidden) == 1 else 's'} still hidden from students."
    if post:
        yield from _post(client, assignment_id, post)
    else:
        yield "Done."


def _delete_comments(client: canvas.Canvas, base: str, user_id: int, comment_ids: list[int]) -> None:
    for comment_id in comment_ids:
        try:
            client.delete(f"{base}/{user_id}/comments/{comment_id}")
        except requests.HTTPError as exc:
            if exc.response.status_code != 404:  # Already gone is fine
                raise


# Posts the grades (and comments) of just these students, as the gradebook's "Post grades" does
POST = """
mutation($id: ID!, $students: [ID!]) {
  postAssignmentGrades(input: {assignmentId: $id, onlyStudentIds: $students}) {
    progress { _id }
    errors { attribute message }
  }
}"""


def _post(client: canvas.Canvas, assignment_id: int, user_ids: list[int]) -> Iterator[str]:
    """Posts these students' grades and comments, then checks Canvas shows them posted."""
    n = len(user_ids)
    yield f"Posting {n} grade{'' if n == 1 else 's'}…"
    data = client.graphql(POST, {"id": str(assignment_id), "students": [str(u) for u in user_ids]})
    progress = data["postAssignmentGrades"]["progress"]["_id"]
    for _ in range(60):
        state = client.get_one(f"progress/{progress}").get("workflow_state")
        if state in ("completed", "failed"):
            break
        time.sleep(2)
    if state != "completed":
        yield f"WARNING: Canvas's posting job is {state}. Check the assignment in Canvas."
        return
    base = f"courses/{config.course().id}/assignments/{assignment_id}/submissions"
    live = {s["user_id"]: s for s in client.get_all(base)}
    posted = sum(1 for u in user_ids if live.get(u, {}).get("posted_at"))
    if posted < n:
        yield f"WARNING: Canvas shows only {posted} of the {n} grades as posted. Check it in Canvas."
    else:
        yield f"Done: posted {n} grade{'' if n == 1 else 's'}. Those students can see them now."
