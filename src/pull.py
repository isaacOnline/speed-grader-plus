"""Pulling the open course from Canvas: its assignments, every submission and submitted file, and its notebooks (see
course_files.py), into the course's submissions/ folder (see storage.py). Also submissions you replace, e.g. with
files a student emailed you.

Student names are replaced with pseudonyms (see anonymize.py) before anything is written.
"""

from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import config
import course_files
import storage
from anonymize import Anonymizer
from canvas import Canvas, client


def previous_aliases(assignment_dir: Path) -> dict[int, str]:
    """Pseudonyms from the last pull of an assignment, by user ID."""
    return {s["user_id"]: s["user"]["name"] for s in storage.read_json(assignment_dir / "submissions.json", [])}


def _replaced_path(assignment_id: int) -> Path:
    return storage.assignment_dir(assignment_id) / "replaced.json"


def replaced(assignment_id: int) -> dict[int, dict]:
    """Students whose submission you've replaced, by user ID: with the files on one of their comments (e.g. they sent
    their notebook as a comment by mistake), as {comment_id}; or with files you uploaded (e.g. ones they emailed you),
    as {files: their names in the student's files folder, submitted_at}."""
    return {int(u): r for u, r in storage.read_json(_replaced_path(assignment_id), {}).items()}


def replace_submission(
    assignment_id: int, user_id: int, replacement: dict | None, uploads: dict[str, bytes] | None = None
) -> str:
    """Replaces a student's submission (see `replaced`), or with None, makes the one they made in Canvas theirs
    again, then pulls the assignment again so it takes effect. `uploads`: the files you uploaded, by the names in
    `replacement`, scrubbed of names as they're saved. Returns the pull's line saying what was pulled."""
    found = replaced(assignment_id)
    before = dict(found)
    if replacement is None:
        found.pop(user_id, None)
    else:
        found[user_id] = replacement
    storage.write_json(_replaced_path(assignment_id), {str(u): r for u, r in sorted(found.items())})
    try:
        return pull_one(assignment_id, {user_id: uploads} if uploads else None)
    except Exception:
        # Uploaded files are only saved by the pull, so don't leave a record of ones that weren't
        storage.write_json(_replaced_path(assignment_id), {str(u): r for u, r in sorted(before.items())})
        raise


def _replace(submission: dict, attachments: list[dict], submitted_at: str, how: str) -> None:
    """Makes `attachments` a student's submission, submitted at `submitted_at`, and late by however long that was
    after its due date (with any extension)."""
    submission["attachments"] = attachments
    submission["submitted_at"] = submitted_at
    submission["replaced"] = how
    due = submission.get("cached_due_date")
    seconds = (datetime.fromisoformat(submitted_at) - datetime.fromisoformat(due)).total_seconds() if due else 0
    submission["seconds_late"] = max(0, round(seconds))
    submission["late"] = seconds > 0


def _apply_replacement(submission: dict, replacement: dict) -> None:
    """Replaces a student's submission as you chose (see `replaced`), in the submission Canvas sent."""
    if "files" in replacement:
        # Named upload1, upload2, ... (see Anonymizer.submissions)
        attachments = [{"id": Path(n).stem, "display_name": n, "upload": True} for n in replacement["files"]]
        _replace(submission, attachments, replacement["submitted_at"], "upload")
        return
    comment = next(
        (
            c
            for c in submission.get("submission_comments") or []
            if c["id"] == replacement["comment_id"]
            and c.get("author_id") == submission["user_id"]
            and c.get("attachments")
        ),
        None,
    )
    # Nothing to do if the comment's gone
    if comment is not None:
        # Copies, since the submission's attachments are renamed to their IDs, and the comment's keep their names
        _replace(submission, [dict(a) for a in comment["attachments"]], comment["created_at"], "comment")


def pull_assignment(
    canvas: Canvas, salt: str, assignment: dict, uploads: dict[int, dict[str, bytes]] | None = None
) -> str:
    """Pulls an assignment's submissions and submitted files, returning a line saying what was pulled. `uploads`:
    files you just uploaded to replace a student's submission (see replace_submission), by user ID, then name."""
    assignment_dir = storage.assignment_dir(assignment["id"])
    replacements = replaced(assignment["id"])
    uploads = uploads or {}
    # Pulled before anyway if it has been, in case that was a replaced submission you've since undone
    pulled = (assignment_dir / "submissions.json").exists()
    if not assignment.get("has_submitted_submissions") and not replacements and not pulled:
        return f"- {assignment['name']}: no submissions yet"

    # One row per enrolled student, including those who haven't submitted
    submissions = canvas.get_all(
        f"courses/{config.course().id}/assignments/{assignment['id']}/submissions",
        {"include[]": ["user", "submission_comments"]},
    )
    for submission in submissions:
        if submission["user_id"] in replacements:
            _apply_replacement(submission, replacements[submission["user_id"]])
    anonymizer = Anonymizer([s["user"] for s in submissions], salt)
    submissions = anonymizer.submissions(submissions)
    previous = previous_aliases(assignment_dir)

    n_submitted, n_downloaded = 0, 0
    for submission in submissions:
        submitted = bool(submission.get("submitted_at"))
        n_submitted += submitted
        user_dir = assignment_dir / "files" / str(submission["user_id"])
        # None for someone who hasn't submitted, so files from a submission you replaced, then undid, are removed
        attachments = submission.get("attachments", []) if submitted else []
        alias = submission["user"]["name"]
        for attachment in attachments:
            dest = user_dir / attachment["display_name"]
            if attachment.get("upload"):
                content = uploads.get(submission["user_id"], {}).get(attachment["display_name"])
                # Uploaded before, so already scrubbed and saved
                if content is None:
                    continue
            else:
                # Files are named by attachment ID, so their contents only change if the pseudonyms (i.e. salt) do
                if dest.exists() and previous.get(submission["user_id"]) == alias:
                    continue
                content = canvas.download(attachment["url"])
            content = anonymizer.scrub_file(content, dest.suffix, alias)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
            n_downloaded += 1
        # Remove files from earlier attempts that were replaced by a resubmission
        current = {a["display_name"] for a in attachments}
        for path in user_dir.glob("*"):
            if path.name not in current:
                path.unlink()

    # Written last, so an interrupted pull still re-scrubs files on the next one if pseudonyms changed
    storage.write_json(assignment_dir / "submissions.json", submissions)
    return f"- {assignment['name']}: {n_submitted} submitted, {n_downloaded} files downloaded"


def pull_one(assignment_id: int, uploads: dict[int, dict[str, bytes]] | None = None) -> str:
    """Pulls one assignment's submissions and submitted files again, returning a line saying what was pulled."""
    canvas = client()
    assignment = canvas.get_one(f"courses/{config.course().id}/assignments/{assignment_id}")
    return pull_assignment(canvas, config.student_id_salt(), assignment, uploads)


def pull() -> Iterator[str]:
    """Pulls the open course's assignments, submissions, submitted files and notebooks, yielding progress lines."""
    course = config.course()
    yield f"Pulling {course.name} from {config.canvas_url()}…"
    canvas = client()
    salt = config.student_id_salt()

    groups = canvas.get_all(f"courses/{course.id}/assignment_groups")
    storage.write_json(storage.course_dir() / "assignment_groups.json", groups)
    assignments = canvas.get_all(f"courses/{course.id}/assignments")
    storage.write_json(storage.course_dir() / "assignments.json", assignments)
    yield f"Found {len(assignments)} assignments in {len(groups)} groups."

    for assignment in assignments:
        yield pull_assignment(canvas, salt, assignment)

    yield from course_files.pull(canvas)
    yield "Done."
