"""Reading and writing what's pulled from Canvas, and your grading, in the open course's submissions/ folder:

assignments.json                  every assignment, as Canvas has it
assignment_groups.json            the course's assignment groups (e.g. "Problem Sets"), in Canvas's order
course_files.json                 each pulled course notebook's Canvas file, as of the pull, and checksum
comments_reviewed.json            students' comments you've marked reviewed
<assignment_id>/submissions.json  every student's submission, with pseudonyms for names
<assignment_id>/files/<user_id>/  their submitted files, scrubbed of names
<assignment_id>/replaced.json     submissions you replaced (see pull.replaced)
<assignment_id>/grading.json      your deductions, and who you've reviewed (see grading.py)
<assignment_id>/comments.json     your general comment for each student
<assignment_id>/settings.json     your settings for the assignment (see push_grades.scoring)
<assignment_id>/late_days.json    days late you count, where you've changed it (see students.py)
<assignment_id>/pushed.json       what was pushed to Canvas (see push_grades.py)
<assignment_id>/ai.json, flags.json, parts.json   what Process with AI found (see ai.py)
"""

import json
from pathlib import Path
from typing import Any

import config


def read_json(path: Path, default: Any = None) -> Any:
    """Reads a JSON file, returning `default` if it doesn't exist."""
    return json.loads(path.read_text()) if path.exists() else default


def write_json(path: Path, obj: Any) -> None:
    """Writes `obj` to a JSON file, creating parent directories. Atomic, so a crash can't leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def course_dir() -> Path:
    """The open course's submissions/ folder."""
    return config.course().submissions


def assignment_dir(assignment_id: int) -> Path:
    return course_dir() / str(assignment_id)


def assignments() -> list[dict]:
    """Every pulled assignment."""
    return read_json(course_dir() / "assignments.json", [])


def assignment(assignment_id: int) -> dict | None:
    return next((a for a in assignments() if a["id"] == assignment_id), None)


def submissions(assignment_id: int) -> list[dict]:
    """Every student's pulled submission to an assignment, including those who didn't submit."""
    return read_json(assignment_dir(assignment_id) / "submissions.json", [])


def group_names() -> dict[int, str]:
    """The name of each assignment group, by ID, in Canvas's order."""
    groups = sorted(read_json(course_dir() / "assignment_groups.json", []), key=lambda g: g.get("position") or 0)
    return {g["id"]: g["name"] for g in groups}


def group_of(assignment: dict) -> str | None:
    """The name of an assignment's group in Canvas, e.g. "Problem Sets", if it's been pulled."""
    return group_names().get(assignment.get("assignment_group_id"))
