"""Each problem's deductions and which students they're applied to, saved per assignment in grading.json.

Also which students' responses you've reviewed, private tags on responses (never sent to students), and the AI's
suggestions of a deduction for a student (which live in ai.json, see ai.py) that you dismissed.
"""

from pydantic import BaseModel, Field

import storage


class Deduction(BaseModel):
    """A mistake worth points off, written as feedback to the student."""

    id: str
    text: str
    points: float = Field(ge=0)


class ProblemGrading(BaseModel):
    """A problem's deductions; for each student (by Canvas user ID) the IDs of those applied, of suggested ones
    dismissed, and their private tags; and the students whose responses you've reviewed, and set aside (in the order
    you set them aside) to review later."""

    deductions: list[Deduction] = []
    applied: dict[int, list[str]] = {}
    dismissed: dict[int, list[str]] = {}
    tags: dict[int, list[str]] = {}
    reviewed_users: list[int] = []
    set_aside: list[int] = []

    def deducted(self, user_id: int) -> float:
        """Points taken off a student on this problem."""
        points = {d.id: d.points for d in self.deductions}
        return sum(points.get(i, 0) for i in self.applied.get(user_id, []))

    def reviewed(self, user_ids: list[int]) -> bool:
        """Whether you've reviewed every one of these students' responses."""
        return bool(user_ids) and set(user_ids) <= set(self.reviewed_users)


def _path(assignment_id: int):
    return storage.assignment_dir(assignment_id) / "grading.json"


def load(assignment_id: int) -> dict[str, ProblemGrading]:
    """Grading for every problem in an assignment, by problem label."""
    raw = storage.read_json(_path(assignment_id), {})
    return {label: ProblemGrading.model_validate(g) for label, g in raw.items()}


def save(assignment_id: int, label: str, problem: ProblemGrading) -> None:
    """Saves one problem's grading, dropping references to deductions that no longer exist."""
    ids = {d.id for d in problem.deductions}
    problem.applied = {u: kept for u, applied in problem.applied.items() if (kept := [i for i in applied if i in ids])}
    problem.dismissed = {u: kept for u, gone in problem.dismissed.items() if (kept := [i for i in gone if i in ids])}
    problem.tags = {u: tags for u, tags in problem.tags.items() if tags}
    raw = storage.read_json(_path(assignment_id), {})
    raw[label] = problem.model_dump(mode="json")
    storage.write_json(_path(assignment_id), raw)


def _settings_path(assignment_id: int):
    return storage.assignment_dir(assignment_id) / "settings.json"


def load_settings(assignment_id: int) -> dict:
    """Your settings for an assignment, e.g. {"percent": True} (see push_grades.scoring)."""
    return storage.read_json(_settings_path(assignment_id), {})


def save_settings(assignment_id: int, **changes) -> dict:
    """Changes some of an assignment's settings; a value of None goes back to the default."""
    settings = {**load_settings(assignment_id), **changes}
    settings = {key: value for key, value in settings.items() if value is not None}
    storage.write_json(_settings_path(assignment_id), settings)
    return settings


def _comments_path(assignment_id: int):
    return storage.assignment_dir(assignment_id) / "comments.json"


def load_comments(assignment_id: int) -> dict[str, str]:
    """Your general comment for each student on an assignment (not tied to a problem), by user ID."""
    return storage.read_json(_comments_path(assignment_id), {})


def save_comment(assignment_id: int, user_id: int, text: str) -> None:
    """Saves (or with empty text, removes) a student's general comment."""
    comments = load_comments(assignment_id)
    if text.strip():
        comments[str(user_id)] = text.strip()
    else:
        comments.pop(str(user_id), None)
    storage.write_json(_comments_path(assignment_id), comments)
