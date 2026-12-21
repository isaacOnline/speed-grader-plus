"""What's known about each student across the course, from the pulled submissions: how late they were, under the
course's late policies (see config.LatePolicy), and the late days and penalties that follow (with how many days late
you count, per assignment, in late_days.json, and late days you've given particular students, in
late_day_allowances.json); and the comments they've left on their submissions, which you mark reviewed (saved in
comments_reviewed.json)."""

import math

import config
import pull
import storage
from config import LatePolicy


def _pulled() -> list[tuple[dict, list[dict]]]:
    """Each pulled assignment with its submissions, in order of due date."""
    found = []
    for assignment in storage.assignments():
        if submissions := storage.submissions(assignment["id"]):
            found.append((assignment, submissions))
    return sorted(found, key=lambda pulled: pulled[0].get("due_at") or "9999")


def policy(assignment: dict | None) -> tuple[int, LatePolicy] | None:
    """The late policy that covers an assignment, with its place in the course's list, or None if none does."""
    if assignment is None:
        return None
    group = storage.group_of(assignment)
    policies = config.course().late_policies
    return next(((k, p) for k, p in enumerate(policies) if p.applies(assignment, group)), None)


def days_late(assignment: dict, submission: dict) -> int:
    """How late a submission was, in days: every day, or part of one, past its due date (with any extension), unless
    it's within its late policy's grace period. 0 on an assignment no late policy covers, even if it's late."""
    found = policy(assignment)
    if found is None or not submission.get("late") or submission.get("excused"):
        return 0
    seconds = submission.get("seconds_late") or 0
    return 0 if seconds <= found[1].grace_minutes * 60 else math.ceil(seconds / 86_400)


def _counted_path(assignment_id: int):
    return storage.assignment_dir(assignment_id) / "late_days.json"


def days_counted(assignment_id: int) -> dict[int, int]:
    """The days late you've chosen to count against each student on an assignment, where you've set it (e.g. 0 for a
    submission a minute late), by user ID. Otherwise all of them count."""
    return {int(user_id): days for user_id, days in storage.read_json(_counted_path(assignment_id), {}).items()}


def set_days_counted(assignment_id: int, user_id: int, days: int | None) -> None:
    """Sets how many of a submission's days late count against the student, or with None, counts them all again."""
    counted = days_counted(assignment_id)
    if days is None:
        counted.pop(user_id, None)
    else:
        counted[user_id] = max(0, days)
    storage.write_json(_counted_path(assignment_id), {str(u): d for u, d in sorted(counted.items())})


def _allowances_path():
    return storage.course_dir() / "late_day_allowances.json"


def allowances() -> dict[int, dict[str, int]]:
    """The late days you've given particular students in place of what their late policy gives, by user ID, then by
    policy (as its `description`, e.g. "Homework")."""
    return {int(u): given for u, given in storage.read_json(_allowances_path(), {}).items()}


def allowed(user_id: int, rule: LatePolicy, given: dict[int, dict[str, int]] | None = None) -> int:
    """The late days a student has under a policy: what you've given them, or else what it gives everyone."""
    given = allowances() if given is None else given
    return given.get(user_id, {}).get(rule.description, rule.late_days)


def set_allowed(user_id: int, policy_index: int, days: int | None) -> None:
    """Gives a student a number of late days under one of the course's policies, or with None, what it gives everyone."""
    policies = config.course().late_policies
    if not 0 <= policy_index < len(policies):
        raise ValueError("No such late policy. Reload the page.")
    rule = policies[policy_index]
    given = allowances()
    theirs = given.setdefault(user_id, {})
    if days is None or days == rule.late_days:
        theirs.pop(rule.description, None)
    else:
        theirs[rule.description] = max(0, days)
    storage.write_json(_allowances_path(), {str(u): g for u, g in sorted(given.items()) if g})


def late_days() -> dict[int, dict]:
    """Each late student's lateness, by user ID: {by_assignment: {assignment ID: days late counted}, free: {assignment
    ID: late days spent on it}, beyond: {assignment ID: days late past those}, used: {policy index: late days spent}}.
    Only the days late you count (see days_counted) are used, and late days go to assignments in order of due date."""
    found: dict[int, dict] = {}
    given = allowances()
    for assignment, submissions in _pulled():
        if (covered := policy(assignment)) is None:
            continue
        k, rule = covered
        counted = days_counted(assignment["id"])
        for s in submissions:
            late = days_late(assignment, s)
            if days := min(late, counted.get(s["user_id"], late)):
                student = found.setdefault(s["user_id"], {"by_assignment": {}, "free": {}, "beyond": {}, "used": {}})
                spent = student["used"].get(k, 0)
                cap = rule.max_late_days_per_assignment
                free = min(days, max(0, allowed(s["user_id"], rule, given) - spent), days if cap is None else cap)
                student["used"][k] = spent + free
                student["by_assignment"][assignment["id"]] = days
                student["free"][assignment["id"]] = free
                if days > free:
                    student["beyond"][assignment["id"]] = days - free
    return found


def _pct(share: float) -> str:
    """E.g. "20%"."""
    return f"{share * 100:g}%"


def late_penalty(assignment_id: int, used: dict) -> tuple[float, str] | None:
    """What handing an assignment in late costs a student, given their `late_days()`: (share of the assignment's
    points taken off, a line of feedback explaining it), or None. See config.LatePolicy."""
    covered = policy(storage.assignment(assignment_id))
    days = used.get("by_assignment", {}).get(assignment_id, 0)
    if covered is None or not days:
        return None
    rule = covered[1]
    beyond = used.get("beyond", {}).get(assignment_id, 0)
    if rule.zero_after_days is not None and days > rule.zero_after_days:
        return (
            1.0,
            f"Submitted {_count(days, 'day')} late. Submissions more than {rule.zero_after_days} days late get 0.",
        )
    share = min(1.0, (rule.penalty_once + beyond * rule.penalty_per_day) if beyond else 0.0)
    if not share:
        return None
    free = days - beyond
    lead = f"Submitted {_count(days, 'day')} late"
    if rule.late_days:
        usable = "left" if rule.max_late_days_per_assignment is None else "to use on it"
        lead += f" with {_count(free, 'late day')} {usable}"
    costs = []
    if rule.penalty_once:
        costs.append(
            f"{_pct(rule.penalty_once)} of the points {'is' if beyond == 1 else 'are'} taken off for being late"
        )
    if rule.penalty_per_day:
        costs.append(
            f"{_count(beyond, 'day')} {'is' if beyond == 1 else 'are'} penalized at {_pct(rule.penalty_per_day)} of "
            "the points per day"
        )
    return share, f"{lead}, so {', and '.join(costs)}."


def _count(n: int, noun: str) -> str:
    """E.g. "1 day", "2 days"."""
    return f"{n} {noun}{'' if n == 1 else 's'}"


def late_summary(assignment: dict, submission: dict, used_by: dict[int, dict]) -> dict:
    """A submission's lateness, given everyone's `late_days()`: {late (days late), here (of those, the days counted),
    penalty (share of the points it costs), total (late days they've spent under this assignment's policy), allowed
    (the late days that policy gives)}."""
    used = used_by.get(submission["user_id"], {})
    penalty = late_penalty(assignment["id"], used)
    covered = policy(assignment)
    return {
        "late": days_late(assignment, submission),
        "here": used.get("by_assignment", {}).get(assignment["id"], 0),
        "penalty": penalty[0] if penalty else 0,
        "total": used.get("used", {}).get(covered[0], 0) if covered else 0,
        "allowed": allowed(submission["user_id"], covered[1]) if covered else 0,
    }


def penalized() -> list[dict]:
    """Students with a late penalty, each {user_id, name, assignments: [{name, days, penalty (share of the points)}]},
    listing only the assignments it's on."""
    pulled = _pulled()
    names = {s["user_id"]: s["user"]["name"] for _, submissions in pulled for s in submissions}
    titles = {a["id"]: a["name"] for a, _ in pulled}
    found = []
    for user_id, used in late_days().items():
        assignments = [
            {"name": titles[a], "days": days, "penalty": penalty[0]}
            for a, days in used["by_assignment"].items()
            if (penalty := late_penalty(a, used))
        ]
        if assignments:
            found.append({"user_id": user_id, "name": names.get(user_id, str(user_id)), "assignments": assignments})
    return found


def history(user_id: int) -> dict | None:
    """A student's lateness on every pulled assignment, in order of due date, to see where their late days went:
    {user_id, name, policies: [{applies_to, used, allowed, default}] (the late days they've spent under each of the
    course's policies, the late days they have, and what it gives everyone), assignments: [{id, name, group,
    due_at, submitted_at, notebook (whether they submitted one), late, applies (whether a late policy covers it),
    days_late, used (of those, the days counted), free (the late days spent on it), used_so_far (late days spent
    under its policy, up to and including it), allowed, penalty (share of the points)}]}, or None for a student on
    none."""
    used = late_days().get(user_id, {})
    given = allowances()
    groups = list(storage.group_names())
    name = None
    rows = []
    spent: dict[int, int] = {}
    for assignment, submissions in _pulled():
        s = next((s for s in submissions if s["user_id"] == user_id), None)
        if s is None:
            continue
        name = s["user"]["name"]
        penalty = late_penalty(assignment["id"], used)
        covered = policy(assignment)
        free = used.get("free", {}).get(assignment["id"], 0)
        if covered:
            spent[covered[0]] = spent.get(covered[0], 0) + free
        rows.append(
            {
                "id": assignment["id"],
                "name": assignment["name"],
                "group": storage.group_of(assignment),
                "group_position": groups.index(assignment.get("assignment_group_id"))
                if assignment.get("assignment_group_id") in groups
                else len(groups),
                "due_at": assignment.get("due_at"),
                "submitted_at": s.get("submitted_at"),
                "notebook": any(f["display_name"].endswith(".ipynb") for f in s.get("attachments") or []),
                "late": bool(s.get("late")),
                "applies": covered is not None,
                "days_late": days_late(assignment, s),
                "used": used.get("by_assignment", {}).get(assignment["id"], 0),
                "free": free,
                "used_so_far": spent.get(covered[0], 0) if covered else 0,
                "allowed": allowed(user_id, covered[1], given) if covered else 0,
                "penalty": penalty[0] if penalty else 0,
            }
        )
    if name is None:
        return None
    policies = [
        {
            "applies_to": p.description,
            "used": used.get("used", {}).get(k, 0),
            "allowed": allowed(user_id, p, given),
            "default": p.late_days,
        }
        for k, p in enumerate(config.course().late_policies)
    ]
    return {"user_id": user_id, "name": name, "policies": policies, "assignments": rows}


# ---- Students' comments on their submissions ----


def _reviewed_path():
    return storage.course_dir() / "comments_reviewed.json"


def _reviewed() -> set[int]:
    """IDs of the students' comments you've marked reviewed."""
    return set(storage.read_json(_reviewed_path(), []))


def comments(assignment_id: int) -> dict[int, list[dict]]:
    """The comments each student left on their own submission to an assignment, oldest first, by user ID: each {id,
    user_id, comment, created_at, reviewed, files (the names of any files attached), submission (whether you've made
    those files their submission, see pull.replaced)}. (Comments by you or other graders aren't included.)"""
    submissions = storage.submissions(assignment_id)
    reviewed = _reviewed()
    chosen = {u: r.get("comment_id") for u, r in pull.replaced(assignment_id).items()}
    found: dict[int, list[dict]] = {}
    for s in submissions:
        theirs = [c for c in s.get("submission_comments") or [] if c.get("author_id") == s["user_id"]]
        if theirs:
            found[s["user_id"]] = [
                {
                    "id": c["id"],
                    "user_id": s["user_id"],
                    "comment": c["comment"],
                    "created_at": c["created_at"],
                    "reviewed": c["id"] in reviewed,
                    "files": [a["display_name"] for a in c.get("attachments") or []],
                    "submission": chosen.get(s["user_id"]) == c["id"],
                }
                for c in sorted(theirs, key=lambda c: c["created_at"])
            ]
    return found


def n_unreviewed(assignment_id: int) -> int:
    """How many of the students' comments on an assignment you haven't marked reviewed."""
    return sum(not c["reviewed"] for found in comments(assignment_id).values() for c in found)


def set_reviewed(comment_id: int, reviewed: bool) -> None:
    """Marks a student's comment reviewed, or not."""
    ids = _reviewed() | {comment_id} if reviewed else _reviewed() - {comment_id}
    storage.write_json(_reviewed_path(), sorted(ids))
