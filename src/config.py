"""Settings: this computer's (config.json), the course you're grading and its folders (courses/<slug>/), and your
Canvas token (secrets.json, or 1Password).

Each course is a folder of its own under courses/, named by its slug, which the app makes when you add the course:

    courses/<slug>/course.json     its Canvas course ID, name, late policies (see `LatePolicy`) and AI features
    courses/<slug>/course-files/   what students get, as in its Canvas Files: each assignment's blank notebook (pulled
                                   from Canvas), and anything else of yours, e.g. data/ for its datasets, or slides/
    courses/<slug>/answer-keys/    answer keys (see answer_keys.py), and exported/, marimo keys' run copies
    courses/<slug>/submissions/    everything pulled from Canvas, and your grading

config.json says which course is open. Files are read again whenever they change, so edits take effect right away.
"""

import json
import re
import secrets
import shutil
import subprocess
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

# The repository: your settings, token and courses are here; the code is in src/
ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
CONFIG_FILE = ROOT / "config.json"
EXAMPLE_CONFIG_FILE = SRC / "config.example.json"
# Your Canvas token and the salt for students' pseudonyms, in plain text, unless you use 1Password. Never commit it.
SECRETS_FILE = ROOT / "secrets.json"
COURSES_DIR = ROOT / "courses"


class ConfigError(Exception):
    """Something in your settings that needs fixing, with a message saying how."""


def _read(path: Path, what: str) -> dict:
    try:
        found = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{what} ({path.relative_to(ROOT)}) isn't valid JSON: {exc}") from None
    if not isinstance(found, dict):
        raise ConfigError(f"{what} ({path.relative_to(ROOT)}) should be a JSON object, {{...}}")
    return found


# Each file's contents, with when it was last changed, by path
_cache: dict[Path, tuple[int, Any]] = {}


def _cached(path: Path, load):
    """`load(path)`, read again only once the file changes."""
    changed = path.stat().st_mtime_ns
    if path not in _cache or _cache[path][0] != changed:
        _cache[path] = (changed, load(path))
    return _cache[path][1]


def settings() -> dict:
    """config.json, made from config.example.json if there isn't one yet."""
    if not CONFIG_FILE.exists():
        shutil.copy(EXAMPLE_CONFIG_FILE, CONFIG_FILE)
        print(f"Made {CONFIG_FILE.name} from {EXAMPLE_CONFIG_FILE.name}. Check canvas_url in it.")
    return _cached(CONFIG_FILE, lambda p: _read(p, "config.json"))


def _save_settings(**changes) -> None:
    CONFIG_FILE.write_text(json.dumps({**settings(), **changes}, indent=2) + "\n")


def canvas_url() -> str:
    url = str(settings().get("canvas_url") or "").rstrip("/")
    if not url.startswith("https://"):
        raise ConfigError(
            'Set canvas_url in config.json to your school\'s Canvas address, e.g. "https://canvas.uw.edu": the one in '
            "your browser's address bar when you're in Canvas."
        )
    return url


# ---- Courses ----


@dataclass(frozen=True)
class LatePolicy:
    """How lateness counts on some of a course's assignments. Each setting is optional.

    A submission is late by every day, or part of one, past its due date (with any extension), unless it's no more
    than `grace_minutes` late. Students have `late_days` to spend across the assignments the policy applies to, at most
    `max_late_days_per_assignment` on any one, in order of due date. Each day late beyond those costs
    `penalty_per_day` of the assignment's points, plus `penalty_once` for being late beyond them at all, and a
    submission more than `zero_after_days` days late gets 0.
    """

    # Assignment group names (as in Canvas), or the starts of assignment names (e.g. "PS-"); none means every assignment
    applies_to: tuple[str, ...] = ()
    late_days: int = 0
    max_late_days_per_assignment: int | None = None
    grace_minutes: float = 0
    penalty_per_day: float = 0
    penalty_once: float = 0
    zero_after_days: int | None = None

    def applies(self, assignment: dict, group: str | None) -> bool:
        """Whether this policy covers an assignment, given the name of its assignment group."""
        names = [n.casefold() for n in self.applies_to]
        name = assignment["name"].casefold()
        return not names or (group or "").casefold() in names or any(name.startswith(n) for n in names)

    @property
    def description(self) -> str:
        """Which assignments it covers, e.g. "Problem sets or PS-…"."""
        return " or ".join(self.applies_to) if self.applies_to else "every assignment"

    @property
    def summary(self) -> str:
        """The whole policy in a sentence, e.g. "PS-…: 3 late days, then 20% off per day; 0 after 5 days late."."""

        def pct(x: float) -> str:
            return f"{x * 100:g}%"

        def days(n: float) -> str:
            return f"{n:g} day{'' if n == 1 else 's'}"

        parts = []
        if self.grace_minutes:
            parts.append(f"{self.grace_minutes:g} minutes' grace")
        if self.late_days:
            each = f" (at most {self.max_late_days_per_assignment} on one)" if self.max_late_days_per_assignment else ""
            parts.append(f"{self.late_days} late day{'' if self.late_days == 1 else 's'}{each}")
        then = [f"{pct(self.penalty_once)} off"] if self.penalty_once else []
        if self.penalty_per_day:
            then.append(f"{pct(self.penalty_per_day)} off per day")
        if then:
            parts.append(("then " if self.late_days else "") + " plus ".join(then))
        rule = ", ".join(parts) or "no penalty"
        if self.zero_after_days is not None:
            rule += f"; 0 after {days(self.zero_after_days)} late"
        return f"{self.description}: {rule}."

    def as_json(self) -> dict:
        """The policy as course.json has it, leaving out settings at their defaults."""
        found = {"applies_to": list(self.applies_to)}
        for f in fields(self):
            if f.name != "applies_to" and getattr(self, f.name) != f.default:
                found[f.name] = getattr(self, f.name)
        return found


_POLICY_FIELDS = {f.name: f.type for f in fields(LatePolicy)}


def _late_policy(raw: Any, where: str) -> LatePolicy:
    if not isinstance(raw, dict):
        raise ConfigError(f'{where} should be a JSON object, like {{"late_days": 3, "penalty_per_day": 0.1}}')
    if unknown := set(raw) - set(_POLICY_FIELDS):
        raise ConfigError(
            f"{where} has a setting the app doesn't know, {', '.join(sorted(unknown))}. The settings are: "
            f"{', '.join(_POLICY_FIELDS)}."
        )
    values = dict(raw)
    applies_to = values.pop("applies_to", [])
    if isinstance(applies_to, str):
        applies_to = [applies_to]
    if not isinstance(applies_to, list) or not all(isinstance(a, str) and a.strip() for a in applies_to):
        raise ConfigError(f'{where}: applies_to should be a list of names, e.g. ["Problem Sets", "PS-"]')
    for key, value in values.items():
        if value is None and key in ("max_late_days_per_assignment", "zero_after_days"):
            continue
        label = key.replace("_", " ")
        if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
            raise ConfigError(f"{where}: {label} should be a number, 0 or more, not {json.dumps(value)}.")
        if key.startswith("penalty") and value > 1:
            raise ConfigError(
                f"{where}: the {label} can be at most 100% of the points (1 in course.json), not {value * 100:g}%."
            )
    return LatePolicy(applies_to=tuple(a.strip() for a in applies_to), **values)


@dataclass(frozen=True)
class Course:
    """A course you grade, from its folder's course.json."""

    slug: str
    id: int
    name: str
    late_policies: tuple[LatePolicy, ...]
    # Which of Process with AI's steps are turned on (see AI_STEPS)
    ai_features: dict[str, bool]

    @property
    def dir(self) -> Path:
        return COURSES_DIR / self.slug

    @property
    def submissions(self) -> Path:
        """Everything pulled from Canvas, and your grading of it."""
        return self.dir / "submissions"

    @property
    def course_files(self) -> Path:
        """The course's notebooks, pulled from its Canvas Files, which are its assignments' blank notebooks."""
        return self.dir / "course-files"

    @property
    def answer_keys(self) -> Path:
        return self.dir / "answer-keys"

    def late_policy(self, assignment: dict, group: str | None) -> LatePolicy | None:
        """The first late policy that covers an assignment, if any does."""
        return next((p for p in self.late_policies if p.applies(assignment, group)), None)


def _load_course(path: Path) -> Course:
    slug = path.parent.name
    raw = _read(path, f"{slug}'s course.json")
    if not isinstance(raw.get("course_id"), int):
        raise ConfigError(f"courses/{slug}/course.json needs its Canvas course ID as course_id, e.g. 1919174")
    policies = raw.get("late_policies", [])
    if not isinstance(policies, list):
        raise ConfigError(f"courses/{slug}/course.json: late_policies should be a list, [{{...}}, ...]")
    return Course(
        slug=slug,
        id=raw["course_id"],
        name=str(raw.get("name") or slug),
        late_policies=tuple(
            _late_policy(p, f"courses/{slug}/course.json, late policy {i}") for i, p in enumerate(policies, start=1)
        ),
        ai_features=_ai_features(raw.get("ai_features")),
    )


# The steps Process with AI can take (see ai.py)
AI_STEPS = ("split", "tag", "mistakes")


def _ai_features(raw: Any) -> dict[str, bool]:
    """Which of Process with AI's steps are on, as course.json says: all of them unless it turns some off."""
    chosen = raw if isinstance(raw, dict) else {}
    return {step: bool(chosen.get(step, True)) for step in AI_STEPS}


def save_course(name: str, late_policies: list[dict], ai_features: dict[str, bool]) -> Course:
    """Changes the open course's name, late policies and AI features, checking the policies first (raising
    ConfigError if they're wrong)."""
    current = course()
    path = current.dir / "course.json"
    checked = [_late_policy(p, f"Late policy {i}") for i, p in enumerate(late_policies, start=1)]
    raw = {**_read(path, "course.json"), "name": name.strip() or current.slug}
    raw["late_policies"] = [p.as_json() for p in checked]
    raw["ai_features"] = _ai_features(ai_features)
    path.write_text(json.dumps(raw, indent=2) + "\n")
    return course()


def courses() -> list[Course]:
    """Every course with a folder under courses/, by name. Ones whose course.json is broken are left out."""
    found = []
    for path in sorted(COURSES_DIR.glob("*/course.json")):
        try:
            found.append(_cached(path, _load_course))
        except ConfigError:
            continue
    return sorted(found, key=lambda c: c.name.casefold())


def course() -> Course:
    """The course you're grading: config.json's `course`."""
    slug = settings().get("course")
    if not slug:
        raise ConfigError("No course chosen yet. Add one on the home page.")
    path = COURSES_DIR / slug / "course.json"
    if not path.exists():
        raise ConfigError(f'config.json says to open course "{slug}", but there\'s no courses/{slug}/course.json.')
    return _cached(path, _load_course)


def set_course(slug: str) -> Course:
    if slug != slugify(slug) or not (COURSES_DIR / slug / "course.json").exists():
        raise ConfigError(f"There's no course {slug!r} in courses/.")
    _save_settings(course=slug)
    return course()


def slugify(text: str) -> str:
    """A folder name for a course, e.g. "imt-573-a-au-26" for "IMT 573 A Au 26"."""
    return re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-") or "course"


def add_course(canvas_course: dict) -> Course:
    """Makes a folder for a Canvas course (as the API gives it), or finds the one it has, and opens it."""
    existing = next((c for c in courses() if c.id == canvas_course["id"]), None)
    if existing:
        return set_course(existing.slug)
    name = canvas_course.get("name") or str(canvas_course["id"])
    base = slugify(canvas_course.get("course_code") or name)
    slug = next(s for k in range(1, 1000) if not (COURSES_DIR / (s := base if k == 1 else f"{base}-{k}")).exists())
    folder = COURSES_DIR / slug
    for sub in ("course-files", "answer-keys", "submissions"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    record = {"course_id": canvas_course["id"], "name": name, "late_policies": [], "ai_features": _ai_features(None)}
    (folder / "course.json").write_text(json.dumps(record, indent=2) + "\n")
    return set_course(slug)


# ---- Your Canvas token, and the salt for students' pseudonyms ----


def onepassword_item() -> str | None:
    """The 1Password item holding your token and salt, if you keep them there (config.json's `onepassword_item`)."""
    return (settings().get("onepassword_item") or "").rstrip("/") or None


def _op_read(field: str) -> str:
    item = onepassword_item()
    try:
        result = subprocess.run(["op", "read", f"{item}/{field}"], capture_output=True, text=True, check=False)
    except FileNotFoundError:
        raise ConfigError(
            "config.json has a onepassword_item, but the 1Password CLI (op) isn't installed. Install it, or remove "
            "onepassword_item to keep your token in secrets.json instead."
        ) from None
    if result.returncode != 0:
        raise ConfigError(f"1Password couldn't read {item}/{field}: {result.stderr.strip()}")
    return result.stdout.strip()


def _secrets() -> dict:
    return _read(SECRETS_FILE, "secrets.json") if SECRETS_FILE.exists() else {}


def _save_secrets(values: dict) -> None:
    SECRETS_FILE.write_text(json.dumps(values, indent=2) + "\n")
    SECRETS_FILE.chmod(0o600)  # Readable only by you


def has_canvas_token() -> bool:
    return bool(onepassword_item() or _secrets().get("canvas_token"))


def canvas_token() -> str:
    if onepassword_item():
        return _op_read("credential")
    token = _secrets().get("canvas_token")
    if not token:
        raise ConfigError("There's no Canvas token yet. Add one on the home page: it shows you how to make one.")
    return token


def save_canvas_token(token: str) -> None:
    """Saves your token in secrets.json, in plain text, with a new salt if there isn't one yet."""
    values = _secrets()
    values["canvas_token"] = token.strip()
    values.setdefault("student_id_salt", secrets.token_hex(16))
    _save_secrets(values)


def student_id_salt() -> str:
    """The key that turns students' names into pseudonyms. Keep it the same, or every pseudonym changes."""
    if onepassword_item():
        return _op_read("student-id-salt")
    values = _secrets()
    if not values.get("student_id_salt"):
        values["student_id_salt"] = secrets.token_hex(16)
        _save_secrets(values)
    return values["student_id_salt"]


# ---- The local model, for Process with AI ----


def ollama_url() -> str:
    return str(settings().get("ollama_url") or "http://localhost:11434").rstrip("/")


def ollama_model() -> str:
    return str(settings().get("ollama_model") or "gemma4:26b-mlx")


def ollama_think() -> bool:
    return bool(settings().get("ollama_think", False))


def ai_features() -> dict[str, bool]:
    """Which of Process with AI's steps are turned on in the open course."""
    return course().ai_features


def save_model(model: str) -> None:
    """Sets the model Process with AI uses on this computer."""
    if not model.strip():
        raise ConfigError("Name the Ollama model to use, e.g. gemma4:26b-mlx.")
    _save_settings(ollama_model=model.strip())
