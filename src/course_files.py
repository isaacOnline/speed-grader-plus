"""The course's notebooks, kept in sync with its Canvas Files: pulled into the course's course-files/ folder (where
grading finds each assignment's blank notebook), and pushed back to Canvas once you've edited them."""

import hashlib
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import config
import storage
from canvas import Canvas

# A file's settings for who can see it and when, which pushing a new version keeps
AVAILABILITY = ("locked", "hidden", "lock_at", "unlock_at", "visibility_level")

CHANGED_IN_CANVAS = (
    "Changed in Canvas since you pulled it, so pushing would overwrite those changes. Move your copy aside, pull, and "
    "redo your edits on Canvas's version."
)


def folder() -> Path:
    return config.course().course_files


def _form_value(value: Any) -> Any:
    """A value as Canvas reads it from form data: None clears it, and booleans are lowercase."""
    return "" if value is None else str(value).lower() if isinstance(value, bool) else value


def shown(path: Path) -> str:
    """A path as you'd find it, relative to the app's folder."""
    return str(path.relative_to(config.ROOT) if path.is_relative_to(config.ROOT) else path)


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _record_path() -> Path:
    return storage.course_dir() / "course_files.json"


def _course_notebooks(canvas: Canvas) -> dict[str, dict]:
    """The notebooks in the course's Files, by their path under course-files/: their folder, then their name."""
    course_id = config.course().id
    folders = {f["id"]: f.get("full_name") or "" for f in canvas.get_all(f"courses/{course_id}/folders")}
    notebooks = {}
    for f in canvas.get_all(f"courses/{course_id}/files"):
        if f["display_name"].lower().endswith(".ipynb"):
            where = folders.get(f["folder_id"], "").removeprefix("course files").strip("/")
            notebooks[(Path(where) / Path(f["display_name"]).name).as_posix()] = f
    return notebooks


def pull(canvas: Canvas) -> Iterator[str]:
    """Downloads the course's notebooks (e.g. the blank problem sets and labs) from its Files into course-files/, to
    tell each assignment's problems and starter code apart from student work. Your copy of a notebook is kept, for
    `push` to upload, if you've edited it since it was pulled or pushed, or if it differs from Canvas's and there's no
    record of pulling it, since it may be your edit."""
    record = storage.read_json(_record_path(), {})
    notebooks = _course_notebooks(canvas)
    n_downloaded, kept = 0, []
    for path, f in notebooks.items():
        dest, pulled = folder() / path, record.get(path)
        local = dest.read_bytes() if dest.is_file() else None
        if pulled and local is not None:
            if _sha256(local) != pulled["sha256"]:
                kept.append(path + (" (also changed in Canvas)" if pulled["updated_at"] != f["updated_at"] else ""))
                continue
            if pulled["id"] == f["id"] and pulled["updated_at"] == f["updated_at"]:
                continue
        content = canvas.download(f["url"])
        record[path] = {"id": f["id"], "updated_at": f["updated_at"], "sha256": _sha256(content)}
        if local == content:
            continue
        if local is not None and not pulled:
            kept.append(path)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        n_downloaded += 1
    storage.write_json(_record_path(), record)
    yield f"Course files: {len(notebooks)} notebooks in {shown(folder())}, {n_downloaded} newly downloaded."
    if not notebooks:
        yield (
            "WARNING: the course's Files in Canvas have no notebooks (.ipynb), so grading can't tell an assignment's "
            "problems from students' work as well. Put each assignment's blank notebook in course-files/ (see README)."
        )
    if kept:
        yield (
            f"Kept your copies of {len(kept)} that differ from Canvas, for Push course files: {', '.join(kept)}. To take "
            "Canvas's version of one instead, delete yours and pull again."
        )


def _first_cell(content: bytes) -> str:
    """A notebook's first cell, whitespace-normalized, which names its assignment."""
    try:
        cells = json.loads(content).get("cells") or [{}]
    except json.JSONDecodeError:
        return ""
    source = cells[0].get("source", "")
    return " ".join(("".join(source) if isinstance(source, list) else source).split())


def _when(moment: datetime) -> str:
    """A time as shown to you, e.g. "Oct 26, 5:53 PM"."""
    return moment.astimezone().strftime("%b %-d, %-I:%M %p")


def check(canvas: Canvas) -> dict:
    """What pushing course files would do, only reading from Canvas: `to_push`, the notebooks in course-files/ you've
    edited since they were pulled (or pushed), each {path, sha256, notes: reasons you might not want to push it}; and
    `skipped`, the ones it wouldn't push, each {path, reason}."""
    record = storage.read_json(_record_path(), {})
    notebooks = _course_notebooks(canvas)
    submitted = [a["name"] for a in storage.assignments() if a["has_submitted_submissions"]]
    to_push, skipped = [], []
    for path, pulled in sorted(record.items()):
        local = folder() / path
        if not local.is_file() or (sha256 := _sha256(content := local.read_bytes())) == pulled["sha256"]:
            continue
        f = notebooks.get(path)
        if f is None:
            skipped.append({"path": path, "reason": "No longer in the course's Files"})
        elif f["id"] != pulled["id"] or f["updated_at"] != pulled["updated_at"]:
            skipped.append({"path": path, "reason": CHANGED_IN_CANVAS})
        else:
            notes = []
            first = _first_cell(content)
            if names := [name for name in submitted if " ".join(name.split()) in first]:
                notes.append(
                    f"{', '.join(names)} already has submissions, made from Canvas's version. Grading lines them up "
                    "against yours, so it may split them wrongly."
                )
            changed = datetime.fromisoformat(f["updated_at"])
            saved = datetime.fromtimestamp(local.stat().st_mtime, UTC)
            if changed > saved:
                notes.append(
                    f"Canvas's copy was changed {_when(changed)}, after yours was last saved ({_when(saved)}), so "
                    "yours may be missing those changes. To take Canvas's instead, delete yours and pull."
                )
            to_push.append({"path": path, "sha256": sha256, "notes": notes})
    for local in sorted(folder().rglob("*.ipynb")):
        parts = local.relative_to(folder()).parts
        path = "/".join(parts)
        if path not in record and not any(part.startswith(".") for part in parts):
            reason = (
                "Pull first, so pushing can tell what you changed. Pulling keeps your copy."
                if path in notebooks
                else "Not in the course's Files, so nothing to replace"
            )
            skipped.append({"path": path, "reason": reason})
    return {"folder": shown(folder()), "to_push": to_push, "skipped": skipped}


def push(canvas: Canvas, files: list[dict]) -> Iterator[str]:
    """Uploads the notebooks a check showed (each {path, sha256}) over their files in Canvas, so links to them, as in
    assignments, give your version. Each is checked again first, and keeps its availability (AVAILABILITY) in Canvas."""
    record = storage.read_json(_record_path(), {})
    notebooks = _course_notebooks(canvas)
    n_pushed = 0
    for item in files:
        path = item["path"]
        local, pulled, f = folder() / path, record.get(path), notebooks.get(path)
        content = local.read_bytes() if local.is_file() else b""
        if _sha256(content) != item["sha256"]:
            yield f"- {path}: changed since the check, so not pushed"
            continue
        if not pulled or not f or f["id"] != pulled["id"] or f["updated_at"] != pulled["updated_at"]:
            yield f"- {path}: changed in Canvas since you pulled it, so not pushed"
            continue
        new = canvas.upload(f["folder_id"], f["display_name"], content)
        availability = {key: f[key] for key in AVAILABILITY if key in f}
        if any(new.get(key) != value for key, value in availability.items()):
            new = canvas.put(f"files/{new['id']}", {key: _form_value(v) for key, v in availability.items()})
        record[path] = {"id": new["id"], "updated_at": new["updated_at"], "sha256": item["sha256"]}
        storage.write_json(_record_path(), record)
        n_pushed += 1
        changed = [key for key, value in availability.items() if new.get(key) != value]
        if changed:
            yield f"- {path}: pushed, but check it in Canvas: its {', '.join(changed)} didn't stay as they were"
        else:
            yield f"- {path}: pushed"
    yield f"Done: {n_pushed} of {len(files)} pushed."
