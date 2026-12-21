"""Replaces student names with stable, salted pseudonyms before anything is written to disk."""

import hashlib
import hmac
import json
import re
from pathlib import Path

# File types whose contents are scrubbed; anything else (e.g. PDFs) is saved as-is
TEXT_SUFFIXES = {".ipynb", ".html", ".htm", ".py", ".md", ".txt", ".csv", ".json"}

# The "Name: ..." line students fill in at the top of each notebook, as markdown and as exported HTML.
# These catch names written differently than Canvas has them (middle names, nicknames, ...).
NAME_LINE = re.compile(r"^(\W*name\W*:[*_ \t]*).+$", re.IGNORECASE | re.MULTILINE)
HTML_NAME_LINE = re.compile(r"(<p>(?:<\w+>)*\s*name(?:</\w+>)*\s*:\s*(?:</\w+>)*\s*).+?(?=</p>|<br|\n)", re.IGNORECASE)
# nbconvert titles the HTML export with the notebook's filename, which often includes the student's name
HTML_TITLE = re.compile(r"<title>.*?</title>", re.IGNORECASE | re.DOTALL)


class Anonymizer:
    """Pseudonymizes a roster of Canvas users, in Canvas records and in their submitted files."""

    def __init__(self, users: list[dict], salt: str):
        self.salt = salt.encode()
        self.patterns: list[tuple[re.Pattern, str]] = []
        for user in users:
            login_id = user.get("login_id") or ""
            last, _, first = (user.get("sortable_name") or "").partition(", ")
            variants = {user.get("name") or "", user.get("short_name") or "", user.get("sortable_name") or ""}
            variants |= {f"{first} {last}", login_id}
            for variant in variants:
                words = variant.split()
                # Single words (e.g. a first name alone) would clobber ordinary words, so only logins may be one word
                if len(words) >= 2 or (words and variant == login_id):
                    regex = r"(?<!\w)" + r"[\s,]+".join(map(re.escape, words)) + r"(?!\w)"
                    self.patterns.append((re.compile(regex, re.IGNORECASE), self.alias(user["name"])))
        # Longest first, so a full name is replaced before any shorter name it contains
        self.patterns.sort(key=lambda p: -len(p[0].pattern))

    def alias(self, name: str) -> str:
        """Stable pseudonym for a student, the same across assignments and pulls."""
        return hmac.new(self.salt, name.encode(), hashlib.sha256).hexdigest()[:8]

    def scrub(self, text: str) -> str:
        """Replaces every known name in `text` with its pseudonym."""
        for regex, alias in self.patterns:
            text = regex.sub(alias, text)
        return text

    def scrub_file(self, content: bytes, suffix: str, alias: str) -> bytes:
        """Scrubs names from a submitted file; `alias` is the submitter's pseudonym for their Name line."""
        suffix = suffix.lower()
        if suffix not in TEXT_SUFFIXES:
            return content
        text = self.scrub(content.decode("utf-8", errors="replace"))
        if suffix == ".ipynb":
            try:
                notebook = json.loads(text)
            except json.JSONDecodeError:
                return text.encode()
            for cell in notebook.get("cells", []):
                if cell.get("cell_type") == "markdown":
                    source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
                    cell["source"] = NAME_LINE.sub(rf"\g<1>{alias}", source).splitlines(keepends=True)
            text = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
        elif suffix in (".html", ".htm"):
            text = HTML_NAME_LINE.sub(rf"\g<1>{alias}", text)
            text = HTML_TITLE.sub(f"<title>{alias}</title>", text)
        return text.encode()

    def submissions(self, submissions: list[dict]) -> list[dict]:
        """Replaces each submission's user with their pseudonym and renames attachments to their Canvas IDs."""
        for submission in submissions:
            user = submission["user"]
            # Canvas's Test Student (from Student View) isn't a real student, so it's never pushed
            test_student = user.get("name") == "Test Student"
            submission["user"] = {
                "id": submission["user_id"],
                "name": self.alias(user["name"]),
                "test_student": test_student,
            }
            for attachment in submission.get("attachments", []):
                name = f"{attachment['id']}{Path(attachment['display_name']).suffix.lower()}"
                attachment["display_name"] = attachment["filename"] = name
        # Catch names anywhere else, e.g. in submission comments
        return json.loads(self.scrub(json.dumps(submissions, ensure_ascii=False)))
