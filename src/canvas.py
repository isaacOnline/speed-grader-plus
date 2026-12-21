"""A small Canvas REST API client. Its errors say what went wrong in words (see `CanvasError`)."""

import requests
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

import config


class CanvasError(RuntimeError):
    """A request Canvas refused or couldn't answer, with a message saying what to do about it."""


def _is_transient(exc: BaseException) -> bool:
    """Whether a request error is worth retrying."""
    if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
        return True
    return isinstance(exc, requests.HTTPError) and exc.response.status_code in (429, 500, 502, 503, 504)


def _raise_for_status(response: requests.Response) -> None:
    """Raises a CanvasError that says why, for a response Canvas refused."""
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        status = response.status_code
        path = response.request.path_url.split("?")[0] if response.request else response.url
        if status == 401:
            raise CanvasError(
                "Canvas didn't accept your token (401 Unauthorized). It may have expired or been deleted: make a new "
                "one (Canvas → Account → Settings → New Access Token) and save it on the home page."
            ) from exc
        if status == 403:
            raise CanvasError(
                f"Canvas says you aren't allowed to do that ({path}, 403 Forbidden). Are you a teacher or TA in this "
                "course, and is it still open to you?"
            ) from exc
        if status == 404:
            raise CanvasError(
                f"Canvas couldn't find {path} (404). If it's the course, check course_id in its course.json."
            ) from exc
        raise


class Canvas:
    """Minimal Canvas REST API client, for the Canvas in config.json."""

    def __init__(self, token: str):
        self.base = config.canvas_url()
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {token}"

    def get(self, url: str, params: dict | None = None) -> requests.Response:
        """GETs a URL, raising on HTTP errors (and retrying ones that may pass)."""
        try:
            return self._get(url, params)
        except (requests.ConnectionError, requests.Timeout) as exc:
            raise CanvasError(
                f"Couldn't reach Canvas at {self.base}. Check your internet connection, and canvas_url in config.json."
            ) from exc

    @retry(
        retry=retry_if_exception(_is_transient),
        stop=stop_after_attempt(4),
        wait=wait_exponential(min=1, max=10),
        reraise=True,
    )
    def _get(self, url: str, params: dict | None = None) -> requests.Response:
        response = self.session.get(url, params=params, timeout=60)
        _raise_for_status(response)
        return response

    def get_all(self, path: str, params: dict | None = None) -> list[dict]:
        """GETs every page of a paginated API endpoint, e.g. `courses/123/assignments`."""
        url = f"{self.base}/api/v1/{path}"
        params = {"per_page": 100, **(params or {})}
        items = []
        while url:
            response = self.get(url, params)
            items.extend(response.json())
            url = response.links.get("next", {}).get("url")
            params = None  # The next link already carries the query string
        return items

    def get_one(self, path: str, params: dict | None = None) -> dict:
        """GETs a single object from an API endpoint, e.g. `users/self`."""
        return self.get(f"{self.base}/api/v1/{path}", params).json()

    def download(self, url: str) -> bytes:
        """Downloads a file attachment."""
        return self.get(url).content

    # Writes are never retried, so a timeout can't send a grade or comment twice

    def put(self, path: str, data: dict) -> dict:
        """PUTs form data to an API endpoint, returning the updated object."""
        response = self.session.put(f"{self.base}/api/v1/{path}", data=data, timeout=60)
        _raise_for_status(response)
        return response.json()

    def upload(self, folder_id: int, name: str, content: bytes) -> dict:
        """Uploads a file to a folder, replacing the file there of the same name, as Canvas's Replace does: links to
        the old file give the new one. Returns the new file."""
        response = self.session.post(
            f"{self.base}/api/v1/folders/{folder_id}/files",
            data={"name": name, "size": len(content), "on_duplicate": "overwrite"},
            timeout=60,
        )
        _raise_for_status(response)
        target = response.json()
        # The upload URL is bound to this upload, so it takes no token
        response = requests.post(
            target["upload_url"],
            data=target["upload_params"],
            files={"file": (name, content)},
            timeout=120,
            allow_redirects=False,
        )
        response.raise_for_status()
        if response.is_redirect:
            return self.get(response.headers["Location"]).json()
        file = response.json()
        # Some upload targets answer with only where the new file is
        return file if "updated_at" in file else self.get(file.get("location") or response.headers["Location"]).json()

    def delete(self, path: str) -> None:
        """DELETEs an API object."""
        _raise_for_status(self.session.delete(f"{self.base}/api/v1/{path}", timeout=60))

    def graphql(self, query: str, variables: dict) -> dict:
        """Runs a GraphQL query or mutation, returning its data. Raises on any error, including a mutation's own."""
        response = self.session.post(
            f"{self.base}/api/graphql", json={"query": query, "variables": variables}, timeout=60
        )
        _raise_for_status(response)
        body = response.json()
        problems = body.get("errors") or [
            e for result in (body.get("data") or {}).values() for e in (result or {}).get("errors") or []
        ]
        if problems:
            raise RuntimeError(f"Canvas GraphQL: {problems}")
        return body["data"]


def client() -> Canvas:
    """A client for your Canvas, with your token."""
    return Canvas(config.canvas_token())


def speed_grader_url(assignment_id: int, user_id: int | None = None) -> str:
    """An assignment in Canvas's SpeedGrader (which shows students' real names), at one student's submission."""
    url = f"{config.canvas_url()}/courses/{config.course().id}/gradebook/speed_grader?assignment_id={assignment_id}"
    return f"{url}&student_id={user_id}" if user_id else url
