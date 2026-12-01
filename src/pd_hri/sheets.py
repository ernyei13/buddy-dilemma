"""Copies every logged round to a Google Sheet, through a Google Apps Script web app.

Setup: tools/google_sheet.gs (paste it into the Sheet's Apps Script, Deploy > New deployment >
Web app), then run with --sheet-url <web app URL> or PD_HRI_SHEET_URL=<URL>.

Uploads run in the background and never block or crash a session. Failed uploads are retried
a few times; the local CSV in data/ always has every row, whatever happens to the upload.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable

import httpx

log = logging.getLogger(__name__)

RETRIES = 4  # after the first try; waits 2, 4, 8, 16 s between tries


class SheetUploader:
    """state: "off" (no URL), "checking", "ready", or "error" (last upload or check failed)."""

    def __init__(
        self,
        url: str,
        token: str = "",
        on_change: Callable[[], Awaitable[None]] | None = None,
        http: httpx.AsyncClient | None = None,
        retry_wait_s: float = 2.0,
    ):
        self.url = url.strip()
        self.token = token
        self.on_change = on_change
        self.state = "checking" if self.url else "off"
        self.error = ""
        self.sent = 0
        # Apps Script answers a POST with a redirect to the result page.
        self.http = http or httpx.AsyncClient(timeout=20.0, follow_redirects=True)
        self.retry_wait_s = retry_wait_s
        self._queue: asyncio.Queue[dict] = asyncio.Queue()
        self._worker: asyncio.Task | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def start(self) -> None:
        if self.enabled and self._worker is None:
            self._worker = asyncio.create_task(self._run())

    async def _set(self, state: str, error: str = "") -> None:
        changed = (state, error) != (self.state, self.error)
        self.state, self.error = state, error
        if changed and self.on_change:
            with contextlib.suppress(Exception):
                await self.on_change()

    async def _post(self, body: dict) -> str:
        """Send one request; returns "" on success, else what went wrong."""
        try:
            res = await self.http.post(self.url, json={"token": self.token, **body})
        except httpx.HTTPError as e:
            return f"cannot reach the web app ({e.__class__.__name__})"
        if res.status_code >= 400:
            return f"HTTP {res.status_code}"
        try:
            answer = res.json()
        except ValueError:
            # A Google sign-in page instead of JSON: the deployment is not open to "Anyone".
            return 'not a JSON answer: set "Who has access" to "Anyone" in the deployment'
        if not answer.get("ok"):
            return str(answer.get("error", "the script answered not ok"))
        return ""

    async def check(self) -> bool:
        """Ping the web app (start screen check). Writes nothing to the sheet."""
        if not self.enabled:
            return False
        error = await self._post({"ping": True})
        await self._set("error" if error else "ready", error)
        if error:
            log.warning("Google Sheet check failed: %s", error)
        return not error

    def send(self, tab: str, fields: list[str], row: dict) -> None:
        """Queue one row for the sheet tab (columns in `fields` order). Returns immediately."""
        if self.enabled:
            self._queue.put_nowait({"sheet": tab, "fields": list(fields), "row": dict(row)})

    async def _run(self) -> None:
        while True:
            item = await self._queue.get()
            try:
                await self._deliver(item)
            finally:
                self._queue.task_done()

    async def _deliver(self, item: dict) -> None:
        for attempt in range(RETRIES + 1):
            error = await self._post(item)
            if not error:
                self.sent += 1
                await self._set("ready")
                return
            log.warning("Google Sheet upload failed (try %d): %s", attempt + 1, error)
            await self._set("error", error)
            if attempt < RETRIES:
                await asyncio.sleep(self.retry_wait_s * 2**attempt)
        log.error("Google Sheet: gave up on a row (it is still in the local CSV): %s", item["row"])

    async def flush(self, timeout: float = 10.0) -> None:
        """Wait (up to timeout) until queued rows are sent."""
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._queue.join(), timeout)

    async def aclose(self) -> None:
        if self._worker:
            self._worker.cancel()
        await self.http.aclose()
