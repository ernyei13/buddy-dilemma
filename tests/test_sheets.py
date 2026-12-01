import asyncio
import json

import httpx

from pd_hri.logger import FIELDS, RoundLogger
from pd_hri.sheets import SheetUploader


def uploader(handler, **kw) -> SheetUploader:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True)
    return SheetUploader("https://script.example/exec", "secret", http=http, retry_wait_s=0, **kw)


def apps_script(received, fail_first=0):
    """Fake web app: a POST is answered with a redirect, like Apps Script does."""
    calls = {"n": 0}

    def handler(request):
        if request.method == "POST":
            calls["n"] += 1
            if calls["n"] <= fail_first:
                return httpx.Response(500)
            received.append(json.loads(request.content))
            return httpx.Response(302, headers={"Location": "https://echo.example/result"})
        return httpx.Response(200, json={"ok": True})

    return handler


def test_check_and_rows_reach_the_sheet_in_column_order():
    received = []
    changes = []

    async def on_change():
        changes.append(up.state)

    up = uploader(apps_script(received), on_change=on_change)

    async def main():
        assert await up.check()
        up.start()
        up.send("rounds", ["a", "b"], {"b": 2, "a": 1})
        up.send("rounds", ["a", "b"], {"a": 3, "b": 4})
        await up.flush(2)
        await up.aclose()

    asyncio.run(main())
    assert received[0] == {"token": "secret", "ping": True}
    assert [r["row"] for r in received[1:]] == [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
    assert received[1]["sheet"] == "rounds" and received[1]["fields"] == ["a", "b"]
    assert up.state == "ready" and up.sent == 2 and changes == ["ready"]


def test_failed_uploads_are_retried():
    received = []
    up = uploader(apps_script(received, fail_first=2))

    async def main():
        up.start()
        up.send("rounds", ["a"], {"a": 1})
        await up.flush(2)
        await up.aclose()

    asyncio.run(main())
    assert [r["row"] for r in received] == [{"a": 1}] and up.state == "ready"


def test_a_sign_in_page_means_the_deployment_is_not_public():
    up = uploader(lambda r: httpx.Response(200, text="<html>Sign in</html>"))
    assert asyncio.run(up.check()) is False
    assert up.state == "error" and "Anyone" in up.error


def test_script_errors_are_reported():
    up = uploader(lambda r: httpx.Response(200, json={"ok": False, "error": "wrong token"}))
    assert asyncio.run(up.check()) is False and up.error == "wrong token"


def test_no_url_means_csv_only():
    up = SheetUploader("")
    assert up.state == "off" and not up.enabled
    up.send("rounds", ["a"], {"a": 1})  # ignored, no error
    assert up._queue.empty()


def test_every_logged_round_is_handed_to_the_sheet(tmp_path):
    rows = []
    logger = RoundLogger(tmp_path, "P01", "friendly", on_row=lambda f, r: rows.append((f, r)))
    logger.write(round=1, trust=5, expr_chat={"happy": 2}, dialogue=["Misty: hi", "Human: hey"])
    logger.close()
    fields, row = rows[0]
    assert fields == FIELDS and list(row) == FIELDS  # every column, in order
    assert row["trust"] == 5 and row["session_id"] == logger.session_id
    assert row["expr_chat"] == '{"happy": 2}' and row["dialogue"] == "Misty: hi | Human: hey"
    assert row["human_vote"] == ""  # columns not given are empty
