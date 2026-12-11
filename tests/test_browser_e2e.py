import datetime as dt
import os
import socket
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")
sync_playwright = playwright_api.sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def _browser_executable():
    candidates = [
        os.environ.get("HABITLENS_CHROME_PATH"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]
    return next((path for path in candidates if path and Path(path).is_file()), None)


@pytest.fixture(scope="module")
def browser_app(tmp_path_factory):
    database = tmp_path_factory.mktemp("habitlens-e2e") / "browser.sqlite3"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    environment = os.environ.copy()
    environment["BH_DB"] = str(database)
    environment["BH_PILOT_CONSENT_TEXT"] = "Automated test notice only; not valid study consent."
    environment["BH_PILOT_CONSENT_VERSION"] = "automated-test-v1"
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "server:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "error",
        ],
        cwd=ROOT,
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(100):
            if process.poll() is not None:
                pytest.fail("HabitLens test server exited before becoming ready")
            try:
                with urllib.request.urlopen(base_url, timeout=1):
                    break
            except Exception:
                time.sleep(0.1)
        else:
            pytest.fail("HabitLens test server did not become ready")

        executable = _browser_executable()
        with sync_playwright() as playwright:
            try:
                browser = playwright.chromium.launch(
                    headless=True,
                    executable_path=executable,
                )
            except Exception as error:
                pytest.skip(f"No runnable Chromium/Chrome browser is installed: {error}")
            try:
                yield base_url, browser
            finally:
                browser.close()
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def _create_account(page, name):
    email = f"habitlens-{uuid.uuid4().hex}@example.invalid"
    password = "Local-Test-Password-42!"
    page.locator("#authSwitch").click()
    page.locator("#authName").fill(name)
    page.locator("#authEmail").fill(email)
    page.locator("#authPassword").fill(password)
    page.locator("#authSubmit").click()
    page.locator("#authOverlay").wait_for(state="hidden")
    return email, password


def _sign_in(page, email, password):
    page.locator("#authOverlay").wait_for(state="visible")
    page.locator("#authEmail").fill(email)
    page.locator("#authPassword").fill(password)
    page.locator("#authSubmit").click()
    page.locator("#authOverlay").wait_for(state="hidden")


def _user_id(page):
    return page.evaluate(
        "fetch('/api/auth/me').then((response) => response.json()).then((user) => user.user_id)"
    )


def _records(page, store, user_id):
    return page.evaluate(
        "({store, userId}) => HabitLensStore.all(store, userId)",
        {"store": store, "userId": user_id},
    )


def _save_checkin(page, day, mood):
    base_url = page.url.split("?", 1)[0].split("#", 1)[0]
    page.goto(base_url + f"?date={day}#checkin")
    page.locator("#local-date").wait_for()
    page.locator("#local-mood").fill(str(mood))
    page.locator("#local-energy").fill("3")
    page.locator("#local-sleep").fill("7")
    page.locator("#local-act").fill("30")
    page.locator("#local-screen").fill("4")
    page.locator("#local-stress").fill("2")
    page.locator("#local-soc").fill("3")
    page.locator("#local-caf").fill("1")
    page.get_by_role("button", name="Save check-in on this device").click()
    page.wait_for_function("location.hash === '#dashboard'")
    page.locator("#app").get_by_text(day, exact=False).first.wait_for()


def _accept_dialog(dialog):
    if dialog.type == "prompt":
        dialog.accept("HabitLens-E2E-backup-passphrase-2026")
    else:
        dialog.accept()


def test_browser_checkins_isolation_import_chat_backup_and_deletion(browser_app, tmp_path):
    base_url, browser = browser_app
    context = browser.new_context(accept_downloads=True)
    page = context.new_page()
    page.set_default_timeout(30_000)
    page.goto(base_url)
    page.locator("#authOverlay").wait_for(state="visible")

    account_a, password_a = _create_account(page, "Test Account A")
    user_a = _user_id(page)
    today = dt.date.today().isoformat()
    yesterday = (dt.date.today() - dt.timedelta(days=1)).isoformat()
    _save_checkin(page, today, 3)
    _save_checkin(page, today, 4)
    local_today = [record for record in _records(page, "checkins", user_a) if record["d"] == today]
    assert len(local_today) == 1
    assert local_today[0]["mood"] == 4
    assert local_today[0]["sleep"] == 7

    legacy_response = page.evaluate(
        """async (day) => {
          const response = await fetch('/api/checkin', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({d: day, mood: 2, energy: 3, sleep: 6, stress: 3, act: 20,
              screen: 5, soc: 2, caf: 1, context_tags: ['illness']})
          });
          return response.status;
        }""",
        yesterday,
    )
    assert legacy_response == 200
    marker = f"legacy-export-v2:{user_a}"
    page.evaluate(
        """async (key) => {
          const db = await HabitLensStore.open();
          await new Promise((resolve, reject) => {
            const transaction = db.transaction('meta', 'readwrite');
            transaction.objectStore('meta').delete(key);
            transaction.oncomplete = resolve;
            transaction.onerror = () => reject(transaction.error);
          });
          db.close();
        }""",
        marker,
    )
    page.evaluate("signOut()")
    page.locator("#authOverlay").wait_for(state="visible")
    _sign_in(page, account_a, password_a)
    imported_handle = page.wait_for_function(
        """async ({userId, day}) => {
          const records = await HabitLensStore.getCheckins(userId);
          return records.find((record) => record.d === day && record.source === 'legacy_import') || false;
        }""",
        arg={"userId": user_a, "day": yesterday},
    )
    imported = [imported_handle.json_value()]
    imported_handle.dispose()
    assert len(imported) == 1
    assert imported[0]["source"] == "legacy_import"
    assert imported[0]["context_tags"] == ["illness"]

    page.on("dialog", _accept_dialog)
    backup_path = tmp_path / "habitlens-encrypted-backup.json"
    with page.expect_download(timeout=60_000) as download_info:
        page.evaluate("exportPersonalData()")
    download_info.value.save_as(backup_path)
    page.remove_listener("dialog", _accept_dialog)
    assert backup_path.is_file()
    assert "HabitLens encrypted backup" in backup_path.read_text(encoding="utf-8")

    page.evaluate("signOut()")
    page.locator("#authOverlay").wait_for(state="visible")
    account_b, password_b = _create_account(page, "Test Account B")
    user_b = _user_id(page)
    assert _records(page, "checkins", user_b) == []
    assert len(_records(page, "checkins", user_a)) == 2

    restore_dialogs = []

    def handle_restore_dialog(dialog):
        restore_dialogs.append(dialog.message)
        _accept_dialog(dialog)

    page.on("dialog", handle_restore_dialog)
    with page.expect_file_chooser() as chooser_info:
        page.evaluate("importPersonalBackup()")
    chooser_info.value.set_files(str(backup_path))
    deadline = time.monotonic() + 30
    while len(restore_dialogs) < 2 and time.monotonic() < deadline:
        page.wait_for_timeout(50)
    page.remove_listener("dialog", handle_restore_dialog)
    restored = _records(page, "checkins", user_b)
    assert restore_dialogs[-1:] == [
        "Encrypted backup imported. Existing records were kept where dates or IDs already existed."
    ], restore_dialogs
    assert len(restored) == 2, {"records": restored, "dialogs": restore_dialogs}
    assert len(_records(page, "checkins", user_a)) == 2

    page.evaluate("location.hash = '#companion'")
    page.locator("#chatInput").wait_for()
    page.locator("#chatInput").fill("Why has my energy been low recently?")
    page.locator("#chat-external-consent").check()
    personal_requests = []
    page.on("request", lambda request: personal_requests.append(request.url) if "/api/chat/generate" in request.url else None)
    page.get_by_role("button", name="Send").click()
    answer = page.locator(".chatMessage.assistant").last
    answer.wait_for()
    assert personal_requests == []
    assert "at least 21" in answer.inner_text()

    general_payloads = []

    def stub_general_chat(route):
        general_payloads.append(route.request.post_data_json)
        route.fulfill(status=200, content_type="application/json", body='{"answer":"Stubbed general reply"}')

    page.route("**/api/chat/generate", stub_general_chat)
    page.locator("#chat-external-consent").check()
    page.locator("#chatInput").fill("Explain photosynthesis")
    page.get_by_role("button", name="Send").click()
    page.get_by_text("Stubbed general reply").wait_for()
    assert len(general_payloads) == 1
    assert general_payloads[0]["context"] == {}
    assert general_payloads[0]["message"] == "Explain photosynthesis"
    page.locator("#chat-external-consent").uncheck()
    previous_answers = page.locator(".chatMessage.assistant").count()
    page.locator("#chatInput").fill("Explain photosynthesis")
    page.get_by_role("button", name="Send").click()
    page.wait_for_function(
        "(previous) => document.querySelectorAll('.chatMessage.assistant').length > previous",
        arg=previous_answers,
    )
    assert len(general_payloads) == 1

    page.once("dialog", lambda dialog: dialog.accept())
    page.get_by_role("button", name="Delete Account").click()
    page.locator("#authOverlay").wait_for(state="visible")
    assert _records(page, "checkins", user_b) == []
    assert len(_records(page, "checkins", user_a)) == 2
    _sign_in(page, account_a, password_a)

    for width in (375, 768, 1280):
        page.set_viewport_size({"width": width, "height": 900})
        for route in ("dashboard", "checkin", "insights", "experiments", "companion"):
            page.evaluate("(route) => { location.hash = `#${route}`; }", route)
            page.get_by_role("heading", level=1).wait_for()
            assert page.locator("nav a.on").get_attribute("aria-current") == "page"
            if route == "checkin":
                assert page.get_by_label("Mood", exact=False).count() >= 1
            if route == "companion":
                assert page.get_by_role("textbox", name="Ask HabitLens a question").count() == 1
                assert page.get_by_role("log", name="Conversation messages").count() == 1
            dimensions = page.evaluate(
                "() => ({viewport: document.documentElement.clientWidth, page: document.documentElement.scrollWidth})"
            )
            overflowers = page.evaluate(
                """() => [...document.querySelectorAll('body *')]
                  .filter((element) => element.getBoundingClientRect().right > innerWidth + 1)
                  .slice(0, 8)
                  .map((element) => ({
                    tag: element.tagName,
                    className: String(element.className).slice(0, 80),
                    right: Math.round(element.getBoundingClientRect().right),
                    text: element.innerText?.slice(0, 80),
                  }))"""
            )
            assert dimensions["page"] <= dimensions["viewport"] + 1, (width, route, dimensions, overflowers)
    accessibility = context.new_cdp_session(page)
    ax_nodes = accessibility.send("Accessibility.getFullAXTree")["nodes"]
    ax_names = {node.get("name", {}).get("value") for node in ax_nodes}
    ax_roles = {node.get("role", {}).get("value") for node in ax_nodes}
    assert {"Main navigation", "Ask HabitLens a question", "Conversation messages"} <= ax_names
    assert {"main", "navigation", "textbox", "log"} <= ax_roles
    accessibility.detach()
    page.get_by_role("link", name="Skip to content").focus()
    page.keyboard.press("Enter")
    assert page.evaluate("document.activeElement.id === 'main-content'")
    page.keyboard.press("Tab")
    assert page.evaluate("document.activeElement.matches(':focus-visible')")
    context.close()


def test_browser_personal_analysis_and_experiment_flow(browser_app):
    base_url, browser = browser_app
    context = browser.new_context()
    page = context.new_page()
    page.set_default_timeout(120_000)
    page.goto(base_url)
    account, password = _create_account(page, "Analysis Test")
    user_id = _user_id(page)
    today = dt.date.today()
    records = []
    for offset in range(-22, 0):
        day = (today + dt.timedelta(days=offset)).isoformat()
        records.append({
            "d": day,
            "mood": 2 + (offset % 4) * 0.5,
            "energy": 2 + (offset % 3) * 0.5,
            "sleep": 6 + (offset % 3) * 0.5,
            "sq": 2,
            "stress": 2 + (offset % 3),
            "act": 20 + (offset % 5) * 10,
            "screen": 3 + (offset % 4) * 0.5,
            "soc": 2 + (offset % 3),
            "caf": 1 + (offset % 2),
            "context_tags": [],
            "context_recorded": True,
        })
    page.evaluate(
        """async ({userId, records}) => {
          for (const record of records) await HabitLensStore.saveCheckin(userId, record);
        }""",
        {"userId": user_id, "records": records},
    )
    page.evaluate("loadApiData()")
    page.evaluate("location.hash = '#insights'")
    page.get_by_role("heading", name="Personal Insights").wait_for()
    page.wait_for_function(
        "() => document.body.innerText.includes('valid adjacent-date observations from') "
        "|| document.body.innerText.includes('Local analysis failed:')",
        timeout=120_000,
    )
    assert "21 valid adjacent-date observations" in page.locator("body").inner_text(), page.locator("body").inner_text()
    assert "coverage was 81% under a null with 20% calendar gaps" in page.locator("body").inner_text()

    page.goto(base_url + "/#experiments")
    page.locator("#experiment-days").wait_for()
    assert page.locator("#experiment-days").input_value() == "42"
    page.locator("#experiment-start").fill(today.isoformat())
    page.locator("#experiment-days").fill("14")
    page.locator("#experiment-plan").fill("Walk outdoors after lunch")
    page.get_by_role("button", name="Create randomized schedule").click()
    card = page.locator(".experimentCard").first
    card.wait_for()
    assigned = card.locator("details li").all_text_contents()
    assert len(assigned) == 14
    schedule = page.evaluate(
        "async (id) => (await HabitLensStore.all('experiments', id))[0].schedule",
        user_id,
    )
    assert sum(schedule) == 7
    assert len(schedule) - sum(schedule) == 7
    assert all(("ON" in item or "OFF" in item) for item in assigned), assigned
    adherence_day = card.locator("select[id^='adherence-day-']")
    assert adherence_day.count() == 1
    card.locator("input[type=checkbox]").check()
    card.get_by_role("button", name="Save adherence").click()
    page.get_by_text("100% of reported assignment days followed").wait_for()
    assert card.locator("details li").count() == 14
    assert card.locator("select[id^='adherence-day-']").count() == 1
    page.close()
    context.close()


def test_browser_pilot_consent_withdrawal(browser_app):
    base_url, browser = browser_app
    context = browser.new_context()
    page = context.new_page()
    page.set_default_timeout(30_000)
    page.goto(base_url)
    _create_account(page, "Pilot Consent Test")
    page.evaluate("location.hash = '#pilot'")
    page.get_by_role("heading", name="Pilot status").wait_for()
    page.locator("#pilot-agree").check()
    page.get_by_role("button", name="Record consent").click()
    page.get_by_text("Consent recorded").wait_for()
    status_before = page.evaluate(
        "fetch('/api/pilot/status').then((response) => response.json())"
    )
    assert status_before["consent"]["consented"] == 1
    assert status_before["pilot_event_count"] == 1

    page.once("dialog", lambda dialog: dialog.accept())
    page.get_by_role("button", name="Withdraw pilot consent").click()
    page.get_by_text("Optional participation").wait_for()
    status_after = page.evaluate(
        "fetch('/api/pilot/status').then((response) => response.json())"
    )
    assert status_after["consent"]["consented"] == 0
    assert status_after["pilot_event_count"] == 1
    assert page.evaluate(
        """async () => (await fetch('/api/pilot/events', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({event_type:'checkin_completed', metadata:{}})
        })).status"""
    ) == 403
    context.close()
