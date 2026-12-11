# Browser Verification

Automated browser flows run with Playwright 1.65.3 and headless Chrome 158 in this environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-e2e.txt
.\.venv\Scripts\python.exe -m pytest -q tests\test_browser_e2e.py
```

The test fixture uses a temporary SQLite database and disposable `.invalid` accounts, then terminates its local server. The automated coverage includes check-in creation/editing, IndexedDB persistence, legacy import, account isolation, encrypted backup/restore, local-vs-opt-in chat, account deletion, pilot consent and withdrawal, responsive widths, local analysis, and randomized experiment/adherence.

The browser suite also queries Chromium's accessibility tree for the main/navigation landmarks, named chat textbox, and conversation log, and verifies skip-link keyboard focus. This checks exposed semantics; it is not a substitute for testing with an actual screen reader.

## Manual checks not covered by automation

Use a private browser profile and synthetic records only. Start the server against a disposable database:

```powershell
$env:BH_DB = Join-Path $env:TEMP "habitlens-manual-browser.db"
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```

1. On a physical phone and tablet, verify check-in, Insights, Experiments, and Companion at narrow widths; confirm no clipped controls or horizontal page overflow.
2. With NVDA on Windows or VoiceOver on macOS, verify landmark/heading navigation, named check-in controls, experiment schedule announcements, chat message announcements, validation errors, and dialog handling. Keyboard-only tests should check visible focus, logical order, skip navigation, labels, and schedule/table accessibility.
3. Go offline after the app shell loads; verify cached navigation and clearly surfaced limits on authentication, account operations, and legacy migration.
4. Verify browser-specific backup passphrase handling and restore after a browser restart. Confirm deleting one browser profile does not imply deletion of copies in another.
5. Seed at least 22 consecutive synthetic complete days; verify analysis requires 21 adjacent lagged pairs and excludes pairs across missing dates.
6. For an experiment, inspect the immutable randomized schedule, record and update adherence, and verify missing observations and outcome dates are displayed correctly.

Stop Uvicorn with Ctrl+C. Remove only the resolved test database file after confirming its path:

```powershell
Test-Path -LiteralPath $env:BH_DB
Remove-Item -LiteralPath $env:BH_DB
```
