# Security policy

Orange BliveClip records Bilibili livestreams and reads danmaku. Both touch services that
authenticate with **cookies**, so the biggest risk in this project is not a remote exploit — it
is a credential ending up in a public issue, a log file, or a committed test fixture.

## Reporting a vulnerability

If you find a security problem, please report it privately instead of opening a normal issue:

- Use GitHub's **Report a vulnerability** form on this repository's Security tab (private
  vulnerability reporting). It reaches only people with maintainer access.
- If that form is not available yet, open an issue whose title is exactly `security issue` and
  whose body contains **no description at all** — the maintainer will reply and continue with you
  in private.

Please give us time to fix before publishing details.

## What must never be published

Do not put any of the following into issues, pull requests, commit messages, screenshots, log
pastes, or attached files:

- Bilibili cookies in any form, in particular `SESSDATA`, `bili_jct`, `buvid3`, `DedeUserID*`
- Access tokens, API keys, `Authorization` headers
- Your own machine's absolute paths containing your username, or intranet addresses
- Real recording files, `.blive-gui/settings.json`, `recorder.log`, or a session folder from a
  broadcast you actually watched or streamed

These values authenticate as their owner. A cookie pasted into a public issue is compromised the
moment it is posted, even if it is deleted afterwards — treat it as leaked and re-login.

## How this project handles credentials

- Recording works without a cookie: an anonymous `playurl` request returns a 1280x720 stream.
  Live danmaku also works without one, but only through an anonymous third-party conn-info
  worker; Bilibili's own conn-info endpoint refuses anonymous callers (`-352`).
  A cookie can be supplied on the Settings page, and it is the only route this project knows of for
  requesting 原画 (1080P) sources — that route is marked unverified in `README.md`, because it has
  not been run on a machine here. The field is masked, and the value is written only to the local GUI
  preference file `.blive-gui/settings.json`, which is git-ignored. A test walks a whole session
  folder for a pasted cookie value to prove it never reaches an artifact the analyzer reads
  (`tests/test_gui_smoke.py::test_the_danmaku_cookie_is_masked_and_stays_out_of_the_session_folder`).
- Stream URLs returned by Bilibili are signed and expire, but they still carry credentials, so
  they are redacted before they reach `recorder.log` or a session manifest
  (`app/recording/backends.py::redact_signed_url`).
- Live danmaku rows carry no speaker identity at all: the source never reads the uid or the
  nickname out of the packet (`app/danmaku/ws.py` fills an anonymous actor slot). Identifiers in
  the test suite are synthetic (rooms `90000001`/`90000002`/`90000003`, uid `911000001`, live id
  `abcdef12-3456-4789-8abc-def012345678`). Anything that looks like a real identity in a
  committed fixture is a bug — report it.

## Dependencies

The GUI depends on PySide6 and QFluentWidgets; recording and clipping shell out to FFmpeg, which
is **not** bundled and must come from your own install. Keep FFmpeg current — decoders handling
untrusted media files are a common source of CVEs. Vulnerabilities in a dependency should also go
through the private channel above rather than a public issue.
