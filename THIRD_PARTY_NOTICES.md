# Third-party notices

Orange BliveClip is distributed under **GPL-3.0-or-later** (see `LICENSE`). It is built on, and
runs alongside, third-party components whose own licences are listed below.

Every licence in this file was read from the component itself — from the metadata and the licence
file that the installed distribution ships, from FFmpeg's own `-version` banner, or from the model
card that came with the weights. Nothing here is stated from memory. Where the evidence is not
strong enough to support a claim, the row says so and the item is repeated under
[Review before distributing](#review-before-distributing).

## How each component reaches a user

| Channel | Components |
|---|---|
| **Committed into this repository** | nothing — no third-party source or binary is vendored |
| **Installed by the package manager when you follow the README** | PySide6 stack, QFluentWidgets stack, pywin32, NumPy, PyTorch, Transformers and their transitive Python dependencies |
| **Copied into the full release bundle (`dist_release_candidate_1.0.0/`)** | the PyInstaller-frozen GUI, a CPython 3.14.7 interpreter together with the 46 distributions of the ASR environment, the Qwen3-ASR checkpoint, and `ffmpeg.exe` / `ffprobe.exe`. Those folders are build output; they are not committed, and a person who builds from source assembles them instead. |
| **Expected on the machine when running from source** | FFmpeg (`ffmpeg`, `ffprobe`) found on `PATH` |
| **Only ever run on a developer machine** | pytest, setuptools, PyInstaller |


## Python runtime — GUI

Imported directly by `app/gui/`.

| Component | Version checked | Licence (as shipped) | Evidence |
|---|---|---|---|
| PySide6, PySide6_Essentials, PySide6_Addons | 6.11.2 (and 6.12.0 from the clean install below) | `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` | The `License` field of each `.dist-info` reads exactly that three-way expression. The wheel's `licenses/` directory ships only `LicenseRef-Qt-Commercial.txt` (Qt's commercial-licence notice), so the expression in the metadata is the operative grant. This project takes the **GPL-3.0-only** branch, which is what makes linking it into a GPL-3 application lawful. |
| shiboken6 | 6.11.2 (and 6.12.0 from the clean install below) | `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` | same `License` field, same `licenses/` contents |
| PySide6 6.12.0, re-read during the 1.0.0 source audit | 6.12.0 | `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` | A brand-new temporary venv installed from `pyproject.toml` resolved PySide6 / Essentials / Addons / shiboken6 to **6.12.0**. Its `.dist-info` carries the identical `License` expression, the identical single `LicenseRef-Qt-Commercial.txt` licence file, and `Requires-Python: <3.16,>=3.10` — so nothing in the grant changes with the version, and the newer wheel is what a stranger gets today. |
| PySide6-Fluent-Widgets (import name `qfluentwidgets`) | 1.11.3 | **GPL-3.0** — the full GNU GPL v3 text, 35,149 bytes, ships as `LICENSE` inside the wheel | the shipped `LICENSE` is byte-identical to `https://www.gnu.org/licenses/gpl-3.0.txt` (sha256 `3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986`). This is the component that sets this repository's own licence: a GPL-only UI library cannot be linked into an MIT/Apache application. |
| PySideSix-Frameless-Window (import name `qframelesswindow`; supplies the caption buttons that `app/gui/qt/caption_buttons.py` subclasses) | 0.8.2 | **LGPL-3.0** (7,651-byte LGPL v3 text shipped as `LICENSE`) | shipped `LICENSE`, plus the wheel's `License` field, which reads `LGPLv3` |
| pywin32 (`win32api`, `win32con`, `win32gui`) — used by the window frame to answer `WM_NCHITTEST` | 312 | Python Software Foundation licence | The `License` field of `pywin32-312.dist-info/METADATA` reads the abbreviation `PSF`; the same file carries the long form as a Trove classifier, `License :: OSI Approved :: Python Software Foundation License`. It ships eight `License-File:` entries pointing at per-subpackage texts (`win32/License.txt`, `com/License.txt`, `pythonwin/License.txt` and others) instead of one flattened SPDX expression, so the metadata field plus that classifier are the cited evidence. |

## Python runtime — speech-to-text

Imported directly by `app/asr/`.

| Component | Version checked | Licence (as shipped) | Evidence / note |
|---|---|---|---|
| torch | 2.9.1+cu128 | BSD-3-Clause | The `License` metadata field. The shipped `LICENSE` (540,626 bytes) is PyTorch's composite notice file: it lists per-component terms for what the wheel bundles (BSD, MIT and Apache sections, and passages that reference the GNU GPL). See [Review before distributing](#review-before-distributing). |
| numpy | 2.5.3 | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` | `License-Expression` |
| transformers | 5.17.0 | Apache-2.0 | shipped `LICENSE` (Apache-2.0 text carrying the Hugging Face copyright line) |
| The rest of the ASR environment — 46 distributions in total, pulled in by the three above | as installed | all permissive: Apache-2.0, MIT, BSD-2/3-Clause, MPL-2.0, ISC, PSF-2.0 | `huggingface_hub` 1.33.0, `tokenizers` 0.23.2, `safetensors` 0.8.0, `accelerate` 1.15.0, `modelscope` 1.40.1 + `modelscope-hub` 0.4.5 (all Apache-2.0), `regex` 2026.9.10 (`Apache-2.0 AND CNRI-Python`), `cryptography` 50.0.1 (`Apache-2.0 OR BSD-3-Clause`), `requests` 2.34.2, `filelock`, `fsspec`, `sympy`, `networkx`, `Jinja2`, `tqdm` (`MPL-2.0 AND MIT`), `rich`, `typer`, `anyio`, `httpx`, `certifi` (its own `LICENSE` covers the bundled CA certificates under MPL-2.0), `typing_extensions` (PSF-2.0) and friends. None of them imposes a copyleft obligation that reaches this repository. |

`modelscope` is how the weights were fetched on the developer machine. It is a convenience of that
machine, not a declared dependency of this repository.

### The interpreter inside the release bundle

The staged `asr-runtime/` is deliberately **not** a copy of `.venv-asr`. On Windows a copied venv
keeps only a 255 KB launcher stub at `Scripts/python.exe`, and that stub reads an absolute `home`
from its own `pyvenv.cfg` — the path on the machine that built it — so the same folder on another
disk fails to start. The bundle therefore ships a relocated plain interpreter instead:
`Scripts/python.exe` beside `python3.dll` / `python314.dll`, the standard library in `Lib/`, the 46
distributions above in `Lib/site-packages`, and no `pyvenv.cfg`. The app looks for exactly
`asr-runtime/Scripts/python.exe`, so this changes the tree, not the resolution order.

| Item | Value |
|---|---|
| Component | CPython 3.14.7 (the interpreter the ASR environment was built against) |
| Licence | Python Software Foundation licence |
| Licence text that travels with it | `asr-runtime/LICENSE-Python.txt`, 35,407 bytes, copied from the interpreter's own `LICENSE.txt` |
| Tcl/Tk, `Doc/`, the installer's own `Lib/site-packages` | not copied — the runtime's third-party set is exactly the ASR environment's |

## FFmpeg

`app/asr/audio.py`, `app/clips/extract.py` and `app/recording/backends.py` shell out to `ffmpeg` /
`ffprobe` and resolve them with `shutil.which`, i.e. through `PATH`. No FFmpeg binary is committed
here, no FFmpeg library is linked or compiled into this code, and no path to a developer's copy is
hard-coded.

| Item | Value |
|---|---|
| Build used for validation | `ffmpeg version 9.0.2-essentials_build-www.gyan.dev` |
| How the program finds it | `shutil.which("ffmpeg")`, then the spawned process resolves it through the normal Windows search order, which starts at the application directory. Running from source expects `ffmpeg` and `ffprobe` on `PATH`; in the release bundle the two binaries sit next to `OrangeBliveClip.exe`, and the ASR child additionally gets that folder first on its `PATH` (`child_env`). |
| Licence terms | The build's own configuration banner contains `--enable-gpl --enable-version3`, so **this binary is GPL version 3 (or later)**, not the LGPL default: it is configured with GPL-only libraries such as `libx264`, `libx265`, `libxvid`, `libass` and `libzimg`. |
| Relation to this program | separate process, argument-vector interface. The WAV/MP4/SRT files it writes are the user's own recordings, not a work produced by combining FFmpeg's code with ours. |
| What you do when running from source | install FFmpeg yourself. Any build works as long as `ffmpeg` and `ffprobe` resolve on `PATH`. |
| As the release bundle ships it | `ffmpeg.exe` and `ffprobe.exe` are copied next to the application. That is distribution of GPL-3 object code and it is exactly review item 1 below — the corresponding-source obligation travels with the folder. |

## Qwen3-ASR model weights

**Model weights are not included in this repository.** The full release bundle does carry a copy,
under `models/Qwen3-ASR-1.7B-hf/` beside the executable.

| Item | Value |
|---|---|
| Model used for validation | `Qwen3-ASR-1.7B-hf`, kept outside the project directory on the developer machine |
| Weight file measured locally | `model.safetensors`, 4,076,193,080 bytes (3.81 GiB) |
| Licence stated by the model card | `README.md` front matter declares `license: apache-2.0`, alongside `pipeline_tag: automatic-speech-recognition` and `library_name: transformers` |
| Licence file shipped next to the weights | **none.** The directory holds `README.md`, `config.json`, `generation_config.json`, `processor_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `.gitattributes` and the weights — no `LICENSE` or `NOTICE` file. The model card travels with them, so the declared `apache-2.0` is the only licence statement a recipient of the bundle gets. |

Because the only licence statement is a metadata field in a downloaded README, this repository
makes no claim about the terms of the weights and does not describe them as free for any purpose.
Fetch the weights from upstream yourself and read the licence presented there at that moment.


## Developer tooling (not distributed)

Used to test or package on a developer machine. A user following the README never receives these.

| Component | Version checked | Licence (as shipped) | Note |
|---|---|---|---|
| pytest | 9.1.1 | MIT | test runner |
| setuptools | 84.0.0 | MIT | build backend |
| PyInstaller | 6.22.3 | GPL-2.0-or-later **with the Bootloader Exception** | `licenses/COPYING.txt` (32,604 bytes) states, under the heading “Bootloader Exception”: “In addition to the permissions in the GNU General Public License, the authors give you unlimited permission to link or embed compiled bootloader and related files into combinations with other programs”. A frozen application built with it is therefore not forced open by the bootloader itself. The spec, version-info file and icon under `packaging/` are ours. |
| pyinstaller-hooks-contrib 2026.8, altgraph 0.17.5 (MIT), pefile 2024.8.26 (MIT), pywin32-ctypes 0.2.3 | as installed | see metadata | PyInstaller's own dependencies. `pyinstaller-hooks-contrib` ships a per-hook notice file (`licenses/LICENSE`, 27,666 bytes) rather than one standard SPDX text, so read that file if you ever re-vendor it. |

## Review before distributing

Points a distributor must settle. They are recorded here rather than answered with a guess:

1. **Bundling FFmpeg into a packaged build.** Live for `dist_release_candidate_1.0.0/`, which puts
   `ffmpeg.exe` and `ffprobe.exe` next to the application. Shipping them is distribution of GPL-3
   object code, and GPL-3 §6 then applies to that binary: a recipient has to be able to get its
   corresponding source. What the bundle does today is name the build
   (`9.0.2-essentials_build-www.gyan.dev`) in this file; what it does **not** do is carry FFmpeg's
   source or a written offer. **Open decision — settle the source route before handing the folder
   to anyone outside internal testing.** Running from source is unaffected: that route takes
   FFmpeg from `PATH`.
2. **Bundling a PyTorch runtime.** Live for the same bundle: `asr-runtime/Lib/site-packages/` holds
   torch 2.9.1+cu128 and its 45 companion distributions. The composite `LICENSE` inside the `torch`
   wheel (540,626 bytes) enumerates bundled components under several licences, including
   GPL-referencing passages, and it is copied along with the package directory, so a recipient gets
   the notice text itself. **Open decision — confirm that shipping the wheel's own notice files
   satisfies each component's redistribution clause; this file does not claim it does.**
3. **Qwen3-ASR weight terms.** The model card says `apache-2.0`, no licence file travels with the
   weights, and upstream may attach further conditions (an acceptable-use policy, or a trademark
   policy on the “Qwen” name). The full bundle ships the checkpoint, so this is no longer theoretical
   for it. **Confirm from the upstream model page before any README, release note or description
   states what the model may be used for.** Nothing in this repository asserts that the whole stack
   is free for unrestricted commercial use.

4. **Qt trademark.** PySide6 is Qt for Python; Qt is a registered trademark of Qt Company Ltd.
   Product naming and artwork must not imply endorsement. Not a licence conflict; recorded for
   completeness.
