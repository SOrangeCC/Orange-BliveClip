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
| **Copied into the full release bundle** | the PyInstaller-frozen GUI, a CPython 3.14.7 interpreter together with the 46 distributions of the ASR environment, the Qwen3-ASR checkpoint with its Apache-2.0 text, and `ffmpeg.exe` / `ffprobe.exe`. Those folders are build output; they are not committed, and a person who builds from source assembles them instead. |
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
| Build used for validation | `ffmpeg version n9.0.2-23-g27b46f0fbc-20261008` (BtbN FFmpeg-Builds, LGPL shared) |
| Its own configuration banner | `--enable-version3 --disable-debug --enable-shared --disable-static … --disable-libx264 --disable-libx265 --disable-libxvid --enable-libopenh264 …` (the full string is printed by `ffmpeg.exe -version`) |
| How the program finds it | In the release bundle the two binaries sit next to `OrangeBliveClip.exe` and are named explicitly (`media_command`, `prefer_bundled_tools`); the ASR child gets that folder first on its `PATH` (`child_env`). Running from source uses `shutil.which`, i.e. `PATH`. |
| Licence terms | Because the banner carries `--enable-version3` and **no** `--enable-gpl` or `--enable-nonfree`, **this binary is LGPL version 3 (or later)**. It is a *shared* build (`--enable-shared --disable-static`), so the dynamic-linking concession of the LGPL applies. The `-L` output confirms: "GNU Lesser General Public License … either version 3 of the License, or (at your option) any later version." |
| Relation to this program | separate process, argument-vector interface. The WAV/MP4/SRT files it writes are the user's own recordings, not a work produced by combining FFmpeg's code with ours. |
| Upstream identity | BtbN's FFmpeg-Builds project, GitHub Actions run id 37775727143 (created 2026-10-08T12:16:38Z), recipe commit `9acad4a9ef1583096af7836cc1e9c8cbcb4d3950` on branch `release/9.0`. The asset `ffmpeg-n9.0.2-23-g27b46f0fbc-win64-lgpl-shared-9.0.zip` (sha256 `a168ed7b…`) matches the publisher's `checksums.sha256`. The version string names FFmpeg commit `27b46f0fbcf8d4ef8ba68f7bdc67f14f246de07a`. We did not rebuild or patch FFmpeg; the files are unmodified copies from that asset: `ffmpeg.exe` (540,160 B, sha256 `3331a285…`) and `ffprobe.exe` (229,888 B, sha256 `4384bd56…`). |
| What you do when running from source | install FFmpeg yourself; any build works as long as `ffmpeg` and `ffprobe` resolve on `PATH`. On that route we convey no FFmpeg binary at all, so §6 never applies to us. |
| What ships with the bundle | `LICENSE` (GPL v3 text for Orange BliveClip itself), this file, and seven runtime DLLs beside the two executables: `avcodec-63.dll`, `avdevice-63.dll`, `avfilter-12.dll`, `avformat-63.dll`, `avutil-61.dll`, `swresample-7.dll`, `swscale-10.dll`. See [FFmpeg companion source archive](#ffmpeg-companion-source-archive). |
| Companion source material | A release attachment, `OrangeBliveClip-FFmpeg-LGPL-Shared-Source.zip`, described in [FFmpeg companion source archive](#ffmpeg-companion-source-archive). Unlike the previous GPL static build, every third-party dependency enabled in this build is pinned by the distributor's published recipe to an exact upstream commit or svn revision. |

### Previous GPL static build (superseded)

The 1.0.0 release was initially assembled with a Gyan.dev GPL static build (`ffmpeg version 9.0.2-essentials_build-www.gyan.dev`). That build has been replaced in `dist_release_candidate_1.0.0_fix2/` by the BtbN LGPL shared build described above. The old companion source archive (`OrangeBliveClip-FFmpeg-Corresponding-Source.zip`) was prepared for those superseded GPL binaries and must **not** be read as the corresponding source for the new LGPL shared binaries.

## Qwen3-ASR model weights

**Model weights are not included in this repository.** The full release bundle does carry a copy,
under `models/Qwen3-ASR-1.7B-hf/` beside the executable.

| Item | Value |
|---|---|
| Upstream repository | `Qwen/Qwen3-ASR-1.7B-hf` — the id the shipped `README.md` itself names. The local copy also carries `configuration.json`, the ModelScope marker file, i.e. it was pulled through ModelScope, which mirrors this same checkpoint; the Hugging Face repository lists 9 files (`README.md`, `config.json`, `generation_config.json`, `processor_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `.gitattributes`, `model.safetensors`) and our directory held exactly those plus the marker. |
| Weight file measured locally | `model.safetensors`, 4,076,193,080 bytes (3.81 GiB) |
| Licence stated by the model card | `README.md` front matter declares `license: apache-2.0`, alongside `pipeline_tag: automatic-speech-recognition` and `library_name: transformers` |
| Licence file shipped next to the weights | **`models/Qwen3-ASR-1.7B-hf/LICENSE`, the Apache-2.0 text** (sha256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`, byte-identical to `https://www.apache.org/licenses/LICENSE-2.0.txt`). It was added by us: the upstream repository has 9 files and carries no `LICENSE` file, its only licence statement being the model card field. |
| Proof the bundled weights are that revision | The public model metadata lists `model.safetensors` with size 4,076,193,080 and lfs sha256 `2db53c7d81bd9b8cbc6a074e89be2c968a0d373fb4ee68bb1b1e14f7042dfee1`, and `tokenizer.json` 11,429,653 / `fe1fad59be22a41ee293363fcf95fdedbc7c93f3b49270b1d2e18bd1399a7a05`. Both files inside the bundle hash to exactly those values (checked 2026-10-09), against repo revision `bcd2b5b7f32b480ab5790554cfa8347f246a14f3` (last modified 2026-07-22). |

The declaration and the bytes therefore match: the checkpoint in the bundle is the Apache-2.0-declared
`Qwen/Qwen3-ASR-1.7B-hf` revision, unmodified. What this file still does **not** claim is that Apache-2.0
is the whole of Qwen's terms — the model card is a metadata field, and the upstream organisation may
attach policies (acceptable use, or a trademark on the "Qwen" name) that a recipient should read on the
model page itself.


## Developer tooling (not distributed)

Used to test or package on a developer machine. A user following the README never receives these.

| Component | Version checked | Licence (as shipped) | Note |
|---|---|---|---|
| pytest | 9.1.1 | MIT | test runner |
| setuptools | 84.0.0 | MIT | build backend |
| PyInstaller | 6.22.3 | GPL-2.0-or-later **with the Bootloader Exception** | `licenses/COPYING.txt` (32,604 bytes) states, under the heading “Bootloader Exception”: “In addition to the permissions in the GNU General Public License, the authors give you unlimited permission to link or embed compiled bootloader and related files into combinations with other programs”. A frozen application built with it is therefore not forced open by the bootloader itself. The spec, version-info file and icon under `packaging/` are ours. |
| pyinstaller-hooks-contrib 2026.8, altgraph 0.17.5 (MIT), pefile 2024.8.26 (MIT), pywin32-ctypes 0.2.3 | as installed | see metadata | PyInstaller's own dependencies. `pyinstaller-hooks-contrib` ships a per-hook notice file (`licenses/LICENSE`, 27,666 bytes) rather than one standard SPDX text, so read that file if you ever re-vendor it. |

## FFmpeg corresponding source offer (superseded)

This section applied to the **Gyan.dev GPL static build** shipped in the initial 1.0.0 release candidate (`dist_release_candidate_1.0.0_fix1/`). That build has been replaced by the BtbN LGPL shared build described in the [FFmpeg](#ffmpeg) section above. The LGPL shared build does not require a written offer under §6 because it is dynamically linked and carries no GPL-requiring libraries; its corresponding source material is conveyed via the companion archive described below.

The original offer text is preserved here for historical accuracy:

`ffmpeg.exe` and `ffprobe.exe` in the full release bundle are GPL-3 object code (their own banner
carries `--enable-gpl --enable-version3 --enable-static`). We did not build them and cannot invent
their source, so we convey them the way GPL-3 §6b allows:

> **Written offer, valid for at least three years from the date you received this bundle.**
> Send a request to **sorangecc@gmail.com** (subject: “FFmpeg source”) and we will give you, at no
> more than the reasonable cost of physically performing source distribution, a complete
> machine-readable copy of the corresponding source of that build — either directly or by
> retrieving it from the published locations named below and handing it to you on the same terms.
> This offer is made to anyone who receives this bundle, and it accompanies every copy.

The identity the offer covered, stated exactly:

| Item | Value |
|---|---|
| Binaries | `ffmpeg.exe` 105,423,872 B sha256 `3256173f3f8bffd7df12227c68adf68025edb1832273a9530688a7bb1ed8edec`; `ffprobe.exe` 105,221,120 B sha256 `f0d36ecbbdd3bcfac3efa078c96c7271c2e68b3810595552ac3b7f17e9a65c52` |
| Build | `ffmpeg version 9.0.2-essentials_build-www.gyan.dev`, built 2026-09-19, 64-bit, static |
| Upstream FFmpeg source the distributor names for that release build | `https://github.com/FFmpeg/FFmpeg/commit/946fcce07b` |
| Upstream package and its published checksum | `ffmpeg-9.0.2-essentials_build.7z`, sha256 `4705843ccaaf54257c16ad90f3e952ece33c17df964ecf7bfdbb0f49c7171077` |
| External libraries statically included (essentials variant, as listed by the distributor) | avisynth+, cairo, libaom, libass, libfreetype, libfribidi, libharfbuzz, libgme, libgsm, libmp3lame, libopencore-amrnb, libopencore-amrwb, libopenjpeg, libopenmpt, libopus, librubberband, libspeex, libsrt, libssh, libtheora, libvidstab, libvmaf, libvo-amrwbenc, libvorbis, libvpx, libwebp, libx264, libx265, libxvid, libzimg, libzmq, mediafoundation, openal, sdl2 |

**Honest limit.** The offer above was the compliant route we chose; it is not a claim that a
ready-packed source archive sits inside this bundle.

One phrase in earlier drafts of this paragraph has been corrected, and the reason is evidence rather
than taste. It used to read that the exact per-library versions were “recoverable from that named
FFmpeg commit, the distributor's own checksum and the `-version` banner of the shipped binary”. On
2026-10-09 we tested that claim against both binaries: a static build carries no library version
table, and a full search of the image produced an identifiable version or baked-in source path for
only four of the linked libraries (libvpx, libzmq, fribidi, gnutls), plus recorded encoder-startup
version lines for libaom and x265. For the rest, nothing recoverable exists in the files we ship.
The offer itself is unchanged, not narrowed and not withdrawn — it still commits us to hand over,
on request, the complete corresponding source of that named build to the extent it can be obtained.
What has changed is that the limit is now stated where it actually sits, and the material we could
assemble is published as [the companion archive below](#ffmpeg-companion-source-archive) instead of
being described as a future reconstruction. The two other lawful routes remain: run from source and
take FFmpeg from `PATH` (nothing is conveyed by us at all), or ship an LGPL shared build instead of
a static GPL one.

## FFmpeg companion source archive

Assembled 2026-10-09 from two builds: the initial Gyan.dev GPL static build and the replacement BtbN LGPL shared build. It is **not** committed to this repository: a multi-megabyte source archive does not belong in the application's Git history, and the FFmpeg binaries it describes are not in Git either.

### Current (LGPL shared build)

| Item | Value |
|---|---|
| File name | `OrangeBliveClip-FFmpeg-LGPL-Shared-Source.zip` |
| Where it ships | As an attachment on the same GitHub Release that carries the Windows bundle, alongside the binary archive — not inside `OrangeBliveClip/`. **No release has been created yet, so no URL is claimed here**; until publication the attachment name above is its whole identity. |
| Size | ~17 MB (compressed) |
| Applies to | `ffmpeg.exe` (540,160 B, sha256 `3331a285…`) and `ffprobe.exe` (229,888 B, sha256 `4384bd56…`) in `dist_release_candidate_1.0.0_fix2/`, plus seven DLLs (`avcodec-63.dll`, `avdevice-63.dll`, `avfilter-12.dll`, `avformat-63.dll`, `avutil-61.dll`, `swresample-7.dll`, `swscale-10.dll`). Those files were read, not touched: they were re-hashed before and after the archive was assembled and are unchanged. |
| Contents | `ffmpeg-27b46f0fbc.tar.gz` — the upstream FFmpeg repository at commit `27b46f0fbcf8d4ef8ba68f7bdc67f14f246de07a` (sha256 `994cd9…`). `ffmpeg-builds-9acad4a9ef1583096af7836cc1e9c8cbcb4d3950.tar.gz` — the BtbN recipe tree at commit `9acad4a9ef1583096af7836cc1e9c8cbcb4d3950` (sha256 `27dca8…`). `DEPENDENCY-COMMITS.tsv` — 59 enabled flags mapped to their pinned upstream repo+revision. Licence texts: `COPYING.LGPLv3`, `COPYING.GPLv3`, `LICENSE.md` from FFmpeg; `licenses/LICENSE.txt` from the BtbN package. `README-FIRST.md`, `SOURCE-MANIFEST.md`, `BUILD-NOTES.md`, `VERIFICATION-POLICY.md`, `CHECKSUMS.txt`. |
| Scope, stated plainly | Every third-party dependency enabled in this build is pinned by the distributor's published recipe (`scripts.d/*.sh`) to an exact upstream commit or svn revision. That closes the gap we previously reported for the Gyan GPL static build, where only 4 of ~40 library versions were recoverable from the binary itself. The four unmapped flags (`pthreads`, `schannel`, `shared`, `version3`) are configure/toolchain/OS-level options with no third-party source to convey. |

### Previous (GPL static build, superseded)

| Item | Value |
|---|---|
| File name | `OrangeBliveClip-FFmpeg-Corresponding-Source.zip` |
| Where it ships | As an attachment on the same GitHub Release that carries the Windows bundle, alongside the binary archive — not inside `OrangeBliveClip/`. **No release has been created yet, so no URL is claimed here**; until publication the attachment name above is its whole identity. |
| Size | 28,699,259 bytes |
| SHA-256 | `5448a0745186d88260c91d487f6ac2cb66c6fcbc8695d329c26ca23ea7644c31` |
| Applies to | `ffmpeg.exe` (105,423,872 B, sha256 `3256173f3f8bffd7df12227c68adf68025edb1832273a9530688a7bb1ed8edec`) and `ffprobe.exe` (105,221,120 B, sha256 `f0d36ecbbdd3bcfac3efa078c96c7271c2e68b3810595552ac3b7f17e9a65c52`) in the initial 1.0.0 bundle (`dist_release_candidate_1.0.0_fix1/`), i.e. `ffmpeg version 9.0.2-essentials_build-www.gyan.dev`. Those two files were read, not touched: they were re-hashed before and after the archive was assembled and are unchanged. |
| Contents | `ffmpeg-source/` — the official `ffmpeg-9.0.2.tar.xz`, its PGP signature `.asc`, and the FFmpeg release key used to verify it. `external-library-source/` — upstream release archives for libvpx 1.17.0-57-gd2413e2ca, libzmq 4.3.5, fribidi 1.0.16, gnutls 3.8.13. `licenses/` — FFmpeg's four GPL/LGPL texts plus its `LICENSE.md`, and the licence/copyright files of each library included. `SOURCE-MANIFEST.md`, `BUILD-NOTES.md`, `VERIFICATION-POLICY.md`, `README-FIRST.md`, `CHECKSUMS.txt`. |
| Scope, stated plainly | **Not** a certified complete corresponding source. It cannot contain gyan.dev's MSYS2 build recipe or patch set, which they do not publish (their 9.0.2 release has six assets, all binary), and it carries no source for a library whose version we could not confirm rather than guess one. `SOURCE-MANIFEST.md` sorts every one of the 53 enabling flags in the banner into: version confirmed and source included / version confirmed but source not included (libaom, x265) / version not confirmable / platform interfaces and configuration-only flags. |

The archive reduces the work a recipient would otherwise repeat, and documents how far it reaches. It
does not discharge the whole of GPL-3 §6 by itself, and nothing here should be read as a claim that
every source obligation for the bundle is settled: the written offer above stays operative for
everything the archive does not cover.

**Important:** `OrangeBliveClip-FFmpeg-Corresponding-Source.zip` was prepared for the superseded GPL static binaries and must **not** be read as the corresponding source for the new LGPL shared binaries in `dist_release_candidate_1.0.0_fix2/`. Use `OrangeBliveClip-FFmpeg-LGPL-Shared-Source.zip` for the current build.

## Review before distributing

Re-checked on 2026-10-09 against the staged bundle
(`dist_release_candidate_1.0.0_fix1/OrangeBliveClip`, 38,890 files) rather than against memory.

1. **Bundling FFmpeg.** Settled by [the §6b written offer](#ffmpeg-corresponding-source-offer),
   which now travels with the bundle inside this file, and partially pre-packed as
   [the companion source archive](#ffmpeg-companion-source-archive) attached to the release.
   Residual risk is practical, not legal: the offer still has to be honoured if anyone takes it up,
   because the distributor's build recipe is outside anything we can convey and only four linked
   libraries let us read their version out of the shipped binary.
2. **Bundling the PyTorch runtime.** Audited by file, not by assumption: of the 46 distributions in
   `asr-runtime/Lib/site-packages/`, 45 ship their licence text with the wheel metadata (40 in a
   `*.dist-info/licenses/` directory, 5 as a `LICENSE` inside `*.dist-info/`), and `torch` itself
   carries its composite `LICENSE` (540,626 B) plus `NOTICE` (24,088 B) in
   `torch-2.9.1+cu128.dist-info/`, which is copied into the bundle. The single gap was **`tokenizers` 0.23.2**: its wheel declares
   `Classifier: License :: OSI Approved :: Apache Software License` and links the upstream
   `LICENSE`, but ships no licence text at all. That text is now in the bundle at
   `asr-runtime/LICENSE-Apache-2.0.txt` (the canonical Apache-2.0 document, sha256
   `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`, byte-identical to
   `https://www.apache.org/licenses/LICENSE-2.0.txt`). What this file still does **not** claim is
   that every one of the components enumerated inside torch's composite notice has been checked
   clause by clause; that would mean re-auditing a 4.6 GB tree, and it is a task for whoever
   redistributes the runtime a second time.
3. **Qwen3-ASR weight terms.** Resolved as far as the evidence goes: the bundled checkpoint hashes
   to the same `model.safetensors` and `tokenizer.json` as upstream revision
   `bcd2b5b7f32b480ab5790554cfa8347f246a14f3` of `Qwen/Qwen3-ASR-1.7B-hf`, whose card declares
   `license: apache-2.0`, and an Apache-2.0 copy now sits beside the weights. Still open and stated
   plainly elsewhere in this file: the model card is a metadata field, upstream may attach further
   policies, and no text in this repository asserts that the whole stack is free for unrestricted
   commercial use.

4. **Qt trademark.** PySide6 is Qt for Python; Qt is a registered trademark of Qt Company Ltd.
   Product naming and artwork must not imply endorsement. Not a licence conflict; recorded for
   completeness.
