"""Lightweight i18n layer for the GUI.

Provides a simple ``tr(key)`` function that looks up translations from JSON
resource files.  The current language is stored in and read from the session
settings, so it survives restarts.

Usage::

    from app.i18n import tr

    QPushButton(tr("start_recording"))
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

#: Directory that holds zh_CN.json, en_US.json, …
_LANG_DIR = Path(__file__).parent

#: Fallback language when a key is missing from the active one.
_FALLBACK = "en_US"

#: Default UI language (zh-CN).
_DEFAULT = "zh_CN"

_cache: Dict[str, Dict[str, str]] = {}
_active_lang: Optional[str] = None


def _load_lang(code: str) -> Dict[str, str]:
    """Load *code*.json from disk (cached)."""
    if code not in _cache:
        path = _LANG_DIR / f"{code}.json"
        if not path.exists():
            logger.warning("i18n: no resource file for %s", code)
            _cache[code] = {}
            return _cache[code]
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                logger.error("i18n: %s.json must contain a JSON object", code)
                _cache[code] = {}
                return _cache[code]
            _cache[code] = {k: str(v) for k, v in data.items()}
        except (json.JSONDecodeError, OSError) as exc:
            logger.error("i18n: failed to load %s: %s", code, exc)
            _cache[code] = {}
    return _cache[code]


def set_language(code: str) -> None:
    """Switch the active UI language.

    Parameters
    ----------
    code:
        Language code such as ``"zh_CN"`` or ``"en_US"``.  The value is persisted
        into the session settings by :func:`save_language`.
    """
    global _active_lang
    _active_lang = code
    # Warm the cache so the first tr() call is fast.
    _load_lang(code)
    _load_lang(_FALLBACK)


def get_language() -> str:
    """Return the currently active language code."""
    return _active_lang or _DEFAULT


def tr(key: str, **kwargs: Any) -> str:
    """Look up *key* in the active language, falling back to English.

    If the key is still missing, return the key itself wrapped in ``«…»`` so
    the developer can spot untranslated strings immediately.

    Supports simple ``{name}`` interpolation via *kwargs*.
    """
    lang = get_language()
    table = _load_lang(lang)
    text = table.get(key)

    # Fallback
    if text is None and lang != _FALLBACK:
        fallback_table = _load_lang(_FALLBACK)
        text = fallback_table.get(key)

    # Still missing → show marker
    if text is None:
        return f"«{key}»"

    # Interpolation
    if kwargs:
        try:
            text = text.format(**kwargs)
        except KeyError:
            pass  # ignore broken placeholders

    return text


def save_language(settings: Any, code: str) -> None:
    """Persist the chosen language into the session settings store."""
    try:
        settings.set("general", "ui_language", code)
    except Exception as exc:  # pragma: no cover -- defensive
        logger.warning("i18n: could not save language: %s", exc)


def load_language_from_settings(settings: Any) -> str:
    """Read the saved language from settings; fall back to zh_CN."""
    try:
        code = settings.get("general", "ui_language")
    except Exception:
        code = None
    if code and isinstance(code, str):
        set_language(code)
        return code
    set_language(_DEFAULT)
    return _DEFAULT
