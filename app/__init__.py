"""Orange BliveClip - Bilibili live recording and highlight clipping.

The desktop application records a live stream, collects its danmaku, analyses the
result into highlight candidates, and exports reviewed windows as clips, subtitles or a
Premiere timeline. ``app.cli.main`` exposes the same pipeline without a window.

Milestones M1-M6 name the analysis stages in the code and in docs/; they are internal
identifiers, not product features.
"""

#: The single source of truth for the version. pyproject.toml reads it
#: (``[tool.setuptools.dynamic] version``) and the packaging spec formats it into the
#: Windows file properties, so nothing else carries a copy.
__version__ = "1.0.0"
