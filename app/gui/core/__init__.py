"""Qt-free application layer for the desktop GUI.

Nothing here imports PySide6. Widgets stay thin: they render these models and
call these controllers, and every decision that could be made in the CLI is
made here so both clients share one behaviour.
"""
