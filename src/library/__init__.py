"""Recap desktop catalog. Import has no side effects.

Use one Library per thread and an isolated profile until desktop cutover::

    with Library(profile) as catalog:
        report = catalog.import_history()  # only when JSON writers are stopped
        page = catalog.search(filters=Filters(statuses=("success",)))
        for card in page.items:
            item = catalog.get_item(card.id)

Only index_pending() reads registered TXT files, after set_content_search(True).
Call reindex(item_id) after external edits. The caller must authorize input paths
and allocate fresh summary outputs BEFORE running the pipeline. A path conflict
at registration cannot undo an overwrite. Raw provider errors stay out of SQLite.
"""

from .history import HistoryError, ImportReport
from .models import Card, ConflictError, Cursor, Filters, IndexStatus, Item, Page, Run, SnippetPart
from .repository import Library
from .schema import SchemaError

__all__ = [
    "Card",
    "ConflictError",
    "Cursor",
    "Filters",
    "HistoryError",
    "ImportReport",
    "IndexStatus",
    "Item",
    "Library",
    "Page",
    "Run",
    "SchemaError",
    "SnippetPart",
]
