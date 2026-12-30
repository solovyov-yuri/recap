"""Recap desktop catalog. Import has no side effects.

Use one Library per thread and an isolated profile until desktop cutover::

    with Library(profile) as catalog:
        report = catalog.import_history()  # only when JSON writers are stopped
        page = catalog.search(filters=Filters(statuses=("success",)))
        for card in page.items:
            item = catalog.get_item(card.id)

The catalog never opens referenced files. The caller must authorize input paths
and allocate fresh summary outputs BEFORE running the pipeline. A path conflict
at registration cannot undo an overwrite. Raw provider errors stay out of SQLite.
"""

from .history import HistoryError, ImportReport
from .models import Card, ConflictError, Cursor, Filters, Item, Page, Run
from .repository import Library
from .schema import SchemaError

__all__ = [
    "Card",
    "ConflictError",
    "Cursor",
    "Filters",
    "HistoryError",
    "ImportReport",
    "Item",
    "Library",
    "Page",
    "Run",
    "SchemaError",
]
