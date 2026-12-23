"""Messages kept in memory, handed out as copies."""
from __future__ import annotations

from typing import Any

import numpy as np


class FreshCopies:
    """The kept messages of one channel, each handed out as a fresh copy.

    A chain reads the same message several times (a window, a second pass, the
    live source at every reference message): a step that edits its array in
    place would otherwise be applied to it once per read, where extracted data
    are loaded anew. Copies are made when read, so a message nobody reads costs
    nothing, and are writable even when the message itself is a read-only view.
    """

    def __init__(self, items: list[Any]) -> None:
        self._items = items

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, i: int) -> Any:
        v = self._items[i]
        return v.copy() if isinstance(v, np.ndarray) else v
