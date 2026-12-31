from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class AbstractIndex(ABC):
    """Common contract for indexes that can provide ranked search results."""

    # Whether search_filtered() is fast for a long list of PDFs, e.g. a big website's.
    fast_long_filters = False

    @abstractmethod
    def search(self, query: Any, k: int):
        """Return ranked results for a query."""

    @abstractmethod
    def total_entries(self) -> int:
        """Return the number of searchable entries."""


def pages_in(allowed_names, rows, row_digests, digests) -> np.ndarray:
    """Which of the pages in rows belong to the PDFs in allowed_names. A page's PDF is
    row_digests[row], an index into digests."""
    pdfs, row_pdfs = np.unique(row_digests[rows], return_inverse=True)
    names = digests[pdfs].tolist()
    return np.array([name.decode() in allowed_names for name in names], bool)[row_pdfs]
