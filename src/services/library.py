# Library service managing saved papers and SQLite-backed analysis selections (max 20).

from __future__ import annotations

from typing import Optional, Sequence

from src.core.config import Settings
from src.core.db import Database
from src.core.models import Paper
from src.services.search import SearchResult, search_all

MAX_SELECTED_PAPERS = 20
DEFAULT_SECTION = "default"


class SelectionLimitError(ValueError):
    """Raised when selecting a paper would exceed the maximum allowed count."""


class LibraryService:
    """Provides CRUD and selection operations over saved papers in SQLite."""

    def __init__(self, db: Database, *, max_selected: int = MAX_SELECTED_PAPERS) -> None:
        self.db = db
        self.max_selected = max(1, int(max_selected))

    def search_online(
        self,
        query: str,
        limit: int = 10,
        *,
        settings: Optional[Settings] = None,
    ) -> SearchResult:
        """Run multi-source academic search using the shared database cache."""
        return search_all(query, limit=limit, settings=settings, db=self.db)

    def add_paper(self, paper: Paper) -> None:
        """Save or update a paper in the library."""
        self.db.save_paper(paper)

    def get_paper(self, paper_id: str) -> Optional[Paper]:
        """Fetch a single saved paper by ID."""
        return self.db.get_paper(paper_id)

    def list_papers(self) -> list[Paper]:
        """Return all saved papers in the library."""
        return self.db.list_papers()

    def saved_paper_ids(self) -> set[str]:
        """Return the set of IDs for all saved papers."""
        return {paper.id for paper in self.db.list_papers()}

    def remove_paper(self, paper_id: str) -> None:
        """Remove a paper and cascade-delete its dependent records and selections."""
        self.db.delete_paper(paper_id)

    def get_selected_ids(self, section: str = DEFAULT_SECTION) -> list[str]:
        """Return selected paper IDs persisted in SQLite for the given section."""
        return self.db.get_selected_paper_ids(section=section)

    def get_selected_papers(self, section: str = DEFAULT_SECTION) -> list[Paper]:
        """Return selected Paper models persisted in SQLite for the given section."""
        return self.db.get_selected_papers(section=section)

    def select_paper(self, paper_id: str, section: str = DEFAULT_SECTION) -> None:
        """Select a saved paper for analysis, enforcing the maximum selection cap."""
        if self.db.get_paper(paper_id) is None:
            raise ValueError(f"Paper '{paper_id}' is not in the library.")
        current = self.db.get_selected_paper_ids(section=section)
        if paper_id in current:
            return
        if len(current) >= self.max_selected:
            raise SelectionLimitError(
                f"You can select at most {self.max_selected} papers for analysis. "
                "Unselect another paper first."
            )
        self.db.select_paper(paper_id, section=section)

    def unselect_paper(self, paper_id: str, section: str = DEFAULT_SECTION) -> None:
        """Remove a paper from the active analysis selection."""
        self.db.unselect_paper(paper_id, section=section)

    def toggle_selection(
        self,
        paper_id: str,
        selected: bool,
        section: str = DEFAULT_SECTION,
    ) -> None:
        """Set a paper's selection state in SQLite."""
        if selected:
            self.select_paper(paper_id, section=section)
        else:
            self.unselect_paper(paper_id, section=section)

    def set_selection(
        self,
        paper_ids: Sequence[str],
        section: str = DEFAULT_SECTION,
    ) -> None:
        """Replace the selected papers for a section while enforcing the maximum cap."""
        unique_ids = list(dict.fromkeys(paper_ids))
        if len(unique_ids) > self.max_selected:
            raise SelectionLimitError(
                f"You can select at most {self.max_selected} papers for analysis."
            )
        saved_ids = self.saved_paper_ids()
        missing = [pid for pid in unique_ids if pid not in saved_ids]
        if missing:
            raise ValueError(f"Cannot select unsaved paper(s): {', '.join(missing)}")
        self.db.set_selected_papers(unique_ids, section=section)
