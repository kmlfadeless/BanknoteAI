"""Tools: local code only, safe to trace and to give to the LLM (no catalog data goes in or out).

* `find_country`: the local country finder (app/agent/countries.py), used by the graph before any LLM reading.
The agents' typed tools (registry, permissions, switches, plugins) are in app/tools; these two are the graph's own
program-logic helpers.

* `find_pictures`: Wikimedia Commons file search (app/agent/pictures.py) for queries built from our own data;
  returns free-licence pictures (link, author, licence). Runs in the graph parallel to the Numista request.

Catalog (Numista) data never goes through a tool: tool calls are traced and tool results are sent to the LLM.
"""

from __future__ import annotations

from langchain.tools import tool
from langchain_core.tools import BaseTool

from app.agent import countries, pictures
from app.agent.pictures import PictureSource


@tool
def find_country(text: str, year_from: int | None = None, year_to: int | None = None) -> dict:
    """Countries and regions named in the text (keywords like "Soviet", "USSR", "Russian"), plus predecessors or
    successors that existed in the given years."""
    found = countries.find_places(text, year_from, year_to)
    return {"countries": found.countries, "related_countries": found.related, "regions": found.regions}


def make_tools(picture_source: PictureSource | None = None) -> dict[str, BaseTool]:
    """picture_source: Wikimedia Commons (app/agent/pictures.py); None: no pictures are searched (tests, demo)."""

    @tool
    def find_pictures(queries: list[str], prefixes: list[str] | None = None) -> list[dict]:
        """Free-licence pictures from Wikimedia Commons for short search phrases ("Ukraine banknote 1995") and
        file-name beginnings ("10UAH", "10-Hryvnia"): file name, picture link, file page, author, licence."""
        if picture_source is None:
            return []
        found = pictures.search_all(picture_source, queries)
        by_prefix = getattr(picture_source, "by_prefix", None)
        if by_prefix is not None:
            seen = {p.image for p in found}
            for prefix in prefixes or []:
                found += [p for p in by_prefix(prefix) if p.image not in seen and not seen.add(p.image)]
        return [p.model_dump() for p in found]

    return {t.name: t for t in (find_country, find_pictures)}

