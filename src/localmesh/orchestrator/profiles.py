"""Pre-configured Work Profiles (General, Data Analyst, Developer, Writer)."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel

from localmesh.registry.catalog import SpecialistRole


class WorkProfile(BaseModel):
    id: str
    label: str
    icon: str
    description: str
    preferred_roles: Optional[list[SpecialistRole]] = None
    guidance: str = ""


WORK_PROFILES: dict[str, WorkProfile] = {
    "general": WorkProfile(
        id="general",
        label="Assistant",
        icon="✨",
        description="Flexible automatic routing for any request.",
        preferred_roles=None,
        guidance="",
    ),
    "analyst": WorkProfile(
        id="analyst",
        label="Data Analyst",
        icon="📊",
        description="Accurate analysis of CSV/Excel/PDF files, real statistics, and Python matplotlib charts.",
        preferred_roles=[SpecialistRole.CODER, SpecialistRole.WRITER],
        guidance=(
            "Data Analyst Profile: always use exact figures from attached files and present rankings, comparisons, "
            "and statistics in clean Markdown tables (| Column | Value |). "
            "If the user requests a chart, generate Python code with matplotlib (save to 'chart.png' using plt.savefig('chart.png', dpi=140, bbox_inches='tight'))."
        ),
    ),
    "developer": WorkProfile(
        id="developer",
        label="Developer",
        icon="⚡",
        description="Focused on clean code, interactive HTML mini-apps, and debugging.",
        preferred_roles=[SpecialistRole.CODER, SpecialistRole.WRITER],
        guidance="Developer Profile: produce complete, runnable, well-structured code without placeholders.",
    ),
    "writer": WorkProfile(
        id="writer",
        label="Writer",
        icon="✍️",
        description="Clear writing, document synthesis, and share-ready reports.",
        preferred_roles=[SpecialistRole.WRITER],
        guidance="Writer Profile: write clearly, concisely, and naturally with structured headings, lists, and Markdown tables in the user's language.",
    ),
}


def get_work_profile(profile_id: Optional[str]) -> WorkProfile:
    if not profile_id:
        return WORK_PROFILES["general"]
    return WORK_PROFILES.get(profile_id.lower(), WORK_PROFILES["general"])
