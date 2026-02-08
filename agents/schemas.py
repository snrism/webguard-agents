"""Agent Input/Output Schemas — Pydantic models for validation."""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# TextAgent
# ---------------------------------------------------------------------------

class TextAgentInput(BaseModel):
    """Input schema for TextAgent."""
    text: str
    url: str = "unknown"


class TextAgentOutput(BaseModel):
    """Output schema for TextAgent."""
    is_safe: bool
    findings: List[str] = Field(default_factory=list)
    recommendation: str = ""
    text_length: int = 0
    source_url: str = "unknown"
    nlp_error: Optional[str] = None


# ---------------------------------------------------------------------------
# ImageAgent
# ---------------------------------------------------------------------------

class DownloadStats(BaseModel):
    """Image download statistics."""
    requested: int = 0
    downloaded: int = 0
    skipped: int = 0
    errors: int = 0
    skipped_urls: List[str] = Field(default_factory=list)
    error_urls: List[str] = Field(default_factory=list)


class ImageAgentInput(BaseModel):
    """Input schema for ImageAgent."""
    image_urls: List[str] = Field(default_factory=list)
    url: str = "unknown"


class ImageAgentOutput(BaseModel):
    """Output schema for ImageAgent."""
    is_safe: bool
    findings: List[str] = Field(default_factory=list)
    weapon_labels: List[str] = Field(default_factory=list)
    recommendation: str = ""
    images_analyzed: int = 0
    images_requested: int = 0
    download_stats: Optional[DownloadStats] = None
    source_url: str = "unknown"


# ---------------------------------------------------------------------------
# ReasonerAgent
# ---------------------------------------------------------------------------

class ReasonerAgentInput(BaseModel):
    """Input schema for ReasonerAgent."""
    agent_results: Dict = Field(default_factory=dict)
    url: str = "unknown"
    content_sample: str = ""


class ReasonerAgentOutput(BaseModel):
    """Output schema for ReasonerAgent."""
    is_safe_for_children: bool = False
    risk_level: str = "unknown"
    findings_summary: Dict = Field(default_factory=dict)
    recommendation: str = ""
    reasoning: str = ""
    content_summary: str = ""
    specific_concerns: List[str] = Field(default_factory=list)
    age_appropriateness: str = ""
    source_url: str = "unknown"
    gemini_model: str = ""


# ---------------------------------------------------------------------------
# OrchestratorAgent
# ---------------------------------------------------------------------------

class OrchestratorInput(BaseModel):
    """Input schema for OrchestratorAgent."""
    url: str
    analyze_text: bool = True
    analyze_images: bool = True
