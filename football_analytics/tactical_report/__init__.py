"""Generate evidence-grounded tactical reports from match-phase summaries."""

from .report import build_report, render_markdown
from .schema import ReportInput

__all__ = ["ReportInput", "build_report", "render_markdown"]
