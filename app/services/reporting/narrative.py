import json
import logging
from dataclasses import dataclass
from typing import List, Optional

from app.core.config import settings
from app.services.analysis.root_cause import RootCauseResult

logger = logging.getLogger(__name__)


@dataclass
class NarrativeReport:
    executive_summary: str         # 2-3 sentence boardroom-ready summary
    what_happened: str             # What the anomaly looks like
    why_it_happened: str           # Root cause explanation
    who_is_affected: str           # Segment breakdown in plain English
    recommended_actions: List[str] # Prioritised action list
    business_impact: str           # Estimated impact narrative
    urgency_level: str             # "Monitor" | "Investigate" | "Act Now"
    confidence_summary: str        # How confident we are in this analysis
    raw_prompt_tokens: int = 0
    raw_completion_tokens: int = 0


class NarrativeGenerator:
    """
    Generates AI-powered plain-English reports for anomaly alerts.

    Falls back to a template-based report if the LLM is unavailable
    or the API key is not configured — ensuring reliability.
    """

    def __init__(self):
        self.api_key = settings.OPENAI_API_KEY
        self.model = settings.NARRATIVE_MODEL
        self.use_llm = bool(self.api_key)

    async def generate(
        self,
        kpi_name: str,
        kpi_unit: str,
        observed_value: float,
        expected_value: float,
        deviation_pct: float,
        direction: str,
        detection_period: str,
        root_causes: List[RootCauseResult],
        what_if_summary: Optional[str] = None,
    ) -> NarrativeReport:
        """Generate a narrative report for an anomaly."""
        if self.use_llm:
            try:
                return await self._llm_generate(
                    kpi_name, kpi_unit, observed_value, expected_value,
                    deviation_pct, direction, detection_period,
                    root_causes, what_if_summary
                )
            except Exception as e:
                logger.warning(f"LLM generation failed ({e}). Falling back to template.")

        return self._template_generate(
            kpi_name, kpi_unit, observed_value, expected_value,
            deviation_pct, direction, detection_period, root_causes
        )

    # ─────────────────────────────────────────
    # LLM Path (OpenAI)
    # ─────────────────────────────────────────

    async def _llm_generate(
        self, kpi_name, kpi_unit, observed, expected,
        dev_pct, direction, period, root_causes, what_if_summary
    ) -> NarrativeReport:
        import openai

        client = openai.AsyncOpenAI(api_key=self.api_key)

        rc_text = "\n".join([
            f"  {i+1}. [{rc.dimension}={rc.dimension_value}] "
            f"contributed {rc.contribution_pct:.1f}% of deviation "
            f"(confidence: {rc.confidence_score:.0%}, "
            f"segment drop: {rc.segment_deviation_pct:.1f}%)"
            for i, rc in enumerate(root_causes[:5])
        ])

        prompt = f"""
You are a senior business analytics consultant. A KPI anomaly has been detected.
Write a concise, actionable report for business stakeholders.

ANOMALY DATA:
- KPI: {kpi_name} ({kpi_unit})
- Period: {period}
- Observed: {observed:,.2f} | Expected: {expected:,.2f}
- Deviation: {dev_pct:+.1f}% ({direction})

TOP ROOT CAUSES (ranked by contribution):
{rc_text}

{f"SIMULATION INSIGHT: {what_if_summary}" if what_if_summary else ""}

Return a JSON object with exactly these keys:
{{
  "executive_summary": "2-3 sentences for C-suite",
  "what_happened": "What the data shows",
  "why_it_happened": "Root cause explanation in business language",
  "who_is_affected": "Which customers/segments are impacted",
  "recommended_actions": ["action 1", "action 2", "action 3"],
  "business_impact": "Estimated business impact narrative",
  "urgency_level": "Monitor|Investigate|Act Now",
  "confidence_summary": "How reliable this analysis is"
}}

Be specific. Use numbers. Avoid jargon. Write as if briefing a VP of Revenue.
""".strip()

        response = await client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            response_format={"type": "json_object"},
        )

        data = json.loads(response.choices[0].message.content)

        return NarrativeReport(
            executive_summary=data.get("executive_summary", ""),
            what_happened=data.get("what_happened", ""),
            why_it_happened=data.get("why_it_happened", ""),
            who_is_affected=data.get("who_is_affected", ""),
            recommended_actions=data.get("recommended_actions", []),
            business_impact=data.get("business_impact", ""),
            urgency_level=data.get("urgency_level", "Investigate"),
            confidence_summary=data.get("confidence_summary", ""),
            raw_prompt_tokens=response.usage.prompt_tokens,
            raw_completion_tokens=response.usage.completion_tokens,
        )

    # ─────────────────────────────────────────
    # Template Fallback (no LLM required)
    # ─────────────────────────────────────────

    def _template_generate(
        self, kpi_name, kpi_unit, observed, expected,
        dev_pct, direction, period, root_causes
    ) -> NarrativeReport:
        """Rule-based report when LLM is unavailable."""
        top_cause = root_causes[0] if root_causes else None
        direction_word = "declined" if direction == "down" else "increased"
        urgency = "Act Now" if abs(dev_pct) > 20 else ("Investigate" if abs(dev_pct) > 10 else "Monitor")

        executive_summary = (
            f"{kpi_name} has {direction_word} by {abs(dev_pct):.1f}% "
            f"({observed:,.0f} vs expected {expected:,.0f} {kpi_unit}) during {period}. "
            f"{'Root cause analysis points to ' + top_cause.dimension + ' (' + top_cause.dimension_value + ').' if top_cause else 'Root cause investigation is ongoing.'} "
            f"Immediate attention recommended."
        )

        who_affected = (
            "\n".join([
                f"• {rc.dimension_value} ({rc.dimension}): "
                f"{rc.contribution_pct:.1f}% contribution, "
                f"{rc.segment_deviation_pct:+.1f}% segment change"
                for rc in root_causes[:3]
            ])
            if root_causes
            else "Segment-level data not yet available."
        )

        actions = [
            f"Investigate {top_cause.dimension} = {top_cause.dimension_value} segment immediately." if top_cause else "Run detailed segment analysis.",
            "Check for data pipeline issues or missing records in the affected period.",
            "Compare with last week's same-day data for seasonality effects.",
            "Notify the relevant product/growth team with this alert.",
        ]

        return NarrativeReport(
            executive_summary=executive_summary,
            what_happened=f"{kpi_name} {direction_word} from {expected:,.2f} to {observed:,.2f} {kpi_unit} ({dev_pct:+.1f}%) during {period}.",
            why_it_happened=f"Statistical analysis identified {len(root_causes)} contributing factor(s). Top cause: {top_cause.explanation if top_cause else 'Under analysis.'}",
            who_is_affected=who_affected,
            recommended_actions=actions,
            business_impact=f"Estimated deviation of {abs(observed - expected):,.2f} {kpi_unit} from baseline. Impact severity: {urgency.lower()}.",
            urgency_level=urgency,
            confidence_summary=f"Analysis based on {len(root_causes)} confirmed root causes. Confidence ranges from {min(r.confidence_score for r in root_causes):.0%}–{max(r.confidence_score for r in root_causes):.0%}." if root_causes else "Confidence assessment pending.",
        )