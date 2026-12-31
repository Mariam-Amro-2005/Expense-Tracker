"""Agent 3: LLM-as-a-Judge Auditor + Deterministic Guardrails."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.agents.llm_client import GeminiClient
from src.schemas.agent_schemas import (
    ExtractedExpenseItem,
    ExtractionResult,
    ItemAudit,
    JudgeAssessment,
    JudgeVerdict,
)

JUDGE_SYSTEM_PROMPT = """
You are the Auditor / LLM-as-a-Judge Agent for Tareeq Field Services' finance team.
Finance reimburses technicians directly from these numbers, so accuracy and honesty matter more than speed.

Compare the raw technician input (text and/or receipt image) against the Extractor's proposed `ExtractionResult`:
1. Did the Extractor GUESS or hallucinate any amount not clearly visible in the text or image? If yes, set `guessed_amount_risk = True` and `verdict = 'flag_for_review'`.
2. Did the Extractor miss any expense in a multi-expense message or on the receipt? If yes, set `missed_items_detected = True` and `overall_verdict = 're_extract'` with `feedback_for_extractor`.
3. Is any receipt total blurry, cropped, handwritten illegibly, or ambiguous between subtotal/total/tip? Flag that item with `verdict = 'flag_for_review'` and provide a specific `clarifying_question` for the technician.
4. Did the Extractor ignore a visible date on the receipt or in the text (`expense_date` is null even though a date is clearly shown)? If yes, set `overall_verdict = 're_extract'` with `feedback_for_extractor` instructing it to extract that exact `YYYY-MM-DD` date.
5. Only assign `verdict = 'approve'` when the amount, currency, date (if present), and description are directly supported by clear evidence in the input.
6. Return one `ItemAudit` per item index in `ExtractionResult.items`.
""".strip()


@dataclass(frozen=True)
class GuardrailDecision:
    approved: bool
    confidence: float
    reason: Optional[str] = None
    clarifying_question: Optional[str] = None


class JudgeAgent:
    """Audits extracted expenses and enforces deterministic anti-guessing guardrails."""

    def __init__(
        self,
        llm_client: GeminiClient,
        model: str,
        confidence_threshold: float = 0.80,
    ) -> None:
        self.llm_client = llm_client
        self.model = model
        self.confidence_threshold = confidence_threshold

    def audit(
        self,
        *,
        user_text: str,
        extraction: ExtractionResult,
        image_bytes: Optional[bytes] = None,
        image_mime_type: Optional[str] = None,
    ) -> tuple[JudgeAssessment, int]:
        if not extraction.items:
            return (
                JudgeAssessment(
                    overall_verdict=JudgeVerdict.FLAG_FOR_REVIEW,
                    missed_items_detected=False,
                    feedback_for_extractor=None,
                    item_audits=[],
                ),
                0,
            )

        parts: list[object] = []
        if image_bytes and image_mime_type:
            parts.append(self.llm_client.build_image_part(image_bytes, image_mime_type))

        prompt = (
            f"Raw technician message:\n{user_text.strip() or '(no text; receipt image only)'}\n\n"
            f"Extractor output JSON:\n{extraction.model_dump_json(indent=2)}"
        )
        parts.append(prompt)

        return self.llm_client.generate_structured(
            model=self.model,
            system_instruction=JUDGE_SYSTEM_PROMPT,
            contents=parts,
            response_schema=JudgeAssessment,
            temperature=0.0,
        )

    def apply_guardrails(
        self,
        *,
        item: ExtractedExpenseItem,
        item_audit: Optional[ItemAudit],
        employee_is_unassigned: bool,
    ) -> GuardrailDecision:
        """Deterministic safety rules that cannot be bypassed by LLM optimism."""
        effective_conf = item.confidence
        if item_audit is not None:
            effective_conf = min(item.confidence, item_audit.adjusted_confidence)

        if item.amount is None or item.amount <= 0:
            return GuardrailDecision(
                approved=False,
                confidence=effective_conf,
                reason=item.ambiguity_reason
                or (item_audit.review_reason if item_audit else None)
                or "Expense amount is missing or unclear.",
                clarifying_question=item.clarifying_question
                or (item_audit.clarifying_question if item_audit else None)
                or f"What was the exact amount paid for '{item.description}'?",
            )

        if item.currency.upper() in {"", "UNKNOWN"}:
            return GuardrailDecision(
                approved=False,
                confidence=effective_conf,
                reason=item.ambiguity_reason or "Currency could not be determined reliably.",
                clarifying_question=item.clarifying_question
                or f"Which currency was the {item.amount} paid in for '{item.description}'?",
            )

        if item.needs_review:
            return GuardrailDecision(
                approved=False,
                confidence=effective_conf,
                reason=item.ambiguity_reason or "Extractor flagged this item for human confirmation.",
                clarifying_question=item.clarifying_question
                or f"Please confirm the amount ({item.amount} {item.currency}) and details for '{item.description}'.",
            )

        if item_audit is not None:
            if item_audit.guessed_amount_risk or item_audit.verdict != JudgeVerdict.APPROVE:
                return GuardrailDecision(
                    approved=False,
                    confidence=effective_conf,
                    reason=item_audit.review_reason
                    or "Auditor flagged this expense for confirmation to avoid guessing.",
                    clarifying_question=item_audit.clarifying_question
                    or f"Please confirm the exact amount for '{item.description}' (detected {item.amount} {item.currency}).",
                )

        if effective_conf < self.confidence_threshold:
            return GuardrailDecision(
                approved=False,
                confidence=effective_conf,
                reason=f"Confidence ({effective_conf:.2f}) is below threshold ({self.confidence_threshold:.2f}).",
                clarifying_question=item.clarifying_question
                or f"Could you confirm '{item.description}' was {item.amount} {item.currency}?",
            )

        if employee_is_unassigned:
            return GuardrailDecision(
                approved=False,
                confidence=effective_conf,
                reason="Technician identity is unassigned; confirm who incurred this expense.",
                clarifying_question=(
                    f"Please select your name in the sidebar or reply with your name to confirm "
                    f"{item.amount} {item.currency} for '{item.description}'."
                ),
            )

        return GuardrailDecision(approved=True, confidence=effective_conf)
