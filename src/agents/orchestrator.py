"""Agent 1: Orchestrator for intent classification, employee detection, and HITL routing."""

from __future__ import annotations

from typing import Optional

from src.agents.llm_client import GeminiClient
from src.schemas.agent_schemas import (
    ClarificationResolution,
    OrchestratorDecision,
    OrchestratorIntent,
)
from src.schemas.db_schemas import ReviewItemRecord

ORCHESTRATOR_SYSTEM_PROMPT = """
You are the Orchestrator Agent for Tareeq Field Services' Expense Tracker in Egypt.
Technicians write messages in Egyptian Arabic, Modern Standard Arabic, English, or Franco-Arabic, and may attach receipt photos.

Your job is to classify the user's current turn into exactly one intent:
1. 'new_expense': The user is reporting one or more expenses, OR attached a receipt image, OR mentioned spending money (even if the amount is missing/unclear).
2. 'clarification_reply': There is at least one pending review item listed in context, AND the user's message is answering or clarifying that open question (e.g., providing a missing amount, confirming currency, or explaining what an unclear receipt was for). Pick the matching `target_review_item_id`.
3. 'non_expense_chat': Greetings, general questions about how the app works, or messages with no receipt and no expense information. Provide a concise, helpful `assistant_message` in the user's language (Arabic or English).

Employee detection rule:
- Only populate `detected_employee_name` if the user explicitly states their name in the message (e.g. "أنا كريم", "I am Omar", "My name is Tarek"). Otherwise set it to null.
""".strip()

CLARIFICATION_SYSTEM_PROMPT = """
You are resolving an open expense review item for Tareeq Field Services.
Given the pending review item details, the original submission text, and the technician's clarification reply:
- Extract the confirmed numeric `amount` ONLY if the technician clearly stated it. NEVER guess.
- Extract `currency`, `category`, or `description` updates if clarified.
- Set `resolved=True` only when enough clear info exists (specifically a clear positive numeric amount).
- If the reply is still unclear or missing the amount, set `resolved=False` and write a polite `follow_up_question`.
""".strip()


class OrchestratorAgent:
    """Routes incoming technician turns and handles clarification replies."""

    def __init__(self, llm_client: GeminiClient, model: str) -> None:
        self.llm_client = llm_client
        self.model = model

    def route(
        self,
        *,
        user_text: str,
        has_image: bool,
        active_employee_name: str,
        pending_reviews: list[ReviewItemRecord],
        image_bytes: Optional[bytes] = None,
        image_mime_type: Optional[str] = None,
    ) -> tuple[OrchestratorDecision, int]:
        # Fast deterministic path: an image-only message is always a new expense submission.
        if has_image and not user_text.strip():
            return (
                OrchestratorDecision(
                    intent=OrchestratorIntent.NEW_EXPENSE,
                    detected_employee_name=None,
                    target_review_item_id=None,
                    assistant_message=None,
                    reasoning="Receipt image uploaded without text; routing directly to expense extraction.",
                ),
                0,
            )

        pending_summary = self._format_pending_reviews(pending_reviews)
        prompt_text = (
            f"Active session technician: {active_employee_name}\n"
            f"Has attached receipt image: {has_image}\n"
            f"Pending review items for this technician:\n{pending_summary}\n\n"
            f"Technician message:\n{user_text.strip() or '(empty text)'}"
        )

        contents: list[object] = [prompt_text]
        if image_bytes and image_mime_type:
            contents.insert(0, self.llm_client.build_image_part(image_bytes, image_mime_type))

        return self.llm_client.generate_structured(
            model=self.model,
            system_instruction=ORCHESTRATOR_SYSTEM_PROMPT,
            contents=contents,
            response_schema=OrchestratorDecision,
            temperature=0.0,
        )

    def resolve_clarification(
        self,
        *,
        review_item: ReviewItemRecord,
        reply_text: str,
    ) -> tuple[ClarificationResolution, int]:
        prompt = (
            f"Pending Review Item #{review_item.id}:\n"
            f"- Original message: {review_item.raw_text or '(none)'}\n"
            f"- Proposed amount: {review_item.proposed_amount}\n"
            f"- Proposed currency: {review_item.proposed_currency}\n"
            f"- Proposed category: {review_item.proposed_category}\n"
            f"- Proposed description: {review_item.proposed_description}\n"
            f"- Review reason: {review_item.reason}\n"
            f"- Question asked: {review_item.clarifying_question}\n\n"
            f"Technician's reply:\n{reply_text}"
        )
        return self.llm_client.generate_structured(
            model=self.model,
            system_instruction=CLARIFICATION_SYSTEM_PROMPT,
            contents=[prompt],
            response_schema=ClarificationResolution,
            temperature=0.0,
        )

    @staticmethod
    def _format_pending_reviews(pending_reviews: list[ReviewItemRecord]) -> str:
        if not pending_reviews:
            return "(none)"
        lines = []
        for item in pending_reviews[:5]:
            lines.append(
                f"- ID={item.id} | category={item.proposed_category} | "
                f"proposed_amount={item.proposed_amount} | desc='{item.proposed_description}' | "
                f"question='{item.clarifying_question}'"
            )
        return "\n".join(lines)
