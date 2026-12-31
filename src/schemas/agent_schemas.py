"""Strict Pydantic schemas for multi-agent Gemini structured outputs."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ExpenseCategory(str, Enum):
    """Allowed expense categories aligned with Tareeq Field Services needs."""

    FUEL = "fuel"
    PARKING = "parking"
    SPARE_PARTS = "spare_parts"
    MEALS = "meals"
    OTHER = "other"


class OrchestratorIntent(str, Enum):
    """Routing decision made by the Orchestrator agent."""

    NEW_EXPENSE = "new_expense"
    CLARIFICATION_REPLY = "clarification_reply"
    NON_EXPENSE_CHAT = "non_expense_chat"


class OrchestratorDecision(BaseModel):
    """Structured triage decision produced by the Orchestrator agent."""

    intent: OrchestratorIntent = Field(
        description=(
            "Use 'new_expense' when the user reports one or more expenses or attaches a receipt. "
            "Use 'clarification_reply' when the user is answering an open review question. "
            "Use 'non_expense_chat' for greetings, help requests, or unrelated conversation."
        )
    )
    detected_employee_name: Optional[str] = Field(
        default=None,
        description="Technician name if explicitly introduced or stated in the message; otherwise null.",
    )
    target_review_item_id: Optional[int] = Field(
        default=None,
        description="ID of the pending review item being answered when intent is 'clarification_reply'.",
    )
    assistant_message: Optional[str] = Field(
        default=None,
        description="Direct helpful reply to show the user when intent is 'non_expense_chat'.",
    )
    reasoning: str = Field(
        description="Brief explanation of why this routing decision was chosen."
    )


class ExtractedExpenseItem(BaseModel):
    """Single expense candidate extracted from user text and/or receipt image."""

    amount: Optional[float] = Field(
        default=None,
        description=(
            "Exact numeric expense amount. MUST be null if missing, illegible, blurry, cut off, "
            "or ambiguous. NEVER guess or estimate."
        ),
    )
    currency: str = Field(
        default="EGP",
        description="3-letter currency code. Default to 'EGP' for Egyptian context unless stated otherwise, or 'UNKNOWN' if unclear.",
    )
    category: ExpenseCategory = Field(
        default=ExpenseCategory.OTHER,
        description="Expense category: fuel, parking, spare_parts, meals, or other.",
    )
    description: str = Field(
        description="Clear, concise description of what was purchased or paid for."
    )
    expense_date: Optional[str] = Field(
        default=None,
        description="Date in YYYY-MM-DD format if explicitly visible in text or receipt; otherwise null.",
    )
    date_is_inferred: bool = Field(
        default=True,
        description="True if no explicit date was found in the input; False if explicitly present.",
    )
    needs_review: bool = Field(
        default=False,
        description="True if any critical detail (especially amount) is uncertain, illegible, or needs technician confirmation.",
    )
    ambiguity_reason: Optional[str] = Field(
        default=None,
        description="Why human review is needed (e.g., 'Receipt total is blurred', 'Amount not stated').",
    )
    clarifying_question: Optional[str] = Field(
        default=None,
        description="Polite, specific question to ask the technician to resolve the ambiguity.",
    )
    source_evidence: str = Field(
        description="Exact text snippet or visual detail from the receipt supporting this extraction."
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Extraction confidence from 0.0 (no confidence) to 1.0 (completely certain).",
    )


class ExtractionResult(BaseModel):
    """Structured output returned by the Multimodal Extractor agent."""

    items: list[ExtractedExpenseItem] = Field(
        default_factory=list,
        description="Zero or more expense items found in the message and/or receipt image.",
    )
    unparsed_notes: Optional[str] = Field(
        default=None,
        description="Any relevant context from the input that could not be mapped to an expense item.",
    )


class JudgeVerdict(str, Enum):
    """Audit verdict produced by the LLM-as-a-Judge agent."""

    APPROVE = "approve"
    FLAG_FOR_REVIEW = "flag_for_review"
    RE_EXTRACT = "re_extract"


class ItemAudit(BaseModel):
    """Judge audit for a single extracted expense candidate."""

    item_index: int = Field(
        ge=0,
        description="0-based index of the item in ExtractionResult.items.",
    )
    verdict: JudgeVerdict = Field(
        description="'approve' only if evidence clearly supports exact amount and details; otherwise 'flag_for_review' or 're_extract'."
    )
    guessed_amount_risk: bool = Field(
        default=False,
        description="True if the extractor appears to have guessed, inferred, or hallucinated the amount.",
    )
    adjusted_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Judge-calibrated confidence score between 0.0 and 1.0.",
    )
    review_reason: Optional[str] = Field(
        default=None,
        description="Clear reason if flagged for human review.",
    )
    clarifying_question: Optional[str] = Field(
        default=None,
        description="Clear question for the technician if flagged for human review.",
    )


class JudgeAssessment(BaseModel):
    """Overall audit returned by the LLM-as-a-Judge agent."""

    overall_verdict: JudgeVerdict = Field(
        description="Overall recommendation: 'approve', 'flag_for_review', or 're_extract'."
    )
    missed_items_detected: bool = Field(
        default=False,
        description="True if the raw message or receipt contains expense items omitted by the extractor.",
    )
    feedback_for_extractor: Optional[str] = Field(
        default=None,
        description="Specific correction instructions if overall_verdict is 're_extract'.",
    )
    item_audits: list[ItemAudit] = Field(
        default_factory=list,
        description="Per-item audit results aligned by item_index.",
    )


class ClarificationResolution(BaseModel):
    """Structured extraction when a technician replies to clarify a pending review item."""

    resolved: bool = Field(
        description="True if the reply clearly resolves the missing or ambiguous expense details."
    )
    amount: Optional[float] = Field(
        default=None,
        description="Confirmed numeric amount if clearly stated; NEVER guess.",
    )
    currency: Optional[str] = Field(
        default=None,
        description="Confirmed 3-letter currency code if stated or clarified.",
    )
    category: Optional[ExpenseCategory] = Field(
        default=None,
        description="Confirmed or updated expense category if clarified.",
    )
    description: Optional[str] = Field(
        default=None,
        description="Updated description if clarified.",
    )
    follow_up_question: Optional[str] = Field(
        default=None,
        description="Follow-up question if the reply is still ambiguous.",
    )
