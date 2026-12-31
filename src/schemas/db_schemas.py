"""Domain records and pipeline outcome schemas for persistence and UI rendering."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class EmployeeRecord(BaseModel):
    id: int
    name: str
    role: str = "Technician"
    created_at: str


class SubmissionRecord(BaseModel):
    id: int
    employee_id: int
    raw_text: str
    receipt_path: Optional[str] = None
    receipt_hash: Optional[str] = None
    created_at: str


class ExpenseRecord(BaseModel):
    id: int
    employee_id: int
    employee_name: Optional[str] = None
    submission_id: Optional[int] = None
    amount: float
    currency: str
    amount_egp: float
    exchange_rate: float = 1.0
    rate_source: str = "identity"
    category: str
    description: str
    expense_date: str
    receipt_path: Optional[str] = None
    confidence: float
    created_at: str
    updated_at: str


class ReviewItemRecord(BaseModel):
    id: int
    employee_id: int
    employee_name: Optional[str] = None
    submission_id: int
    resolved_expense_id: Optional[int] = None
    proposed_amount: Optional[float] = None
    proposed_currency: str = "EGP"
    proposed_category: str = "other"
    proposed_description: str = ""
    proposed_expense_date: Optional[str] = None
    reason: str
    clarifying_question: str
    status: str = "pending"
    resolution_note: Optional[str] = None
    created_at: str
    resolved_at: Optional[str] = None
    raw_text: Optional[str] = None
    receipt_path: Optional[str] = None


class FailureRecord(BaseModel):
    id: int
    submission_id: Optional[int] = None
    employee_id: Optional[int] = None
    employee_name: Optional[str] = None
    stage: str
    error_type: str
    error_message: str
    retry_count: int = 0
    resolved: bool = False
    created_at: str
    raw_text: Optional[str] = None
    receipt_path: Optional[str] = None


class PipelineOutcome(BaseModel):
    """Structured result returned by the expense pipeline to the UI."""

    submission_id: Optional[int] = None
    employee_id: int
    employee_name: str
    intent: str
    saved_expenses: list[ExpenseRecord] = Field(default_factory=list)
    flagged_reviews: list[ReviewItemRecord] = Field(default_factory=list)
    resolved_reviews: list[ReviewItemRecord] = Field(default_factory=list)
    failure: Optional[FailureRecord] = None
    assistant_reply: str = ""
    processed_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
