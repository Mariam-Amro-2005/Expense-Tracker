"""End-to-end orchestration pipeline connecting storage, multi-agent Gemini calls, and SQLite."""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

from src.agents.extractor import MultimodalExtractorAgent
from src.agents.judge import JudgeAgent
from src.agents.llm_client import GeminiClient, LLMCallError
from src.agents.orchestrator import OrchestratorAgent
from src.config import PROJECT_ROOT, Settings
from src.db.connection import init_database
from src.db.repositories import (
    EmployeeRepository,
    ExpenseRepository,
    FailureRepository,
    ReviewRepository,
    SubmissionRepository,
)
from src.schemas.agent_schemas import JudgeVerdict, OrchestratorIntent
from src.schemas.db_schemas import (
    EmployeeRecord,
    ExpenseRecord,
    FailureRecord,
    PipelineOutcome,
    ReviewItemRecord,
)
from src.services.currency_service import CurrencyService
from src.services.storage_service import ReceiptStorageError, StorageService

logger = logging.getLogger(__name__)


class ExpensePipeline:
    """Coordinates persistence, Orchestrator -> Extractor -> Judge agents, HITL, and failure logging."""

    def __init__(
        self,
        settings: Settings,
        llm_client: Optional[GeminiClient] = None,
        currency_service: Optional[CurrencyService] = None,
    ) -> None:
        self.settings = settings
        init_database(settings.sqlite_db_path)

        self.employees = EmployeeRepository(settings.sqlite_db_path)
        self.submissions = SubmissionRepository(settings.sqlite_db_path)
        self.expenses = ExpenseRepository(settings.sqlite_db_path)
        self.reviews = ReviewRepository(settings.sqlite_db_path)
        self.failures = FailureRepository(settings.sqlite_db_path)

        self.storage = StorageService(
            upload_dir=settings.receipt_upload_dir,
            project_root=PROJECT_ROOT,
            max_size_mb=settings.max_receipt_size_mb,
        )
        self.currency_service = currency_service or CurrencyService()

        self.llm_client = llm_client or GeminiClient(settings)
        self.orchestrator = OrchestratorAgent(self.llm_client, settings.orchestrator_model)
        self.extractor = MultimodalExtractorAgent(self.llm_client, settings.extractor_model)
        self.judge = JudgeAgent(
            self.llm_client,
            settings.judge_model,
            confidence_threshold=settings.confidence_threshold,
        )

    def process_turn(
        self,
        *,
        employee_id: int,
        user_text: str,
        receipt_bytes: Optional[bytes] = None,
        receipt_filename: str = "receipt.jpg",
    ) -> PipelineOutcome:
        """Process a single technician chat turn (text, receipt image, or both)."""
        employee = self.employees.get_by_id(employee_id)
        if employee is None:
            employee = self.employees.get_or_create("Unassigned Technician")

        cleaned_text = user_text.strip()
        if not cleaned_text and receipt_bytes is None:
            return PipelineOutcome(
                employee_id=employee.id,
                employee_name=employee.name,
                intent=OrchestratorIntent.NON_EXPENSE_CHAT.value,
                assistant_reply="Please type an expense message or attach a receipt photo so I can record it.",
            )

        stored_receipt = None
        if receipt_bytes is not None:
            try:
                stored_receipt = self.storage.save_receipt(receipt_bytes, receipt_filename)
            except ReceiptStorageError as exc:
                failure = self.failures.create(
                    stage="receipt_storage",
                    error_type="ReceiptStorageError",
                    error_message=str(exc),
                    employee_id=employee.id,
                    retry_count=0,
                )
                return PipelineOutcome(
                    employee_id=employee.id,
                    employee_name=employee.name,
                    intent="failure",
                    failure=failure,
                    assistant_reply=(
                        f"I could not save that receipt image: {exc} "
                        "Nothing was recorded silently—please upload a valid JPEG, PNG, or WEBP image."
                    ),
                )

        submission = self.submissions.create(
            employee_id=employee.id,
            raw_text=cleaned_text,
            receipt_path=stored_receipt.relative_path if stored_receipt else None,
            receipt_hash=stored_receipt.sha256_hash if stored_receipt else None,
        )

        return self._run_agents_for_submission(
            submission_id=submission.id,
            employee=employee,
            cleaned_text=cleaned_text,
            image_bytes=receipt_bytes,
            image_mime_type=stored_receipt.mime_type if stored_receipt else None,
            receipt_path=stored_receipt.relative_path if stored_receipt else None,
        )

    def reprocess_submission(self, submission_id: int, failure_id: Optional[int] = None) -> PipelineOutcome:
        """Re-run the multi-agent pipeline on a previously saved submission."""
        submission = self.submissions.get_by_id(submission_id)
        if submission is None:
            raise ValueError(f"Submission #{submission_id} not found.")
        employee = self.employees.get_by_id(submission.employee_id)
        if employee is None:
            employee = self.employees.get_or_create("Unassigned Technician")

        image_bytes: Optional[bytes] = None
        image_mime_type: Optional[str] = None
        if submission.receipt_path:
            image_bytes, image_mime_type = self.storage.load_receipt_bytes(submission.receipt_path)

        outcome = self._run_agents_for_submission(
            submission_id=submission.id,
            employee=employee,
            cleaned_text=submission.raw_text,
            image_bytes=image_bytes,
            image_mime_type=image_mime_type,
            receipt_path=submission.receipt_path,
        )
        if outcome.failure is None and failure_id is not None:
            self.failures.mark_resolved(failure_id)
        return outcome

    def _run_agents_for_submission(
        self,
        *,
        submission_id: int,
        employee: EmployeeRecord,
        cleaned_text: str,
        image_bytes: Optional[bytes],
        image_mime_type: Optional[str],
        receipt_path: Optional[str],
    ) -> PipelineOutcome:
        pending_reviews = self.reviews.list_by_status(status="pending", employee_id=employee.id)

        # Stage 1: Orchestrator
        try:
            decision, _ = self.orchestrator.route(
                user_text=cleaned_text,
                has_image=image_bytes is not None,
                active_employee_name=employee.name,
                pending_reviews=pending_reviews,
                image_bytes=image_bytes,
                image_mime_type=image_mime_type,
            )
        except LLMCallError as exc:
            return self._record_failure(
                submission_id=submission_id,
                employee=employee,
                stage="orchestrator",
                error_type=exc.error_type,
                error_message=str(exc),
                retry_count=exc.retry_count,
                user_message=exc.user_message,
            )
        except Exception as exc:
            logger.exception("Unexpected error in orchestrator stage")
            return self._record_failure(
                submission_id=submission_id,
                employee=employee,
                stage="orchestrator",
                error_type=type(exc).__name__,
                error_message=str(exc),
                retry_count=0,
                user_message="Something unexpected went wrong while understanding your message. Your submission was saved safely.",
            )

        # Auto-detect/switch employee if explicitly stated in chat
        if decision.detected_employee_name:
            detected = self.employees.get_or_create(decision.detected_employee_name)
            if detected.id != employee.id:
                employee = detected
                self.submissions.update_employee(submission_id, employee.id)
                pending_reviews = self.reviews.list_by_status(status="pending", employee_id=employee.id)

        # Branch A: Non-expense chat
        if decision.intent == OrchestratorIntent.NON_EXPENSE_CHAT:
            reply = decision.assistant_message or (
                "Hello! Send me an expense message (for example: 'دفعت 120 بنزين') or attach a receipt photo, and I will log it."
            )
            return PipelineOutcome(
                submission_id=submission_id,
                employee_id=employee.id,
                employee_name=employee.name,
                intent=decision.intent.value,
                assistant_reply=reply,
            )

        # Branch B: Clarification reply to an open review item
        if decision.intent == OrchestratorIntent.CLARIFICATION_REPLY and pending_reviews:
            target = next(
                (r for r in pending_reviews if r.id == decision.target_review_item_id),
                pending_reviews[0],
            )
            try:
                resolution, _ = self.orchestrator.resolve_clarification(
                    review_item=target,
                    reply_text=cleaned_text,
                )
            except LLMCallError as exc:
                return self._record_failure(
                    submission_id=submission_id,
                    employee=employee,
                    stage="clarification_resolution",
                    error_type=exc.error_type,
                    error_message=str(exc),
                    retry_count=exc.retry_count,
                    user_message=exc.user_message,
                )
            except Exception as exc:
                logger.exception("Unexpected error resolving clarification")
                return self._record_failure(
                    submission_id=submission_id,
                    employee=employee,
                    stage="clarification_resolution",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    retry_count=0,
                    user_message="Could not process your clarification due to an unexpected error. Nothing was lost.",
                )

            if resolution.resolved and resolution.amount is not None and resolution.amount > 0:
                resolved_currency = (resolution.currency or target.proposed_currency or "EGP").upper()
                conversion = self.currency_service.convert_to_egp(
                    resolution.amount, resolved_currency
                )
                if conversion is None:
                    return PipelineOutcome(
                        submission_id=submission_id,
                        employee_id=employee.id,
                        employee_name=employee.name,
                        intent=decision.intent.value,
                        flagged_reviews=[target],
                        assistant_reply=(
                            f"I could not convert currency `{resolved_currency}` to EGP automatically. "
                            f"Please clarify the currency or resolve item #{target.id} in the Review Queue."
                        ),
                    )
                resolved_date = self._resolve_expense_date(target.proposed_expense_date)
                updated_review, created_expense = self.reviews.resolve_and_create_expense(
                    review_id=target.id,
                    amount=conversion.original_amount,
                    currency=conversion.original_currency,
                    amount_egp=conversion.amount_egp,
                    exchange_rate=conversion.exchange_rate,
                    rate_source=conversion.rate_source,
                    category=(
                        resolution.category.value
                        if resolution.category
                        else target.proposed_category
                    ),
                    description=resolution.description or target.proposed_description or "Confirmed expense",
                    expense_date=resolved_date,
                    resolution_note=f"Resolved in chat: {cleaned_text}",
                )
                egp_note = (
                    f" (= **{created_expense.amount_egp:.2f} EGP** @ {created_expense.exchange_rate:.4f})"
                    if created_expense.currency != "EGP"
                    else ""
                )
                return PipelineOutcome(
                    submission_id=submission_id,
                    employee_id=employee.id,
                    employee_name=employee.name,
                    intent=decision.intent.value,
                    saved_expenses=[created_expense],
                    resolved_reviews=[updated_review],
                    assistant_reply=(
                        f"Confirmed and saved review item #{updated_review.id}: "
                        f"**{created_expense.amount:.2f} {created_expense.currency}**{egp_note} "
                        f"({created_expense.category}) — {created_expense.description}."
                    ),
                )

            follow_up = (
                resolution.follow_up_question
                or target.clarifying_question
                or "Could you please share the exact numeric amount so I can save this expense?"
            )
            return PipelineOutcome(
                submission_id=submission_id,
                employee_id=employee.id,
                employee_name=employee.name,
                intent=decision.intent.value,
                flagged_reviews=[target],
                assistant_reply=f"I still need a quick clarification for item #{target.id}: {follow_up}",
            )

        # Branch C: New expense extraction + Judge audit
        try:
            extraction, _ = self.extractor.extract(
                user_text=cleaned_text,
                image_bytes=image_bytes,
                image_mime_type=image_mime_type,
            )
        except LLMCallError as exc:
            return self._record_failure(
                submission_id=submission_id,
                employee=employee,
                stage="extractor",
                error_type=exc.error_type,
                error_message=str(exc),
                retry_count=exc.retry_count,
                user_message=exc.user_message,
            )
        except Exception as exc:
            logger.exception("Unexpected error in extractor stage")
            return self._record_failure(
                submission_id=submission_id,
                employee=employee,
                stage="extractor",
                error_type=type(exc).__name__,
                error_message=str(exc),
                retry_count=0,
                user_message="Something went wrong while reading your expense. Your message/receipt was saved safely.",
            )

        try:
            assessment, _ = self.judge.audit(
                user_text=cleaned_text,
                extraction=extraction,
                image_bytes=image_bytes,
                image_mime_type=image_mime_type,
            )
            # Bounded single re-extraction if Judge detected missed items or asked for a retry
            if (
                assessment.overall_verdict == JudgeVerdict.RE_EXTRACT
                and assessment.feedback_for_extractor
            ):
                extraction, _ = self.extractor.extract(
                    user_text=cleaned_text,
                    image_bytes=image_bytes,
                    image_mime_type=image_mime_type,
                    judge_feedback=assessment.feedback_for_extractor,
                )
                assessment, _ = self.judge.audit(
                    user_text=cleaned_text,
                    extraction=extraction,
                    image_bytes=image_bytes,
                    image_mime_type=image_mime_type,
                )
        except LLMCallError as exc:
            return self._record_failure(
                submission_id=submission_id,
                employee=employee,
                stage="judge",
                error_type=exc.error_type,
                error_message=str(exc),
                retry_count=exc.retry_count,
                user_message=exc.user_message,
            )
        except Exception as exc:
            logger.exception("Unexpected error in judge stage")
            return self._record_failure(
                submission_id=submission_id,
                employee=employee,
                stage="judge",
                error_type=type(exc).__name__,
                error_message=str(exc),
                retry_count=0,
                user_message="Something went wrong while verifying your expense. Your message/receipt was saved safely.",
            )

        # Persist outcomes (zero items -> still create a review item so receipt is never dropped)
        saved_expenses: list[ExpenseRecord] = []
        flagged_reviews: list[ReviewItemRecord] = []

        if not extraction.items:
            review = self.reviews.create(
                employee_id=employee.id,
                submission_id=submission_id,
                proposed_amount=None,
                proposed_currency="EGP",
                proposed_category="other",
                proposed_description=cleaned_text or "Uploaded receipt image",
                reason="No clear expense amount or details could be extracted automatically.",
                clarifying_question=(
                    "I saved your message/receipt, but could not read a clear expense amount. "
                    "What was spent and how much was the exact amount?"
                ),
            )
            flagged_reviews.append(review)
        else:
            audit_by_index = {audit.item_index: audit for audit in assessment.item_audits}
            is_unassigned = employee.name.lower() == "unassigned technician"

            for idx, item in enumerate(extraction.items):
                resolved_date = self._resolve_expense_date(item.expense_date)
                guardrail = self.judge.apply_guardrails(
                    item=item,
                    item_audit=audit_by_index.get(idx),
                    employee_is_unassigned=is_unassigned,
                )
                if guardrail.approved and item.amount is not None:
                    conversion = self.currency_service.convert_to_egp(
                        item.amount, item.currency or "EGP"
                    )
                    if conversion is not None:
                        expense = self.expenses.create(
                            employee_id=employee.id,
                            submission_id=submission_id,
                            amount=conversion.original_amount,
                            currency=conversion.original_currency,
                            amount_egp=conversion.amount_egp,
                            exchange_rate=conversion.exchange_rate,
                            rate_source=conversion.rate_source,
                            category=item.category.value,
                            description=item.description,
                            expense_date=resolved_date,
                            receipt_path=receipt_path,
                            confidence=guardrail.confidence,
                        )
                        saved_expenses.append(expense)
                        continue

                    # Currency could not be converted deterministically -> flag for human review
                    review = self.reviews.create(
                        employee_id=employee.id,
                        submission_id=submission_id,
                        proposed_amount=item.amount,
                        proposed_currency=(item.currency or "UNKNOWN").upper(),
                        proposed_category=item.category.value,
                        proposed_description=item.description,
                        proposed_expense_date=resolved_date if item.expense_date else None,
                        reason=f"Unsupported or unknown currency '{item.currency}' could not be converted to EGP.",
                        clarifying_question=(
                            f"Which currency was the {item.amount} paid in for '{item.description}', "
                            "or what is the equivalent EGP amount?"
                        ),
                    )
                    flagged_reviews.append(review)
                else:
                    review = self.reviews.create(
                        employee_id=employee.id,
                        submission_id=submission_id,
                        proposed_amount=item.amount,
                        proposed_currency=item.currency or "EGP",
                        proposed_category=item.category.value,
                        proposed_description=item.description,
                        proposed_expense_date=resolved_date if item.expense_date else None,
                        reason=guardrail.reason or "Flagged for human verification.",
                        clarifying_question=guardrail.clarifying_question
                        or "Please confirm the exact amount and category for this expense.",
                    )
                    flagged_reviews.append(review)

        reply = self._compose_reply(saved_expenses, flagged_reviews)
        return PipelineOutcome(
            submission_id=submission_id,
            employee_id=employee.id,
            employee_name=employee.name,
            intent=OrchestratorIntent.NEW_EXPENSE.value,
            saved_expenses=saved_expenses,
            flagged_reviews=flagged_reviews,
            assistant_reply=reply,
        )

    def _record_failure(
        self,
        *,
        submission_id: int,
        employee: EmployeeRecord,
        stage: str,
        error_type: str,
        error_message: str,
        retry_count: int,
        user_message: str,
    ) -> PipelineOutcome:
        failure = self.failures.create(
            submission_id=submission_id,
            employee_id=employee.id,
            stage=stage,
            error_type=error_type,
            error_message=error_message,
            retry_count=retry_count,
        )
        return PipelineOutcome(
            submission_id=submission_id,
            employee_id=employee.id,
            employee_name=employee.name,
            intent="failure",
            failure=failure,
            assistant_reply=(
                f"{user_message}\n\n"
                f"**Error reference:** Failure #{failure.id} (stage: `{stage}`, retries: {retry_count})."
            ),
        )

    @staticmethod
    def _resolve_expense_date(raw_date: Optional[str]) -> str:
        """Use extracted YYYY-MM-DD date when valid; otherwise default to today."""
        if raw_date:
            try:
                return date.fromisoformat(raw_date.strip()).isoformat()
            except ValueError:
                logger.warning("Invalid extracted date '%s'; falling back to today.", raw_date)
        return date.today().isoformat()

    @staticmethod
    def _compose_reply(
        saved_expenses: list[ExpenseRecord],
        flagged_reviews: list[ReviewItemRecord],
    ) -> str:
        lines: list[str] = []
        if saved_expenses:
            lines.append(f"Saved **{len(saved_expenses)}** expense(s):")
            for exp in saved_expenses:
                egp_suffix = (
                    f" (= **{exp.amount_egp:.2f} EGP** @ {exp.exchange_rate:.4f})"
                    if exp.currency.upper() != "EGP"
                    else ""
                )
                lines.append(
                    f"- **{exp.amount:.2f} {exp.currency}**{egp_suffix} — `{exp.category}` — {exp.description} "
                    f"(Employee: {exp.employee_name}, Date: {exp.expense_date})"
                )

        if flagged_reviews:
            if lines:
                lines.append("")
            lines.append(
                f"Flagged **{len(flagged_reviews)}** item(s) for confirmation (I never guess unclear amounts):"
            )
            for rev in flagged_reviews:
                lines.append(f"- **Review #{rev.id}**: {rev.clarifying_question}")
            lines.append("\nYou can reply right here in chat with the missing details, or review them in the **Review Queue** tab.")

        if not lines:
            return "Submission received, though no expenses were extracted."
        return "\n".join(lines)
