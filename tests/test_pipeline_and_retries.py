"""Tests for multi-agent pipeline, guardrails, HITL resolution, and retry/failure logging."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

from google.genai import errors
from PIL import Image

from src.agents.llm_client import GeminiClient
from src.config import Settings
from src.schemas.agent_schemas import (
    ClarificationResolution,
    ExpenseCategory,
    ExtractedExpenseItem,
    ExtractionResult,
    ItemAudit,
    JudgeAssessment,
    JudgeVerdict,
    OrchestratorDecision,
    OrchestratorIntent,
)
from src.services.expense_pipeline import ExpensePipeline


def _test_settings(tmp_path: Path) -> Settings:
    return Settings(
        gemini_api_key="test-key",
        orchestrator_model="gemini-2.5-flash",
        extractor_model="gemini-2.5-flash",
        judge_model="gemini-2.5-flash",
        sqlite_db_path=tmp_path / "expenses.db",
        receipt_upload_dir=tmp_path / "receipts",
        max_llm_retries=3,
        retry_min_wait_seconds=0.01,
        retry_max_wait_seconds=0.02,
        confidence_threshold=0.80,
        max_receipt_size_mb=5,
    )


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (60, 60), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


class FakeQueueGeminiClient(GeminiClient):
    """Deterministic fake GeminiClient returning queued structured responses or raising errors."""

    def __init__(self, settings: Settings, responses: list[object]) -> None:
        super().__init__(settings)
        self._responses = list(responses)

    def generate_structured(self, *, model, system_instruction, contents, response_schema, temperature=0.1):
        if not self._responses:
            raise AssertionError(f"No queued fake response for {response_schema.__name__}")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt, 0


def test_multi_expense_arabic_and_auto_employee_detection(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path)
    fake_client = FakeQueueGeminiClient(
        settings,
        [
            OrchestratorDecision(
                intent=OrchestratorIntent.NEW_EXPENSE,
                detected_employee_name="Tarek Mahmoud",
                reasoning="User introduced himself and listed three expenses.",
            ),
            ExtractionResult(
                items=[
                    ExtractedExpenseItem(
                        amount=120.0,
                        currency="EGP",
                        category=ExpenseCategory.FUEL,
                        description="Benzene fuel",
                        source_evidence="120 بنزين",
                        confidence=0.96,
                    ),
                    ExtractedExpenseItem(
                        amount=25.0,
                        currency="EGP",
                        category=ExpenseCategory.PARKING,
                        description="Parking fee",
                        source_evidence="25 ركنة",
                        confidence=0.95,
                    ),
                    ExtractedExpenseItem(
                        amount=60.0,
                        currency="EGP",
                        category=ExpenseCategory.MEALS,
                        description="Lunch meal",
                        source_evidence="60 غدا",
                        confidence=0.92,
                    ),
                ]
            ),
            JudgeAssessment(
                overall_verdict=JudgeVerdict.APPROVE,
                item_audits=[
                    ItemAudit(item_index=0, verdict=JudgeVerdict.APPROVE, adjusted_confidence=0.96),
                    ItemAudit(item_index=1, verdict=JudgeVerdict.APPROVE, adjusted_confidence=0.95),
                    ItemAudit(item_index=2, verdict=JudgeVerdict.APPROVE, adjusted_confidence=0.92),
                ],
            ),
        ],
    )

    pipeline = ExpensePipeline(settings, llm_client=fake_client)
    default_emp = pipeline.employees.list_all()[0]

    outcome = pipeline.process_turn(
        employee_id=default_emp.id,
        user_text="أنا طارق محمود، دفعت 120 بنزين و 25 ركنة و 60 غدا",
    )

    assert outcome.failure is None
    assert outcome.employee_name == "Tarek Mahmoud"
    assert len(outcome.saved_expenses) == 3
    assert len(outcome.flagged_reviews) == 0
    assert sum(e.amount for e in outcome.saved_expenses) == 205.0


def test_ambiguous_amount_never_guessed_and_resolved_in_chat(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path)
    fake_client = FakeQueueGeminiClient(
        settings,
        [
            # Turn 1: receipt image only -> Orchestrator takes deterministic image-only path (no LLM call)
            # Extractor returns missing amount + Judge flags
            ExtractionResult(
                items=[
                    ExtractedExpenseItem(
                        amount=None,
                        currency="EGP",
                        category=ExpenseCategory.SPARE_PARTS,
                        description="Compressor valve receipt",
                        needs_review=True,
                        ambiguity_reason="Receipt total is smudged.",
                        clarifying_question="The receipt total is smudged. How much did you pay?",
                        source_evidence="Receipt image",
                        confidence=0.45,
                    )
                ]
            ),
            JudgeAssessment(
                overall_verdict=JudgeVerdict.FLAG_FOR_REVIEW,
                item_audits=[
                    ItemAudit(
                        item_index=0,
                        verdict=JudgeVerdict.FLAG_FOR_REVIEW,
                        guessed_amount_risk=False,
                        adjusted_confidence=0.45,
                        review_reason="Total illegible",
                        clarifying_question="How much was the spare part receipt?",
                    )
                ],
            ),
            # Turn 2: clarification reply
            OrchestratorDecision(
                intent=OrchestratorIntent.CLARIFICATION_REPLY,
                target_review_item_id=1,
                reasoning="User provided the missing amount for Review #1.",
            ),
            ClarificationResolution(
                resolved=True,
                amount=340.0,
                currency="EGP",
                category=ExpenseCategory.SPARE_PARTS,
                description="Compressor valve",
            ),
        ],
    )

    pipeline = ExpensePipeline(settings, llm_client=fake_client)
    emp = pipeline.employees.get_or_create("Hassan")

    turn1 = pipeline.process_turn(
        employee_id=emp.id,
        user_text="",
        receipt_bytes=_make_png_bytes(),
        receipt_filename="smudged.png",
    )
    assert len(turn1.saved_expenses) == 0
    assert len(turn1.flagged_reviews) == 1
    assert turn1.flagged_reviews[0].proposed_amount is None

    turn2 = pipeline.process_turn(
        employee_id=emp.id,
        user_text="340 جنيه",
    )
    assert len(turn2.resolved_reviews) == 1
    assert len(turn2.saved_expenses) == 1
    assert turn2.saved_expenses[0].amount == 340.0


def test_guardrail_overrides_optimistic_judge_when_amount_missing(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path)
    fake_client = FakeQueueGeminiClient(
        settings,
        [
            OrchestratorDecision(
                intent=OrchestratorIntent.NEW_EXPENSE,
                reasoning="Expense without amount.",
            ),
            ExtractionResult(
                items=[
                    ExtractedExpenseItem(
                        amount=None,
                        currency="EGP",
                        category=ExpenseCategory.FUEL,
                        description="Fuel stop",
                        needs_review=False,
                        source_evidence="fuel",
                        confidence=0.95,
                    )
                ]
            ),
            JudgeAssessment(
                overall_verdict=JudgeVerdict.APPROVE,
                item_audits=[
                    ItemAudit(item_index=0, verdict=JudgeVerdict.APPROVE, adjusted_confidence=0.95)
                ],
            ),
        ],
    )

    pipeline = ExpensePipeline(settings, llm_client=fake_client)
    emp = pipeline.employees.get_or_create("Mona")
    outcome = pipeline.process_turn(employee_id=emp.id, user_text="حطيت بنزين")

    assert len(outcome.saved_expenses) == 0
    assert len(outcome.flagged_reviews) == 1


def test_gemini_client_retries_transient_server_error_and_succeeds(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path)
    client = GeminiClient(settings)

    expected = OrchestratorDecision(
        intent=OrchestratorIntent.NON_EXPENSE_CHAT,
        assistant_message="Hello!",
        reasoning="Greeting",
    )

    calls = {"count": 0}

    class FakeModels:
        def generate_content(self, **kwargs):
            calls["count"] += 1
            if calls["count"] < 3:
                raise errors.ServerError(503, {"error": {"message": "Temporary overload"}}, None)
            return SimpleNamespace(parsed=expected, text=expected.model_dump_json())

    client._client = SimpleNamespace(models=FakeModels())

    parsed, retry_count = client.generate_structured(
        model="gemini-2.5-flash",
        system_instruction="test",
        contents=["hi"],
        response_schema=OrchestratorDecision,
    )
    assert parsed.intent == OrchestratorIntent.NON_EXPENSE_CHAT
    assert retry_count == 2
    assert calls["count"] == 3


def test_persistent_api_failure_is_logged_and_reported_clearly(tmp_path: Path) -> None:
    settings = _test_settings(tmp_path)
    client = GeminiClient(settings)

    class AlwaysFailModels:
        def generate_content(self, **kwargs):
            raise errors.ServerError(503, {"error": {"message": "Service down"}}, None)

    client._client = SimpleNamespace(models=AlwaysFailModels())

    pipeline = ExpensePipeline(settings, llm_client=client)
    emp = pipeline.employees.get_or_create("Youssef")

    outcome = pipeline.process_turn(
        employee_id=emp.id,
        user_text="دفعت 120 بنزين",
        receipt_bytes=_make_png_bytes(),
        receipt_filename="fuel.png",
    )

    assert outcome.failure is not None
    assert outcome.failure.stage == "orchestrator"
    assert outcome.failure.retry_count == 2
    assert "Failure #" in outcome.assistant_reply
    assert len(pipeline.submissions.list_all()) == 1
    assert len(pipeline.failures.list_all()) == 1


def test_load_settings_reads_env_changes_without_mutating_os_environ(
    tmp_path: Path, monkeypatch
) -> None:
    import src.config as config_mod

    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_EXTRACTOR_MODEL=gemini-helium\n", encoding="utf-8")
    monkeypatch.setattr(config_mod, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("GEMINI_EXTRACTOR_MODEL", raising=False)

    first = config_mod.load_settings()
    assert first.extractor_model == "gemini-helium"
    assert "GEMINI_EXTRACTOR_MODEL" not in config_mod.os.environ

    env_file.write_text("GEMINI_EXTRACTOR_MODEL=gemini-3.8-flash\n", encoding="utf-8")
    second = config_mod.load_settings()
    assert second.extractor_model == "gemini-3.8-flash"


def test_foreign_currency_normalization_and_explicit_expense_date(tmp_path: Path) -> None:
    from src.services.currency_service import CurrencyService

    settings = _test_settings(tmp_path)
    fake_client = FakeQueueGeminiClient(
        settings,
        [
            OrchestratorDecision(
                intent=OrchestratorIntent.NEW_EXPENSE,
                reasoning="Foreign currency expense with explicit date.",
            ),
            ExtractionResult(
                items=[
                    ExtractedExpenseItem(
                        amount=15.0,
                        currency="USD",
                        category=ExpenseCategory.SPARE_PARTS,
                        description="Sensor module",
                        expense_date="2026-12-18",
                        date_is_inferred=False,
                        source_evidence="15 USD on 18 Dec 2026",
                        confidence=0.95,
                    )
                ]
            ),
            JudgeAssessment(
                overall_verdict=JudgeVerdict.APPROVE,
                item_audits=[
                    ItemAudit(item_index=0, verdict=JudgeVerdict.APPROVE, adjusted_confidence=0.95)
                ],
            ),
        ],
    )

    currency_service = CurrencyService()
    currency_service._rate_cache["USD"] = (50.25, "live_api")

    pipeline = ExpensePipeline(settings, llm_client=fake_client, currency_service=currency_service)
    emp = pipeline.employees.get_or_create("Nader")
    outcome = pipeline.process_turn(
        employee_id=emp.id,
        user_text="Bought sensor module for 15 USD on 2026-12-18",
    )

    assert len(outcome.saved_expenses) == 1
    saved = outcome.saved_expenses[0]
    assert saved.amount == 15.0
    assert saved.currency == "USD"
    assert saved.exchange_rate == 50.25
    assert saved.amount_egp == 753.75
    assert saved.rate_source == "live_api"
    assert saved.expense_date == "2026-12-18"
    assert "753.75 EGP" in outcome.assistant_reply
