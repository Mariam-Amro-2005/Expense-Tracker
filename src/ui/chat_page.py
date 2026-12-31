"""Technician chat page supporting text, receipt photos, and inline HITL clarification."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.schemas.db_schemas import PipelineOutcome
from src.services.expense_pipeline import ExpensePipeline


def _render_outcome_badges(outcome: PipelineOutcome) -> None:
    if outcome.saved_expenses:
        st.success(f"Saved {len(outcome.saved_expenses)} expense(s) to database.")
    if outcome.resolved_reviews:
        st.success(f"Resolved {len(outcome.resolved_reviews)} pending review item(s).")
    if outcome.flagged_reviews:
        st.warning(
            f"{len(outcome.flagged_reviews)} item(s) need human confirmation before saving to payouts."
        )
    if outcome.failure is not None:
        st.error(
            f"Processing issue (Failure #{outcome.failure.id} at `{outcome.failure.stage}`). "
            "Your input was preserved safely."
        )


def render_chat_page(pipeline: ExpensePipeline, active_employee_id: int) -> None:
    """Render the multimodal expense chat interface."""
    st.header("Technician Expense Chat")
    st.caption(
        "Write an expense in Arabic or English (e.g., 'دفعت 120 بنزين'), attach a receipt photo, or both."
    )

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "أهلاً بك! Welcome to Tareeq Expense Tracker.\n\n"
                    "Send your expense message (for example: `دفعت 120 بنزين` or multiple expenses in one message) "
                    "and/or attach a receipt image using the paperclip icon below."
                ),
                "image_bytes": None,
                "outcome": None,
            }
        ]

    # Show any open review items for the active technician right above chat
    open_reviews = pipeline.reviews.list_by_status(
        status="pending", employee_id=active_employee_id
    )
    if open_reviews:
        with st.container(border=True):
            st.markdown(f"**Pending Clarification ({len(open_reviews)})**")
            for rev in open_reviews[:3]:
                st.markdown(f"- **Review #{rev.id}**: {rev.clarifying_question}")
            st.caption("Reply in the chat box below to confirm, or resolve in the Review Queue tab.")

    # Render chat history
    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            if msg.get("image_bytes"):
                st.image(msg["image_bytes"], width=280)
            if msg.get("content"):
                st.markdown(msg["content"])
            outcome_data: dict[str, Any] | None = msg.get("outcome")
            if outcome_data:
                _render_outcome_badges(PipelineOutcome.model_validate(outcome_data))

    submission = st.chat_input(
        "Describe your expense or attach a receipt photo...",
        accept_file=True,
        file_type=["jpg", "jpeg", "png", "webp"],
    )

    if submission is None:
        return

    user_text = (submission.text or "").strip() if hasattr(submission, "text") else str(submission).strip()
    uploaded_files = list(getattr(submission, "files", []) or [])

    receipt_bytes: bytes | None = None
    receipt_filename = "receipt.jpg"
    if uploaded_files:
        first_file = uploaded_files[0]
        receipt_bytes = first_file.getvalue()
        receipt_filename = getattr(first_file, "name", "receipt.jpg") or "receipt.jpg"

    if not user_text and receipt_bytes is None:
        return

    st.session_state["chat_messages"].append(
        {
            "role": "user",
            "content": user_text or "(Receipt image attached)",
            "image_bytes": receipt_bytes,
            "outcome": None,
        }
    )

    with st.chat_message("user"):
        if receipt_bytes is not None:
            st.image(receipt_bytes, width=280)
        st.markdown(user_text or "(Receipt image attached)")

    with st.chat_message("assistant"):
        with st.spinner("Analyzing expense with Orchestrator, Extractor, and Judge..."):
            outcome = pipeline.process_turn(
                employee_id=active_employee_id,
                user_text=user_text,
                receipt_bytes=receipt_bytes,
                receipt_filename=receipt_filename,
            )

        if outcome.employee_id != active_employee_id:
            st.session_state["active_employee_id"] = outcome.employee_id

        st.markdown(outcome.assistant_reply)
        _render_outcome_badges(outcome)

        if len(uploaded_files) > 1:
            st.info(
                f"Note: {len(uploaded_files)} files were attached; processed `{receipt_filename}` on this turn. "
                "Please send additional receipts one at a time."
            )

    st.session_state["chat_messages"].append(
        {
            "role": "assistant",
            "content": outcome.assistant_reply,
            "image_bytes": None,
            "outcome": outcome.model_dump(),
        }
    )
    st.rerun()
