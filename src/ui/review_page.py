"""Human-in-the-Loop review queue and failure audit log."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import streamlit as st

from src.config import PROJECT_ROOT
from src.services.expense_pipeline import ExpensePipeline

CATEGORIES = ["fuel", "parking", "spare_parts", "meals", "other"]


def _resolve_receipt_path(rel_or_abs: str) -> Path:
    path = Path(rel_or_abs)
    return path if path.is_absolute() else PROJECT_ROOT / path


def render_review_page(pipeline: ExpensePipeline) -> None:
    """Render pending HITL review items and the persistent failure log."""
    st.header("Human Review Queue & Failure Log")

    pending = pipeline.reviews.list_by_status(status="pending")
    st.subheader(f"Pending Human Review ({len(pending)})")

    if not pending:
        st.success("All flagged expenses have been reviewed!")
    else:
        employees = pipeline.employees.list_all()
        emp_id_to_name = {emp.id: emp.name for emp in employees}
        emp_ids = list(emp_id_to_name.keys())

        for item in pending:
            title = (
                f"Review #{item.id} — {item.employee_name} — "
                f"{item.proposed_category} ({item.proposed_amount or 'amount needed'} {item.proposed_currency})"
            )
            with st.expander(title, expanded=True):
                left, right = st.columns([1, 1])
                with left:
                    st.markdown(f"**Why flagged:** {item.reason}")
                    st.markdown(f"**Question asked:** {item.clarifying_question}")
                    st.markdown(f"**Original message:** `{item.raw_text or '(no text)'}`")
                    if item.receipt_path:
                        img_path = _resolve_receipt_path(item.receipt_path)
                        if img_path.exists():
                            st.image(str(img_path), caption="Attached Receipt", width=360)
                        else:
                            st.warning(f"Receipt file not found: `{item.receipt_path}`")

                with right:
                    with st.form(f"resolve_review_{item.id}"):
                        default_emp_idx = emp_ids.index(item.employee_id) if item.employee_id in emp_ids else 0
                        selected_emp_id = st.selectbox(
                            "Assigned Technician",
                            options=emp_ids,
                            index=default_emp_idx,
                            format_func=lambda eid: emp_id_to_name[eid],
                        )
                        new_tech_name = st.text_input(
                            "Or assign to a new technician (optional)",
                            placeholder="Leave blank to use selected technician above",
                        )

                        amount_default = float(item.proposed_amount) if item.proposed_amount and item.proposed_amount > 0 else 0.0
                        amount = st.number_input(
                            "Confirmed Amount (Original Currency)",
                            min_value=0.0,
                            value=amount_default,
                            step=5.0,
                        )
                        currency = st.text_input("Currency", value=item.proposed_currency or "EGP")
                        manual_rate = st.number_input(
                            "Override Exchange Rate to EGP (0 = auto-fetch live rate)",
                            min_value=0.0,
                            value=0.0,
                            step=0.1,
                            format="%.4f",
                        )
                        cat_idx = CATEGORIES.index(item.proposed_category) if item.proposed_category in CATEGORIES else 4
                        category = st.selectbox("Category", CATEGORIES, index=cat_idx)
                        description = st.text_input("Description", value=item.proposed_description or "")

                        default_date = date.today()
                        if item.proposed_expense_date:
                            try:
                                default_date = date.fromisoformat(item.proposed_expense_date)
                            except ValueError:
                                pass
                        exp_date = st.date_input("Expense Date", value=default_date)
                        note = st.text_input("Resolution Note", value="Verified by finance/human reviewer")

                        b1, b2 = st.columns(2)
                        approve_clicked = b1.form_submit_button("Approve & Save Expense", type="primary")
                        reject_clicked = b2.form_submit_button("Reject / Dismiss")

                        if approve_clicked:
                            if amount <= 0:
                                st.error("Amount must be greater than 0 before saving.")
                            else:
                                target_emp_id = selected_emp_id
                                if new_tech_name.strip():
                                    target_emp_id = pipeline.employees.get_or_create(new_tech_name).id

                                target_currency = currency.strip().upper() or "EGP"
                                conversion = pipeline.currency_service.convert_to_egp(
                                    amount,
                                    target_currency,
                                    override_rate=manual_rate if manual_rate > 0 else None,
                                )
                                if conversion is None:
                                    st.error(
                                        f"Could not convert '{target_currency}' to EGP automatically. "
                                        "Please enter an explicit exchange rate above."
                                    )
                                else:
                                    pipeline.reviews.resolve_and_create_expense(
                                        review_id=item.id,
                                        employee_id=target_emp_id,
                                        amount=conversion.original_amount,
                                        currency=conversion.original_currency,
                                        amount_egp=conversion.amount_egp,
                                        exchange_rate=conversion.exchange_rate,
                                        rate_source=conversion.rate_source,
                                        category=category,
                                        description=description or "Confirmed expense",
                                        expense_date=exp_date.isoformat(),
                                        resolution_note=note,
                                    )
                                    st.success(
                                        f"Review #{item.id} approved ({conversion.amount_egp:.2f} EGP)!"
                                    )
                                    st.rerun()

                        if reject_clicked:
                            pipeline.reviews.reject(item.id, resolution_note=note or "Rejected by reviewer")
                            st.info(f"Review #{item.id} marked as rejected.")
                            st.rerun()

    st.divider()
    st.subheader("Failure Audit Log")
    show_all = st.checkbox("Include resolved failures", value=False)
    failures = pipeline.failures.list_all(only_unresolved=not show_all)

    if not failures:
        st.caption("No failures logged.")
    else:
        for fail in failures:
            status_badge = "Resolved" if fail.resolved else "Open"
            with st.expander(
                f"Failure #{fail.id} [{status_badge}] — Stage: {fail.stage} — {fail.error_type}",
                expanded=not fail.resolved,
            ):
                st.markdown(f"**Technician:** {fail.employee_name or 'Unknown'}")
                st.markdown(f"**Submission ID:** {fail.submission_id or 'N/A'} | **Retries:** {fail.retry_count}")
                st.markdown(f"**Timestamp:** {fail.created_at}")
                st.markdown(f"**Original Text:** `{fail.raw_text or '(none)'}`")
                st.code(fail.error_message, language="text")

                if fail.receipt_path:
                    img_path = _resolve_receipt_path(fail.receipt_path)
                    if img_path.exists():
                        st.image(str(img_path), caption="Preserved Receipt", width=300)

                col_a, col_b = st.columns(2)
                if fail.submission_id and not fail.resolved:
                    if col_a.button("Retry Processing Submission", key=f"retry_fail_{fail.id}"):
                        with st.spinner("Retrying multi-agent pipeline..."):
                            outcome = pipeline.reprocess_submission(
                                fail.submission_id, failure_id=fail.id
                            )
                        if outcome.failure:
                            st.error(outcome.assistant_reply)
                        else:
                            st.success("Submission reprocessed successfully!")
                            st.rerun()
                if not fail.resolved:
                    if col_b.button("Mark Failure Resolved", key=f"resolve_fail_{fail.id}"):
                        pipeline.failures.mark_resolved(fail.id)
                        st.rerun()
