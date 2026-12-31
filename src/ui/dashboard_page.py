"""Finance dashboard, CSV export, receipt preview, and database explorer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import PROJECT_ROOT
from src.services.expense_pipeline import ExpensePipeline


def _resolve_receipt_path(rel_or_abs: str) -> Path:
    path = Path(rel_or_abs)
    return path if path.is_absolute() else PROJECT_ROOT / path


def render_dashboard_page(pipeline: ExpensePipeline) -> None:
    """Render the Expenses Dashboard and Database Viewer."""
    st.header("Expenses Dashboard & Database")

    expenses = pipeline.expenses.list_all()
    pending_reviews = pipeline.reviews.list_by_status("pending")
    failures = pipeline.failures.list_all(only_unresolved=True)

    egp_total = sum(e.amount_egp for e in expenses)
    foreign_count = sum(1 for e in expenses if e.currency.upper() != "EGP")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Approved Total (EGP)", f"{egp_total:,.2f} EGP")
    m2.metric("Saved Expenses", len(expenses))
    m3.metric("Pending Reviews", len(pending_reviews))
    m4.metric("Open Failures", len(failures))
    if foreign_count:
        st.caption(
            f"Includes {foreign_count} foreign-currency expense(s) normalized to EGP for accurate totals and charts."
        )

    st.divider()

    # Filters
    employees = pipeline.employees.list_all()
    emp_options = {"All": None}
    for emp in employees:
        emp_options[emp.name] = emp.id

    categories = ["All", "fuel", "parking", "spare_parts", "meals", "other"]

    f1, f2, f3 = st.columns(3)
    selected_emp_label = f1.selectbox("Filter by Technician", list(emp_options.keys()))
    selected_cat = f2.selectbox("Filter by Category", categories)
    search_query = f3.text_input("Search description", placeholder="e.g., بنزين or parking")

    filtered = pipeline.expenses.list_all(
        employee_id=emp_options[selected_emp_label],
        category=None if selected_cat == "All" else selected_cat,
    )
    if search_query.strip():
        q = search_query.strip().lower()
        filtered = [
            e
            for e in filtered
            if q in e.description.lower() or (e.employee_name and q in e.employee_name.lower())
        ]

    if filtered:
        df = pd.DataFrame([e.model_dump() for e in filtered])

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Spend by Category (EGP)")
            cat_summary = df.groupby("category", as_index=False)["amount_egp"].sum().set_index("category")
            st.bar_chart(cat_summary)
        with c2:
            st.subheader("Spend by Technician (EGP)")
            emp_summary = df.groupby("employee_name", as_index=False)["amount_egp"].sum().set_index("employee_name")
            st.bar_chart(emp_summary)

        st.subheader("Saved Expenses")
        display_cols = [
            "id",
            "expense_date",
            "employee_name",
            "category",
            "amount",
            "currency",
            "amount_egp",
            "exchange_rate",
            "rate_source",
            "description",
            "confidence",
            "receipt_path",
            "created_at",
        ]
        st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

        csv_bytes = df[display_cols].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="Export Filtered Expenses (CSV)",
            data=csv_bytes,
            file_name="tareeq_expenses.csv",
            mime="text/csv",
        )

        with_receipts = [e for e in filtered if e.receipt_path]
        if with_receipts:
            with st.expander("Preview Attached Receipts"):
                selected_exp_id = st.selectbox(
                    "Select expense with receipt",
                    options=[e.id for e in with_receipts],
                    format_func=lambda eid: next(
                        f"#{x.id} — {x.employee_name} — {x.amount:.2f} {x.currency} ({x.description})"
                        for x in with_receipts
                        if x.id == eid
                    ),
                )
                chosen = next(x for x in with_receipts if x.id == selected_exp_id)
                img_path = _resolve_receipt_path(chosen.receipt_path or "")
                if img_path.exists():
                    st.image(str(img_path), caption=f"Receipt for Expense #{chosen.id}", width=420)
                else:
                    st.warning(f"Receipt file missing at `{chosen.receipt_path}`.")
    else:
        st.info("No saved expenses match the current filters yet.")

    st.divider()
    with st.expander("Database Tables Inspector (5 Normalized Tables)"):
        table_choice = st.selectbox(
            "Select table to inspect",
            ["expenses", "review_items", "failures", "submissions", "employees"],
        )
        if table_choice == "expenses":
            rows = [e.model_dump() for e in pipeline.expenses.list_all()]
        elif table_choice == "review_items":
            rows = [r.model_dump() for r in pipeline.reviews.list_by_status(status=None)]
        elif table_choice == "failures":
            rows = [f.model_dump() for f in pipeline.failures.list_all()]
        elif table_choice == "submissions":
            rows = [s.model_dump() for s in pipeline.submissions.list_all()]
        else:
            rows = [emp.model_dump() for emp in pipeline.employees.list_all()]

        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.caption(f"Table `{table_choice}` currently has no rows.")
