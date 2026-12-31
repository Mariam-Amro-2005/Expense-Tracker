"""Sidebar technician selector, live metrics, and environment status."""

from __future__ import annotations

import streamlit as st

from src.services.expense_pipeline import ExpensePipeline


def render_sidebar(pipeline: ExpensePipeline) -> int:
    """Render sidebar controls and return the selected `employee_id`."""
    with st.sidebar:
        st.title("Tareeq Field Services")
        st.caption("AI Expense Tracker")

        if not pipeline.settings.has_api_key:
            st.error(
                "GEMINI_API_KEY is not set in `.env`. Add your key to enable AI extraction."
            )
        else:
            st.success("Gemini API key loaded")
            st.caption(
                f"Orchestrator: `{pipeline.settings.orchestrator_model}`  \n"
                f"Extractor: `{pipeline.settings.extractor_model}`  \n"
                f"Judge: `{pipeline.settings.judge_model}`"
            )

        st.divider()
        st.subheader("Active Technician")

        employees = pipeline.employees.list_all()
        if not employees:
            default_emp = pipeline.employees.get_or_create("Unassigned Technician")
            employees = [default_emp]

        id_to_name = {emp.id: emp.name for emp in employees}
        emp_ids = list(id_to_name.keys())

        current_id = st.session_state.get("active_employee_id")
        if current_id not in id_to_name:
            current_id = emp_ids[0]
            st.session_state["active_employee_id"] = current_id

        selected_id = st.selectbox(
            "Select technician",
            options=emp_ids,
            index=emp_ids.index(current_id),
            format_func=lambda eid: id_to_name[eid],
            key="sidebar_employee_select",
        )
        st.session_state["active_employee_id"] = selected_id

        with st.expander("Add new technician"):
            with st.form("add_technician_form", clear_on_submit=True):
                new_name = st.text_input("Technician full name", placeholder="e.g., Karim Hassan")
                submitted = st.form_submit_button("Add & Select")
                if submitted:
                    if new_name.strip():
                        created = pipeline.employees.get_or_create(new_name)
                        st.session_state["active_employee_id"] = created.id
                        st.success(f"Selected {created.name}")
                        st.rerun()
                    else:
                        st.warning("Please enter a valid technician name.")

        st.divider()
        st.subheader("Live Snapshot")
        all_expenses = pipeline.expenses.list_all()
        pending_reviews = pipeline.reviews.list_by_status("pending")
        unresolved_failures = pipeline.failures.list_all(only_unresolved=True)

        col1, col2 = st.columns(2)
        col1.metric("Expenses", len(all_expenses))
        col2.metric("Pending Review", len(pending_reviews))
        st.metric("Unresolved Failures", len(unresolved_failures))

        return selected_id
