"""Streamlit entry point for Tareeq Field Services AI Expense Tracker."""

from __future__ import annotations

import logging

import streamlit as st

from src.config import load_settings
from src.services.expense_pipeline import ExpensePipeline
from src.ui.chat_page import render_chat_page
from src.ui.dashboard_page import render_dashboard_page
from src.ui.review_page import render_review_page
from src.ui.sidebar import render_sidebar

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def main() -> None:
    st.set_page_config(
        page_title="Tareeq Expense Tracker",
        page_icon="🧾",
        layout="wide",
    )

    settings = load_settings()
    pipeline = ExpensePipeline(settings)

    active_employee_id = render_sidebar(pipeline)

    pending_count = len(pipeline.reviews.list_by_status("pending"))
    failure_count = len(pipeline.failures.list_all(only_unresolved=True))

    tab_chat, tab_dashboard, tab_review = st.tabs(
        [
            "Technician Chat",
            "Expenses Dashboard & DB",
            f"Review Queue ({pending_count}) & Failures ({failure_count})",
        ]
    )

    with tab_chat:
        render_chat_page(pipeline, active_employee_id)

    with tab_dashboard:
        render_dashboard_page(pipeline)

    with tab_review:
        render_review_page(pipeline)


if __name__ == "__main__":
    main()
