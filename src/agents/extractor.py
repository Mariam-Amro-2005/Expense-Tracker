"""Agent 2: Unified Multimodal Expense Extractor."""

from __future__ import annotations

from datetime import date
from typing import Optional

from src.agents.llm_client import GeminiClient
from src.schemas.agent_schemas import ExtractionResult

EXTRACTOR_SYSTEM_PROMPT = """
You are the Multimodal Expense Extractor Agent for Tareeq Field Services in Egypt.
Technicians submit expenses in Egyptian Arabic, Modern Standard Arabic, Franco-Arabic, English, receipt photos, or both combined.

Core extraction rules:
1. Extract EVERY distinct expense into its own item in `items` (e.g., if a message lists fuel + parking + meal, emit 3 separate items).
2. Read BOTH the message text AND the attached receipt image together so cross-modal context is preserved. Do not double-count an expense mentioned in text if the attached receipt is clearly for that same single item; if text mentions extra items not on the receipt, include them too.
3. NEVER GUESS AN AMOUNT. If the amount is missing, cut off, blurry, illegible, or contradictory (e.g. two different totals without clarity), set `amount = null`, `needs_review = True`, explain why in `ambiguity_reason`, and write a clear `clarifying_question`.
4. Categories MUST be one of: `fuel`, `parking`, `spare_parts`, `meals`, `other`.
   - Egyptian clues: بنزين / سولار / تفويل -> fuel; ركنة / جراج / سايس / باركينج -> parking; قطع غيار / مسمار / فلتر / كابل -> spare_parts; غدا / فطار / أكل / شاي / قهوة / وجبة -> meals.
5. Currency defaults to `EGP` (جنيه / ج.م / LE) for Egyptian context unless another currency (USD, $, SAR, EUR, AED, GBP, etc.) is clearly shown. Extract the original amount and original currency code as written; do NOT convert currencies yourself. If an amount has a symbol/currency that is genuinely ambiguous, set `currency = "UNKNOWN"` and `needs_review = True`.
6. Expense date priority: ALWAYS inspect BOTH the receipt image AND the message text for a date (e.g., `DD/MM/YYYY`, `YYYY-MM-DD`, `30 Dec 2026`, Arabic numerals `٣٠/١٢/٢٠٢٦`, or clear relative dates like "yesterday"/"أمس" resolved against Today's reference date). Whenever an expense date is present or clearly indicated, convert it to `YYYY-MM-DD` in `expense_date` and set `date_is_inferred = False`. Only leave `expense_date = null` and `date_is_inferred = True` if NO date is provided anywhere in text or receipt.
7. Provide exact `source_evidence` (quoted text or specific receipt line) and an honest `confidence` score (0.0 to 1.0).
""".strip()


class MultimodalExtractorAgent:
    """Extracts 0..N structured expenses from text, receipt images, or both."""

    def __init__(self, llm_client: GeminiClient, model: str) -> None:
        self.llm_client = llm_client
        self.model = model

    def extract(
        self,
        *,
        user_text: str,
        image_bytes: Optional[bytes] = None,
        image_mime_type: Optional[str] = None,
        judge_feedback: Optional[str] = None,
    ) -> tuple[ExtractionResult, int]:
        today_iso = date.today().isoformat()
        parts: list[object] = []
        if image_bytes and image_mime_type:
            parts.append(self.llm_client.build_image_part(image_bytes, image_mime_type))

        prompt_sections = [
            f"Today's reference date: {today_iso}",
            f"Technician message text:\n{user_text.strip() or '(no text provided; inspect the attached receipt image)'}",
        ]
        if judge_feedback:
            prompt_sections.append(
                f"Auditor feedback from previous attempt (fix these issues carefully):\n{judge_feedback}"
            )

        parts.append("\n\n".join(prompt_sections))

        return self.llm_client.generate_structured(
            model=self.model,
            system_instruction=EXTRACTOR_SYSTEM_PROMPT,
            contents=parts,
            response_schema=ExtractionResult,
            temperature=0.0,
        )
