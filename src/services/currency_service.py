"""Deterministic currency normalization service converting expenses to EGP."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# Conservative fallback rates to EGP when live FX lookup is offline/unavailable.
FALLBACK_RATES_TO_EGP: dict[str, float] = {
    "EGP": 1.0,
    "USD": 50.0,
    "EUR": 54.0,
    "GBP": 63.0,
    "SAR": 13.3,
    "AED": 13.6,
    "KWD": 162.0,
}


@dataclass(frozen=True)
class CurrencyConversion:
    original_amount: float
    original_currency: str
    amount_egp: float
    exchange_rate: float
    rate_source: str


class CurrencyService:
    """Fetches live exchange rates (with in-memory cache + fallback) and converts to EGP."""

    def __init__(self, timeout_seconds: float = 4.0) -> None:
        self.timeout_seconds = timeout_seconds
        self._rate_cache: dict[str, tuple[float, str]] = {"EGP": (1.0, "identity")}

    def get_rate_to_egp(self, currency: str) -> Optional[tuple[float, str]]:
        """Return `(rate_to_egp, rate_source)` or `None` if currency is unknown and unconvertible."""
        code = (currency or "EGP").strip().upper()
        if not code or code == "UNKNOWN":
            return None
        if code == "EGP":
            return 1.0, "identity"
        if code in self._rate_cache:
            return self._rate_cache[code]

        live_rate = self._fetch_live_rate(code)
        if live_rate is not None:
            self._rate_cache[code] = (live_rate, "live_api")
            return live_rate, "live_api"

        if code in FALLBACK_RATES_TO_EGP:
            fallback = FALLBACK_RATES_TO_EGP[code]
            self._rate_cache[code] = (fallback, "fallback_config")
            return fallback, "fallback_config"

        return None

    def convert_to_egp(
        self,
        amount: float,
        currency: str,
        override_rate: Optional[float] = None,
    ) -> Optional[CurrencyConversion]:
        """Convert `amount` in `currency` to EGP deterministically."""
        code = (currency or "EGP").strip().upper()
        if override_rate is not None and override_rate > 0:
            rate = float(override_rate)
            source = "identity" if code == "EGP" else "manual_rate"
        else:
            resolved = self.get_rate_to_egp(code)
            if resolved is None:
                return None
            rate, source = resolved

        amount_egp = round(float(amount) * rate, 2)
        return CurrencyConversion(
            original_amount=round(float(amount), 2),
            original_currency=code,
            amount_egp=amount_egp,
            exchange_rate=round(rate, 6),
            rate_source=source,
        )

    def _fetch_live_rate(self, currency_code: str) -> Optional[float]:
        """Query open.er-api.com for live rate to EGP without requiring an API key."""
        url = f"https://open.er-api.com/v6/latest/{currency_code}"
        try:
            resp = requests.get(url, timeout=self.timeout_seconds)
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("result") != "success":
                return None
            rates = payload.get("rates") or {}
            egp_rate = rates.get("EGP")
            if isinstance(egp_rate, (int, float)) and egp_rate > 0:
                return float(egp_rate)
        except Exception as exc:
            logger.warning("Live FX lookup failed for %s -> EGP: %s", currency_code, exc)
        return None
