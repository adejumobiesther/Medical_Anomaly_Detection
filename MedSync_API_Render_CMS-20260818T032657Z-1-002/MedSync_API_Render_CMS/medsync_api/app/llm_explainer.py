from __future__ import annotations

import json
import os
import re
from typing import Any

from huggingface_hub import InferenceClient


def _to_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _score_strength(score: Any) -> str:
    value = _to_float(score)

    if value is None:
        return "unavailable"
    if value < 0.25:
        return "low"
    if value < 0.50:
        return "mild"
    if value < 0.75:
        return "moderate"
    return "strong"


def _z_phrase(z: Any) -> str | None:
    value = _to_float(z)

    if value is None:
        return None

    magnitude = abs(value)

    if magnitude < 0.5:
        return "broadly similar to peers"

    if magnitude < 1.5:
        degree = "somewhat"
    elif magnitude < 3.0:
        degree = "notably"
    else:
        degree = "substantially"

    direction = (
        "higher than peers"
        if value > 0
        else "lower than peers"
    )

    return f"{degree} {direction}"


def _build_deterministic_explanation(
    provider_record: dict[str, Any],
    reference_metadata: dict[str, Any],
) -> dict[str, Any]:
    """
    Interpret MedSync evidence deterministically.

    Gemma does not decide which evidence is important and does not interpret
    raw z-scores, percentiles, HCPCS shares, or payment ratios.
    """

    views = provider_record.get("views", {}) or {}

    billing_score = _to_float(
        provider_record.get("service_billing_score")
    )
    utilization_score = _to_float(
        provider_record.get("service_utilization_score")
    )
    financial_score = _to_float(
        provider_record.get("financial_payment_score")
    )

    ranked = [
        ("Service Billing Pattern", billing_score),
        ("Service Utilization Pattern", utilization_score),
        ("Financial Payment Pattern", financial_score),
    ]

    ranked = [
        (name, score)
        for name, score in ranked
        if score is not None
    ]

    ranked.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    strongest_name = (
        ranked[0][0]
        if ranked
        else "Available MedSync evidence"
    )

    stands_out: list[str] = []
    does_not_stand_out: list[str] = []
    review: list[str] = []

    # ---------------------------------------------------------
    # Service Utilization Pattern
    # ---------------------------------------------------------
    utilization = views.get("service_utilization", {}) or {}

    if utilization.get("valid"):
        utilization_strength = _score_strength(
            utilization_score
        )

        peer_z = utilization.get(
            "peer_z_scores",
            {},
        ) or {}

        total_phrase = _z_phrase(
            peer_z.get("log_total_services")
        )

        services_phrase = _z_phrase(
            peer_z.get(
                "log_services_per_summed_beneficiary"
            )
        )

        days_phrase = _z_phrase(
            peer_z.get(
                "log_beneficiary_days_per_summed_beneficiary"
            )
        )

        if utilization_strength in {
            "moderate",
            "strong",
        }:
            if services_phrase:
                stands_out.append(
                    "Services relative to beneficiary counts "
                    "in the submitted service records are "
                    f"{services_phrase}."
                )

            if (
                total_phrase
                and total_phrase
                != "broadly similar to peers"
            ):
                stands_out.append(
                    "Overall service volume is "
                    f"{total_phrase}."
                )

            if (
                days_phrase
                and days_phrase
                != "broadly similar to peers"
            ):
                stands_out.append(
                    "Beneficiary days relative to beneficiary "
                    "counts are "
                    f"{days_phrase}."
                )

        if total_phrase == "broadly similar to peers":
            does_not_stand_out.append(
                "Overall service volume is broadly "
                "similar to peers."
            )

        if days_phrase == "broadly similar to peers":
            does_not_stand_out.append(
                "Beneficiary days relative to beneficiary "
                "counts are broadly similar to peers."
            )

        review.append(
            "Review the source records and aggregation "
            "behind the utilization measures that differ "
            "most from peers."
        )

    # ---------------------------------------------------------
    # Financial Payment Pattern
    # ---------------------------------------------------------
    financial = views.get("financial_payment", {}) or {}

    if financial.get("valid"):
        financial_strength = _score_strength(
            financial_score
        )

        percentile = _to_float(
            financial.get(
                "payment_to_charge_peer_percentile"
            )
        )

        if (
            financial_strength
            in {"moderate", "strong"}
            and percentile is not None
        ):
            percentile_pct = percentile * 100

            if percentile > 0.5:
                stands_out.append(
                    "The payment-to-charge ratio is higher "
                    "than about "
                    f"{percentile_pct:.1f}% of comparable "
                    "providers in the matched peer group."
                )

            elif percentile < 0.5:
                stands_out.append(
                    "The payment-to-charge ratio is lower "
                    "than about "
                    f"{100 - percentile_pct:.1f}% of "
                    "comparable providers in the matched "
                    "peer group."
                )

            else:
                does_not_stand_out.append(
                    "The payment-to-charge ratio is near "
                    "the middle of the matched peer "
                    "distribution."
                )

        if financial_strength == "low":
            does_not_stand_out.append(
                "The Financial Payment Pattern has a low "
                "MedSync anomaly score."
            )

        if financial_strength in {
            "moderate",
            "strong",
        }:
            review.append(
                "If the financial pattern is relevant to "
                "the review, examine the submitted charge "
                "and payment records behind the ratio."
            )

    # ---------------------------------------------------------
    # Service Billing Pattern
    # ---------------------------------------------------------
    billing = views.get("service_billing", {}) or {}

    if billing.get("valid"):
        billing_strength = _score_strength(
            billing_score
        )

        if billing_strength == "low":
            does_not_stand_out.append(
                "The overall Service Billing Pattern has a "
                "low MedSync anomaly score. Individual "
                "service-code share differences are context, "
                "not a major MedSync finding."
            )

        elif billing_strength in {
            "moderate",
            "strong",
        }:
            stands_out.append(
                "The overall mix of billed service codes "
                "differs meaningfully from the matched "
                "peer service mix."
            )

            review.append(
                "Review the service-code mix that contributes "
                "most to the billing-pattern difference."
            )

    # ---------------------------------------------------------
    # Deterministic headline
    # ---------------------------------------------------------
    if strongest_name == "Service Utilization Pattern":
        headline = (
            "Service utilization is the main behavior that "
            "stands out relative to comparable providers."
        )

    elif strongest_name == "Financial Payment Pattern":
        headline = (
            "Financial payment behavior is the main pattern "
            "that stands out relative to comparable providers."
        )

    elif strongest_name == "Service Billing Pattern":
        headline = (
            "The billing service mix is the main pattern that "
            "stands out relative to comparable providers."
        )

    else:
        headline = (
            "MedSync identified peer-relative behavioral "
            "differences."
        )

    # ---------------------------------------------------------
    # Deterministic summary
    # ---------------------------------------------------------
    summary_parts: list[str] = []

    if utilization_score is not None:
        summary_parts.append(
            "Service utilization shows "
            f"{_score_strength(utilization_score)} "
            "peer-relative anomaly evidence."
        )

    if financial_score is not None:
        summary_parts.append(
            "Financial payment behavior shows "
            f"{_score_strength(financial_score)} "
            "peer-relative anomaly evidence."
        )

    if billing_score is not None:
        summary_parts.append(
            "The billing pattern shows "
            f"{_score_strength(billing_score)} "
            "peer-relative anomaly evidence."
        )

    summary = " ".join(summary_parts)

    return {
        "headline": headline,
        "summary": summary,
        "what_stands_out": stands_out,
        "what_does_not_stand_out": (
            does_not_stand_out
        ),
        "suggested_review": list(
            dict.fromkeys(review)
        ),
        "important_context": (
            "MedSync identifies behavior that is unusual "
            "relative to peers. It does not determine fraud, "
            "waste, abuse, wrongdoing, medical necessity, "
            "coding correctness, or intent."
        ),
        "_gemma_input": {
            "headline": headline,
            "summary": summary,
            "strongest_view": strongest_name,
            "peer_group": provider_record.get(
                "peer_group"
            ),
            "reference_name": reference_metadata.get(
                "name"
            ),
        },
    }


def _polish_headline_and_summary_with_gemma(
    deterministic: dict[str, Any],
    token: str,
    model: str,
) -> tuple[str, str]:
    """
    Gemma improves readability only.

    Gemma receives no raw MedSync statistics here. It cannot reinterpret
    z-scores, HCPCS shares, peer percentiles, or payment ratios.
    """

    source = deterministic["_gemma_input"]

    client = InferenceClient(
        api_key=token,
        provider="auto",
    )

    instructions = """
You are the plain-language writing layer for MedSync.

Rewrite only the supplied headline and summary so a non-technical
healthcare reader can understand them.

Rules:
- Preserve the exact meaning.
- Do not add new facts.
- Do not add numbers, percentages, service codes, clinical claims,
  or new comparisons.
- Do not move evidence between billing, utilization, and financial
  categories.
- Keep the supplied strongest_view as the main emphasis.
- "Anomaly" means unusual relative to peers, not fraud or wrongdoing.
- Do not infer fraud, waste, abuse, medical necessity, coding errors,
  inappropriate care, or intent.
- Keep the headline to one short sentence.
- Keep the summary to two or three short sentences.

Return valid JSON with exactly these fields:
{
  "headline": "...",
  "summary": "..."
}

MEDSYNC TEXT TO REWRITE:
""".strip()

    prompt = (
        instructions
        + "\n\n"
        + json.dumps(
            source,
            indent=2,
            default=str,
        )
    )

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        max_tokens=180,
        temperature=0.0,
    )

    content = (
        completion
        .choices[0]
        .message
        .content
    )

    if not content:
        return (
            deterministic["headline"],
            deterministic["summary"],
        )

    cleaned = content.strip()

    if cleaned.startswith("```json"):
        cleaned = cleaned[
            len("```json"):
        ].strip()

    elif cleaned.startswith("```"):
        cleaned = cleaned[
            len("```"):
        ].strip()

    if cleaned.endswith("```"):
        cleaned = cleaned[:-3].strip()

    try:
        parsed = json.loads(cleaned)

        headline = str(
            parsed.get("headline", "")
        ).strip()

        summary = str(
            parsed.get("summary", "")
        ).strip()

        # Gemma is instructed not to add numbers. If it does,
        # reject the rewrite and keep deterministic text.
        if (
            re.search(r"\d", headline)
            or re.search(r"\d", summary)
        ):
            return (
                deterministic["headline"],
                deterministic["summary"],
            )

        if not headline or not summary:
            return (
                deterministic["headline"],
                deterministic["summary"],
            )

        return headline, summary

    except (
        json.JSONDecodeError,
        TypeError,
        ValueError,
    ):
        return (
            deterministic["headline"],
            deterministic["summary"],
        )


def explain_provider(
    provider_record: dict[str, Any],
    reference_metadata: dict[str, Any],
) -> dict[str, Any]:
    """
    Generate a safe plain-language MedSync explanation.

    Python interprets all evidence first.
    Gemma only polishes the deterministic headline and summary.

    Environment variables:
        HF_TOKEN
        MEDSYNC_LLM_MODEL

    Recommended model:
        google/gemma-3-4b-it
    """

    deterministic = (
        _build_deterministic_explanation(
            provider_record=provider_record,
            reference_metadata=reference_metadata,
        )
    )

    token = os.getenv("HF_TOKEN")
    model = os.getenv(
        "MEDSYNC_LLM_MODEL",
        "google/gemma-3-4b-it",
    )

    if token and model:
        try:
            (
                headline,
                summary,
            ) = (
                _polish_headline_and_summary_with_gemma(
                    deterministic=deterministic,
                    token=token,
                    model=model,
                )
            )

            deterministic["headline"] = headline
            deterministic["summary"] = summary

        except Exception:
            # Gemma failure must never break the explanation.
            # The deterministic explanation remains valid.
            pass

    deterministic.pop(
        "_gemma_input",
        None,
    )

    return deterministic