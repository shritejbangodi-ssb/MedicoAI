import re
from typing import Any, Dict, List, Tuple
from rapidfuzz import fuzz
from llm_service import DischargeExplanation, MedicineItem


DOSE_REGEX = re.compile(
    r"(\d+(?:\.\d+)?)\s*(mg|ml|mcg|g|iu|units|tab|tabs|tablet|tablets|cap|caps|drops|tsp|puff|puffs|sachet|sachets)\b",
    re.IGNORECASE,
)

UNIT_ALIASES = {
    "tab": "tab",
    "tabs": "tab",
    "tablet": "tab",
    "tablets": "tab",
    "cap": "cap",
    "caps": "cap",
    "puff": "puff",
    "puffs": "puff",
    "sachet": "sachet",
    "sachets": "sachet",
    "unit": "units",
    "units": "units",
}

DRUG_MATCH_THRESHOLD = 85.0

SIMULATED_DRUG_LABELS = {
    "kn": "ಅಮೋಕ್ಸಿಸಿಲಿನ್ (Amoxicillin)",
    "hi": "एमोक्सिसिलिन (Amoxicillin)",
    "ta": "அமாக்சிசிலின் (Amoxicillin)",
    "te": "అమోక్సిసిలిన్ (Amoxicillin)",
}


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _extract_doses(text: str) -> List[Tuple[str, str]]:
    """Extract normalized (numeric_value, canonical_unit) tuples from text."""
    matches = DOSE_REGEX.findall(text or "")
    normalized: List[Tuple[str, str]] = []
    for num_str, unit in matches:
        # Normalize '500.0' -> '500' while keeping '2.5' -> '2.5'
        try:
            num_val = float(num_str)
            clean_num = str(int(num_val)) if num_val.is_integer() else str(num_val)
        except ValueError:
            clean_num = num_str
        clean_unit = UNIT_ALIASES.get(unit.lower(), unit.lower())
        normalized.append((clean_num, clean_unit))
    return normalized


def inject_simulated_hallucination(
    explanation: DischargeExplanation, language_code: str = "kn"
) -> DischargeExplanation:
    """Inject a fake 'Amoxicillin 500 mg' medicine item for live safety-alert demos."""
    fake_item = MedicineItem(
        drug_name_regional=SIMULATED_DRUG_LABELS.get(language_code, "Amoxicillin"),
        english_drug_name="Amoxicillin",
        dose_regional="500 mg",
        english_dose="500 mg",
        morning="1",
        afternoon="—",
        night="1",
        duration_regional="5 days",
        source_sentence="[SIMULATED HALLUCINATION: Not present in source report]",
    )
    updated_timetable = list(explanation.medicine_timetable) + [fake_item]
    return explanation.model_copy(update={"medicine_timetable": updated_timetable})


def verify_explanation(
    explanation: DischargeExplanation,
    source_english_text: str,
) -> Dict[str, Any]:
    """
    Cross-check every medicine's english_drug_name (rapidfuzz partial_ratio >= 85)
    and english_dose (regex) against the extracted English discharge summary.
    """
    norm_source = _normalize_text(source_english_text)
    source_doses = set(_extract_doses(source_english_text))

    item_results: List[Dict[str, Any]] = []
    flagged_items: List[Dict[str, Any]] = []

    for item in explanation.medicine_timetable:
        drug_name = (item.english_drug_name or "").strip()
        dose_str = (item.english_dose or "").strip()

        if not drug_name or not norm_source:
            drug_score = 0.0
        else:
            drug_score = float(fuzz.partial_ratio(_normalize_text(drug_name), norm_source))

        drug_verified = drug_score >= DRUG_MATCH_THRESHOLD

        # Dose verification: allow 'As directed' (or no numeric dose) to pass on drug name alone
        extracted_item_doses = _extract_doses(dose_str)
        if _normalize_text(dose_str) in {"", "as directed", "n/a", "none"} or not extracted_item_doses:
            dose_verified = True
        else:
            dose_verified = all(d in source_doses for d in extracted_item_doses)

        verified = drug_verified and dose_verified
        reasons: List[str] = []
        if not drug_verified:
            reasons.append(
                f"Drug '{drug_name}' not found in source report (match score: {drug_score:.0f}%)"
            )
        if not dose_verified:
            reasons.append(
                f"Dose '{dose_str}' not found in source report"
            )

        reason_text = "; ".join(reasons) if reasons else None

        result_entry = {
            "english_drug_name": drug_name,
            "english_dose": dose_str,
            "verified": verified,
            "drug_score": round(drug_score, 1),
            "dose_verified": dose_verified,
            "reason": reason_text,
        }
        item_results.append(result_entry)

        if not verified:
            flagged_items.append(result_entry)

    all_verified = len(flagged_items) == 0
    overall_score = (
        round(sum(r["drug_score"] for r in item_results) / len(item_results), 1)
        if item_results
        else 100.0
    )

    return {
        "all_verified": all_verified,
        "overall_score": overall_score,
        "flagged_items": flagged_items,
        "item_results": item_results,
    }
