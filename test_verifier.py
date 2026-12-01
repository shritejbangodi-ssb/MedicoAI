from llm_service import DischargeExplanation, MedicineItem, TranslatedLine
from verifier import inject_simulated_hallucination, verify_explanation


SAMPLE_SOURCE = """
DISCHARGE SUMMARY
Diagnosis: Acute Appendicitis
Medications:
1. Tab. Pantoprazole 40 mg - 1 tab in the morning before breakfast for 7 days.
2. Tab. Paracetamol 500 mg - 1 tablet SOS for pain.
3. Oral rehydration salts - As directed for hydration.
Danger Signs: High fever, severe abdominal pain.
"""


def _build_explanation(meds):
    return DischargeExplanation(
        summary_lines=[
            TranslatedLine(
                text_regional="ನಿಮಗೆ ಅಪೆಂಡಿಕ್ಸ್ ಶಸ್ತ್ರಚಿಕಿತ್ಸೆ ಮಾಡಲಾಗಿದೆ.",
                source_sentence="Diagnosis: Acute Appendicitis",
            )
        ],
        allergies_regional=[],
        medicine_timetable=meds,
        danger_signs=[
            TranslatedLine(
                text_regional="ತೀವ್ರ ಜ್ವರ ಬಂದರೆ ತಕ್ಷಣ ಆಸ್ಪತ್ರೆಗೆ ಬನ್ನಿ.",
                source_sentence="Danger Signs: High fever, severe abdominal pain.",
            )
        ],
    )


def test_valid_medicines_and_as_directed_pass():
    meds = [
        MedicineItem(
            drug_name_regional="ಪ್ಯಾಂಟೋಪ್ರಜೋಲ್",
            english_drug_name="Pantoprazole",
            dose_regional="40 mg",
            english_dose="40 mg",
            morning="1 ಮಾತ್ರೆ",
            afternoon="—",
            night="—",
            duration_regional="7 ದಿನಗಳು",
            source_sentence="Tab. Pantoprazole 40 mg - 1 tab in the morning before breakfast for 7 days.",
        ),
        MedicineItem(
            drug_name_regional="ಪ್ಯಾರಾಸಿಟಮಾಲ್",
            english_drug_name="Paracetamol",
            dose_regional="500 mg",
            english_dose="500 mg",
            morning="1 ಮಾತ್ರೆ",
            afternoon="—",
            night="—",
            duration_regional="ಅಗತ್ಯವಿದ್ದರೆ",
            source_sentence="Tab. Paracetamol 500 mg - 1 tablet SOS for pain.",
        ),
        MedicineItem(
            drug_name_regional="ಓಆರ್‌ಎಸ್",
            english_drug_name="Oral rehydration salts",
            dose_regional="ಸೂಚಿಸಿದಂತೆ",
            english_dose="As directed",
            morning="—",
            afternoon="—",
            night="—",
            duration_regional="ಅಗತ್ಯವಿದ್ದರೆ",
            source_sentence="Oral rehydration salts - As directed for hydration.",
        ),
    ]
    exp = _build_explanation(meds)
    result = verify_explanation(exp, SAMPLE_SOURCE)
    assert result["all_verified"] is True
    assert result["flagged_items"] == []
    assert len(result["item_results"]) == 3


def test_simulated_hallucination_is_caught():
    meds = [
        MedicineItem(
            drug_name_regional="ಪ್ಯಾರಾಸಿಟಮಾಲ್",
            english_drug_name="Paracetamol",
            dose_regional="500 mg",
            english_dose="500 mg",
            morning="1",
            afternoon="—",
            night="—",
            duration_regional="5 days",
            source_sentence="Tab. Paracetamol 500 mg - 1 tablet SOS for pain.",
        )
    ]
    exp = inject_simulated_hallucination(_build_explanation(meds), "kn")
    result = verify_explanation(exp, SAMPLE_SOURCE)
    assert result["all_verified"] is False
    assert len(result["flagged_items"]) == 1
    assert result["flagged_items"][0]["english_drug_name"] == "Amoxicillin"
    assert result["flagged_items"][0]["english_dose"] == "500 mg"


def test_wrong_dose_is_caught():
    meds = [
        MedicineItem(
            drug_name_regional="ಪ್ಯಾರಾಸಿಟಮಾಲ್",
            english_drug_name="Paracetamol",
            dose_regional="650 mg",
            english_dose="650 mg",
            morning="1",
            afternoon="—",
            night="—",
            duration_regional="5 days",
            source_sentence="Tab. Paracetamol 500 mg",
        )
    ]
    exp = _build_explanation(meds)
    result = verify_explanation(exp, SAMPLE_SOURCE)
    assert result["all_verified"] is False
    assert len(result["flagged_items"]) == 1
    assert "650 mg" in result["flagged_items"][0]["reason"]
