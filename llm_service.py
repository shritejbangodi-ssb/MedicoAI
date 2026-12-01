import os
from pydantic import BaseModel, Field
from google import genai
from google.genai import types


LANGUAGE_MAP = {
    "kn": "Kannada (ಕನ್ನಡ)",
    "hi": "Hindi (हिन्दी)",
    "ta": "Tamil (தமிழ்)",
    "te": "Telugu (తెలుగు)",
}


class TranslatedLine(BaseModel):
    text_regional: str = Field(
        description="Simple, patient-friendly sentence in the target regional language."
    )
    source_sentence: str = Field(
        description="Exact verbatim English sentence or phrase from the source discharge summary supporting this statement."
    )


class MedicineItem(BaseModel):
    drug_name_regional: str = Field(
        description="Medicine name written clearly in the target regional script (with English name in parentheses if helpful for clarity)."
    )
    english_drug_name: str = Field(
        description="Exact English drug/medicine name as it appears in the discharge summary."
    )
    dose_regional: str = Field(
        description="Dose in the target regional language (e.g., '500 mg' or '1 ಮಾತ್ರೆ')."
    )
    english_dose: str = Field(
        description="Exact English numeric dose and unit from the discharge summary (e.g., '500 mg', '40 mg', '10 ml'). If no numeric dose is stated, use 'As directed'."
    )
    morning: str = Field(
        description="Morning dose/instruction in the target regional language, or '—' if not taken in the morning."
    )
    afternoon: str = Field(
        description="Afternoon dose/instruction in the target regional language, or '—' if not taken in the afternoon."
    )
    night: str = Field(
        description="Night dose/instruction in the target regional language, or '—' if not taken at night."
    )
    duration_regional: str = Field(
        description="How many days/duration and any food timing note in the target regional language (e.g., '5 ದಿನಗಳು (ಊಟದ ನಂತರ)')."
    )
    source_sentence: str = Field(
        description="Exact verbatim English line or sentence from the discharge summary where this medicine is prescribed."
    )


class DischargeExplanation(BaseModel):
    summary_lines: list[TranslatedLine] = Field(
        description="2 to 4 simple, reassuring sentences in the target language explaining the diagnosis, procedure/treatment done, and recovery advice."
    )
    allergies_regional: list[str] = Field(
        default_factory=list,
        description="List of patient allergies translated into the target language if an 'Allergic To' or 'Allergies' section exists in the report; otherwise empty list."
    )
    medicine_timetable: list[MedicineItem] = Field(
        default_factory=list,
        description="Structured list of all discharge medications from the report."
    )
    danger_signs: list[TranslatedLine] = Field(
        default_factory=list,
        description="Bulleted list of urgent warning signs / red flags from the report in the target language."
    )


def _get_genai_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError(
            "GEMINI_API_KEY is not set. Please set it in your environment or .env file."
        )
    return genai.Client(api_key=api_key)


def explain_discharge_summary(english_text: str, language_code: str) -> DischargeExplanation:
    """
    Call Gemini 2.5 Flash with Pydantic structured JSON output to translate and simplify
    a discharge summary into the requested Indian regional language.
    """
    if language_code not in LANGUAGE_MAP:
        raise ValueError(f"Unsupported language code: {language_code}")

    target_language = LANGUAGE_MAP[language_code]
    client = _get_genai_client()

    system_instruction = (
        "You are MediExplain AI, a clinical communication assistant helping patients understand "
        "their hospital discharge summary in simple, warm, everyday regional language.\n"
        "STRICT SAFETY RULES:\n"
        "1. NEVER invent, guess, or add any medicine, dosage, allergy, diagnosis, or instruction "
        "that is NOT explicitly present in the provided English discharge summary.\n"
        "2. For every item in `summary_lines`, `medicine_timetable`, and `danger_signs`, "
        "provide the exact verbatim `source_sentence` copied from the English input.\n"
        "3. For `english_drug_name`, copy the exact English drug name from the report so automated "
        "safety verification can match it.\n"
        "4. For `english_dose`, copy the exact numeric dose and unit (e.g., '500 mg', '40 mg', '5 ml', '1 tablet'). "
        "If a medicine has no numeric dose in the report (e.g., 'Oral rehydration salts' or 'Ferrous sulfate once daily'), "
        "set `english_dose` to 'As directed'.\n"
        "5. Keep `summary_lines` to 2-4 clear, reassuring sentences in plain, non-jargon language.\n"
        "6. Only populate `allergies_regional` if allergies are explicitly mentioned (and not 'None' or 'NKDA')."
    )

    user_prompt = (
        f"Target Language: {target_language}\n\n"
        f"English Discharge Summary:\n\"\"\"\n{english_text}\n\"\"\"\n\n"
        "Generate the structured JSON explanation in the target language."
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=DischargeExplanation,
            temperature=0.1,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )

    if isinstance(response.parsed, DischargeExplanation):
        return response.parsed

    raw_text = response.text
    if not raw_text:
        raise ValueError("Gemini returned an empty response.")

    return DischargeExplanation.model_validate_json(raw_text)
