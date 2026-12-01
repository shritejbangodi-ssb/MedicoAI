import io
import os
from typing import Tuple
from pypdf import PdfReader, PdfWriter
from google import genai
from google.genai import types


def _get_genai_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError(
            "GEMINI_API_KEY is not set. Please set it in your environment or .env file."
        )
    return genai.Client(api_key=api_key)


def get_pdf_page_count(file_bytes: bytes) -> int:
    """Return the number of pages in a PDF file."""
    reader = PdfReader(io.BytesIO(file_bytes))
    return len(reader.pages)


def _extract_single_pdf_page_bytes(file_bytes: bytes, page_number: int) -> bytes:
    """Extract a single 1-indexed page from a PDF into standalone PDF bytes."""
    reader = PdfReader(io.BytesIO(file_bytes))
    total_pages = len(reader.pages)
    if page_number < 1 or page_number > total_pages:
        raise ValueError(f"Page number {page_number} out of range (1-{total_pages}).")

    writer = PdfWriter()
    writer.add_page(reader.pages[page_number - 1])
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def _ocr_with_gemini(file_bytes: bytes, mime_type: str) -> str:
    """Use Gemini 2.5 Flash Vision to transcribe scanned PDFs or images verbatim in English."""
    client = _get_genai_client()
    prompt = (
        "You are a medical document OCR assistant. "
        "Transcribe ALL text from this discharge summary image or scanned PDF verbatim in English. "
        "Preserve all medication names, dosages, frequencies, durations, allergies, diagnoses, "
        "and warning signs exactly as written. Do not summarize or omit anything."
    )
    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=[
            types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
            prompt,
        ],
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    return (response.text or "").strip()


def extract_text_from_file(
    file_bytes: bytes,
    filename: str,
    page_number: int = 1,
) -> Tuple[str, int, str]:
    """
    Extract English text from an uploaded file (.pdf, .txt, .jpg, .jpeg, .png).

    Returns:
        (extracted_text, total_pages, extraction_method)
    """
    ext = os.path.splitext(filename.lower())[1]

    if ext == ".txt":
        try:
            text = file_bytes.decode("utf-8").strip()
        except UnicodeDecodeError:
            text = file_bytes.decode("latin-1", errors="replace").strip()
        return text, 1, "text"

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        total_pages = len(reader.pages)
        if total_pages == 0:
            raise ValueError("The uploaded PDF has no pages.")
        if page_number < 1 or page_number > total_pages:
            raise ValueError(f"Requested page {page_number} is out of range (1-{total_pages}).")

        page_text = (reader.pages[page_number - 1].extract_text() or "").strip()
        if len(page_text) >= 50:
            return page_text, total_pages, "pypdf"

        # Scanned PDF fallback: isolate the selected page and run Gemini Vision OCR
        single_page_bytes = _extract_single_pdf_page_bytes(file_bytes, page_number)
        ocr_text = _ocr_with_gemini(single_page_bytes, "application/pdf")
        return ocr_text, total_pages, "gemini_vision_pdf"

    if ext in {".jpg", ".jpeg", ".png"}:
        mime_type = "image/png" if ext == ".png" else "image/jpeg"
        ocr_text = _ocr_with_gemini(file_bytes, mime_type)
        return ocr_text, 1, "gemini_vision_image"

    raise ValueError(f"Unsupported file type '{ext}'. Supported formats: .pdf, .txt, .jpg, .png")
