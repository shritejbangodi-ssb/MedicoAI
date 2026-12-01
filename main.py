import os
from typing import Optional
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from audio_service import generate_audio_mp3
from extractor import extract_text_from_file, get_pdf_page_count
from llm_service import explain_discharge_summary
from verifier import inject_simulated_hallucination, verify_explanation

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = FastAPI(title="MediExplain AI", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class TTSRequest(BaseModel):
    text: str
    language: str = "kn"


@app.get("/")
async def serve_dashboard():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Dashboard UI not found.")
    return FileResponse(index_path)


@app.get("/api/health")
async def health_check():
    return {"status": "ok"}


@app.post("/api/inspect-file")
async def inspect_file(file: UploadFile = File(...)):
    """Inspect uploaded file metadata (e.g., page count for multi-page PDFs)."""
    filename = file.filename or "document"
    ext = os.path.splitext(filename.lower())[1]
    file_bytes = await file.read()

    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if ext == ".pdf":
        try:
            page_count = get_pdf_page_count(file_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not read PDF: {exc}") from exc
        return {"filename": filename, "page_count": max(1, page_count)}

    if ext in {".txt", ".jpg", ".jpeg", ".png"}:
        return {"filename": filename, "page_count": 1}

    raise HTTPException(
        status_code=400,
        detail=f"Unsupported file format '{ext}'. Please upload .pdf, .txt, .jpg, or .png.",
    )


@app.post("/api/explain")
async def explain_report(
    file: Optional[UploadFile] = File(None),
    text_input: Optional[str] = Form(None),
    language: str = Form("kn"),
    page_number: int = Form(1),
    simulate_hallucination: bool = Form(False),
):
    """Extract text, generate regional explanation via Gemini, and verify medications."""
    try:
        if file is not None and file.filename:
            file_bytes = await file.read()
            if not file_bytes:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")
            extracted_text, total_pages, extraction_method = extract_text_from_file(
                file_bytes=file_bytes,
                filename=file.filename,
                page_number=page_number,
            )
        elif text_input and text_input.strip():
            extracted_text = text_input.strip()
            total_pages = 1
            extraction_method = "pasted_text"
        else:
            raise HTTPException(
                status_code=400,
                detail="Please upload a discharge summary file or paste report text.",
            )

        if not extracted_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No readable text could be extracted from the document.",
            )

        explanation = explain_discharge_summary(extracted_text, language)

        if simulate_hallucination:
            explanation = inject_simulated_hallucination(explanation, language)

        verification = verify_explanation(explanation, extracted_text)

        return {
            "language": language,
            "page_number": page_number,
            "total_pages": total_pages,
            "extraction_method": extraction_method,
            "extracted_text": extracted_text,
            "explanation": explanation.model_dump(),
            "verification": verification,
        }
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Processing failed: {exc}") from exc


@app.post("/api/tts")
async def text_to_speech(payload: TTSRequest):
    """Generate MP3 audio in the selected regional language using gTTS."""
    try:
        mp3_bytes = generate_audio_mp3(payload.text, payload.language)
        return Response(
            content=mp3_bytes,
            media_type="audio/mpeg",
            headers={"Content-Disposition": "inline; filename=mediexplain_summary.mp3"},
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audio generation failed: {exc}") from exc
