# MedicoAI


# 🩺 Discharge Summary Explainer for Patients

An AI-powered healthcare NLP application that transforms complex English hospital discharge summaries into simple, patient-friendly Indian regional languages.

### 🎯 Problem
Many patients struggle to understand English medical discharge instructions, leading to confusion about medications, recovery care, and warning signs.

### 💡 Solution
Our application bridges the gap between doctors and patients by converting medical documents into easy-to-understand regional language explanations with audio accessibility.

### ✨ Key Features
- 📄 Upload PDFs, medical images, or paste report text.
- 🔍 OCR for scanned reports using Gemini Vision.
- 🌐 Multilingual explanations in Kannada, Hindi, Tamil, and Telugu.
- 💊 Structured medicine timetables.
- 🚨 Highlighted danger signs and emergency instructions.
- 🔊 Audio explanations with MP3 download.
- 🛡️ Drug and dosage hallucination verification.
- 👨‍⚕️ Doctor-Review Mode with source-text comparison.
- 🧪 Demo mode for testing hallucination detection.

### 🛡️ Our Innovation
Unlike basic translation tools, our system includes a **deterministic medication verification layer** that cross-checks AI-generated drug names and doses against the original report, helping identify unsupported medical information.

### 🛠️ Tech Stack
`Python` · `Streamlit` · `Gemini 2.5 Flash` · `Pydantic` · `pypdf` · `RapidFuzz` · `Regex` · `gTTS`

### 🚀 Run Locally
```bash
pip install -r requirements.txt
```

Add your Gemini API key in `.env`:
```env
GEMINI_API_KEY=your_api_key
```

Launch:
```bash
streamlit run app.py
```

### 🌍 Impact
- Improves patient understanding of treatment.
- Makes healthcare information accessible in regional languages.
- Supports elderly patients and caregivers.
- Encourages safer medication awareness.
- Bridges the communication gap between hospitals and patients.

### 🔮 Future Scope
- More Indian languages.
- Voice-based interaction.
- Offline accessibility.
- Hospital/EHR integration.
- Clinician-approved translations.

> ⚠️ **Disclaimer:** This is a hackathon prototype, not a medical diagnostic tool. AI-generated information must be verified by a qualified healthcare professional.

**"Every patient deserves to understand their treatment—not just receive a report."**
