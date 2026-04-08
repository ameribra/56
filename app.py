import asyncio
import base64
import io
import json
import os

import edge_tts
import requests
from google import genai
from openai import OpenAI
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from flask import Flask, jsonify, render_template, request, send_file

app = Flask(__name__)

BASE_DIR = os.path.dirname(__file__)
AUDIO_DIR = os.path.join(BASE_DIR, "static", "audio")
os.makedirs(AUDIO_DIR, exist_ok=True)

# =========================
# Environment Variables
# =========================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
ALIBABA_API_KEY = os.getenv("ALIBABA_API_KEY", "").strip()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/auto").strip()
ALIBABA_MODEL = os.getenv("ALIBABA_MODEL", "qwen-vl-max").strip()
ALIBABA_BASE_URL = os.getenv(
    "ALIBABA_BASE_URL",
    "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
).strip()

TTS_VOICE = os.getenv("TTS_VOICE", "ar-IQ-RanaNeural").strip()

gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
alibaba_client = (
    OpenAI(api_key=ALIBABA_API_KEY, base_url=ALIBABA_BASE_URL)
    if ALIBABA_API_KEY
    else None
)


# =========================
# Helpers
# =========================
def preprocess(image_bytes: bytes) -> bytes:
    img = Image.open(io.BytesIO(image_bytes)).convert("L")

    img = ImageOps.autocontrast(img)
    img = ImageEnhance.Contrast(img).enhance(3.0)
    img = img.filter(ImageFilter.MedianFilter(size=3))
    img = img.filter(ImageFilter.SHARPEN)

    img = img.point(lambda p: 255 if p > 140 else 0)
    img = img.resize((img.width * 3, img.height * 3))

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=95)
    return out.getvalue()


def image_bytes_to_data_url(image_bytes: bytes, mime_type: str = "image/jpeg") -> str:
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


# =========================
# Gemini
# =========================
def analyze_scene_with_gemini(image_bytes: bytes) -> dict:
    if not gemini_client:
        raise RuntimeError("GEMINI_API_KEY is missing.")

    processed = preprocess(image_bytes)

    prompt = """
حلل الصورة لمساعدة شخص كفيف.
أرجع JSON فقط بدون أي شرح خارجي.

{
  "scene_type": "text | medicine | street | store | general",
  "priority_message": "",
  "text_content": "",
  "medicine_name": "",
  "medicine_strength": "",
  "expiry_date": "",
  "street_info": "",
  "store_name": ""
}
"""

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            prompt,
            {
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": base64.b64encode(processed).decode("utf-8"),
                }
            },
        ],
    )

    text = (getattr(response, "text", "") or "").strip()
    if not text:
        raise RuntimeError("Gemini returned empty text.")

    start = text.find("{")
    end = text.rfind("}") + 1
    if start == -1 or end <= 0:
        raise RuntimeError("Gemini did not return valid JSON.")

    return json.loads(text[start:end])


def read_text_with_gemini(image_bytes: bytes) -> str:
    if not gemini_client:
        raise RuntimeError("GEMINI_API_KEY is missing.")

    processed = preprocess(image_bytes)

    prompt = (
        "اقرأ النص الموجود في الصورة بدقة عالية جدا. "
        "الصورة تحتوي غالبا على ورقة أو شاشة فيها نص عربي أو إنجليزي أو أرقام. "
        "اقرأ كل الأسطر كما هي بدون شرح. "
        "إذا يوجد أرقام أو نقاط أو ترتيب مثل 1- 2- 3- اذكرها. "
        "إذا يوجد اسم منتج أو موديل أو قدرة كهربائية أو فولتية فاذكرها كما هي. "
        "لا تقل النص غير واضح إلا إذا فعلا لا يوجد نص مقروء."
    )

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            prompt,
            {
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": base64.b64encode(processed).decode("utf-8"),
                }
            },
        ],
    )

    text = (getattr(response, "text", "") or "").strip()
    if not text:
        raise RuntimeError("Gemini returned empty text.")

    return text


# =========================
# OpenRouter
# =========================
def read_text_with_openrouter(image_bytes: bytes) -> str:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is missing.")

    processed = preprocess(image_bytes)
    data_url = image_bytes_to_data_url(processed)

    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": OPENROUTER_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "اقرأ النص الموجود في الصورة بدقة عالية. "
                                "اقرأ العربي والإنجليزي والأرقام كما هي. "
                                "إذا يوجد اسم منتج أو موديل أو قدرة كهربائية فاذكرها. "
                                "لا تشرح ولا تضف أي تعليق. "
                                "لا تقل النص غير واضح إلا إذا فعلا لا يوجد نص مقروء."
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            "temperature": 0.0,
        },
        timeout=60,
    )

    response.raise_for_status()
    payload = response.json()
    text = payload["choices"][0]["message"]["content"].strip()

    if not text:
        raise RuntimeError("OpenRouter returned empty text.")

    return text


def describe_with_openrouter(image_bytes: bytes) -> str:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is missing.")

    processed = preprocess(image_bytes)
    data_url = image_bytes_to_data_url(processed)

    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": OPENROUTER_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "صف هذه الصورة باختصار شديد وبأسلوب عملي لشخص كفيف.",
                        },
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            "temperature": 0.1,
        },
        timeout=60,
    )

    response.raise_for_status()
    payload = response.json()
    text = payload["choices"][0]["message"]["content"].strip()

    if not text:
        raise RuntimeError("OpenRouter returned empty description.")

    return text


# =========================
# Alibaba
# =========================
def read_or_describe_with_alibaba(image_bytes: bytes, mode: str = "read") -> str:
    if not alibaba_client:
        raise RuntimeError("ALIBABA_API_KEY is missing.")

    processed = preprocess(image_bytes)
    data_url = image_bytes_to_data_url(processed)

    if mode == "describe":
        prompt = "صف هذه الصورة باختصار شديد وبأسلوب عملي لشخص كفيف."
    else:
        prompt = (
            "اقرأ النص الموجود في الصورة بدقة. "
            "اقرأ العربي والإنجليزي والأرقام كما هي. "
            "لا تشرح ولا تضف تعليقات. "
            "لا تقل النص غير واضح إلا إذا فعلا لا يوجد نص مقروء."
        )

    response = alibaba_client.chat.completions.create(
        model=ALIBABA_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        temperature=0.1,
    )

    text = (response.choices[0].message.content or "").strip()
    if not text:
        raise RuntimeError("Alibaba returned empty text.")

    return text


# =========================
# Build scene speech
# =========================
def build_message_from_scene(data: dict) -> str:
    scene_type = (data.get("scene_type") or "general").strip()

    if scene_type == "text":
        text = (data.get("text_content") or "").strip()
        return text or "النص غير واضح."

    if scene_type == "medicine":
        parts = [
            f"دواء {data.get('medicine_name', '').strip()}".strip(),
            data.get("medicine_strength", "").strip(),
            (
                f"تاريخ الانتهاء {data.get('expiry_date', '').strip()}"
                if data.get("expiry_date")
                else ""
            ).strip(),
        ]
        result = " ".join([p for p in parts if p]).strip()
        return result or "تم اكتشاف دواء لكن التفاصيل غير واضحة."

    if scene_type == "street":
        return (data.get("street_info") or "يوجد شارع.").strip()

    if scene_type == "store":
        name = (data.get("store_name") or "").strip()
        return f"محل {name}".strip() if name else "توجد واجهة محل."

    return (data.get("priority_message") or "المشهد غير واضح.").strip()


# =========================
# Fallbacks
# =========================
def process_with_fallbacks(image_bytes: bytes, mode: str) -> str:
    gemini_error = None
    openrouter_error = None
    alibaba_error = None

    if mode == "describe":
        try:
            print("Trying Gemini describe...")
            data = analyze_scene_with_gemini(image_bytes)
            text = build_message_from_scene(data)
            if text:
                print("Gemini describe success")
                return text
        except Exception as exc:
            gemini_error = str(exc)
            print("Gemini describe failed:", gemini_error)

        try:
            print("Trying OpenRouter describe...")
            return describe_with_openrouter(image_bytes)
        except Exception as exc:
            openrouter_error = str(exc)
            print("OpenRouter describe failed:", openrouter_error)

        try:
            print("Trying Alibaba describe...")
            return read_or_describe_with_alibaba(image_bytes, mode="describe")
        except Exception as exc:
            alibaba_error = str(exc)
            print("Alibaba describe failed:", alibaba_error)

        raise RuntimeError(
            "All providers failed in describe mode. "
            f"Gemini: {gemini_error or 'N/A'} | "
            f"OpenRouter: {openrouter_error or 'N/A'} | "
            f"Alibaba: {alibaba_error or 'N/A'}"
        )

    try:
        print("Trying Gemini read...")
        return read_text_with_gemini(image_bytes)
    except Exception as exc:
        gemini_error = str(exc)
        print("Gemini read failed:", gemini_error)

    try:
        print("Trying OpenRouter read...")
        return read_text_with_openrouter(image_bytes)
    except Exception as exc:
        openrouter_error = str(exc)
        print("OpenRouter read failed:", openrouter_error)

    try:
        print("Trying Alibaba read...")
        return read_or_describe_with_alibaba(image_bytes, mode="read")
    except Exception as exc:
        alibaba_error = str(exc)
        print("Alibaba read failed:", alibaba_error)

    raise RuntimeError(
        "All providers failed in read mode. "
        f"Gemini: {gemini_error or 'N/A'} | "
        f"OpenRouter: {openrouter_error or 'N/A'} | "
        f"Alibaba: {alibaba_error or 'N/A'}"
    )


# =========================
# TTS
# =========================
def speak(text: str) -> str:
    filename = f"{os.urandom(4).hex()}.mp3"
    path = os.path.join(AUDIO_DIR, filename)
    asyncio.run(edge_tts.Communicate(text, TTS_VOICE).save(path))
    return filename


# =========================
# API Debug
# =========================
def test_gemini():
    if not gemini_client:
        return {"configured": False, "ok": False, "error": "GEMINI_API_KEY missing"}

    try:
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=["قل كلمة: تم"],
        )
        text = (getattr(response, "text", "") or "").strip()
        return {"configured": True, "ok": True, "response": text}
    except Exception as exc:
        return {"configured": True, "ok": False, "error": str(exc)}


def test_openrouter():
    if not OPENROUTER_API_KEY:
        return {"configured": False, "ok": False, "error": "OPENROUTER_API_KEY missing"}

    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": OPENROUTER_MODEL,
                "messages": [{"role": "user", "content": "قل كلمة: تم"}],
                "temperature": 0,
            },
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        text = payload["choices"][0]["message"]["content"].strip()
        return {"configured": True, "ok": True, "response": text}
    except Exception as exc:
        return {"configured": True, "ok": False, "error": str(exc)}


def test_alibaba():
    if not alibaba_client:
        return {"configured": False, "ok": False, "error": "ALIBABA_API_KEY missing"}

    try:
        response = alibaba_client.chat.completions.create(
            model=ALIBABA_MODEL,
            messages=[{"role": "user", "content": "قل كلمة: تم"}],
            temperature=0,
        )
        text = (response.choices[0].message.content or "").strip()
        return {"configured": True, "ok": True, "response": text}
    except Exception as exc:
        return {"configured": True, "ok": False, "error": str(exc)}


# =========================
# Routes
# =========================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/get_audio")
def get_audio():
    fn = (request.args.get("fn") or "").strip()
    path = os.path.join(AUDIO_DIR, fn)

    if not fn or not os.path.isfile(path):
        return jsonify({"error": "الملف الصوتي غير موجود"}), 404

    return send_file(path, mimetype="audio/mpeg")


@app.route("/debug_keys")
def debug_keys():
    return jsonify({
        "gemini": bool(GEMINI_API_KEY),
        "openrouter": bool(OPENROUTER_API_KEY),
        "alibaba": bool(ALIBABA_API_KEY),
        "gemini_model": GEMINI_MODEL,
        "openrouter_model": OPENROUTER_MODEL,
        "alibaba_model": ALIBABA_MODEL,
    })


@app.route("/debug_providers")
def debug_providers():
    return jsonify({
        "gemini": test_gemini(),
        "openrouter": test_openrouter(),
        "alibaba": test_alibaba(),
    })


@app.route("/process", methods=["POST"])
def process():
    try:
        img_file = request.files.get("image")
        if not img_file:
            return jsonify({"error": "ماكو صورة"}), 400

        image_bytes = img_file.read()
        mode = (request.form.get("mode") or "read").strip().lower()

        if mode not in {"read", "describe"}:
            mode = "read"

        text = process_with_fallbacks(image_bytes, mode)
        audio = speak(text)

        return jsonify({
            "text": text,
            "audio_url": f"/get_audio?fn={audio}"
        })

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port)
