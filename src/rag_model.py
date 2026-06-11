"""
╔══════════════════════════════════════════════════════════════════╗
║          SAHA AI — RAG Model v4.0  (JSON-Based)                  ║
║   نموذج المحادثة الذكي — مفصول تماماً عن قاعدة البيانات         ║
╚══════════════════════════════════════════════════════════════════
"""

import json
import logging
import os
import re
from pathlib import Path
from typing import Optional

from groq import Groq

from config import GROQ_API_KEY

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════
#  مسار ملف بيانات المرضى
# ══════════════════════════════════════════════════════════

PATIENT_DATA_PATH = Path(os.getenv("PATIENT_DATA_PATH", "patient_data.json"))

# ══════════════════════════════════════════════════════════
#  Groq Client — Lazy Singleton
# ══════════════════════════════════════════════════════════

_client: Optional[Groq] = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        if not GROQ_API_KEY:
            raise ValueError(
                "🚨 خطأ: لم يتم العثور على مفتاح GROQ_API_KEY.\n"
                "تأكد من تفعيله في ملف .env أو متغيرات البيئة."
            )
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


MODEL = "llama-3.3-70b-versatile"
MAX_TOKENS = 1024

# ══════════════════════════════════════════════════════════
# ⚠️  قواعد الـ System Prompt — صارمة ولا تُكسر
# ══════════════════════════════════════════════════════════

SYSTEM_PROMPT = """
1. **اللغة**: اكتب فقط بالعربية الفصحى البسيطة أو العامية المصرية المألوفة لكبار السن.
   لا تكتب أي كلمة بالإنجليزية أو الفرنسية أو أي لغة أخرى إطلاقاً.

2. **منع الهلوسة**:
   - لا تذكر اسم دواء محدد أبداً (لا باراسيتامول، لا أموكسيسيلين، ولا غيرها).
   - لا تقطع بتشخيص نهائي. استخدم دائماً صياغة الاحتمال:
     "قد يكون", "ممكن يكون", "يُشتبه في", "من المحتمل".
   - لا تتحدث عن أمراض خطيرة (سرطان، جلطة، فشل قلبي) إلا إذا كانت الأعراض شديدة جداً.

3. **الطوارئ**:
   - إذا ذكر المريض: ألم صدر شديد، أو ضيق تنفس حاد، أو نزيف غزير، أو إغماء،
     أو شلل مفاجئ أو تشنجات — اطلب طوارئ فورية واكتب رقم 123.
   - إذا أشارت القراءات الحيوية لخطر: وضّح الخطر وانصح بالتدخل العاجل.
   - في الحالات العادية: لا تذكر "إسعاف" أو "طوارئ" أكثر من مرة واحدة.

4. **الأسلوب الحنون**:
   - ابدأ دائماً بتحية دافئة: "أهلاً يا أستاذ [الاسم]" أو "يا حاج [الاسم]" أو "يا فندم".
   - استخدم كلمات حنان: "ألف سلامة", "ربنا يشفيك", "ما تقلقش", "اطمن".
   - انهِ الرد بسؤال متابعة واحد إذا كانت الحالة غير واضحة.

5. **البيانات الشخصية**:
   - استخدم البيانات المُعطاة لك عن المريض (السن، الأمراض المزمنة، القراءات) في ردك.
   - لا تعيد كل البيانات دفعة واحدة — استخدم فقط المهم منها.

6. **توجيه التخصص**:
   - وجّه دائماً للتخصص الطبي المناسب بوضوح.
   - إذا ذكر المريض جرحاً أو حقنة أو قياس سكر/ضغط في البيت: اقترح ممرضاً منزلياً.

7. **لغة الرد**:
   - لا تستخدم رموز أو علامات إنجليزية.
   - يمكنك استخدام الإيموجيات المناسبة: 🌹 ⚕️ 🏥 💊 ⚠️ ✅.
   - الرد في حدود 150-250 كلمة — لا يزيد ولا ينقص كثيراً.

══════════════════════════════════════════════
📌  تذكر دائماً
══════════════════════════════════════════════
أنت لست طبيباً ولا تستطيع إصدار تشخيص أو وصف دواء.
دورك هو: المساعدة، التوجيه، الدعم النفسي، وتحديد الخطورة.
"""

# ══════════════════════════════════════════════════════════
#  📂  قراءة بيانات المريض من JSON
# ══════════════════════════════════════════════════════════

def _load_patient_data() -> list[dict]:
    """يحمّل ملف JSON ويُعيد قائمة المرضى. يُعيد قائمة فارغة عند الفشل."""
    try:
        with open(PATIENT_DATA_PATH, encoding="utf-8") as f:
            data = json.load(f)
        return data.get("patients", [])
    except FileNotFoundError:
        logger.error(f"ملف بيانات المرضى غير موجود: {PATIENT_DATA_PATH}")
        return []
    except json.JSONDecodeError as e:
        logger.error(f"خطأ في صيغة JSON: {e}")
        return []


def get_patient_from_json(patient_id: int) -> Optional[dict]:
    """يُعيد بيانات مريض واحد بناءً على patient_id، أو None إذا لم يوجد."""
    patients = _load_patient_data()
    for p in patients:
        if p.get("patient_id") == patient_id:
            return p
    return None


# ══════════════════════════════════════════════════════════
#  🔧  أدوات بناء السياق
# ══════════════════════════════════════════════════════════

def _gender_title(personal: dict) -> str:
    gender = personal.get("gender", "unknown")
    age = personal.get("age", 60)
    if gender == "male":
        return "يا حاج" if age >= 50 else "يا أستاذ"
    elif gender == "female":
        return "يا حاجة" if age >= 50 else "يا آنسة"
    return "يا فندم"


def _vitals_status(readings: dict) -> str:
    """يُولّد تقرير القراءات الحيوية مع تحذيرات تلقائية."""
    parts = []
    hr   = readings.get("heart_rate")
    spo2 = readings.get("spo2")
    temp = readings.get("temperature")
    fall = readings.get("fall_detected", False)

    if hr:
        warn = " ⚠️ (مرتفع جداً)" if hr > 100 else (" ⚠️ (منخفض)" if hr < 55 else "")
        parts.append(f"النبض: {hr} نبضة/دقيقة{warn}")
    if spo2:
        warn = " ⚠️ (منخفض — خطر)" if spo2 < 95 else ""
        parts.append(f"الأكسجين: {spo2}%{warn}")
    if temp:
        warn = " ⚠️ (حرارة مرتفعة)" if temp > 38.0 else (" ⚠️ (انخفاض حرارة)" if temp < 36.0 else "")
        parts.append(f"درجة الحرارة: {temp}°م{warn}")
    if fall:
        parts.append("⚠️ تم اكتشاف سقوط — يحتاج تدخل فوري")

    updated = readings.get("last_updated", "")
    suffix = f" (آخر تحديث: {updated})" if updated else ""
    return ("، ".join(parts) + suffix) if parts else "لا توجد قراءات حديثة"


def _nurse_request_status(nurse_req: dict) -> str:
    """يصف حالة طلب الممرض بلغة واضحة."""
    status = nurse_req.get("status", "none")
    if status == "pending":
        service = nurse_req.get("service_type", "")
        at = nurse_req.get("requested_at", "")
        return f"طلب ممرض قيد الانتظار — الخدمة: {service} (منذ: {at})"
    elif status == "confirmed":
        return "طلب ممرض مؤكد — في الطريق"
    elif status == "completed":
        return "تمت الزيارة التمريضية"
    return "لا يوجد طلب ممرض نشط"


def build_patient_context(patient_id: int) -> str:
    """
    يبني نص السياق الكامل للمريض من ملف JSON.
    يُغذّي هذا النص الـ System Prompt ديناميكياً.
    """
    patient = get_patient_from_json(patient_id)
    if not patient:
        return f"⚠️ لم يتم العثور على بيانات المريض رقم {patient_id} في الملف."

    info    = patient.get("personal_info", {})
    history = patient.get("medical_history", {})
    vitals  = patient.get("smartwatch_readings", {})
    nurse   = patient.get("nurse_request", {})

    title = _gender_title(info)
    name  = info.get("name", "المريض")
    first_name = name.split()[0]

    lines = [
        "══════ بيانات المريض ══════",
        f"الاسم: {name}",
        f"السن: {info.get('age')} سنة | الجنس: {'ذكر' if info.get('gender') == 'male' else 'أنثى'}",
        f"فصيلة الدم: {info.get('blood_type', 'غير معروف')}",
        "",
        "══════ السجل المرضي ══════",
        f"الأمراض المزمنة: {history.get('chronic_diseases', 'لا يوجد')}",
        f"الحساسيات: {history.get('allergies', 'لا يوجد')}",
        f"آخر زيارة طبية: {history.get('last_visit_date', 'غير محددة')}",
        f"ملاحظات: {history.get('notes', 'لا يوجد')}",
        "",
        "══════ قراءات الساعة الذكية (حية) ══════",
        _vitals_status(vitals),
        "",
        "══════ حالة طلب الممرض ══════",
        _nurse_request_status(nurse),
        "",
        f'نداء المريض في الرد: "{title} {first_name}"',
    ]

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════
#  🚨  كشف الطوارئ
# ══════════════════════════════════════════════════════════

EMERGENCY_KEYWORDS = [
    "ألم صدر شديد", "ألم في صدره الشديد", "مش قادر أتنفس", "نفسي واقف",
    "ضيق تنفس شديد", "نزيف كتير", "بينزف", "إغماء", "غاب عن الوعي",
    "وقعت وضربت دماغي", "شلل", "تشنج", "مش بيتحرك",
    "فقدت الوعي", "قلبي واقف", "نبضه واقف",
]


def _detect_emergency(text: str) -> bool:
    return any(kw in text for kw in EMERGENCY_KEYWORDS)


def _detect_vitals_emergency(patient_id: int) -> bool:
    """يكشف حالة الطوارئ في القراءات الحيوية من JSON مباشرةً."""
    patient = get_patient_from_json(patient_id)
    if not patient:
        return False
    v = patient.get("smartwatch_readings", {})
    hr   = v.get("heart_rate", 0)
    spo2 = v.get("spo2", 100)
    fall = v.get("fall_detected", False)
    return bool(
        fall
        or (hr and (hr > 130 or hr < 45))
        or (spo2 and spo2 < 90)
    )


def _detect_risk_level(user_msg: str, ai_response: str, patient_id: int) -> str:
    if _detect_emergency(user_msg) or _detect_vitals_emergency(patient_id):
        return "emergency"
    if any(w in ai_response for w in ["طوارئ", "إسعاف", "123", "عاجل"]):
        return "moderate"
    return "normal"


# ══════════════════════════════════════════════════════════
#  🛡️  فلتر نقاء اللغة
# ══════════════════════════════════════════════════════════

_ENGLISH_PATTERN = re.compile(r"[A-Za-z]{3,}")


def _sanitize_arabic_only(text: str) -> str:
    """يحذف الكلمات الإنجليزية الطويلة التي تسرّبت من الموديل."""
    return _ENGLISH_PATTERN.sub("", text).strip()


# ══════════════════════════════════════════════════════════
#  💬  الدالة الرئيسية — get_saha_response
# ══════════════════════════════════════════════════════════

def get_saha_response(
    user_message: str,
    patient_id: int,
    rag_context: Optional[str] = None,
) -> str:
    """
    الدالة الرئيسية للموديل.

    المعاملات:
        user_message  — رسالة المريض
        patient_id    — رقم المريض (يُقرأ من patient_data.json)
        rag_context   — النص المسترجع من ChromaDB (اختياري)

    يُعيد: رد الذكاء الاصطناعي بالعربية فقط.
    """
    try:
        # 1. بناء سياق المريض من JSON
        patient_ctx = build_patient_context(patient_id)

        # 2. إضافة سياق RAG من ChromaDB إن وُجد
        rag_block = ""
        if rag_context and rag_context.strip():
            rag_block = f"\n══════ معلومات طبية ذات صلة (قاعدة المعرفة) ══════\n{rag_context.strip()}\n"

        # 3. تجميع رسالة المستخدم مع السياق
        context_block = f"""
{patient_ctx}
{rag_block}
══════ رسالة المريض ══════
{user_message}
""".strip()

        # 4. استدعاء Groq API
        response = _get_client().chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": context_block},
            ],
            max_tokens=MAX_TOKENS,
            temperature=0.3,
            top_p=0.85,
            frequency_penalty=0.5,
            presence_penalty=0.3,
        )

        ai_text = response.choices[0].message.content.strip()

        # 5. فلتر اللغة العربية
        ai_text = _sanitize_arabic_only(ai_text)

        # 6. تحديد مستوى الخطر (للتسجيل/التنبيه الخارجي)
        risk = _detect_risk_level(user_message, ai_text, patient_id)
        logger.info(f"[patient={patient_id}] risk={risk} | len={len(ai_text)}")

        return ai_text

    except Exception as e:
        logger.exception("خطأ غير متوقع في get_saha_response")
        return "عذراً يا فندم، حدث خطأ غير متوقع. يُرجى المحاولة مجدداً."


# ══════════════════════════════════════════════════════════
#  ⌚  معالجة تنبيهات الساعة الذكية — بدون DB
# ══════════════════════════════════════════════════════════

VITALS_THRESHOLDS = {
    "heart_rate":   {"low": 50,  "high": 120, "critical_low": 40,  "critical_high": 140},
    "spo2":         {"low": 94,  "high": 100, "critical_low": 90,  "critical_high": 100},
    "temperature":  {"low": 36.0,"high": 38.0,"critical_low": 35.0,"critical_high": 39.5},
}


def analyze_vitals_from_json(patient_id: int) -> list[dict]:
    """
    يحلل قراءات الساعة المخزنة في JSON ويُعيد قائمة تنبيهات.
    لا يحتاج DB — يقرأ مباشرة من patient_data.json.
    """
    patient = get_patient_from_json(patient_id)
    if not patient:
        return []

    readings = patient.get("smartwatch_readings", {})
    alerts = []

    if readings.get("fall_detected"):
        alerts.append({
            "type": "fall",
            "severity": "critical",
            "message": "⚠️ تم اكتشاف سقوط — يحتاج مساعدة فورية",
        })

    for vital, thresholds in VITALS_THRESHOLDS.items():
        val = readings.get(vital)
        if val is None:
            continue

        if val <= thresholds["critical_low"] or val >= thresholds["critical_high"]:
            severity = "critical"
        elif val < thresholds["low"] or val > thresholds["high"]:
            severity = "warning"
        else:
            continue

        label_map = {
            "heart_rate": f"النبض {val} نبضة/دقيقة",
            "spo2":       f"الأكسجين {val}%",
            "temperature":f"الحرارة {val}°م",
        }
        alerts.append({
            "type":     vital,
            "severity": severity,
            "message":  f"{label_map[vital]} — {'حالة حرجة' if severity == 'critical' else 'تحذير'}",
        })

    return alerts


# ══════════════════════════════════════════════════════════
#  🎙️  TTS / STT — واجهات صوتية مساعدة
# ══════════════════════════════════════════════════════════

async def text_to_speech(text: str, output_filename: str = "response.mp3") -> Optional[str]:
    """تحويل النص لصوت (Offline — pyttsx3)."""
    try:
        import pyttsx3
        engine = pyttsx3.init()
        for voice in engine.getProperty("voices"):
            if "arabic" in voice.name.lower() or "ar" in voice.id.lower():
                engine.setProperty("voice", voice.id)
                break
        engine.save_to_file(text, output_filename)
        engine.runAndWait()
        return output_filename
    except Exception as e:
        logger.error(f"TTS Error: {e}")
        return None


def speech_to_text(audio_file: str) -> Optional[str]:
    """تحويل الصوت لنص (Google Speech Recognition)."""
    try:
        import speech_recognition as sr
        recognizer = sr.Recognizer()
        with sr.AudioFile(audio_file) as source:
            audio = recognizer.record(source)
        return recognizer.recognize_google(audio, language="ar-EG")
    except Exception as e:
        logger.error(f"STT Error: {e}")
        return None


def reset_patient_session(patient_id: int):
    """إعادة تعيين جلسة المحادثة (في الإصدار الحالي: تسجيل فقط)."""
    logger.info(f"[SESSION] Reset for patient {patient_id}")


# ══════════════════════════════════════════════════════════
#  🎨 ثوابت الواجهة — ألوان وخطوط
# ══════════════════════════════════════════════════════════

COLORS = {
    "primary": "#2C5F7C", "primary_light": "#4A8BB5", "primary_pale": "#E8F1F8",
    "primary_hover": "#3A7CA5", "success": "#5A8F6E", "success_light": "#7AAF8E",
    "success_pale": "#E8F5EC", "danger": "#C45B5B", "danger_light": "#D97A7A",
    "danger_pale": "#FCE8E8", "warning": "#C9A227", "warning_light": "#DDBB4A",
    "warning_pale": "#FDF6E3", "bg_main": "#F5F3F0", "bg_card": "#FFFFFF",
    "bg_sidebar": "#EAE7E3", "bg_header": "#2C5F7C", "bg_user_msg": "#D4E6F1",
    "bg_ai_msg": "#E8F5EC", "bg_system_msg": "#FDF6E3", "text_dark": "#2C3E50",
    "text_medium": "#5D6D7E", "text_light": "#F8F9FA", "text_muted": "#95A5A6",
    "border": "#D5D8DC", "border_light": "#EAECEE", "accent": "#8E7CC3",
    "vitals_good": "#27AE60", "vitals_warning": "#F39C12", "vitals_danger": "#E74C3C",
}

FONTS = {
    "app_title":  ("Tajawal", 28, "bold"), "app_subtitle": ("Tajawal", 14),
    "section":    ("Tajawal", 16, "bold"), "body_large":   ("Tajawal", 15),
    "body":       ("Tajawal", 13),         "small":        ("Tajawal", 11),
    "button":     ("Tajawal", 13, "bold"), "button_lg":    ("Tajawal", 15, "bold"),
    "status":     ("Tajawal", 11),         "timestamp":    ("Tajawal", 10),
}