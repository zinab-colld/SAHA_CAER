"""
╔══════════════════════════════════════════════════════════════════╗
║              SAHA AI - FastAPI Server v4.0  (JSON-Based)         ║
║         RAG + JSON + Voice + Anti-Hallucination                  ║
╚══════════════════════════════════════════════════════════════════╝

"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import uvicorn

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_model import (
    get_saha_response,
    reset_patient_session,
    get_patient_from_json,
    analyze_vitals_from_json,
    PATIENT_DATA_PATH,
)

logger = logging.getLogger("SAHA_API")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

# ═══════════════════════════════════════════════════════════════════
#  إعداد التطبيق
# ═══════════════════════════════════════════════════════════════════

app = FastAPI(
    title="SAHA AI — المساعد الطبي الذكي",
    description=(
        "API لتطبيق صحة AI لمساعدة المرضى وكبار السن. "
        "v4.0 — مستقل عن قاعدة البيانات، يعتمد على patient_data.json."
    ),
    version="4.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════════════════════
#  أدوات JSON المشتركة
# ═══════════════════════════════════════════════════════════════════

def _load_json() -> dict:
    """يحمّل patient_data.json ويُعيد المحتوى كاملاً."""
    try:
        with open(PATIENT_DATA_PATH, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"patients": []}
    except json.JSONDecodeError as e:
        logger.error(f"JSON parse error: {e}")
        return {"patients": []}


def _save_json(data: dict) -> bool:
    """يحفظ القاموس في patient_data.json. يُعيد True عند النجاح."""
    try:
        with open(PATIENT_DATA_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        logger.error(f"Failed to save JSON: {e}")
        return False


def _find_patient_index(data: dict, patient_id: int) -> int:
    """يُعيد index المريض في قائمة patients، أو -1 إن لم يوجد."""
    for i, p in enumerate(data.get("patients", [])):
        if p.get("patient_id") == patient_id:
            return i
    return -1


# ═══════════════════════════════════════════════════════════════════
#  نماذج Pydantic
# ═══════════════════════════════════════════════════════════════════

class UserQuery(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000, description="رسالة المريض")
    patient_id: int = Field(default=1, description="رقم المريض في patient_data.json")
    rag_context: Optional[str] = Field(default=None, description="نص RAG من ChromaDB (اختياري)")


class VitalsUpdate(BaseModel):
    """قراءة جديدة من الساعة الذكية — تُكتب مباشرة في JSON."""
    patient_id: int = Field(..., description="رقم المريض")
    heart_rate: Optional[int]   = Field(default=None, description="النبض (bpm)")
    spo2: Optional[float]       = Field(default=None, description="نسبة الأكسجين (%)")
    temperature: Optional[float]= Field(default=None, description="درجة الحرارة (°C)")
    fall_detected: bool         = Field(default=False, description="هل تم اكتشاف سقوط؟")
    device_id: Optional[str]    = Field(default=None, description="معرّف الجهاز")


class NurseRequest(BaseModel):
    """طلب ممرض منزلي — يُحفظ في JSON."""
    patient_id: int = Field(..., description="رقم المريض")
    service_type: str = Field(..., description="نوع الخدمة (قياس ضغط/غيار جرح/...)")


class NurseRequestClose(BaseModel):
    """إغلاق طلب ممرض أو تحديث حالته."""
    patient_id: int
    status: str = Field(..., description="none | pending | confirmed | completed")


# ═══════════════════════════════════════════════════════════════════
#  Startup — التحقق من وجود JSON
# ═══════════════════════════════════════════════════════════════════

@app.on_event("startup")
def _startup():
    if not Path(PATIENT_DATA_PATH).exists():
        logger.warning(
            f"⚠️  ملف {PATIENT_DATA_PATH} غير موجود! "
            "سيتم إنشاء ملف فارغ — يرجى تعبئة بيانات المرضى."
        )
        _save_json({"patients": []})
    else:
        data = _load_json()
        n = len(data.get("patients", []))
        logger.info(f"✅ تم تحميل {PATIENT_DATA_PATH} — {n} مريض")


# ═══════════════════════════════════════════════════════════════════
#  General Endpoints
# ═══════════════════════════════════════════════════════════════════

@app.get("/", tags=["General"])
def home():
    return {
        "app": "SAHA AI",
        "version": "4.0.0",
        "architecture": "JSON-Based (no DB)",
        "status": "running",
        "timestamp": datetime.now().isoformat(),
        "message": "مرحباً في صحة AI — مساعدك الطبي الذكي 🏥",
    }


@app.get("/health", tags=["General"])
def health_check():
    """فحص صحة السيرفر وتوفر ملف JSON."""
    json_ok = Path(PATIENT_DATA_PATH).exists()
    return {
        "status": "healthy" if json_ok else "degraded",
        "json_file": str(PATIENT_DATA_PATH),
        "json_available": json_ok,
        "timestamp": datetime.now().isoformat(),
    }


# ═══════════════════════════════════════════════════════════════════
#  Chat Endpoint
# ═══════════════════════════════════════════════════════════════════

@app.post("/ask", tags=["Chat"])
def ask_saha(query: UserQuery, background_tasks: BackgroundTasks):
    """
    ── الـ Endpoint الرئيسي: إرسال سؤال والحصول على رد ──

    - يقرأ بيانات المريض من patient_data.json
    - يمرر rag_context من ChromaDB (لو الموبايل أرسله)
    - يُعيد الرد العربي + مستوى الخطر + زمن الاستجابة
    """
    start = time.time()

    # تحقق من وجود المريض
    patient = get_patient_from_json(query.patient_id)
    if not patient:
        raise HTTPException(
            status_code=404,
            detail=f"المريض رقم {query.patient_id} غير موجود في patient_data.json"
        )

    # توليد الرد
    ai_response = get_saha_response(
        user_message=query.message,
        patient_id=query.patient_id,
        rag_context=query.rag_context,
    )

    # تحليل مستوى الخطر (بناءً على الكلمات المفتاحية في الرسالة والرد)
    emergency_words = ["إسعاف", "طوارئ", "123", "عاجل", "فوراً"]
    risk = "emergency" if any(w in ai_response for w in emergency_words) else "normal"

    elapsed = round(time.time() - start, 2)

    return {
        "status": "success",
        "patient_id": query.patient_id,
        "answer": ai_response,
        "risk_level": risk,
        "response_time_sec": elapsed,
    }


# ═══════════════════════════════════════════════════════════════════
#  Patient Endpoints
# ═══════════════════════════════════════════════════════════════════

@app.get("/patient/{patient_id}", tags=["Patient"])
def get_patient_info(patient_id: int):
    """
    جلب بيانات المريض الكاملة من JSON:
    البيانات الشخصية + السجل الطبي + آخر قراءات الساعة + حالة طلب الممرض.
    """
    patient = get_patient_from_json(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="المريض غير موجود")

    # تحليل القراءات الحيوية الحالية
    vitals_alerts = analyze_vitals_from_json(patient_id)

    return {
        "patient_id": patient_id,
        "personal_info": patient.get("personal_info", {}),
        "medical_history": patient.get("medical_history", {}),
        "smartwatch_readings": patient.get("smartwatch_readings", {}),
        "nurse_request": patient.get("nurse_request", {}),
        "vitals_alerts": vitals_alerts,
        "retrieved_at": datetime.now().isoformat(),
    }


@app.get("/patients", tags=["Patient"])
def list_patients():
    """قائمة بجميع المرضى المسجلين (بيانات مختصرة)."""
    data = _load_json()
    summary = []
    for p in data.get("patients", []):
        info = p.get("personal_info", {})
        summary.append({
            "patient_id": p.get("patient_id"),
            "name": info.get("name"),
            "age": info.get("age"),
            "gender": info.get("gender"),
        })
    return {"count": len(summary), "patients": summary}


@app.delete("/patient/{patient_id}/session", tags=["Patient"])
def clear_patient_session(patient_id: int):
    """إعادة تعيين جلسة المحادثة للمريض (تسجيل فقط في v4.0)."""
    patient = get_patient_from_json(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="المريض غير موجود")
    reset_patient_session(patient_id)
    return {"status": "success", "message": f"تم مسح جلسة المريض {patient_id}"}


# ═══════════════════════════════════════════════════════════════════
#  Vitals Endpoint
# ═══════════════════════════════════════════════════════════════════

@app.post("/patient/vitals", tags=["Vitals"])
def update_patient_vitals(data: VitalsUpdate):
    """
    رفع قراءة جديدة من الساعة الذكية.
    تُكتب مباشرة في حقل smartwatch_readings بـ patient_data.json.
    يُعيد قائمة بالتنبيهات الحيوية الناتجة.
    """
    json_data = _load_json()
    idx = _find_patient_index(json_data, data.patient_id)

    if idx == -1:
        raise HTTPException(status_code=404, detail="المريض غير موجود في JSON")

    # تحديث القراءات
    readings = json_data["patients"][idx].setdefault("smartwatch_readings", {})
    if data.heart_rate  is not None: readings["heart_rate"]   = data.heart_rate
    if data.spo2        is not None: readings["spo2"]         = data.spo2
    if data.temperature is not None: readings["temperature"]  = data.temperature
    readings["fall_detected"] = data.fall_detected
    readings["last_updated"]  = datetime.now().isoformat()

    if data.device_id:
        readings["device_id"] = data.device_id

    saved = _save_json(json_data)
    if not saved:
        raise HTTPException(status_code=500, detail="فشل حفظ القراءات في الملف")

    # تحليل التنبيهات
    alerts = analyze_vitals_from_json(data.patient_id)

    return {
        "status": "success",
        "message": "تم تحديث القراءات ✅",
        "updated_readings": readings,
        "vitals_alerts": alerts,
        "alert_count": len(alerts),
    }


@app.get("/patient/{patient_id}/vitals", tags=["Vitals"])
def get_patient_vitals(patient_id: int):
    """جلب آخر قراءات الساعة الذكية للمريض مع تحليل التنبيهات."""
    patient = get_patient_from_json(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="المريض غير موجود")

    readings = patient.get("smartwatch_readings", {})
    alerts   = analyze_vitals_from_json(patient_id)

    return {
        "patient_id": patient_id,
        "readings": readings,
        "alerts": alerts,
        "has_critical": any(a["severity"] == "critical" for a in alerts),
    }


# ═══════════════════════════════════════════════════════════════════
#  Nurse Request Endpoints
# ═══════════════════════════════════════════════════════════════════

@app.post("/patient/nurse-request", tags=["Nurse"])
def request_nurse(req: NurseRequest):
    """
    إنشاء طلب ممرض منزلي للمريض.
    يُحفظ في حقل nurse_request بـ patient_data.json.
    """
    json_data = _load_json()
    idx = _find_patient_index(json_data, req.patient_id)

    if idx == -1:
        raise HTTPException(status_code=404, detail="المريض غير موجود")

    nurse_req = {
        "status": "pending",
        "requested_at": datetime.now().isoformat(),
        "service_type": req.service_type,
    }
    json_data["patients"][idx]["nurse_request"] = nurse_req

    if not _save_json(json_data):
        raise HTTPException(status_code=500, detail="فشل حفظ طلب الممرض")

    return {
        "status": "success",
        "message": "تم تسجيل طلب الممرض ✅",
        "nurse_request": nurse_req,
    }


@app.patch("/patient/nurse-request/status", tags=["Nurse"])
def update_nurse_request_status(req: NurseRequestClose):
    """
    تحديث حالة طلب الممرض: none | pending | confirmed | completed.
    يستخدمه تيم الـ Backend / Mobile لتحديث الحالة بعد التأكيد.
    """
    valid_statuses = {"none", "pending", "confirmed", "completed"}
    if req.status not in valid_statuses:
        raise HTTPException(
            status_code=400,
            detail=f"حالة غير صحيحة. المقبول: {valid_statuses}"
        )

    json_data = _load_json()
    idx = _find_patient_index(json_data, req.patient_id)

    if idx == -1:
        raise HTTPException(status_code=404, detail="المريض غير موجود")

    nurse_req = json_data["patients"][idx].setdefault("nurse_request", {})
    nurse_req["status"] = req.status

    if req.status == "none":
        nurse_req["requested_at"]  = None
        nurse_req["service_type"]  = None

    if not _save_json(json_data):
        raise HTTPException(status_code=500, detail="فشل تحديث الحالة")

    return {
        "status": "success",
        "message": f"تم تحديث حالة الطلب إلى: {req.status}",
        "nurse_request": nurse_req,
    }


@app.get("/patient/{patient_id}/nurse-request", tags=["Nurse"])
def get_nurse_request(patient_id: int):
    """جلب حالة طلب الممرض الحالية للمريض."""
    patient = get_patient_from_json(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="المريض غير موجود")
    return {
        "patient_id": patient_id,
        "nurse_request": patient.get("nurse_request", {"status": "none"}),
    }