"""
╔══════════════════════════════════════════════════════════════════════╗
║           SAHA AI - Medical Data Processor v4.0                     ║
║                                                                      ║
║  ✦ Multi-language Symptom Processing (EN → AR)                       ║
║  ✦ Smart Specialty Mapping (EN + AR)                                ║
║  ✦ Chronic Disease Detection                                         ║
║  ✦ Quality Scoring with Symptom Weights                             ║
║  ✦ RAG-Optimized Text Generation for ChromaDB                       ║
║  ✦ Disease Name Normalization & Synonyms                            ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import os
import sys
import io
import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from collections import Counter

# ════════════════════════════════════════════════════════════════════
#  ENCODING FIX
# ════════════════════════════════════════════════════════════════════
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ════════════════════════════════════════════════════════════════════
#  1. TRANSLATION & MAPPING TABLES
# ════════════════════════════════════════════════════════════════════

SYMPTOM_TRANSLATIONS = {
    # === الجهاز التنفسي ===
    "fever": "حمى", "high fever": "حمى شديدة", "low grade fever": "حمى خفيفة",
    "cough": "سعال", "dry cough": "سعال جاف", "wet cough": "سعال ببلغم",
    "shortness of breath": "ضيق تنفس", "breathlessness": "اختناق",
    "chest pain": "ألم صدر", "chest tightness": "ضيق صدر",
    "phlegm": "بلغم", "sputum": "بلغم", "runny nose": "سيلان أنف",
    "nasal congestion": "احتقان أنف", "sneezing": "عطس",
    "sore throat": "التهاب حلق", "hoarseness": "بحة صوت",

    # === الجهاز الهضمي ===
    "nausea": "غثيان", "vomiting": "قيء", "diarrhea": "إسهال",
    "constipation": "إمساك", "abdominal pain": "ألم بطن",
    "stomach pain": "ألم معدة", "bloating": "انتفاخ",
    "loss of appetite": "فقدان شهية", "heartburn": "حرقة معدة",
    "indigestion": "عسر هضم", "yellow skin": "اصفرار جلد",
    "yellow eyes": "اصفرار عيون", "dark urine": "بول داكن",

    # === الجهاز العصبي ===
    "headache": "صداع", "migraine": "شقيقة", "dizziness": "دوار",
    "vertigo": "دوار حركي", "seizure": "نوبة صرع", "convulsions": "تشنجات",
    "paralysis": "شلل", "numbness": "تنمل", "tingling": "وخز",
    "confusion": "ارتباك", "memory loss": "فقدان ذاكرة",
    "slurred speech": "تلعثم في الكلام", "vision problems": "مشاكل رؤية",

    # === الجلد ===
    "skin rash": "طفح جلدي", "itching": "حكة", "red spots": "بقع حمراء",
    "dry skin": "جفاف جلد", "skin discoloration": "تغير لون الجلد",
    "bruising": "كدمات", "swelling": "تورم", "nodal skin eruptions": "بثور عقدية",

    # === العضلات والعظام ===
    "joint pain": "ألم مفاصل", "muscle pain": "ألم عضلات",
    "back pain": "ألم ظهر", "neck pain": "ألم رقبة",
    "stiffness": "تصلب", "muscle weakness": "ضعف عضلات",

    # === القلب والدورة الدموية ===
    "palpitations": "خفقان قلب", "irregular heartbeat": "عدم انتظام نبض",
    "high blood pressure": "ضغط دم مرتفع", "low blood pressure": "ضغط دم منخفض",
    "cold extremities": "برودة أطراف", "swollen legs": "تورم ساقين",

    # === عام ===
    "fatigue": "إرهاق", "tiredness": "تعب", "weakness": "ضعف عام",
    "weight loss": "فقدان وزن", "weight gain": "زيادة وزن",
    "excessive hunger": "جوع مفرط", "excessive thirst": "عطش مفرط",
    "sweating": "تعرق", "night sweats": "تعرق ليلي",
    "chills": "قشعريرة", "shivering": "رعشة",
    "anxiety": "قلق", "depression": "اكتئاب", "insomnia": "أرق",

    # === أخرى ===
    "burning micturition": "حرقان بالتبول", "blood in urine": "دم بالبول",
    "frequent urination": "تكرار التبول", "painful urination": "ألم بالتبول",
    "acidity": "حموضة", "ulcers on tongue": "قرح باللسان",
    "passage of gases": "غازات", "internal itching": "حكة داخلية",
    "toxic look": "مظهر سام", "belly pain": "ألم بطن",
    "abnormal menstruation": "دورة غير طبيعية", "spotting urination": "تقطع بالتبول",
    "dischromic patches": "بقع متغيرة اللون", "watering from eyes": "دموع",
    "increased appetite": "زيادة شهية", "polyuria": "كثرة التبول",
    "mucoid sputum": "بلغم مخاطي", "rusty sputum": "بلغم صدئ",
    "lack of concentration": "عدم تركيز", "visual disturbances": "اضطرابات بصرية",
    "receiving blood transfusion": "تلقي نقل دم",
    "receiving unsterile injections": "حقن غير معقمة",
    "coma": "غيبوبة", "stomach bleeding": "نزيف معدة",
    "distention of abdomen": "انتفاخ بطن",
    "history of alcohol consumption": "تاريخ شرب كحول",
    "fluid overload": "احتباس سوائل", "blood in sputum": "دم بالبلغم",
    "prominent veins on calf": "دوالي ساق", "painful walking": "ألم بالمشي",
    "pus filled pimples": "بثور صديدية", "blackheads": "رؤوس سوداء",
    "scurring": "تندب", "skin peeling": "تقشر جلد",
    "silver like dusting": "تغبر فضي",
    "small dents in nails": "تجاويف صغيرة بالأظافر",
    "inflammatory nails": "أظافر ملتهبة",
    "blister": "بثرة", "red sore around nose": "قرح حمراء حول الأنف",
    "yellow crust ooze": "إفرازات صفراء متقشرة",
}

DISEASE_SYNONYMS = {
    "flu": "influenza",
    "common cold": "upper respiratory infection",
    "stomach flu": "gastroenteritis",
    "food poisoning": "gastroenteritis",
    "high blood pressure": "hypertension",
    "low blood pressure": "hypotension",
    "sugar disease": "diabetes",
    "heart attack": "myocardial infarction",
    "stroke": "cerebrovascular accident",
    "tb": "tuberculosis",
    "hepatitis a": "viral hepatitis",
    "hepatitis b": "viral hepatitis",
    "hepatitis c": "viral hepatitis",
    "hepatitis d": "viral hepatitis",
    "hepatitis e": "viral hepatitis",
    "alcoholic hepatitis": "alcoholic liver disease",
    "peptic ulcer": "gastric ulcer",
    "duodenal ulcer": "gastric ulcer",
    "varicose veins": "chronic venous insufficiency",
    "hypoglycemia": "low blood sugar",
    "hyperglycemia": "high blood sugar",
    "gerd": "gastroesophageal reflux disease",
    "acid reflux": "gastroesophageal reflux disease",
}

CHRONIC_DISEASES = [
    "diabetes", "hypertension", "asthma", "heart disease", "copd",
    "chronic kidney disease", "liver cirrhosis", "hepatitis",
    "tuberculosis", "hiv", "aids", "cancer", "arthritis",
    "epilepsy", "migraine", "hypothyroidism", "hyperthyroidism",
    "anemia", "sickle cell", "thalassemia",
]

SPECIALTY_MAP = {
    "باطنة - كبد وجهاز هضمي": {
        "en": "Gastroenterology & Hepatology",
        "keywords": ["yellow", "liver", "hepatitis", "dark urine", "abdominal pain",
                     "nausea", "vomiting", "diarrhea", "constipation", "bloating",
                     "heartburn", "indigestion", "stomach", "gastric", "ulcer",
                     "jaundice", "hepatomegaly", "ascites"]
    },
    "أمراض صدرية": {
        "en": "Pulmonology",
        "keywords": ["cough", "breath", "chest", "phlegm", "high fever",
                     "sputum", "pneumonia", "bronchitis", "asthma", "tuberculosis",
                     "lung", "respiratory", "wheezing", "dyspnea", "tachypnea"]
    },
    "جلدية": {
        "en": "Dermatology",
        "keywords": ["skin", "rash", "itch", "spots", "nodal", "acne",
                     "eczema", "psoriasis", "dermatitis", "blister", "peeling",
                     "discoloration", "pimples", "blackheads", "scurring"]
    },
    "مخ وأعصاب": {
        "en": "Neurology",
        "keywords": ["headache", "seizure", "paralysis", "vision", "dizziness",
                     "vertigo", "numbness", "tingling", "confusion", "memory",
                     "speech", "tremor", "ataxia", "syncope", "convulsions"]
    },
    "عظام ومفاصل": {
        "en": "Orthopedics",
        "keywords": ["joint", "muscle", "back pain", "neck pain", "fracture",
                     "sprain", "arthritis", "stiffness", "swelling", "bone",
                     "cartilage", "tendon", "ligament", "dislocation"]
    },
    "قلب وأوعية دموية": {
        "en": "Cardiology",
        "keywords": ["chest pain", "palpitations", "heartbeat", "blood pressure",
                     "heart", "cardiac", "angina", "myocardial", "edema",
                     "cyanosis", "murmur", "tachycardia", "bradycardia"]
    },
    "أنف وأذن وحنجرة": {
        "en": "ENT (Otolaryngology)",
        "keywords": ["ear", "nose", "throat", "sinus", "tonsils", "hearing",
                     "tinnitus", "vertigo", "nasal", "pharyngitis", "laryngitis"]
    },
    "عيون": {
        "en": "Ophthalmology",
        "keywords": ["eye", "vision", "blurred", "cataract", "glaucoma",
                     "conjunctivitis", "pupil", "retina", "cornea", "watering"]
    },
    "مسالك بولية": {
        "en": "Urology",
        "keywords": ["urine", "bladder", "kidney", "urination", "prostate",
                     "hematuria", "dysuria", "frequency", "urgency", "incontinence"]
    },
    "نساء وتوليد": {
        "en": "Gynecology & Obstetrics",
        "keywords": ["menstruation", "pregnancy", "vaginal", "uterus", "ovary",
                     "breast", "labor", "fertility", "menopause", "cervix"]
    },
    "أطفال": {
        "en": "Pediatrics",
        "keywords": ["child", "infant", "newborn", "growth", "development",
                     "vaccination", "congenital", "premature", "jaundice"]
    },
    "ممارس عام / باطنة العامة": {
        "en": "General Practice / Internal Medicine",
        "keywords": []
    },
}

SYMPTOM_WEIGHTS = {
    "chest pain": 10, "shortness of breath": 9, "high fever": 8,
    "seizure": 10, "paralysis": 10, "coma": 10,
    "severe headache": 8, "stiff neck": 8, "confusion": 7,
    "blood in urine": 7, "blood in sputum": 8, "stomach bleeding": 9,
    "jaundice": 7, "yellow skin": 7, "yellow eyes": 7,
    "irregular heartbeat": 8, "palpitations": 6,
    "severe abdominal pain": 7, "persistent vomiting": 7,
    "fainting": 8, "loss of consciousness": 9,
    "severe back pain": 6, "joint swelling": 5,
    "skin rash": 4, "itching": 3, "fatigue": 3,
    "mild headache": 3, "cough": 4, "runny nose": 2,
    "sore throat": 3, "mild fever": 4, "nausea": 4,
    "dizziness": 5, "weakness": 3, "loss of appetite": 3,
}


# ════════════════════════════════════════════════════════════════════
#  2. HELPER FUNCTIONS
# ════════════════════════════════════════════════════════════════════

def normalize_disease_name(disease: str) -> str:
    """توحيد اسم المرض وإزالة المرادفات"""
    d = disease.lower().strip()
    for synonym, standard in DISEASE_SYNONYMS.items():
        if synonym in d:
            d = d.replace(synonym, standard)
    return d.strip()


def translate_symptoms(symptoms_text: str) -> str:
    """ترجمة الأعراض من إنجليزي لعربي"""
    if not symptoms_text:
        return ""
    symptoms_list = [s.strip() for s in symptoms_text.split(',')]
    translated = []
    for sym in symptoms_list:
        sym_lower = sym.lower()
        found = False
        for en, ar in sorted(SYMPTOM_TRANSLATIONS.items(), key=lambda x: -len(x[0])):
            if en in sym_lower:
                translated.append(ar)
                found = True
                break
        if not found:
            translated.append(sym)
    return ', '.join(translated)


def infer_specialty(symptoms: str) -> Tuple[str, str]:
    """استنتاج التخصص من الأعراض. Returns: (specialty_ar, specialty_en)"""
    s = symptoms.lower()
    scores = {}
    for specialty_ar, data in SPECIALTY_MAP.items():
        score = sum(1 for kw in data["keywords"] if kw in s)
        if score > 0:
            scores[specialty_ar] = score
    if not scores:
        return "ممارس عام / باطنة العامة", "General Practice / Internal Medicine"
    best = max(scores, key=scores.get)
    return best, SPECIALTY_MAP[best]["en"]


def calculate_quality_score(row: pd.Series, symptom_cols: List[str]) -> int:
    """حساب درجة جودة البيانات (max 50)"""
    score = 0
    symptoms_text = str(row.get('combined_symptoms', '')).lower()
    disease = str(row.get('Disease', '')).strip()
    if not disease or not symptoms_text:
        return 0
    symptoms_list = [s.strip() for s in symptoms_text.split(',') if s.strip()]
    count = len(symptoms_list)
    if count >= 5: score += 10
    elif count >= 3: score += 7
    elif count >= 1: score += 3
    for symptom_keyword, weight in SYMPTOM_WEIGHTS.items():
        if symptom_keyword in symptoms_text:
            score += weight
    specialty_ar, _ = infer_specialty(symptoms_text)
    if specialty_ar != "ممارس عام / باطنة العامة":
        score += 2
    return min(score, 50)


def detect_chronic_disease(disease: str) -> bool:
    """اكتشاف إذا كان المرض مزمن"""
    d = disease.lower()
    return any(chronic in d for chronic in CHRONIC_DISEASES)


def generate_rag_text(row: pd.Series) -> str:
    """توليد النص الأمثل للـ Vector DB / RAG"""
    return "\n".join([
        f"=== {row['Disease'].upper()} ===",
        "",
        f"🩺 التشخيص: {row['Disease']}",
        f"📋 الأعراض (عربي): {row['symptoms_ar']}",
        f"📋 Symptoms (EN): {row['combined_symptoms']}",
        f"🏥 التخصص المطلوب: {row['specialty']} ({row['specialty_en']})",
        f"📊 نوع الحالة: {'مزمنة' if row['is_chronic'] else 'حادة / طارئة'}",
        f"⭐ درجة الجودة: {row['quality_score']}/50",
    ])


def generate_summary_text(row: pd.Series) -> str:
    """نص موجز للـ Frontend / Chatbot"""
    return (
        f"المرض: {row['Disease']}\n"
        f"الأعراض: {row['symptoms_ar']}\n"
        f"التخصص: {row['specialty']}"
    )


# ════════════════════════════════════════════════════════════════════
#  3. MAIN PROCESSING FUNCTION
# ════════════════════════════════════════════════════════════════════

def process_medical_data(
    input_path: str = None,
    output_path: str = None,
    stats_path: str = None,
):
    """
    معالجة dataset.csv لبناء بيانات ChromaDB.

    ملاحظة: هذه الدالة لا علاقة لها بـ patient_data.json.
    هي تعالج البيانات الطبية العامة لبناء الـ Vector DB (RAG).
    """

    # AUTO-DETECT PROJECT ROOT & PATHS
    current_file = os.path.abspath(__file__) if '__file__' in dir() else os.path.abspath(sys.argv[0])
    current_dir  = os.path.dirname(current_file)

    possible_roots = [
        current_dir,
        os.path.dirname(current_dir),
        os.path.dirname(os.path.dirname(current_dir)),
    ]

    project_root = None
    for root in possible_roots:
        if os.path.exists(os.path.join(root, 'Data')):
            project_root = root
            break

    if project_root is None:
        project_root = os.path.dirname(current_dir)
        if not os.path.exists(os.path.join(project_root, 'Data')):
            project_root = current_dir

    data_dir = os.path.join(project_root, 'Data')
    if input_path  is None: input_path  = os.path.join(data_dir, 'dataset.csv')
    if output_path is None: output_path = os.path.join(data_dir, 'processed_data.csv')
    if stats_path  is None: stats_path  = os.path.join(data_dir, 'processing_stats.json')

    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"📁 تم إنشاء مجلد: {data_dir}")

    print(f"📂 المشروع: {project_root}")
    print(f"📂 ملف الإدخال: {input_path}")
    print(f"📂 ملف الإخراج: {output_path}")

    # 3.1 LOAD DATA
    try:
        print("📂 جاري تحميل قاعدة البيانات الطبية...")
        df = pd.read_csv(input_path)
        print(f"✅ تم تحميل {len(df)} صف")
    except Exception as e:
        print(f"❌ خطأ: {e}")
        print(f"💡 تأكد من وجود: {input_path}")
        return

    # 3.2 IDENTIFY SYMPTOM COLUMNS
    symptom_cols = [c for c in df.columns if 'Symptom' in c or 'symptom' in c.lower()]
    if not symptom_cols:
        symptom_cols = [c for c in df.columns if c not in ['Disease', 'disease', ' prognosis']]
    print(f"🔍 تم العثور على {len(symptom_cols)} عمود أعراض")

    # 3.3 CLEANING
    print("🧹 جاري تنظيف البيانات...")
    for col in symptom_cols + ['Disease']:
        if col in df.columns and df[col].dtype == 'object':
            df[col] = df[col].astype(str).str.replace('_', ' ').str.strip().str.lower()
    df[symptom_cols] = df[symptom_cols].fillna('')
    df['Disease'] = df['Disease'].fillna('')
    df = df[df['Disease'] != '']
    before_dedup = len(df)
    df = df.drop_duplicates()
    print(f"🗑️ تم حذف {before_dedup - len(df)} صف مكرر")

    # 3.4 COMBINE SYMPTOMS
    print("🔗 جاري تجميع الأعراض...")
    def combine_symptoms(row):
        items = [str(row.get(c, '')).strip()
                 for c in symptom_cols
                 if str(row.get(c, '')).strip().lower() not in ['nan', 'none', '']]
        return ', '.join(items)
    df['combined_symptoms'] = df.apply(combine_symptoms, axis=1)
    df = df[df['combined_symptoms'] != '']
    print(f"✅ تم تجميع الأعراض: {len(df)} صف صالح")

    # 3.5 NORMALIZE DISEASE NAMES
    print("🏥 جاري توحيد أسماء الأمراض...")
    df['Disease'] = df['Disease'].apply(normalize_disease_name)

    # 3.6 TRANSLATE SYMPTOMS
    print("🌐 جاري ترجمة الأعراض للعربية...")
    df['symptoms_ar'] = df['combined_symptoms'].apply(translate_symptoms)

    # 3.7 INFER SPECIALTY
    print("🧠 جاري استنتاج التخصصات الطبية...")
    specialties = df['combined_symptoms'].apply(infer_specialty)
    df['specialty']    = specialties.apply(lambda x: x[0])
    df['specialty_en'] = specialties.apply(lambda x: x[1])

    # 3.8 DETECT CHRONIC DISEASES
    print("💊 جاري تحديد الأمراض المزمنة...")
    df['is_chronic'] = df['Disease'].apply(detect_chronic_disease)
    chronic_count = df['is_chronic'].sum()
    print(f"   🔴 مزمنة: {chronic_count} | 🟢 حادة: {len(df) - chronic_count}")

    # 3.9 QUALITY SCORING
    print("⭐ جاري حساب درجات الجودة...")
    df['quality_score'] = df.apply(lambda row: calculate_quality_score(row, symptom_cols), axis=1)
    q_stats = df['quality_score'].describe()
    print(f"   متوسط: {q_stats['mean']:.1f} | أعلى: {q_stats['max']:.0f} | أقل: {q_stats['min']:.0f}")
    min_quality = 5 if len(df) > 1000 else 3
    before_filter = len(df)
    df = df[df['quality_score'] >= min_quality]
    print(f"   تم حذف {before_filter - len(df)} صف جودة منخفضة (<{min_quality})")

    # 3.10 GENERATE RAG TEXTS
    print("📝 جاري توليد النصوص للـ AI...")
    df['rag_text']     = df.apply(generate_rag_text, axis=1)
    df['summary_text'] = df.apply(generate_summary_text, axis=1)

    # 3.11 REORDER COLUMNS
    priority_cols = [
        'Disease', 'symptoms_ar', 'combined_symptoms',
        'specialty', 'specialty_en', 'is_chronic', 'quality_score',
        'rag_text', 'summary_text'
    ]
    other_cols = [c for c in df.columns if c not in priority_cols]
    df = df[priority_cols + other_cols]

    # 3.12 SAVE OUTPUT
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"💾 تم حفظ الملف المعالج: {output_path}")

    # 3.13 SAVE STATS
    stats = {
        "processing_date":   datetime.now().isoformat(),
        "total_records":     len(df),
        "chronic_diseases":  int(chronic_count),
        "acute_diseases":    int(len(df) - chronic_count),
        "quality_stats": {
            "mean":   round(float(q_stats['mean']), 2),
            "min":    int(q_stats['min']),
            "max":    int(q_stats['max']),
            "median": round(float(q_stats['50%']), 2),
        },
        "specialty_distribution": dict(df['specialty'].value_counts().to_dict()),
        "top_diseases": dict(df['Disease'].value_counts().head(10).to_dict()),
        "symptom_translation_coverage": {
            "translated": int((df['symptoms_ar'] != df['combined_symptoms']).sum()),
            "total": len(df),
        },
    }
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"📊 تم حفظ الإحصائيات: {stats_path}")

    # 3.14 PRINT SUMMARY
    print("\n" + "=" * 55)
    print("✅ تم الانتهاء من معالجة البيانات بنجاح!")
    print("=" * 55)
    print(f"📊 إجمالي الحالات الجاهزة: {len(df)} حالة")
    print(f"🔴 مزمنة: {chronic_count} | 🟢 حادة: {len(df) - chronic_count}")
    print(f"⭐ متوسط جودة البيانات: {q_stats['mean']:.1f}/50")
    print("\n📈 توزيع التخصصات:")
    for spec, count in df['specialty'].value_counts().head(8).items():
        print(f"   • {spec}: {count} حالة")
    print("\n🏆 Top 5 أمراض:")
    for disease, count in df['Disease'].value_counts().head(5).items():
        print(f"   • {disease}: {count} حالة")
    print("=" * 55)

    return df


# ════════════════════════════════════════════════════════════════════
#  4. UTILITY FUNCTIONS (للاستخدام الخارجي)
# ════════════════════════════════════════════════════════════════════

def load_processed_data(path: str = 'Data/processed_data.csv') -> Optional[pd.DataFrame]:
    """تحميل البيانات المعالجة"""
    try:
        return pd.read_csv(path, encoding='utf-8-sig')
    except Exception as e:
        print(f"❌ خطأ في تحميل البيانات: {e}")
        return None


def search_diseases_by_symptom(symptom_query: str, df: pd.DataFrame = None) -> pd.DataFrame:
    """البحث عن أمراض بناءً على عرض معين"""
    if df is None:
        df = load_processed_data()
        if df is None:
            return pd.DataFrame()
    query = symptom_query.lower()
    mask = (
        df['combined_symptoms'].str.lower().str.contains(query, na=False) |
        df['symptoms_ar'].str.contains(query, na=False)
    )
    return df[mask][['Disease', 'symptoms_ar', 'specialty', 'quality_score']].sort_values(
        'quality_score', ascending=False
    )


def get_disease_info(disease_name: str, df: pd.DataFrame = None) -> Optional[dict]:
    """جلب معلومات مرض معين"""
    if df is None:
        df = load_processed_data()
        if df is None:
            return None
    disease_name = disease_name.lower().strip()
    row = df[df['Disease'].str.lower() == disease_name]
    if row.empty:
        row = df[df['Disease'].str.lower().str.contains(disease_name, na=False)]
    if row.empty:
        return None
    r = row.iloc[0]
    return {
        "disease":      r['Disease'],
        "symptoms_en":  r['combined_symptoms'],
        "symptoms_ar":  r['symptoms_ar'],
        "specialty":    r['specialty'],
        "specialty_en": r['specialty_en'],
        "is_chronic":   bool(r['is_chronic']),
        "quality_score":int(r['quality_score']),
    }


# ════════════════════════════════════════════════════════════════════
#  5. ENTRY POINT
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    df = process_medical_data()