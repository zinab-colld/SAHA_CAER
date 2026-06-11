import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
import os

def build_vector_database():
    input_path = 'Data/processed_data.csv'
    db_path = 'medical_vector_db' # المجلد اللي هيتحفظ فيه الـ Database

    # 1. تحميل البيانات المعالجة
    if not os.path.exists(input_path):
        print(f"❌ خطأ: لم يتم العثور على {input_path}. شغل data_engine.py أولاً.")
        return

    df = pd.read_csv(input_path)
    print(f"📂 تم تحميل {len(df)} صف من البيانات المعالجة.")

    # 2. إعداد ChromaDB
    # بنستخدم Sentence Transformer كـ Embedding Function (مجانية وسريعة)
    client = chromadb.PersistentClient(path=db_path)
    
    # اختيار موديل يدعم لغات متعددة (عربي/إنجليزي) لو متاح، أو موديل قوي للإنجليزية
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

    # إنشاء الـ Collection (زي الجدول في SQL)
    # get_or_create عشان ميعملش Duplicate لو شغلتي الكود مرتين
    collection = client.get_or_create_collection(
        name="medical_knowledge",
        embedding_function=emb_fn
    )

    # 3. تجهيز البيانات للـ Vector DB
    # chroma بتحتاج: documents (النصوص), ids (معرفات فريدة), metadatas (بيانات إضافية)
    documents = df['final_text'].tolist()
    
    # الـ Metadatas بتساعدنا نفلتر النتائج لو حبينا (مثلاً حسب المرض)
    metadatas = [{"disease": d, "specialty": s} for d, s in zip(df['Disease'], df['specialty'])]
    
    # عمل ID لكل صف (مثلاً: id_0, id_1, ...)
    ids = [f"id_{i}" for i in range(len(df))]

    # 4. إضافة البيانات للـ Database
    print("🚀 جاري تحويل النصوص إلى Vectors وحفظها في ChromaDB... قد يستغرق ذلك لحظات.")
    
    # بنضيف البيانات على دفعات (Batches) عشان م يحصلش Crash لو الداتا كبيرة
    batch_size = 100
    for i in range(0, len(ids), batch_size):
        collection.add(
            documents=documents[i:i + batch_size],
            metadatas=metadatas[i:i + batch_size],
            ids=ids[i:i + batch_size]
        )

    print(f"✅ تم بناء قاعدة البيانات المتجهة بنجاح في المجلد: {db_path}")

if __name__ == "__main__":
    build_vector_database()