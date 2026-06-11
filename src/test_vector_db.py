import chromadb
from chromadb.utils import embedding_functions

def test_my_medical_db(user_query):
    # 1. الاتصال بقاعدة البيانات اللي عملناها
    db_path = 'medical_vector_db'
    client = chromadb.PersistentClient(path=db_path)
    
    # 2. تعريف نفس موديل الـ Embedding (عشان يفهم السؤال بنفس الطريقة)
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

    # 3. الوصول للـ Collection
    collection = client.get_collection(name="medical_knowledge", embedding_function=emb_fn)

    print(f"🔍 السؤال التجريبي: {user_query}")
    print("-" * 30)

    # 4. البحث (Query)
    # n_results=2 يعني هات لي أقرب نتيجتين
    results = collection.query(
        query_texts=[user_query],
        n_results=2
    )

    # 5. عرض النتائج
    for i in range(len(results['documents'][0])):
        print(f"النتيجة رقم {i+1}:")
        print(f"📄 النص المستخرج: {results['documents'][0][i]}")
        print(f"🩺 التخصص المخزن: {results['metadatas'][0][i]['specialty']}")
        print(f"🎯 نسبة التشابه (Distance): {results['distances'][0][i]:.4f}")
        print("-" * 20)

if __name__ == "__main__":
    # جربي تسألي سؤال بالإنجليزية (بما إن الداتا إنجليزية) 
    # وشوفي هيطلع لك Hepatitis ولا لأ
    test_query = "I have yellowish skin, abdominal pain and dark urine"
    test_my_medical_db(test_query)