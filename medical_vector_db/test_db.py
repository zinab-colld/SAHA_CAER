import chromadb
client = chromadb.PersistentClient(path="./medical_vector_db")
collection = client.get_collection(name="saha_knowledge")
print(f"✅ تم العثور على: {collection.count()} سجل طبي في الذاكرة!")
