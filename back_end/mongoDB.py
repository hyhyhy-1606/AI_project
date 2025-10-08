from pymongo import MongoClient, errors

client = MongoClient("mongodb://localhost:27017/", connect=False)

db = client["language_db"]
collection = db["predictions"]

def save_prediction(text: str, language: str):
    global client, db, collection  # ✅ đặt ở đầu hàm

    try:
        client.admin.command("ping")
        collection.insert_one({"text": text, "language": language})
        print(f"✅ Saved: {text[:30]}... -> {language}")
    except errors.PyMongoError as e:
        print(f"⚠️ MongoDB reconnecting: {e}")
        client = MongoClient("mongodb://localhost:27017/")
        db = client["language_db"]
        collection = db["predictions"]
        collection.insert_one({"text": text, "language": language})
