# main.py
from fastapi import FastAPI
from pydantic import BaseModel
import torch
import torch.nn as nn
from fastapi.middleware.cors import CORSMiddleware
from mongoDB import client, db, collection, save_prediction


# =========================
# Import RNN từ file rnn_model.py
# =========================
from rnn_model import RNN

# =========================
# FastAPI setup
# =========================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # FE URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# Load model + embedding + vocab + labels
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint_path = "rnn_langid_4.pth"
checkpoint = torch.load(checkpoint_path, map_location=device)

# vocab & label encoder
vocab = checkpoint["vocab"]
classes = checkpoint["label_encoder"]  # ['en', 'fr', ...]

# mapping từ nhãn -> tên tiếng Anh
label_to_lang = {
    "en": "English",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "ru": "Russian",
    "zh": "Chinese",
    "ja": "Japanese",
    "ar": "Arabic",
    "hi": "Hindi",
    "pl": "Polish",
    "th": "Thai",
    "vi": "Vietnamese",
    "bg": "Bulgarian",
    "sw": "Swahili",
    "el": "Greek",
    "ur": "Urdu",
    "tr": "Turkish"
}



char_to_idx = {c: i + 1 for i, c in enumerate(vocab)}

# Hyperparameters
vocab_size = len(vocab) + 1
input_size = 128
hidden_size = 256
output_size = len(classes)

# Khởi tạo embedding + model
embedding = nn.Embedding(vocab_size, input_size)
model = RNN(input_size, hidden_size, output_size)

# Load trọng số
model.load_state_dict(checkpoint["model_state_dict"])
embedding.load_state_dict(checkpoint["embedding_state_dict"])
model.eval()

# =========================
# Pydantic model cho input
# =========================
class TextInput(BaseModel):
    text: str

# =========================
# Preprocess text giống lúc train
# =========================
max_len = 20

def preprocess_text(text: str):
    encoded = [char_to_idx.get(c, 0) for c in text[:max_len]]
    padded = encoded + [0] * (max_len - len(encoded))
    X = torch.tensor([padded])
    X = embedding(X).permute(1, 0, 2)
    return X

# =========================
# Predict API   
# =========================
@app.post("/predict")
def predict(input_data: TextInput):
    text = input_data.text
    X = preprocess_text(text)
    hidden = model.init_hidden(1)
    with torch.no_grad():
        outputs, _ = model(X, hidden)
        pred_idx = torch.argmax(outputs[-1], dim=1).item()
        label = classes[pred_idx]  # 'en', 'fr', ...
        language = label_to_lang.get(label, "Unknown")
        save_prediction(text, language)
    return {"language": language}
