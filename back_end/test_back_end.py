import torch

# Load checkpoint
checkpoint_path = "rnn_langid_2.pth"
checkpoint = torch.load(checkpoint_path, map_location="cpu")  # load trên CPU cho an toàn

# Kiểm tra keys có trong checkpoint
print("Keys in checkpoint:", checkpoint.keys())

# Kiểm tra model_state_dict
if "model_state_dict" in checkpoint:
    print("\n✅ model_state_dict keys:")
    for k in list(checkpoint["model_state_dict"].keys())[:10]:  # in 10 key đầu
        print(k)
else:
    print("❌ model_state_dict not found")

# Kiểm tra embedding_state_dict
if "embedding_state_dict" in checkpoint:
    print("\n✅ embedding_state_dict keys:")
    for k in list(checkpoint["embedding_state_dict"].keys())[:10]:  # in 10 key đầu
        print(k)
else:
    print("❌ embedding_state_dict not found")

# Kiểm tra label_encoder
if "label_encoder" in checkpoint:
    print("\n✅ label_encoder:", checkpoint["label_encoder"])
else:
    print("❌ label_encoder not found")

# Kiểm tra vocab
if "vocab" in checkpoint:
    print("\n✅ vocab size:", len(checkpoint["vocab"]))
    print("Sample vocab:", checkpoint["vocab"][:20])
else:
    print("❌ vocab not found")
