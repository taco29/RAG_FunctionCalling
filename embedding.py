from langchain_huggingface import HuggingFaceEmbeddings
import torch

class Embedding():
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", normalize: bool = True): #vector về độ dài 1
        self.model_name = model_name
        self.normalize = normalize

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Sử dụng {device} cho việc embedding")
        self.embedding = HuggingFaceEmbeddings(
            model_name= self.model_name,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": self.normalize}
        )
    def get(self):
        return self.embedding
    