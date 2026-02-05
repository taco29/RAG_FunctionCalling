from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
import uuid

class CreateVectorStore:
    def __init__(self, url="http://localhost:6868/"):
        self.client = QdrantClient(url)
        self.url = url

    def create_vectorstore(self, documents, embedding, collection_name="data", recreate=False):
        """
        Tạo vector store từ documents
        Args:
            documents: Danh sách documents
            embedding: Embedding model
            collection_name: Tên collection
            recreate: Nếu True, xóa collection cũ và tạo mới
        """
        ids = [str(uuid.uuid4()) for _ in documents]
        
        # Lấy vector size
        try:
            vector_size = embedding.embedding_dimension
        except Exception:
            try:
                sample = embedding.embed_query("test")
            except Exception:
                sample = embedding.embed_documents(["test"])[0]
            vector_size = len(sample)
        
        # Xóa collection cũ nếu recreate=True hoặc nếu collection đã tồn tại
        if recreate and self.client.collection_exists(collection_name):
            print(f"[DB] Xóa collection cũ: {collection_name}")
            self.client.delete_collection(collection_name)
        
        # Tạo collection mới nếu chưa tồn tại
        if not self.client.collection_exists(collection_name):
            print(f"[DB] Tạo collection mới: {collection_name}")
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
            )
        
        return QdrantVectorStore.from_documents(
            documents=documents,
            embedding=embedding,
            collection_name=collection_name,
            url=self.url,
            ids=ids
        )
    
    def get_existing_vectorstore(self, embedding, collection_name):
        """
        Lấy vector store đã tồn tại (không tạo mới)
        """
        if not self.client.collection_exists(collection_name):
            return None
        return QdrantVectorStore(
            client=self.client,
            collection_name=collection_name,
            embedding=embedding
        )
