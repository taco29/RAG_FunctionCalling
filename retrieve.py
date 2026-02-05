from chunking import Preprocess
from db import CreateVectorStore
from embedding import Embedding
from typing import Optional, List
from langchain_core.documents import Document

class EmbeddingManager:
    """Singleton class để quản lý embedding model, tránh tạo lại mỗi lần sử dụng (load embedding model 1 lần duy nhất)"""
    _instance: Optional['EmbeddingManager'] = None
    _embedding = None
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
        
    def get_embedding(self):
        """Load embedding model nếu chưa load, trả về embedding model đã load"""
        if self._embedding is None:
            self._embedding = Embedding().get()
        return self._embedding

class Retrieve():
    def __init__(self, path: str, k: int = 3, collection_name: str = "data"):
        self.path = path
        self.k = k
        self.collection_name = collection_name
        self.chunker = Preprocess()
        self._embedding_manager = EmbeddingManager()
        self._vectorstore = None
        self._retriever = None
    
    def _load_and_chunk_docs(self) -> List[Document]:
        """Load, chunk docs từ file"""
        text = self.chunker.load_docs(self.path)
        return self.chunker.chunking(text)
    
    def _create_vectorstore(self):
        """Tạo vector store từ docs đã chunk, hoặc lấy từ collection đã tồn tại"""
        if self._vectorstore is None:
            embedding = self._embedding_manager.get_embedding()
            db = CreateVectorStore()
            
            # Kiểm tra collection đã tồn tại chưa
            existing_store = db.get_existing_vectorstore(embedding, self.collection_name)
            if existing_store is not None:
                print(f"[Retrieve] Sử dụng collection đã tồn tại: {self.collection_name}")
                self._vectorstore = existing_store
            else:
                # Tạo mới nếu chưa có
                print(f"[Retrieve] Tạo collection mới: {self.collection_name}")
                docs = self._load_and_chunk_docs()
                self._vectorstore = db.create_vectorstore(
                    docs, embedding, self.collection_name
                )
        return self._vectorstore
    
    def get_retriever(self):
        """Lấy retriever từ vector store"""
        if self._retriever is None:
            vectorstore = self._create_vectorstore()
            self._retriever = vectorstore.as_retriever(search_type= "similarity",search_kwargs={"k": self.k})
        return self._retriever
    
    def search_docs(self, query: str) -> List[Document]:
        """Tìm kiếm docs liên quan đến query"""
        retriever = self.get_retriever()
        return retriever.invoke(query)
    def get_chunk(self) -> List[Document]:
        """Lấy các chunk đã được tách từ tài liệu"""
        return self._load_and_chunk_docs()

class RetrieverFactory:
    """Factory để quản lý các Retriever, tránh tạo lại nhiều lần cho cùng 1 file"""
    _retrievers = {}
    @classmethod
    def create_retriever(cls, path: str, k: int = 3, collection_name: Optional[str] = None) -> Retrieve:
        """Lấy hoặc tạo mới Retriever cho một file"""
        #Tạo unique key cho mỗi retriever
        if collection_name is None:
            collection_name = path.replace("\\", "_").replace("/", "_").replace(".", "_")
        key = f"{path}_{collection_name}"
         
        if key not in cls._retrievers:
            cls._retrievers[key] = Retrieve(
                path= path,
                k= k,
                collection_name= collection_name
            )
        #cập nhật nếu k thay đổi
        cls._retrievers[key].k= k   
        return  cls._retrievers[key]
    @classmethod
    def clear_cache(cls):
        """Xóa cache retrievers"""
        cls._retrievers.clear()