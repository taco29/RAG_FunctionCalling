from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document

separator = ["\n\n", "\n", "▪", "•", "◦", " ", ""]

class Preprocess():
    def __init__(self, chunk_size= 800, chunk_overlap= 50):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separator
        )
    def load_docs(self, path: str):
        loader = TextLoader(path, encoding="utf-8")
        documents = loader.load()[0].page_content
        return documents
    def chunking(self, docs: str):
        return [Document(page_content=chunk) for chunk in self.text_splitter.split_text(docs)]