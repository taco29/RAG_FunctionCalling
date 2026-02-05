import os
from retrieve import Retrieve

class DocumentSearcher:
    """Base class để tìm docs"""

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "data")

    def __init__(self, filename: str, k: int = 3, collection_name: str = "data"):
        self.filepath = os.path.join(self.DATA_DIR, filename)
        self.retrieve = Retrieve(
            path=self.filepath,
            k=k,
            collection_name=collection_name
        )
    def search(self, query: str) -> list:
        """Tìm kiếm docs liên quan đến query"""
        return self.retrieve.search_docs(query)
    def to_json(self, docs: list) -> dict:
        """Chuyển docs sang dạng json"""
        items = [{"content": doc.page_content, 
                  "metadata": getattr(doc, 'metadata', {}) or {}} 
                 for doc in docs]
        return {self.doc_type: items}
    def query(self, query: str) -> dict:
        """Tìm kiếm docs và trả về kết quả dạng json"""
        docs = self.search(query)
        return self.to_json(docs)
class EmployeeSearch(DocumentSearcher):
    doc_type = "employees"
    def __init__(self, k:int = 5):
        super().__init__(filename="employee_info.txt", k=k, collection_name="employees")
class ProductSearch(DocumentSearcher):
    doc_type = "products"
    def __init__(self, k:int = 5):
        super().__init__(filename="products.txt", k=k, collection_name="products")
class ReviewSearch(DocumentSearcher):
    doc_type = "reviews"
    def __init__(self, k:int = 5):
        super().__init__(filename="reviews.txt", k=k, collection_name="reviews")

def about_employee(query: str) -> dict:
    return EmployeeSearch().query(query)
def about_product(query: str) -> dict:
    return ProductSearch().query(query)
def about_review(query: str) -> dict:
    return ReviewSearch().query(query)
