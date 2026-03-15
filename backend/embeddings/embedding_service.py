"""
embedding_service.py

This module manages the initialization and usage of vector embeddings.
It wraps HuggingFace embeddings via LangChain to generate dense vectors from text chunks.
"""

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    HuggingFaceEmbeddings = None

class EmbeddingService:
    """
    A service class to provide text embeddings using a HuggingFace model.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu"):
        """
        Initialize the embedding service.
        
        Args:
            model_name (str): The name or path of the HuggingFace sentence-transformers model.
            device (str): Device to run the model on (e.g., 'cpu' or 'cuda').
        """
        self.model_name = model_name
        self.device = device
        self._embeddings = None

    def get_embeddings_model(self):
        """
        Lazy-loads and returns the embeddings model instance.
        
        Returns:
            HuggingFaceEmbeddings: The LangChain embeddings wrapper.
        """
        if HuggingFaceEmbeddings is None:
            raise ImportError("Please install langchain-huggingface and sentence-transformers.")

        if self._embeddings is None:
            model_kwargs = {'device': self.device}
            encode_kwargs = {'normalize_embeddings': True}
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs=model_kwargs,
                encode_kwargs=encode_kwargs
            )
        
        return self._embeddings

    def embed_query(self, text: str):
        """
        Embed a single search query.
        
        Args:
            text (str): The query text.
            
        Returns:
            List[float]: The dense vector representing the text.
        """
        model = self.get_embeddings_model()
        return model.embed_query(text)
