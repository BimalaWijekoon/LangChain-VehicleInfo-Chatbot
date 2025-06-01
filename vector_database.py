"""
Vector Database Manager
Manages ChromaDB vector database for storing and retrieving vehicle embeddings.
"""

import chromadb
from chromadb.config import Settings
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Optional, Tuple
import logging
import json
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorDatabase:
    """Manages vector embeddings and similarity search for vehicle data"""
    
    def __init__(self, persist_directory: str = "g:\\Langchain chatbot\\chroma_db"):
        """Initialize the vector database"""
        self.persist_directory = persist_directory
        self.embedding_model_name = "all-MiniLM-L6-v2"  # Fast and efficient model
        
        # Initialize embedding model
        logger.info(f"Loading embedding model: {self.embedding_model_name}")
        self.embedding_model = SentenceTransformer(self.embedding_model_name)
        
        # Initialize ChromaDB
        self._initialize_chroma()
        
    def _initialize_chroma(self):
        """Initialize ChromaDB client and collection"""
        try:
            # Create persist directory if it doesn't exist
            os.makedirs(self.persist_directory, exist_ok=True)
            
            # Initialize ChromaDB client with persistent storage
            self.client = chromadb.PersistentClient(path=self.persist_directory)
            
            # Create or get collection
            self.collection = self.client.get_or_create_collection(
                name="vehicle_knowledge",
                metadata={"description": "Vehicle data and FAQ embeddings"}
            )
            
            logger.info(f"ChromaDB initialized with collection: {self.collection.name}")
            logger.info(f"Current collection count: {self.collection.count()}")
            
        except Exception as e:
            logger.error(f"Error initializing ChromaDB: {e}")
            raise
    
    def create_embeddings(self, texts: List[str]) -> np.ndarray:
        """Create embeddings for a list of texts"""
        logger.info(f"Creating embeddings for {len(texts)} texts...")
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        return embeddings
    
    def add_vehicle_data(self, df: pd.DataFrame):
        """Add vehicle data to the vector database"""
        logger.info("Adding vehicle data to vector database...")
        
        # Prepare data for ChromaDB
        documents = []
        metadatas = []
        ids = []
        
        for idx, row in df.iterrows():
            # Use full description for embedding
            documents.append(row['full_description'])
            
            # Store metadata
            metadata = {
                "type": "vehicle",
                "make": row['make'],
                "model": row['model'],
                "year": str(row['year']),
                "vehicle_type": row['type'],
                "price": str(row['price']),
                "mpg_city": str(row['mpg_city']),
                "mpg_highway": str(row['mpg_highway']),
                "price_category": row['price_category'],
                "efficiency_category": row['efficiency_category']
            }
            metadatas.append(metadata)
            ids.append(f"vehicle_{idx}")
        
        # Add to collection
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        logger.info(f"Added {len(documents)} vehicle records to database")
    
    def add_faq_data(self, faq_data: List[Dict]):
        """Add FAQ data to the vector database"""
        logger.info("Adding FAQ data to vector database...")
        
        documents = []
        metadatas = []
        ids = []
        
        for idx, faq in enumerate(faq_data):
            # Combine question and answer for better search
            document = f"Question: {faq['question']} Answer: {faq['answer']}"
            documents.append(document)
            
            metadata = {
                "type": "faq",
                "question": faq['question'],
                "answer": faq['answer'],
                "category": faq['category']
            }
            metadatas.append(metadata)
            ids.append(f"faq_{idx}")
        
        # Add to collection
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        logger.info(f"Added {len(documents)} FAQ records to database")
    
    def search_similar(self, query: str, n_results: int = 5, filter_metadata: Dict = None) -> Dict:
        """Search for similar content using vector similarity"""
        logger.info(f"Searching for: '{query}'")
        
        try:
            # Perform similarity search
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                where=filter_metadata
            )
            
            # Format results
            formatted_results = {
                "query": query,
                "results": []
            }
            
            if results['documents'] and results['documents'][0]:
                for i in range(len(results['documents'][0])):
                    result = {
                        "document": results['documents'][0][i],
                        "metadata": results['metadatas'][0][i],
                        "distance": results['distances'][0][i] if results['distances'] else None,
                        "id": results['ids'][0][i]
                    }
                    formatted_results["results"].append(result)
            
            logger.info(f"Found {len(formatted_results['results'])} similar results")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error searching database: {e}")
            return {"query": query, "results": []}
    
    def search_vehicles(self, query: str, n_results: int = 3) -> List[Dict]:
        """Search specifically for vehicle information"""
        results = self.search_similar(
            query=query,
            n_results=n_results,
            filter_metadata={"type": "vehicle"}
        )
        return results['results']
    
    def search_faq(self, query: str, n_results: int = 3) -> List[Dict]:
        """Search specifically for FAQ information"""
        results = self.search_similar(
            query=query,
            n_results=n_results,
            filter_metadata={"type": "faq"}
        )
        return results['results']
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the vector database"""
        try:
            count = self.collection.count()
            
            # Get sample of metadata to understand data types
            if count > 0:
                sample = self.collection.get(limit=min(10, count))
                
                # Count by type
                type_counts = {}
                for metadata in sample['metadatas']:
                    data_type = metadata.get('type', 'unknown')
                    type_counts[data_type] = type_counts.get(data_type, 0) + 1
                
                return {
                    "total_documents": count,
                    "collection_name": self.collection.name,
                    "embedding_model": self.embedding_model_name,
                    "sample_types": type_counts,
                    "persist_directory": self.persist_directory
                }
            else:
                return {
                    "total_documents": 0,
                    "collection_name": self.collection.name,
                    "embedding_model": self.embedding_model_name,
                    "message": "No documents in collection"
                }
                
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {"error": str(e)}
    
    def clear_collection(self):
        """Clear all data from the collection"""
        try:
            # Delete the collection
            self.client.delete_collection(name="vehicle_knowledge")
            
            # Recreate the collection
            self.collection = self.client.get_or_create_collection(
                name="vehicle_knowledge",
                metadata={"description": "Vehicle data and FAQ embeddings"}
            )
            
            logger.info("Collection cleared successfully")
            
        except Exception as e:
            logger.error(f"Error clearing collection: {e}")
    
    def get_relevant_context(self, query: str, max_results: int = 5) -> str:
        """Get relevant context for a query as formatted text"""
        # Search both vehicles and FAQs
        vehicle_results = self.search_vehicles(query, n_results=3)
        faq_results = self.search_faq(query, n_results=2)
        
        context_parts = []
        
        # Add FAQ context
        if faq_results:
            context_parts.append("=== Relevant FAQ Information ===")
            for result in faq_results:
                metadata = result['metadata']
                context_parts.append(f"Q: {metadata['question']}")
                context_parts.append(f"A: {metadata['answer']}")
                context_parts.append("")
        
        # Add vehicle context
        if vehicle_results:
            context_parts.append("=== Relevant Vehicle Information ===")
            for result in vehicle_results:
                metadata = result['metadata']
                context_parts.append(
                    f"{metadata['year']} {metadata['make']} {metadata['model']} "
                    f"({metadata['vehicle_type']}) - ${metadata['price']} - "
                    f"{metadata['mpg_city']}/{metadata['mpg_highway']} MPG"
                )
                context_parts.append("")
        
        return "\n".join(context_parts)

if __name__ == "__main__":
    # Test the vector database
    from vehicle_data_collector import VehicleDataCollector, VEHICLE_FAQ_DATA
    
    # Initialize
    vector_db = VectorDatabase()
    collector = VehicleDataCollector()
    
    # Load or create data
    df = collector.load_dataset()
    
    # Clear existing data (for testing)
    vector_db.clear_collection()
    
    # Add data to vector database
    vector_db.add_vehicle_data(df)
    vector_db.add_faq_data(VEHICLE_FAQ_DATA)
    
    # Test search
    print("\n=== Database Stats ===")
    stats = vector_db.get_collection_stats()
    print(json.dumps(stats, indent=2))
    
    print("\n=== Test Searches ===")
    
    # Test vehicle search
    print("\nSearching for 'fuel efficient sedan':")
    results = vector_db.search_vehicles("fuel efficient sedan")
    for result in results:
        metadata = result['metadata']
        print(f"- {metadata['year']} {metadata['make']} {metadata['model']} ({metadata['mpg_city']}/{metadata['mpg_highway']} MPG)")
    
    # Test FAQ search
    print("\nSearching for 'best family car':")
    results = vector_db.search_faq("best family car")
    for result in results:
        metadata = result['metadata']
        print(f"- {metadata['question']}")
    
    # Test context generation
    print("\n=== Context for 'electric car' ===")
    context = vector_db.get_relevant_context("electric car")
    print(context)
