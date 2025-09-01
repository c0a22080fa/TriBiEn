#!/usr/bin/env python3
"""
Test script to verify the actual dimensions of all-MiniLM-L6-v2 model
"""

def test_embedding_dimensions():
    """Test the actual output dimensions of the sentence transformer model"""
    
    try:
        from sentence_transformers import SentenceTransformer
        
        print("Testing all-MiniLM-L6-v2 embedding dimensions...")
        print("=" * 50)
        
        # Load the model
        model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        
        # Test with sample texts
        test_texts = [
            "This is a test sentence",
            "Another example text",
            "Knowledge graph node representation"
        ]
        
        # Get embeddings
        embeddings = model.encode(test_texts)
        
        print(f"Model name: all-MiniLM-L6-v2")
        print(f"Input texts: {len(test_texts)}")
        print(f"Embeddings shape: {embeddings.shape}")
        print(f"Dimension per embedding: {embeddings.shape[1]}")
        print(f"Data type: {embeddings.dtype}")
        
        # Test single embedding
        single_embedding = model.encode("Single test")
        print(f"Single embedding shape: {single_embedding.shape}")
        
        print("=" * 50)
        print("CONCLUSION:")
        if embeddings.shape[1] == 384:
            print("✅ CONFIRMED: all-MiniLM-L6-v2 outputs 384 dimensions")
        else:
            print(f"❌ INCORRECT: all-MiniLM-L6-v2 outputs {embeddings.shape[1]} dimensions, not 384")
            
        return embeddings.shape[1]
        
    except ImportError:
        print("❌ sentence-transformers not available")
        return None
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

if __name__ == "__main__":
    test_embedding_dimensions()
