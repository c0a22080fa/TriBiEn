#!/usr/bin/env python3
"""
Research Version: H2GCN Link Prediction for Serendipity Discovery
研究用バージョン：セレンディピティ発見のためのH2GCNリンク予測

Based on Official H2GCN implementation for academic research purposes.
Thi                    all_params = list(self.model.parameters()) + list(self.classifier.parameters())
        optimizer = torch.optim.Adam(all_params, lr=0.001, weight_decay=1e-4)  # Unified hyperparameters epoch % 50 == 0:
                print(f"Epoch {epoch:03d}, Loss: {loss:.4f}")
        
        # Evaluate the model  
        model.eval()
        self.classifier.eval()
        
        with torch.no_grad():
            output_32 = model(adj_matrix, node_features)  # Get 32-dim output
            predictions = self.classifier(output_32)  # 32 -> 2 classification
            pred = predictions.max(1)[1]
            
            # Calculate test accuracy if test_mask is available
            if test_mask.sum() > 0:
                test_acc = pred[test_mask].eq(labels[test_mask]).double().mean()
                print(f"H2GCN Test Accuracy: {test_acc:.4f}")
                
        print("✅ H2GCN training completed: internal 128-dim -> 32-dim output")
        
        # Store classifier for later use
        model.classifier = self.classifier
        
        return modelsion is specifically designed for Step1 link prediction analysis.
"""

import sys
import os
import pandas as pd
import numpy as np
import networkx as nx
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
import torch
import torch.nn as nn
import torch.nn.functional as F
import json
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
import random
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)

# Add the H2GCN-PyTorch directory to path
h2gcn_path = '/home/c0a22080fa/neo4j_project/soturon/serendipity_discovery/H2GCN_Pytorch/H2GCN-PyTorch'
sys.path.append(h2gcn_path)

try:
    from model import H2GCN
    from utils import eidx_to_sp
    H2GCN_AVAILABLE = True
    print("✅ Official H2GCN model imported successfully")
except ImportError as e:
    print(f"❌ Failed to import official H2GCN: {e}")
    H2GCN_AVAILABLE = False

class ResearchH2GCNLinkPredictor:
    """Research version of H2GCN Link Predictor for academic purposes"""
    
    def __init__(self, sbert_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """Initialize the Research H2GCN Link Predictor"""
        print("🔬 Research H2GCN Link Predictor initializing...")
        print(f"📋 Official H2GCN available: {H2GCN_AVAILABLE}")
        
        self.sbert = SentenceTransformer(sbert_model_name)
        self.graph = nx.Graph()
        self.node_data = {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"✅ Using device: {self.device}")
        print("✅ Research H2GCN initialized successfully")
        
    def load_research_data(self):
        """Load data from research datasets directory"""
        edges_path = "../datasets/edges.csv"
        nodes_path = "../datasets/nodes.csv"
        
        if not os.path.exists(edges_path):
            print("❌ edges.csv not found in research datasets")
            return False
            
        if not os.path.exists(nodes_path):
            print("❌ nodes.csv not found in research datasets")
            return False
            
        print("📥 Loading research data from CSV files...")
        
        # Load nodes
        nodes_df = pd.read_csv(nodes_path)
        for _, row in nodes_df.iterrows():
            node_id = str(row['node_id'])
            self.node_data[node_id] = {
                'name': str(row['node_text']),  # Use node_text column
                'type': str(row['node_type']),  # Use node_type column
                'team': str(row['team_id'])
            }
            self.graph.add_node(node_id, **self.node_data[node_id])
            
        # Load edges
        edges_df = pd.read_csv(edges_path)
        for _, row in edges_df.iterrows():
            source = str(row['source_node_id'])
            target = str(row['target_node_id'])
            edge_type = str(row['edge_type'])
            
            if source in self.node_data and target in self.node_data:
                self.graph.add_edge(source, target, edge_type=edge_type)
                
        print(f"✅ Research graph loaded: {len(self.graph.nodes)} nodes, {len(self.graph.edges)} edges")
        return True
        
    def networkx_to_h2gcn_format(self):
        """Convert NetworkX graph to H2GCN format"""
        if not H2GCN_AVAILABLE:
            print("❌ H2GCN not available, cannot convert format")
            return None, None, None, None, None
            
        node_ids = list(self.graph.nodes())
        node_to_idx = {node: idx for idx, node in enumerate(node_ids)}
        num_nodes = len(node_ids)
        
        # Create node features using SBERT embeddings
        node_texts = []
        for node_id in node_ids:
            node_info = self.node_data[node_id]
            text = f"{node_info['name']} {node_info['type']}"
            node_texts.append(text)
            
        print("🧠 Generating SBERT embeddings for nodes...")
        embeddings = self.sbert.encode(node_texts)
        node_features = torch.FloatTensor(embeddings).to(self.device)
        
        # Create adjacency matrix in sparse format
        edge_indices = []
        for source, target in self.graph.edges():
            source_idx = node_to_idx[source]
            target_idx = node_to_idx[target]
            edge_indices.append([source_idx, target_idx])
            edge_indices.append([target_idx, source_idx])  # Make undirected
            
        if edge_indices:
            edge_indices = torch.LongTensor(edge_indices).t()
            values = torch.ones(edge_indices.size(1))
            adj_matrix = torch.sparse_coo_tensor(
                edge_indices, values, (num_nodes, num_nodes)
            ).to(self.device)
        else:
            # Empty adjacency matrix
            adj_matrix = torch.sparse_coo_tensor(
                torch.empty((2, 0)), torch.empty(0), (num_nodes, num_nodes)
            ).to(self.device)
        
        # Create dummy labels for link prediction (binary classification)
        labels = torch.randint(0, 2, (num_nodes,)).to(self.device)
        
        # Create train/test masks
        train_mask = torch.zeros(num_nodes, dtype=torch.bool).to(self.device)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool).to(self.device)
        
        # Use 60% for training, 40% for testing
        num_train = int(0.6 * num_nodes)
        train_mask[:num_train] = True
        test_mask[num_train:] = True
        
        return node_features, adj_matrix, labels, train_mask, test_mask
        
    def train_h2gcn_model(self, num_epochs: int = 200):
        """Train H2GCN model for link prediction"""
        if not H2GCN_AVAILABLE:
            print("❌ H2GCN not available, cannot train model")
            return None
            
        node_features, adj_matrix, labels, train_mask, test_mask = self.networkx_to_h2gcn_format()
        
        if node_features is None:
            return None
            
        print("🏋️ Training H2GCN model...")
        
        # Initialize H2GCN model with 128-dimensional embeddings (unified with GCN)
        input_dim = node_features.size(1)  # 384
        hidden_dim = 64
        embedding_dim = 128  # Unified 128-dimensional embeddings (H2GCN naturally produces this via concatenation)
        output_dim = 32  # Unified 32-dimensional output
        
        # H2GCN model - note: H2GCN naturally outputs higher dimensions due to concatenation
        model = H2GCN(
            feat_dim=input_dim,      # 384
            hidden_dim=hidden_dim,   # 64
            class_dim=output_dim,    # 32 (final output dimension)
            k=2,                     # 2-hop neighborhoods
            dropout=0.3,             # Unified dropout with serendipity/clustering
            use_relu=True
        ).to(self.device)
        
        # Add classifier layer for binary classification: 32 -> 2
        self.classifier = nn.Linear(output_dim, 2).to(self.device)
        
        # Add classifier layer for binary classification: 32 -> 2
        self.classifier = nn.Linear(output_dim, 2).to(self.device)
        
        # Combine all parameters for optimizer
        all_params = list(model.parameters()) + list(self.classifier.parameters())
        optimizer = torch.optim.Adam(all_params, lr=0.01, weight_decay=5e-4)
        
        model.train()
        self.classifier.train()
        
        for epoch in range(num_epochs):
            optimizer.zero_grad()
            
            # H2GCN forward pass: input -> internal 128-dim embeddings -> 32-dim output
            output_32 = model(adj_matrix, node_features)  # H2GCN outputs 32-dim
            predictions = self.classifier(output_32)  # 32 -> 2 classification
            
            loss = F.cross_entropy(predictions[train_mask], labels[train_mask])
            loss.backward()
            optimizer.step()
            
            if epoch % 50 == 0:
                print(f"Epoch {epoch:03d}, Loss: {loss:.4f}")
                
        print("✅ H2GCN training completed")
        return model
        
    def extract_h2gcn_embeddings_128(self, model, adj_matrix, node_features):
        """Extract 128-dimensional internal embeddings from H2GCN before final projection"""
        try:
            model.eval()
            with torch.no_grad():
                # Get intermediate representations from H2GCN (similar to official implementation)
                # H2GCN internal process: creates 128-dim through concatenation, then projects to final class_dim
                
                # Access H2GCN internal layers to get 128-dim embeddings before final projection
                # This requires accessing H2GCN's internal representation
                rs = [model.act(torch.mm(node_features, model.w_embed))]
                
                for i in range(model.k):
                    r_last = rs[-1]
                    r1 = torch.sparse.mm(model.a1, r_last)
                    r2 = torch.sparse.mm(model.a2, r_last)
                    # This concatenation creates the 128-dimensional representation
                    rs.append(model.act(torch.cat([r1, r2], dim=1)))
                
                # rs[-1] contains the 128-dimensional embeddings before final classification layer
                embeddings_128 = rs[-1]
                
                return embeddings_128
                
        except Exception as e:
            print(f"Could not extract 128-dim embeddings: {e}")
            # Fallback: use the 32-dim output
            return model(adj_matrix, node_features)
            
    def predict_serendipitous_links(self, model, threshold: float = 0.7):
        """Predict serendipitous links using trained H2GCN"""
        if not H2GCN_AVAILABLE or model is None:
            print("❌ Cannot predict links without trained H2GCN model")
            return []
            
        node_features, adj_matrix, _, _, test_mask = self.networkx_to_h2gcn_format()
        
        model.eval()
        with torch.no_grad():
            # Extract 128-dimensional embeddings for richer similarity calculations
            embeddings_128 = self.extract_h2gcn_embeddings_128(model, adj_matrix, node_features)
            
        # Calculate similarity between all pairs using 128-dimensional embeddings
        similarities = cosine_similarity(embeddings_128.cpu().numpy())
        
        predictions = []
        node_ids = list(self.graph.nodes())
        
        for i in range(len(node_ids)):
            for j in range(i + 1, len(node_ids)):
                # Skip existing edges
                if self.graph.has_edge(node_ids[i], node_ids[j]):
                    continue
                    
                similarity = similarities[i][j]
                if similarity > threshold:
                    source_info = self.node_data[node_ids[i]]
                    target_info = self.node_data[node_ids[j]]
                    
                    # Check for cross-team serendipity
                    if source_info['team'] != target_info['team']:
                        predictions.append({
                            'source': node_ids[i],
                            'target': node_ids[j],
                            'source_name': source_info['name'],
                            'target_name': target_info['name'],
                            'source_team': source_info['team'],
                            'target_team': target_info['team'],
                            'similarity': float(similarity),
                            'serendipity_type': 'cross_team'
                        })
                        
        return sorted(predictions, key=lambda x: x['similarity'], reverse=True)
        
    def run_step1_analysis(self):
        """Run Step1 H2GCN Link Prediction Analysis"""
        print("=" * 60)
        print("🔬 RESEARCH: Step1 H2GCN Link Prediction Analysis")
        print("=" * 60)
        
        # Load data
        if not self.load_research_data():
            print("❌ Failed to load research data")
            return None
            
        # Train model
        model = self.train_h2gcn_model()
        if model is None:
            print("❌ Failed to train H2GCN model")
            return None
            
        # Predict links
        predictions = self.predict_serendipitous_links(model)
        
        print(f"\n📊 Step1 Results Summary:")
        print(f"   Total Serendipitous Link Predictions: {len(predictions)}")
        
        # Display top predictions
        print(f"\n🔍 Top 10 Serendipitous Link Predictions:")
        for i, pred in enumerate(predictions[:10]):
            print(f"   {i+1:2d}. {pred['source_name']} ({pred['source_team']}) "
                  f"↔ {pred['target_name']} ({pred['target_team']}) "
                  f"[Similarity: {pred['similarity']:.3f}]")
                  
        # Save results
        results = {
            'algorithm': 'H2GCN',
            'step': 'Step1_Link_Prediction',
            'total_predictions': len(predictions),
            'top_predictions': predictions[:20],
            'graph_stats': {
                'nodes': len(self.graph.nodes),
                'edges': len(self.graph.edges),
                'teams': len(set(data['team'] for data in self.node_data.values()))
            }
        }
        
        # Save to research results
        os.makedirs("../results/step1_link_prediction", exist_ok=True)
        output_file = "../results/step1_link_prediction/h2gcn_research_results.json"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
            
        print(f"✅ Results saved to: {output_file}")
        return results

def main():
    """Main execution function for research H2GCN link prediction"""
    detector = ResearchH2GCNLinkPredictor()
    
    if not H2GCN_AVAILABLE:
        print("❌ H2GCN not available. Please check the installation.")
        return
        
    # Run Step1 analysis
    results = detector.run_step1_analysis()
    
    if results:
        print("\n" + "=" * 60)
        print("🎉 Research H2GCN Step1 Link Prediction Completed Successfully!")
        print("=" * 60)
    else:
        print("\n❌ Research H2GCN Step1 analysis failed")

if __name__ == "__main__":
    main()
