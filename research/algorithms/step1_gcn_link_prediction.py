#!/usr/bin/env python3
"""
Research Version: GCN Link Prediction for Serendipity Discovery
研究用バージョン：セレンディピティ発見のためのGCNリンク予測

Standard GCN implementation for comparison with H2GCN in Ste        all_params = list(self.model.parameters()) + list(self.output_projection.parameters()) + list(self.classifier.parameters())
        optimizer = torch.optim.Adam(all_params, lr=0.001, weight_decay=1e-4)  # Unified hyperparameters analysis.
This version is specifically designed for Step1 link prediction analysis.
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
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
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

class GCNModel(nn.Module):
    """Standard GCN model for link prediction"""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 2, dropout: float = 0.3):
        super(GCNModel, self).__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(input_dim, hidden_dim))
        
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            
        self.convs.append(GCNConv(hidden_dim, output_dim))
        
    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

class ResearchGCNLinkPredictor:
    """Research version of GCN Link Predictor for academic purposes"""
    
    def __init__(self, sbert_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """Initialize the Research GCN Link Predictor"""
        print("Research GCN Link Predictor initializing...")
        
        self.sbert = SentenceTransformer(sbert_model_name)
        self.graph = nx.Graph()
        self.node_data = {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        print("Research GCN initialized successfully")
        
    def load_research_data(self):
        """Load data from research datasets directory"""
        edges_path = "../datasets/edges.csv"
        nodes_path = "../datasets/nodes.csv"
        
        if not os.path.exists(edges_path):
            print("edges.csv not found in research datasets")
            return False
            
        if not os.path.exists(nodes_path):
            print("nodes.csv not found in research datasets")
            return False
            
        print("Loading research data from CSV files...")
        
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
                
        print(f"Research graph loaded: {len(self.graph.nodes)} nodes, {len(self.graph.edges)} edges")
        return True
        
    def networkx_to_gcn_format(self):
        """Convert NetworkX graph to GCN format"""
        node_ids = list(self.graph.nodes())
        node_to_idx = {node: idx for idx, node in enumerate(node_ids)}
        
        # Create node features using SBERT embeddings
        node_texts = []
        for node_id in node_ids:
            node_info = self.node_data[node_id]
            text = f"{node_info['name']} {node_info['type']}"
            node_texts.append(text)
            
        print("Generating SBERT embeddings for GCN...")
        embeddings = self.sbert.encode(node_texts)
        node_features = torch.FloatTensor(embeddings).to(self.device)
        
        # Create edge list
        edge_list = []
        for source, target in self.graph.edges():
            source_idx = node_to_idx[source]
            target_idx = node_to_idx[target]
            edge_list.append([source_idx, target_idx])
            edge_list.append([target_idx, source_idx])  # Make undirected
            
        edge_index = torch.LongTensor(edge_list).t().contiguous().to(self.device)
        
        # Create dummy labels for link prediction
        num_nodes = len(node_ids)
        labels = torch.randint(0, 2, (num_nodes,)).to(self.device)
        
        # Create train/test masks
        train_mask = torch.zeros(num_nodes, dtype=torch.bool).to(self.device)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool).to(self.device)
        
        num_train = int(0.6 * num_nodes)
        train_mask[:num_train] = True
        test_mask[num_train:] = True
        
        return node_features, edge_index, labels, train_mask, test_mask
        
    def train_gcn_model(self, num_epochs: int = 200):
        """Train GCN model for link prediction"""
        node_features, edge_index, labels, train_mask, test_mask = self.networkx_to_gcn_format()
        
        if node_features is None:
            return None
            
        print("Training GCN model...")
        
        # Initialize GCN model with 128-dimensional embeddings (unified with H2GCN)
        input_dim = node_features.size(1)  # 384
        hidden_dim = 64
        embedding_dim = 128  # Unified 128-dimensional embeddings
        output_dim = 32  # Unified 32-dimensional output
        
        # Create GCN model that outputs 128-dimensional embeddings
        model = GCNModel(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=embedding_dim,  # 128-dim embeddings
            num_layers=2,
            dropout=0.3  # Unified dropout with serendipity/clustering
        ).to(self.device)
        
        # Add output projection layer: 128 -> 32
        self.output_projection = torch.nn.Linear(embedding_dim, output_dim).to(self.device)
        
        # Add classifier layer for binary classification: 32 -> 2
        self.classifier = torch.nn.Linear(output_dim, 2).to(self.device)
        
        # Combine all parameters for optimizer
        all_params = list(model.parameters()) + list(self.output_projection.parameters()) + list(self.classifier.parameters())
        optimizer = torch.optim.Adam(all_params, lr=0.01, weight_decay=5e-4)
        
        model.train()
        self.output_projection.train()
        self.classifier.train()
        
        for epoch in range(num_epochs):
            optimizer.zero_grad()
            # Forward pass: input -> 128-dim embeddings -> 32-dim output -> 2-dim classification
            embeddings_128 = model(node_features, edge_index)  # 128-dimensional embeddings
            output_32 = self.output_projection(embeddings_128)  # 32-dimensional output
            predictions = self.classifier(output_32)  # 2-dimensional classification
            
            loss = F.cross_entropy(predictions[train_mask], labels[train_mask])
            loss.backward()
            optimizer.step()
            
            if epoch % 50 == 0:
                print(f"Epoch {epoch:03d}, Loss: {loss:.4f}")
        
        # Evaluate the model
        model.eval()
        self.output_projection.eval()
        self.classifier.eval()
        
        with torch.no_grad():
            embeddings_128 = model(node_features, edge_index)  # 128-dimensional embeddings
            output_32 = self.output_projection(embeddings_128)  # 32-dimensional output
            predictions = self.classifier(output_32)  # 2-dimensional classification
            pred = predictions.max(1)[1]
            
            # Calculate test accuracy if test_mask is available
            if test_mask.sum() > 0:
                test_acc = pred[test_mask].eq(labels[test_mask]).double().mean()
                print(f"GCN Test Accuracy: {test_acc:.4f}")
                
        print("✅ GCN training completed: 128-dim embeddings -> 32-dim output")
        
        # Store projection layers for later use
        model.output_projection = self.output_projection
        model.classifier = self.classifier
        
        return model
        
    def predict_serendipitous_links(self, model, threshold: float = 0.7):
        """Predict serendipitous links using trained GCN"""
        node_features, edge_index, _, _, test_mask = self.networkx_to_gcn_format()
        
        model.eval()
        with torch.no_grad():
            embeddings_128 = model(node_features, edge_index)  # Get 128-dimensional embeddings
            # For link prediction, we can use either 128-dim embeddings or 32-dim output
            # Using 128-dim for richer representation in similarity calculations
            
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
        """Run Step1 GCN Link Prediction Analysis"""
        print("=" * 60)
        print("RESEARCH: Step1 GCN Link Prediction Analysis")
        print("=" * 60)
        
        # Load data
        if not self.load_research_data():
            print("Failed to load research data")
            return None
            
        # Train model
        model = self.train_gcn_model()
        if model is None:
            print("Failed to train GCN model")
            return None
            
        # Predict links
        predictions = self.predict_serendipitous_links(model)
        
        print(f"\nStep1 Results Summary:")
        print(f"   Total Serendipitous Link Predictions: {len(predictions)}")
        
        # Display top predictions
        print(f"\nTop 10 Serendipitous Link Predictions:")
        for i, pred in enumerate(predictions[:10]):
            print(f"   {i+1:2d}. {pred['source_name']} ({pred['source_team']}) "
                  f"↔ {pred['target_name']} ({pred['target_team']}) "
                  f"[Similarity: {pred['similarity']:.3f}]")
                  
        # Save results
        results = {
            'algorithm': 'GCN',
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
        output_file = "../results/step1_link_prediction/gcn_research_results.json"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
            
        print(f"Results saved to: {output_file}")
        return results

def main():
    """Main execution function for research GCN link prediction"""
    detector = ResearchGCNLinkPredictor()
    
    # Run Step1 analysis
    results = detector.run_step1_analysis()
    
    if results:
        print("\n" + "=" * 60)
        print("Research GCN Step1 Link Prediction Completed Successfully!")
        print("=" * 60)
    else:
        print("\nResearch GCN Step1 analysis failed")

if __name__ == "__main__":
    main()
