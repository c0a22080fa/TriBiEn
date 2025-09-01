#!/usr/bin/env python3
"""
Official GCN for Serendipity Discovery using PyTorch Geometric
通常のGCNを使用したセレンディピティ発見システム（H2GCN比較実験用）

Comparison baseline for H2GCN serendipity discovery experiments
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
import matplotlib.pyplot as plt
import matplotlib.style as mplstyle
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
    """Standard GCN model for node representation learning"""
    
    def __init__(self, feat_dim: int, hidden_dim: int, class_dim: int, dropout: float = 0.3):
        super(GCNModel, self).__init__()
        
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.class_dim = class_dim
        self.dropout = dropout
        
        # GCN layers
        self.conv1 = GCNConv(feat_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, class_dim)
        
        # Dropout
        self.dropout_layer = nn.Dropout(dropout)
        
    def forward(self, x, edge_index):
        """Forward pass through GCN"""
        # First GCN layer
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout_layer(x)
        
        # Second GCN layer
        x = self.conv2(x, edge_index)
        
        return x


class OfficialGCNSerendipityDetector:
    """Standard GCN-based Serendipity Detection for comparison with H2GCN"""
    
    def __init__(self, sbert_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """Initialize the GCN Detector"""
        print("Official GCN Serendipity Detector initializing...")
        
        self.sbert = SentenceTransformer(sbert_model_name)
        self.graph = nx.Graph()
        self.node_data = {}
        self.candidates = []
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        print("Initialized successfully")
        
    def load_from_json(self):
        """Load serendipity discovery data from inknowledge.json"""
        json_path = "../dataset/inknowledge.json"
        if not os.path.exists(json_path):
            json_path = "dataset/inknowledge.json"
            
        if not os.path.exists(json_path):
            print("inknowledge.json not found")
            return False
            
        print("Loading serendipity discovery data from JSON...")
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        # Process nodes
        for node in data.get('nodes', []):
            node_id = str(node['id'])
            self.node_data[node_id] = {
                'name': str(node.get('label', node.get('name', node_id))),
                'type': str(node['type']),
                'team': str(node.get('team_id', node.get('team', 'unknown')))
            }
            self.graph.add_node(node_id, **self.node_data[node_id])
            
        # Process edges
        for edge in data.get('edges', []):
            source = str(edge.get('from', edge.get('source', '')))
            target = str(edge.get('to', edge.get('target', '')))
            relationship = str(edge.get('rel', edge.get('relationship', 'CONNECTED')))
            
            if source in self.node_data and target in self.node_data:
                self.graph.add_edge(source, target, relationship=relationship)
                
        print(f"Serendipity graph loaded: {len(self.graph.nodes)} nodes, {len(self.graph.edges)} edges")
        return True
        
    def networkx_to_gcn_format(self):
        """Convert NetworkX graph to PyTorch Geometric format"""
        print("Converting to GCN format...")
        
        # Create node mapping
        nodes = list(self.graph.nodes())
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        n = len(nodes)
        
        # Get text embeddings as node features
        node_texts = [self.node_data[node]['name'] for node in nodes]
        text_embeddings = self.sbert.encode(node_texts)
        x = torch.tensor(text_embeddings, dtype=torch.float).to(self.device)
        
        # Create edge index for PyTorch Geometric
        edge_list = []
        for edge in self.graph.edges():
            source_idx = node_to_idx[edge[0]]
            target_idx = node_to_idx[edge[1]]
            edge_list.append([source_idx, target_idx])
            edge_list.append([target_idx, source_idx])  # Undirected
            
        if edge_list:
            edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous().to(self.device)
        else:
            # Create empty edge index for isolated nodes
            edge_index = torch.zeros((2, 0), dtype=torch.long).to(self.device)
            
        print(f"GCN format ready: {x.shape} features, {edge_index.shape} edges")
        return x, edge_index, nodes, node_to_idx
        
    def compute_official_gcn_embeddings(self):
        """Compute embeddings using standard GCN model with proper training"""
        print("\nComputing Official GCN embeddings with training...")
        
        # Prepare data
        x, edge_index, nodes, node_to_idx = self.networkx_to_gcn_format()
        
        # Initialize GCN model with unified dimensions (128-dim embeddings, 32-dim output)
        feat_dim = x.size(1)  # 384 for all-MiniLM-L6-v2
        hidden_dim = 64       # Same as H2GCN
        embedding_dim = 128   # Unified 128-dimensional embeddings
        class_dim = 32        # Unified 32-dimensional output
        
        gcn_model = GCNModel(
            feat_dim=feat_dim,
            hidden_dim=hidden_dim,
            class_dim=embedding_dim,  # Output 128-dimensional embeddings
            dropout=0.3  # Same as H2GCN
        ).to(self.device)
        
        # Add projection layer: 128 -> 32 for unified output
        self.output_projection = torch.nn.Linear(embedding_dim, class_dim).to(self.device)
        
        # Train the model using self-supervised learning approach
        print("Training GCN model for node representation learning...")
        embeddings_dict = self.train_gcn_for_embeddings(gcn_model, x, edge_index, nodes, node_to_idx)
        
        return embeddings_dict
    
    def train_gcn_for_embeddings(self, model, x, edge_index, nodes, node_to_idx, epochs=200):
        """Train GCN model using self-supervised link prediction with visualization"""
        
        # Generate positive and negative samples from graph structure
        positive_pairs, negative_pairs = self.generate_link_prediction_samples(nodes, node_to_idx)
        
        print(f"Generated {len(positive_pairs)} positive pairs and {len(negative_pairs)} negative pairs")
        print(f"Expected random loss (log(2)): {torch.log(torch.tensor(2.0)):.4f}")
        
        # Optimizer with same settings as H2GCN for fair comparison (include projection layer)
        all_params = list(model.parameters()) + list(self.output_projection.parameters())
        optimizer = torch.optim.Adam(all_params, lr=0.001, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)
        
        # Training tracking for visualization
        training_history = {
            'epochs': [],
            'total_loss': [],
            'pos_loss': [],
            'neg_loss': [],
            'learning_rate': [],
            'pos_score_stats': [],
            'neg_score_stats': []
        }
        
        # Training loop
        model.train()
        best_loss = float('inf')
        patience = 50  # Same as H2GCN
        patience_counter = 0
        
        print(f"Training GCN with self-supervised link prediction...")
        
        for epoch in range(epochs):
            # Resample negative pairs more frequently for better diversity
            if epoch % 5 == 0:
                _, negative_pairs = self.generate_link_prediction_samples(nodes, node_to_idx)
            
            optimizer.zero_grad()
            
            # Get 128-dimensional embeddings from GCN, then project to 32-dim for unified output
            embeddings_128 = model(x, edge_index)  # 128-dimensional embeddings
            embeddings_32 = self.output_projection(embeddings_128)  # Project to 32-dimensional output
            
            # Compute link prediction loss using 32-dimensional output
            loss, loss_components = self.compute_link_prediction_loss_with_stats(
                embeddings_32, positive_pairs, negative_pairs, node_to_idx
            )
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping for stability (same as H2GCN)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step(loss)
            
            # Track training progress
            current_lr = optimizer.param_groups[0]['lr']
            training_history['epochs'].append(epoch)
            training_history['total_loss'].append(loss.item())
            training_history['pos_loss'].append(loss_components['pos_loss'])
            training_history['neg_loss'].append(loss_components['neg_loss'])
            training_history['learning_rate'].append(current_lr)
            training_history['pos_score_stats'].append(loss_components['pos_score_stats'])
            training_history['neg_score_stats'].append(loss_components['neg_score_stats'])
            
            if epoch % 20 == 0:
                print(f"Epoch {epoch:3d} | Loss: {loss.item():.4f} | Pos: {loss_components['pos_loss']:.4f} | Neg: {loss_components['neg_loss']:.4f} | LR: {current_lr:.6f}")
            
            # Early stopping with same criteria as H2GCN
            if loss.item() < best_loss - 1e-4:
                best_loss = loss.item()
                patience_counter = 0
                # Save best embeddings (32-dimensional output)
                model.eval()
                self.output_projection.eval()
                with torch.no_grad():
                    embeddings_128 = model(x, edge_index)
                    best_embeddings = self.output_projection(embeddings_128)  # 32-dimensional output
                model.train()
                self.output_projection.train()
            else:
                patience_counter += 1
                if patience_counter > patience:
                    print(f"Early stopping at epoch {epoch}")
                    break
        
        print(f"GCN self-supervised training completed. Best loss: {best_loss:.4f}")
        
        # Create loss visualization
        self.visualize_training_progress(training_history)
        
        # Convert to embeddings dictionary using best embeddings
        embeddings_dict = {}
        for node, idx in node_to_idx.items():
            embeddings_dict[node] = best_embeddings[idx].cpu().numpy()
            
        return embeddings_dict
    
    def generate_link_prediction_samples(self, nodes, node_to_idx, negative_ratio=2):
        """Generate positive and negative samples for link prediction (same as H2GCN)"""
        import random
        
        # Positive samples: existing edges
        positive_pairs = []
        for edge in self.graph.edges():
            src_idx = node_to_idx[edge[0]]
            tgt_idx = node_to_idx[edge[1]]
            positive_pairs.append((src_idx, tgt_idx))
        
        # Negative samples: non-existing edges
        negative_pairs = []
        num_negatives = len(positive_pairs) * negative_ratio
        node_indices = list(range(len(nodes)))
        
        # Create set of existing edges for efficient lookup
        existing_edges = set()
        for edge in self.graph.edges():
            src_idx = node_to_idx[edge[0]]
            tgt_idx = node_to_idx[edge[1]]
            existing_edges.add((src_idx, tgt_idx))
            existing_edges.add((tgt_idx, src_idx))  # Undirected
        
        # Sample negative pairs
        attempts = 0
        max_attempts = num_negatives * 10  # Prevent infinite loop
        
        while len(negative_pairs) < num_negatives and attempts < max_attempts:
            src_idx = random.choice(node_indices)
            tgt_idx = random.choice(node_indices)
            
            # Skip self-loops and existing edges
            if src_idx != tgt_idx and (src_idx, tgt_idx) not in existing_edges:
                negative_pairs.append((src_idx, tgt_idx))
            
            attempts += 1
        
        return positive_pairs, negative_pairs
    
    def compute_link_prediction_loss_with_stats(self, embeddings, positive_pairs, negative_pairs, node_to_idx):
        """Compute binary cross-entropy loss for link prediction with detailed statistics (same as H2GCN)"""
        
        if not positive_pairs or not negative_pairs:
            return torch.tensor(0.0, requires_grad=True).to(self.device), {
                'pos_loss': 0.0, 'neg_loss': 0.0, 
                'pos_score_stats': {}, 'neg_score_stats': {}
            }
        
        # Normalize embeddings for better stability
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        
        # Positive samples - compute in batches for efficiency
        pos_scores = []
        for src_idx, tgt_idx in positive_pairs:
            # Dot product similarity
            score = torch.dot(embeddings[src_idx], embeddings[tgt_idx])
            pos_scores.append(score)
        
        # Negative samples  
        neg_scores = []
        for src_idx, tgt_idx in negative_pairs:
            score = torch.dot(embeddings[src_idx], embeddings[tgt_idx])
            neg_scores.append(score)
        
        # Stack scores
        pos_scores = torch.stack(pos_scores)
        neg_scores = torch.stack(neg_scores)
        
        # Compute statistics
        pos_score_stats = {
            'mean': pos_scores.mean().item(),
            'std': pos_scores.std().item(),
            'min': pos_scores.min().item(),
            'max': pos_scores.max().item()
        }
        
        neg_score_stats = {
            'mean': neg_scores.mean().item(),
            'std': neg_scores.std().item(),
            'min': neg_scores.min().item(),
            'max': neg_scores.max().item()
        }
        
        # Apply sigmoid and compute BCE loss with numerical stability
        pos_probs = torch.sigmoid(pos_scores)
        neg_probs = torch.sigmoid(neg_scores)
        
        # Clamp probabilities to avoid log(0)
        eps = 1e-7
        pos_probs = torch.clamp(pos_probs, eps, 1 - eps)
        neg_probs = torch.clamp(neg_probs, eps, 1 - eps)
        
        # Binary cross-entropy loss
        pos_loss = -torch.log(pos_probs).mean()
        neg_loss = -torch.log(1 - neg_probs).mean()
        
        total_loss = pos_loss + neg_loss
        
        loss_components = {
            'pos_loss': pos_loss.item(),
            'neg_loss': neg_loss.item(),
            'pos_score_stats': pos_score_stats,
            'neg_score_stats': neg_score_stats
        }
        
        return total_loss, loss_components
    
    def visualize_training_progress(self, training_history):
        """Create comprehensive training visualization (same structure as H2GCN)"""
        print("\nCreating training progress visualization...")
        
        try:
            import matplotlib.pyplot as plt
            import matplotlib.style as mplstyle
            mplstyle.use('fast')  # For faster rendering
            
            # Create figure with subplots
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle('GCN Self-Supervised Training Progress', fontsize=16, fontweight='bold')
            
            epochs = training_history['epochs']
            
            # 1. Total Loss Evolution
            ax1 = axes[0, 0]
            ax1.plot(epochs, training_history['total_loss'], 'b-', linewidth=2, label='Total Loss')
            ax1.axhline(y=0.6931, color='r', linestyle='--', alpha=0.7, label='Random Baseline (log 2)')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.set_title('Total Loss Evolution')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 2. Positive vs Negative Loss
            ax2 = axes[0, 1]
            ax2.plot(epochs, training_history['pos_loss'], 'g-', linewidth=2, label='Positive Loss')
            ax2.plot(epochs, training_history['neg_loss'], 'r-', linewidth=2, label='Negative Loss')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Loss')
            ax2.set_title('Positive vs Negative Loss')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 3. Learning Rate Schedule
            ax3 = axes[0, 2]
            ax3.plot(epochs, training_history['learning_rate'], 'purple', linewidth=2)
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Learning Rate')
            ax3.set_title('Learning Rate Schedule')
            ax3.set_yscale('log')
            ax3.grid(True, alpha=0.3)
            
            # 4. Positive Score Statistics
            ax4 = axes[1, 0]
            pos_means = [stats['mean'] for stats in training_history['pos_score_stats']]
            pos_stds = [stats['std'] for stats in training_history['pos_score_stats']]
            pos_mins = [stats['min'] for stats in training_history['pos_score_stats']]
            pos_maxs = [stats['max'] for stats in training_history['pos_score_stats']]
            
            ax4.plot(epochs, pos_means, 'g-', linewidth=2, label='Mean')
            ax4.fill_between(epochs, 
                           [m - s for m, s in zip(pos_means, pos_stds)],
                           [m + s for m, s in zip(pos_means, pos_stds)],
                           alpha=0.3, color='green')
            ax4.plot(epochs, pos_mins, 'g--', alpha=0.7, label='Min/Max')
            ax4.plot(epochs, pos_maxs, 'g--', alpha=0.7)
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Score')
            ax4.set_title('Positive Pair Scores')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            # 5. Negative Score Statistics
            ax5 = axes[1, 1]
            neg_means = [stats['mean'] for stats in training_history['neg_score_stats']]
            neg_stds = [stats['std'] for stats in training_history['neg_score_stats']]
            neg_mins = [stats['min'] for stats in training_history['neg_score_stats']]
            neg_maxs = [stats['max'] for stats in training_history['neg_score_stats']]
            
            ax5.plot(epochs, neg_means, 'r-', linewidth=2, label='Mean')
            ax5.fill_between(epochs,
                           [m - s for m, s in zip(neg_means, neg_stds)],
                           [m + s for m, s in zip(neg_means, neg_stds)],
                           alpha=0.3, color='red')
            ax5.plot(epochs, neg_mins, 'r--', alpha=0.7, label='Min/Max')
            ax5.plot(epochs, neg_maxs, 'r--', alpha=0.7)
            ax5.set_xlabel('Epoch')
            ax5.set_ylabel('Score')
            ax5.set_title('Negative Pair Scores')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
            
            # 6. Score Separation Analysis
            ax6 = axes[1, 2]
            separation = [pos_m - neg_m for pos_m, neg_m in zip(pos_means, neg_means)]
            ax6.plot(epochs, separation, 'purple', linewidth=2, label='Mean Separation')
            ax6.axhline(y=0, color='black', linestyle='-', alpha=0.5)
            ax6.set_xlabel('Epoch')
            ax6.set_ylabel('Score Difference')
            ax6.set_title('Positive-Negative Score Separation')
            ax6.legend()
            ax6.grid(True, alpha=0.3)
            
            # Adjust layout and save
            plt.tight_layout()
            
            # Create results directory
            os.makedirs("results/gcn_analysis", exist_ok=True)
            
            # Save plot
            plot_path = "results/gcn_analysis/gcn_training_progress.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Training visualization saved to {plot_path}")
            
            # Save training data
            data_path = "results/gcn_analysis/gcn_training_data.json"
            with open(data_path, 'w', encoding='utf-8') as f:
                json.dump(training_history, f, indent=2, ensure_ascii=False)
            print(f"Training data saved to {data_path}")
            
            plt.close()  # Close to free memory
            
        except ImportError:
            print("matplotlib not available, skipping visualization")
            # Save training data anyway
            os.makedirs("results/gcn_analysis", exist_ok=True)
            data_path = "results/gcn_analysis/gcn_training_data.json"
            with open(data_path, 'w', encoding='utf-8') as f:
                json.dump(training_history, f, indent=2, ensure_ascii=False)
            print(f"Training data saved to {data_path}")
            
        except Exception as e:
            print(f"Visualization failed: {e}")
            # Save training data anyway
            os.makedirs("results/gcn_analysis", exist_ok=True)
            data_path = "results/gcn_analysis/gcn_training_data.json"
            with open(data_path, 'w', encoding='utf-8') as f:
                json.dump(training_history, f, indent=2, ensure_ascii=False)
            print(f"Training data saved to {data_path}")
    
    def find_serendipity_candidates(self, embeddings: Dict, top_k: int = None):
        """Find serendipity trigger candidates using GCN embeddings (same logic as H2GCN)"""
        if top_k is None:
            print(f"\nFinding all serendipity candidates using GCN...")
        else:
            print(f"\nFinding serendipity candidates using GCN (top {top_k})...")
        
        candidates = []
        nodes = list(self.graph.nodes())
        
        for i, node1 in enumerate(nodes):
            for j, node2 in enumerate(nodes[i+1:], i+1):
                # Skip if already connected
                if self.graph.has_edge(node1, node2):
                    continue
                    
                # Compute GCN similarity using the same method as training
                emb1 = embeddings[node1]
                emb2 = embeddings[node2]
                
                # Normalize embeddings (same as training)
                emb1_norm = emb1 / np.linalg.norm(emb1)
                emb2_norm = emb2 / np.linalg.norm(emb2)
                
                # Dot product similarity (same as training) = Cosine similarity
                dot_product = np.dot(emb1_norm, emb2_norm)  # Range: [-1, 1]
                
                # Check for NaN or inf values and handle them
                if np.isnan(dot_product) or np.isinf(dot_product):
                    dot_product = 0.0  # Default to neutral similarity
                
                # Apply sigmoid to convert to 0-1 range (same as training)
                # THIS IS THE CORE LINK PREDICTION PROBABILITY
                gcn_sim = 1 / (1 + np.exp(-dot_product))  # Range: [0, 1] - Link existence probability
                
                # Compute structural score (graph topology based)
                structural_score = self.compute_structural_score(node1, node2)
                
                # Compute type affinity for serendipity (domain knowledge based)
                type_affinity = self.compute_serendipity_type_affinity(node1, node2)
                
                # PURE GCN LINK PREDICTION SCORE (this is what we trained for)
                pure_link_prediction_score = gcn_sim
                
                # ENHANCED SCORING SCHEMES (same as H2GCN for fair comparison)
                # Scheme 1: GCN + Structural (graph-theoretic enhancement)
                graph_enhanced_score = gcn_sim * 0.9 + structural_score * 0.1
                
                # Scheme 2: GCN + Type Affinity (domain-specific enhancement) 
                domain_enhanced_score = gcn_sim * 0.8 + type_affinity * 0.2
                
                # Scheme 3: Full combination (all factors) - EXPERIMENTAL
                experimental_score = gcn_sim * 0.7 + structural_score * 0.15 + type_affinity * 0.15
                
                candidates.append({
                    'source_id': node1,
                    'target_id': node2,
                    'source_name': self.node_data[node1]['name'],
                    'target_name': self.node_data[node2]['name'],
                    'source_type': self.node_data[node1]['type'],
                    'target_type': self.node_data[node2]['type'],
                    # CORE GCN PREDICTIONS
                    'gcn_link_prediction': pure_link_prediction_score,
                    'official_gcn_similarity': gcn_sim,
                    # ADDITIONAL SCORES  
                    'structural_score': structural_score,
                    'type_affinity': type_affinity,
                    # SCORING SCHEMES
                    'graph_enhanced_score': graph_enhanced_score,
                    'domain_enhanced_score': domain_enhanced_score,
                    'experimental_score': experimental_score,
                    # COMPATIBILITY WITH H2GCN FORMAT
                    'h2gcn_similarity': gcn_sim,  # For compatibility with pattern mining
                    'combined_score': graph_enhanced_score  # Primary score
                })
                
        # Sort by primary scoring scheme
        candidates.sort(key=lambda x: x['combined_score'], reverse=True)
        if top_k is not None:
            self.candidates = candidates[:top_k]
        else:
            self.candidates = candidates
        
        print(f"Found {len(self.candidates)} serendipity candidates using GCN")
        return self.candidates
    
    def compute_structural_score(self, node1: str, node2: str) -> float:
        """Compute structural similarity score (same as H2GCN)"""
        try:
            neighbors1 = set(self.graph.neighbors(node1))
            neighbors2 = set(self.graph.neighbors(node2))
            
            if not neighbors1 and not neighbors2:
                return 0.1
                
            common = len(neighbors1.intersection(neighbors2))
            total = len(neighbors1.union(neighbors2))
            jaccard = common / total if total > 0 else 0
            
            deg1 = self.graph.degree(node1)
            deg2 = self.graph.degree(node2)
            degree_sim = 1 - abs(deg1 - deg2) / max(deg1 + deg2, 1)
            
            return 0.7 * jaccard + 0.3 * degree_sim
        except:
            return 0.1
            
    def compute_serendipity_type_affinity(self, node1: str, node2: str) -> float:
        """Compute type affinity for serendipity discovery (same as H2GCN)"""
        type1 = self.node_data[node1]['type']
        type2 = self.node_data[node2]['type']
        
        # Serendipity-focused type affinity matrix
        serendipity_affinities = {
            ('Resource', 'Means'): 0.9,      # High serendipity potential
            ('Function', 'Means'): 0.8,      # Good cross-domain connection
            ('Function', 'Requirement'): 0.8, # Solution-need matching
            ('Resource', 'Function'): 0.7,   # Resource enabling function
            ('Means', 'Requirement'): 0.7,   # Method-requirement link
            ('Resource', 'ResourceTech'): 0.85, # Technology enhancement
            ('Means', 'ResourceTech'): 0.75, # Technical means
        }
        
        affinity = serendipity_affinities.get((type1, type2), 
                                            serendipity_affinities.get((type2, type1), 0.5))
        
        if type1 == type2:
            affinity = 0.6  # Moderate for same type
            
        return affinity
        
    def normalize_scores(self):
        """Normalize all scores using Min-Max scaling (same as H2GCN)"""
        print("\n📏 Normalizing scores...")
        
        if not self.candidates:
            print("No candidates to normalize")
            return
            
        # Extract all score types
        score_types = ['official_gcn_similarity', 'structural_score', 'type_affinity', 
                      'combined_score', 'h2gcn_similarity']  # Keep h2gcn_similarity for compatibility
        
        scalers = {}
        normalized = {}
        
        for score_type in score_types:
            if score_type in self.candidates[0]:  # Check if score exists
                scores = [c[score_type] for c in self.candidates]
                scaler = MinMaxScaler()
                normalized[score_type] = scaler.fit_transform(np.array(scores).reshape(-1, 1)).flatten()
                scalers[score_type] = scaler
        
        # Update candidates with normalized scores
        for i, candidate in enumerate(self.candidates):
            for score_type in score_types:
                if score_type in normalized:
                    candidate[f'{score_type}_norm'] = normalized[score_type][i]
        
        # Re-sort by normalized combined score
        self.candidates.sort(key=lambda x: x.get('combined_score_norm', x['combined_score']), reverse=True)
        
        print(f"Scores normalized for {len(score_types)} score types")
        
    def save_results(self, output_file: str = "official_gcn_serendipity.csv"):
        """Save serendipity candidates"""
        print(f"\nSaving GCN serendipity results to {output_file}...")
        
        if not self.candidates:
            print("No candidates to save")
            return
            
        # Create results directory
        os.makedirs("results/gcn_analysis", exist_ok=True)
        output_path = f"results/gcn_analysis/{output_file}"
        
        # Convert to DataFrame and save
        df = pd.DataFrame(self.candidates)
        df.to_csv(output_path, index=False)
        
        print(f"Saved {len(self.candidates)} GCN serendipity candidates to {output_path}")
        
        # Show top results
        print(f"\nTop 5 clustering-enhanced serendipity candidates:")
        print("=" * 84)
        for i, candidate in enumerate(self.candidates[:5]):
            print(f"   {i+1}. {candidate['source_name']} → {candidate['target_name']}")
            print(f"      LINK PREDICTION ANALYSIS:")
            print(f"         Pure GCN Prediction: {candidate['gcn_link_prediction']:.4f} (Core trained model)")
            print(f"         🏗Graph Enhanced (GCN+Struct): {candidate['graph_enhanced_score']:.4f}")
            print(f"         Domain Enhanced (GCN+Type): {candidate['domain_enhanced_score']:.4f}")
            print(f"         Experimental (All factors): {candidate['experimental_score']:.4f}")
            print(f"      COMPONENT SCORES:")
            print(f"         Structural Similarity: {candidate['structural_score']:.4f}")
            print(f"         Type Affinity: {candidate['type_affinity']:.4f}")
            print(f"      Pattern: {candidate['source_type']} → {candidate['target_type']}")
            print("=" * 84)
            
        return output_path


def main():
    """Main execution function for official GCN serendipity detection"""
    print("================================================================================")
    print("Official Implementation Serendipity Detection System")
    print("Using Standard GCN for H2GCN Comparison Study")
    print("================================================================================")
    
    try:
        # Initialize detector
        detector = OfficialGCNSerendipityDetector()
        
        # Load serendipity discovery data
        success = detector.load_from_json()
        if not success:
            print("Failed to load serendipity data")
            return None
            
        # Compute official GCN embeddings
        embeddings = detector.compute_official_gcn_embeddings()
        
        # Find serendipity candidates
        candidates = detector.find_serendipity_candidates(embeddings, top_k=None)
        
        # Normalize scores
        detector.normalize_scores()
        
        # Save results
        output_path = detector.save_results()
        
        print("\n" + "=" * 84)
        print("Official implementation serendipity detection completed successfully!")
        print(f"Found {len(candidates)} candidates using official implementation")
        print("Ready for pattern mining analysis")
        print("=" * 84)
        
        return output_path
        
    except Exception as e:
        print(f"\nError during execution: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    main()
