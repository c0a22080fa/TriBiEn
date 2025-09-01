#!/usr/bin/env python3
"""
Official H2GCN for Serendipity Discovery with Clustering Analysis
クローンした正式H2GCN-PyTorchリポジトリを使用したセレンディピティ発見システム（クラスタリング拡張版）

Based on: https://github.com/GemsLab/H2GCN-PyTorch
Paper: "Beyond Homophily in Graph Neural Networks: Current Limitations and Effective Designs"
Extended with clustering analysis for enhanced serendipity discovery
"""

import sys
import os
import pandas as pd
import numpy as np
import networkx as nx
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
import torch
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
    print("Official H2GCN model imported successfully")
except ImportError as e:
    print(f"Failed to import official H2GCN: {e}")
    H2GCN_AVAILABLE = False

class OfficialH2GCNClusteringSerendipityDetector:
    """Official H2GCN-based Serendipity Detection with Clustering Analysis"""
    
    def __init__(self, sbert_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """Initialize the Official H2GCN Clustering Detector"""
        print("Official H2GCN Clustering Serendipity Detector initializing...")
        print(f"Official H2GCN available: {H2GCN_AVAILABLE}")
        
        self.sbert = SentenceTransformer(sbert_model_name)
        self.graph = nx.Graph()
        self.node_data = {}
        self.candidates = []
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Clustering-related attributes
        self.clustering_methods = {}
        self.cluster_assignments = {}
        self.cluster_statistics = {}
        
        print(f"Using device: {self.device}")
        print("Initialized successfully with clustering capabilities")
        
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
        
    def networkx_to_h2gcn_format(self):
        """Convert NetworkX graph to H2GCN format"""
        print("Converting to H2GCN format...")
        
        # Create node mapping
        nodes = list(self.graph.nodes())
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        n = len(nodes)
        
        # Get text embeddings as node features
        node_texts = [self.node_data[node]['name'] for node in nodes]
        text_embeddings = self.sbert.encode(node_texts)
        x = torch.tensor(text_embeddings, dtype=torch.float).to(self.device)
        
        # Create edge index
        edge_list = []
        for edge in self.graph.edges():
            source_idx = node_to_idx[edge[0]]
            target_idx = node_to_idx[edge[1]]
            edge_list.append([source_idx, target_idx])
            edge_list.append([target_idx, source_idx])  # Undirected
            
        if edge_list:
            edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous().to(self.device)
            adj = eidx_to_sp(n, edge_index, self.device)
        else:
            # Create empty sparse tensor for isolated nodes
            indices = torch.zeros((2, 0), dtype=torch.long).to(self.device)
            values = torch.zeros(0, dtype=torch.float).to(self.device)
            adj = torch.sparse_coo_tensor(indices, values, (n, n), device=self.device)
            
        print(f"H2GCN format ready: {x.shape} features, {adj.shape} adjacency")
        return x, adj, nodes, node_to_idx
        
    def compute_official_h2gcn_embeddings(self):
        """Compute embeddings using official H2GCN model with proper training"""
        print("\nComputing Official H2GCN embeddings with training...")
        
        if not H2GCN_AVAILABLE:
            print("Official H2GCN not available, using fallback")
            return self.compute_fallback_embeddings()
            
        # Prepare data
        x, adj, nodes, node_to_idx = self.networkx_to_h2gcn_format()
        
        # Initialize H2GCN model with smaller dimensions
        feat_dim = x.size(1)  # 384 for all-MiniLM-L6-v2
        hidden_dim = 64       # Reduced for stability
        class_dim = 32        # For unsupervised node representation learning
        
        h2gcn_model = H2GCN(
            feat_dim=feat_dim,
            hidden_dim=hidden_dim,
            class_dim=class_dim,
            k=2,  # 2-hop neighborhoods
            dropout=0.3,  # Reduced dropout for training
            use_relu=True
        ).to(self.device)
        
        # Train the model using self-supervised learning approach
        print("Training H2GCN model for node representation learning...")
        embeddings_dict = self.train_h2gcn_for_embeddings(h2gcn_model, x, adj, nodes, node_to_idx)
        
        return embeddings_dict
    
    def train_h2gcn_for_embeddings(self, model, x, adj, nodes, node_to_idx, epochs=200):
        """Train H2GCN model using self-supervised link prediction with visualization"""
        
        # Generate positive and negative samples from graph structure
        positive_pairs, negative_pairs = self.generate_link_prediction_samples(nodes, node_to_idx)
        
        print(f"Generated {len(positive_pairs)} positive pairs and {len(negative_pairs)} negative pairs")
        print(f"Expected random loss (log(2)): {torch.log(torch.tensor(2.0)):.4f}")
        
        # Prepare adjacency matrix for H2GCN
        if not model.initialized:
            model._prepare_prop(adj)
        
        # Optimizer with lower learning rate for stability
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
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
        patience = 50  # Increased patience
        patience_counter = 0
        
        print(f"Training H2GCN with self-supervised link prediction...")
        
        for epoch in range(epochs):
            # Resample negative pairs more frequently for better diversity
            if epoch % 5 == 0:
                _, negative_pairs = self.generate_link_prediction_samples(nodes, node_to_idx)
            
            optimizer.zero_grad()
            
            # Get node embeddings from H2GCN
            embeddings = self.extract_h2gcn_embeddings(model, x, adj)
            
            # Compute link prediction loss with detailed tracking
            loss, loss_components = self.compute_link_prediction_loss_with_stats(
                embeddings, positive_pairs, negative_pairs, node_to_idx
            )
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping for stability  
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
            
            # Early stopping with more conservative criteria
            if loss.item() < best_loss - 1e-4:  # Require significant improvement
                best_loss = loss.item()
                patience_counter = 0
                # Save best embeddings
                model.eval()
                with torch.no_grad():
                    best_embeddings = self.extract_h2gcn_embeddings(model, x, adj)
                model.train()
            else:
                patience_counter += 1
                if patience_counter > patience:
                    print(f"Early stopping at epoch {epoch}")
                    break
        
        print(f"H2GCN self-supervised training completed. Best loss: {best_loss:.4f}")
        
        # Create loss visualization
        self.visualize_training_progress(training_history)
        
        # Convert to embeddings dictionary using best embeddings
        embeddings_dict = {}
        for node, idx in node_to_idx.items():
            embeddings_dict[node] = best_embeddings[idx].cpu().numpy()
            
        return embeddings_dict
    
    def generate_link_prediction_samples(self, nodes, node_to_idx, negative_ratio=2):
        """Generate positive and negative samples for link prediction"""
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
        """Compute binary cross-entropy loss for link prediction with detailed statistics"""
        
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
        """Create comprehensive training visualization"""
        print("\nCreating training progress visualization...")
        
        try:
            import matplotlib.pyplot as plt
            import matplotlib.style as mplstyle
            mplstyle.use('fast')  # For faster rendering
            
            # Create figure with subplots
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle('H2GCN Clustering Self-Supervised Training Progress', fontsize=16, fontweight='bold')
            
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
            os.makedirs("results/clustering_analysis", exist_ok=True)
            
            # Save plot
            plot_path = "results/clustering_analysis/h2gcn_clustering_training_progress.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Training visualization saved to {plot_path}")
            
            # Save training data
            data_path = "results/clustering_analysis/h2gcn_clustering_training_data.json"
            with open(data_path, 'w', encoding='utf-8') as f:
                json.dump(training_history, f, indent=2, ensure_ascii=False)
            print(f"Training data saved to {data_path}")
            
            plt.close()  # Close to free memory
            
        except ImportError:
            print("matplotlib not available, skipping visualization")
            # Save training data anyway
            os.makedirs("results/clustering_analysis", exist_ok=True)
            data_path = "results/clustering_analysis/h2gcn_clustering_training_data.json"
            with open(data_path, 'w', encoding='utf-8') as f:
                json.dump(training_history, f, indent=2, ensure_ascii=False)
            print(f"Training data saved to {data_path}")
            
        except Exception as e:
            print(f"Visualization failed: {e}")
            # Save training data anyway
            os.makedirs("results/clustering_analysis", exist_ok=True)
            data_path = "results/clustering_analysis/h2gcn_clustering_training_data.json"
            with open(data_path, 'w', encoding='utf-8') as f:
                json.dump(training_history, f, indent=2, ensure_ascii=False)
            print(f"Training data saved to {data_path}")
    
    def extract_h2gcn_embeddings(self, model, x, adj):
        """Extract embeddings from trained H2GCN model (before final classification layer)"""
        try:
            # Get intermediate representations from H2GCN
            rs = [model.act(torch.mm(x, model.w_embed))]
            for i in range(model.k):
                r_last = rs[-1]
                r1 = torch.sparse.mm(model.a1, r_last)
                r2 = torch.sparse.mm(model.a2, r_last)
                rs.append(model.act(torch.cat([r1, r2], dim=1)))
                
            # Use the last hidden representation (before classification)
            h2gcn_embeddings = rs[-1]  # Use final layer representation
            
            return h2gcn_embeddings
            
        except Exception as e:
            print(f"Using simplified embedding extraction: {e}")
            # Fallback to direct embedding
            return model.act(torch.mm(x, model.w_embed))
    
    def perform_clustering_analysis(self, embeddings: Dict):
        """Perform comprehensive clustering analysis on H2GCN embeddings"""
        print("\nPerforming clustering analysis on H2GCN embeddings...")
        
        # Prepare embedding matrix
        nodes = list(embeddings.keys())
        embedding_matrix = np.array([embeddings[node] for node in nodes])
        
        print(f"Clustering {len(nodes)} nodes with {embedding_matrix.shape[1]}-dimensional embeddings")
        
        # Multiple clustering methods
        clustering_configs = {
            'kmeans_5': {'method': KMeans, 'params': {'n_clusters': 5, 'random_state': 42, 'n_init': 10}},
            'kmeans_8': {'method': KMeans, 'params': {'n_clusters': 8, 'random_state': 42, 'n_init': 10}},
            'kmeans_10': {'method': KMeans, 'params': {'n_clusters': 10, 'random_state': 42, 'n_init': 10}},
            'hierarchical_5': {'method': AgglomerativeClustering, 'params': {'n_clusters': 5, 'linkage': 'ward'}},
            'hierarchical_8': {'method': AgglomerativeClustering, 'params': {'n_clusters': 8, 'linkage': 'ward'}},
            'gmm_5': {'method': GaussianMixture, 'params': {'n_components': 5, 'random_state': 42}},
            'gmm_8': {'method': GaussianMixture, 'params': {'n_components': 8, 'random_state': 42}},
            'dbscan_auto': {'method': DBSCAN, 'params': {'eps': 0.5, 'min_samples': 3}}
        }
        
        # Perform clustering
        for name, config in clustering_configs.items():
            try:
                print(f"   Running {name} clustering...")
                
                if name.startswith('gmm'):
                    # Gaussian Mixture Model
                    model = config['method'](**config['params'])
                    model.fit(embedding_matrix)
                    labels = model.predict(embedding_matrix)
                else:
                    # Scikit-learn clustering methods
                    model = config['method'](**config['params'])
                    labels = model.fit_predict(embedding_matrix)
                
                # Store results
                self.clustering_methods[name] = model
                self.cluster_assignments[name] = {node: int(label) for node, label in zip(nodes, labels)}
                
                # Calculate statistics
                unique_labels = np.unique(labels)
                n_clusters = len(unique_labels) if -1 not in unique_labels else len(unique_labels) - 1  # Exclude noise for DBSCAN
                n_noise = np.sum(labels == -1) if -1 in unique_labels else 0
                
                self.cluster_statistics[name] = {
                    'n_clusters': n_clusters,
                    'n_noise': n_noise,
                    'silhouette_score': self.calculate_silhouette_score(embedding_matrix, labels),
                    'cluster_sizes': {int(label): int(np.sum(labels == label)) for label in unique_labels},
                    'type_distribution': self.analyze_type_distribution_in_clusters(nodes, labels, name)
                }
                
                print(f"      {name}: {n_clusters} clusters, {n_noise} noise points")
                
            except Exception as e:
                print(f"      {name} failed: {e}")
                continue
        
        # Analyze clustering results
        self.analyze_clustering_quality()
        self.visualize_clustering_results(embedding_matrix, nodes)
        
        print(f"Clustering analysis completed with {len(self.clustering_methods)} methods")
        
    def calculate_silhouette_score(self, embedding_matrix, labels):
        """Calculate silhouette score for clustering quality"""
        try:
            from sklearn.metrics import silhouette_score
            # Filter out noise points for DBSCAN
            if -1 in labels:
                mask = labels != -1
                if np.sum(mask) < 2:  # Need at least 2 points
                    return 0.0
                return silhouette_score(embedding_matrix[mask], labels[mask])
            else:
                if len(np.unique(labels)) < 2:  # Need at least 2 clusters
                    return 0.0
                return silhouette_score(embedding_matrix, labels)
        except:
            return 0.0
    
    def analyze_type_distribution_in_clusters(self, nodes, labels, method_name):
        """Analyze how node types are distributed across clusters"""
        type_distribution = {}
        
        for node, label in zip(nodes, labels):
            node_type = self.node_data[node]['type']
            
            if label not in type_distribution:
                type_distribution[label] = {}
            if node_type not in type_distribution[label]:
                type_distribution[label][node_type] = 0
                
            type_distribution[label][node_type] += 1
            
        return {int(k): v for k, v in type_distribution.items()}
    
    def analyze_clustering_quality(self):
        """Analyze and compare clustering quality across methods"""
        print("\nClustering Quality Analysis:")
        print("=" * 80)
        
        quality_results = []
        
        for method_name, stats in self.cluster_statistics.items():
            quality_results.append({
                'method': method_name,
                'n_clusters': stats['n_clusters'],
                'n_noise': stats['n_noise'],
                'silhouette_score': stats['silhouette_score']
            })
            
            print(f"{method_name.upper()}:")
            print(f"   Clusters: {stats['n_clusters']}")
            print(f"   🔊 Noise Points: {stats['n_noise']}")
            print(f"   📈 Silhouette Score: {stats['silhouette_score']:.3f}")
            print(f"   📦 Cluster Sizes: {stats['cluster_sizes']}")
            print()
        
        # Find best method by silhouette score
        best_method = max(quality_results, key=lambda x: x['silhouette_score'])
        print(f"Best clustering method: {best_method['method']} (Silhouette: {best_method['silhouette_score']:.3f})")
        
        return quality_results
    
    def visualize_clustering_results(self, embedding_matrix, nodes):
        """Visualize clustering results using dimensionality reduction"""
        print("\nCreating clustering visualization...")
        
        try:
            import matplotlib.pyplot as plt
            from sklearn.decomposition import PCA
            from sklearn.manifold import TSNE
            
            # Dimensionality reduction for visualization
            print("   Applying PCA and t-SNE...")
            pca = PCA(n_components=2, random_state=42)
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(nodes)-1))
            
            pca_result = pca.fit_transform(embedding_matrix)
            tsne_result = tsne.fit_transform(embedding_matrix)
            
            # Select top clustering methods for visualization
            methods_to_plot = ['kmeans_8', 'hierarchical_8', 'gmm_8', 'dbscan_auto']
            methods_to_plot = [m for m in methods_to_plot if m in self.cluster_assignments]
            
            # Create subplots
            fig_size = (20, 15) if len(methods_to_plot) >= 4 else (15, 10)
            fig, axes = plt.subplots(2, len(methods_to_plot), figsize=fig_size)
            if len(methods_to_plot) == 1:
                axes = axes.reshape(2, 1)
            
            fig.suptitle('H2GCN Clustering Results Visualization', fontsize=16, fontweight='bold')
            
            # Color maps for different clustering methods
            colors = plt.cm.Set3(np.linspace(0, 1, 12))
            
            for i, method in enumerate(methods_to_plot):
                labels = [self.cluster_assignments[method][node] for node in nodes]
                unique_labels = np.unique(labels)
                
                # PCA plot
                ax_pca = axes[0, i]
                for j, label in enumerate(unique_labels):
                    mask = np.array(labels) == label
                    color = colors[j % len(colors)] if label != -1 else 'black'
                    label_name = f'Cluster {label}' if label != -1 else 'Noise'
                    ax_pca.scatter(pca_result[mask, 0], pca_result[mask, 1], 
                                 c=[color], label=label_name, alpha=0.7, s=60)
                
                ax_pca.set_title(f'{method.upper()} - PCA')
                ax_pca.set_xlabel('PC1')
                ax_pca.set_ylabel('PC2')
                ax_pca.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                ax_pca.grid(True, alpha=0.3)
                
                # t-SNE plot
                ax_tsne = axes[1, i]
                for j, label in enumerate(unique_labels):
                    mask = np.array(labels) == label
                    color = colors[j % len(colors)] if label != -1 else 'black'
                    label_name = f'Cluster {label}' if label != -1 else 'Noise'
                    ax_tsne.scatter(tsne_result[mask, 0], tsne_result[mask, 1], 
                                  c=[color], label=label_name, alpha=0.7, s=60)
                
                ax_tsne.set_title(f'{method.upper()} - t-SNE')
                ax_tsne.set_xlabel('t-SNE 1')
                ax_tsne.set_ylabel('t-SNE 2')
                ax_tsne.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                ax_tsne.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Save visualization
            os.makedirs("results/clustering_analysis", exist_ok=True)
            plot_path = "results/clustering_analysis/clustering_visualization.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Clustering visualization saved to {plot_path}")
            
            plt.close()
            
        except ImportError:
            print("matplotlib/sklearn not available for visualization")
        except Exception as e:
            print(f"Clustering visualization failed: {e}")
    
    def compute_fallback_embeddings(self):
        """Fallback embedding computation without official H2GCN"""
        print("Using fallback H2GCN approximation...")
        
        nodes = list(self.graph.nodes())
        node_texts = [self.node_data[node]['name'] for node in nodes]
        text_embeddings = self.sbert.encode(node_texts)
        
        # Simple H2GCN approximation
        embeddings = {}
        for i, node in enumerate(nodes):
            embeddings[node] = text_embeddings[i]
            
        # Approximate H2GCN aggregation
        h2gcn_embeddings = {}
        for node in self.graph.nodes():
            h0 = embeddings[node]
            
            # 1-hop neighbors
            neighbors_1hop = list(self.graph.neighbors(node))
            if neighbors_1hop:
                h1 = np.mean([embeddings[n] for n in neighbors_1hop], axis=0)
            else:
                h1 = np.zeros_like(h0)
                
            # 2-hop neighbors
            neighbors_2hop = set()
            for n1 in neighbors_1hop:
                for n2 in self.graph.neighbors(n1):
                    if n2 != node and n2 not in neighbors_1hop:
                        neighbors_2hop.add(n2)
                        
            if neighbors_2hop:
                h2 = np.mean([embeddings[n] for n in neighbors_2hop], axis=0)
            else:
                h2 = np.zeros_like(h0)
                
            # H2GCN combination
            h2gcn_embeddings[node] = 0.4 * h0 + 0.4 * h1 + 0.2 * h2
            
        return h2gcn_embeddings
        
    def find_serendipity_candidates(self, embeddings: Dict, top_k: int = None):
        """Find serendipity trigger candidates using H2GCN embeddings with clustering information"""
        if top_k is None:
            print(f"\nFinding all serendipity candidates with clustering analysis...")
        else:
            print(f"\nFinding serendipity candidates with clustering analysis (top {top_k})...")
        
        candidates = []
        nodes = list(self.graph.nodes())
        
        # Select best clustering method for serendipity scoring
        best_clustering_method = self.select_best_clustering_method()
        print(f"   Using clustering method: {best_clustering_method}")
        
        for i, node1 in enumerate(nodes):
            for j, node2 in enumerate(nodes[i+1:], i+1):
                # Skip if already connected
                if self.graph.has_edge(node1, node2):
                    continue
                    
                # Compute H2GCN similarity using the same method as training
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
                h2gcn_sim = 1 / (1 + np.exp(-dot_product))  # Range: [0, 1] - Link existence probability
                
                # Compute structural score (graph topology based)
                structural_score = self.compute_structural_score(node1, node2)
                
                # Compute type affinity for serendipity (domain knowledge based)
                type_affinity = self.compute_serendipity_type_affinity(node1, node2)
                
                # NEW: Compute clustering-based scores
                cluster_scores = self.compute_clustering_scores(node1, node2, best_clustering_method)
                
                # PURE H2GCN LINK PREDICTION SCORE (this is what we trained for)
                pure_link_prediction_score = h2gcn_sim
                
                # ENHANCED SCORING SCHEMES (experimental)
                # Scheme 1: H2GCN + Structural (graph-theoretic enhancement)
                graph_enhanced_score = h2gcn_sim * 0.9 + structural_score * 0.1
                
                # Scheme 2: H2GCN + Type Affinity (domain-specific enhancement) 
                domain_enhanced_score = h2gcn_sim * 0.8 + type_affinity * 0.2
                
                # Scheme 3: Full combination (all factors) - EXPERIMENTAL
                experimental_score = h2gcn_sim * 0.7 + structural_score * 0.15 + type_affinity * 0.15
                
                # NEW CLUSTERING-BASED SCHEMES
                # Scheme 4: H2GCN + Cross-cluster serendipity
                cross_cluster_score = h2gcn_sim * 0.7 + cluster_scores['cross_cluster_bonus'] * 0.3
                
                # Scheme 5: H2GCN + Cluster diversity serendipity
                cluster_diversity_score = h2gcn_sim * 0.6 + cluster_scores['diversity_score'] * 0.4
                
                # Scheme 6: Full clustering-enhanced
                clustering_enhanced_score = (h2gcn_sim * 0.5 + 
                                           structural_score * 0.1 + 
                                           type_affinity * 0.15 + 
                                           cluster_scores['cross_cluster_bonus'] * 0.15 + 
                                           cluster_scores['diversity_score'] * 0.1)
                
                candidates.append({
                    'source_id': node1,
                    'target_id': node2,
                    'source_name': self.node_data[node1]['name'],
                    'target_name': self.node_data[node2]['name'],
                    'source_type': self.node_data[node1]['type'],
                    'target_type': self.node_data[node2]['type'],
                    # CORE H2GCN PREDICTIONS
                    'h2gcn_link_prediction': pure_link_prediction_score,
                    'official_h2gcn_similarity': h2gcn_sim,
                    # ADDITIONAL SCORES  
                    'structural_score': structural_score,
                    'type_affinity': type_affinity,
                    # CLUSTERING SCORES
                    'cluster_cross_bonus': cluster_scores['cross_cluster_bonus'],
                    'cluster_diversity': cluster_scores['diversity_score'],
                    'source_cluster': cluster_scores['source_cluster'],
                    'target_cluster': cluster_scores['target_cluster'],
                    # ORIGINAL SCORING SCHEMES
                    'graph_enhanced_score': graph_enhanced_score,
                    'domain_enhanced_score': domain_enhanced_score,
                    'experimental_score': experimental_score,
                    # NEW CLUSTERING-BASED SCHEMES
                    'cross_cluster_score': cross_cluster_score,
                    'cluster_diversity_score': cluster_diversity_score,
                    'clustering_enhanced_score': clustering_enhanced_score,
                    # LEGACY COMPATIBILITY
                    'official_h2gcn_score': graph_enhanced_score,
                    'combined_score': clustering_enhanced_score  # Use clustering-enhanced as primary
                })
                
        # Sort by primary scoring scheme (clustering-enhanced)
        candidates.sort(key=lambda x: x['clustering_enhanced_score'], reverse=True)
        if top_k is not None:
            self.candidates = candidates[:top_k]
        else:
            self.candidates = candidates
        
        print(f"Found {len(self.candidates)} serendipity candidates with clustering analysis")
        return self.candidates
    
    def select_best_clustering_method(self):
        """Select the best clustering method based on silhouette score and cluster count"""
        if not self.cluster_statistics:
            return None
            
        # Prefer methods with good silhouette score and reasonable cluster count
        best_method = None
        best_score = -1
        
        for method_name, stats in self.cluster_statistics.items():
            # Composite score: silhouette score with penalty for too many/few clusters
            silhouette = stats['silhouette_score']
            n_clusters = stats['n_clusters']
            
            # Penalty for extreme cluster counts
            cluster_penalty = 0
            if n_clusters < 3:
                cluster_penalty = 0.2
            elif n_clusters > 15:
                cluster_penalty = 0.1
                
            composite_score = silhouette - cluster_penalty
            
            if composite_score > best_score:
                best_score = composite_score
                best_method = method_name
                
        return best_method
    
    def compute_clustering_scores(self, node1: str, node2: str, clustering_method: str) -> Dict:
        """Compute clustering-based scores for serendipity discovery"""
        if clustering_method is None or clustering_method not in self.cluster_assignments:
            return {
                'cross_cluster_bonus': 0.5,
                'diversity_score': 0.5,
                'source_cluster': -1,
                'target_cluster': -1
            }
        
        cluster_assignments = self.cluster_assignments[clustering_method]
        cluster_stats = self.cluster_statistics[clustering_method]
        
        source_cluster = cluster_assignments.get(node1, -1)
        target_cluster = cluster_assignments.get(node2, -1)
        
        # Cross-cluster bonus: higher score for connections across different clusters
        if source_cluster != target_cluster and source_cluster != -1 and target_cluster != -1:
            cross_cluster_bonus = 0.9  # High bonus for cross-cluster connections
        elif source_cluster == -1 or target_cluster == -1:
            cross_cluster_bonus = 0.7  # Medium bonus for connections involving noise points
        else:
            cross_cluster_bonus = 0.3  # Lower score for intra-cluster connections
        
        # Diversity score: based on cluster size and type diversity
        diversity_score = 0.5  # Default
        
        if source_cluster in cluster_stats['cluster_sizes'] and target_cluster in cluster_stats['cluster_sizes']:
            # Prefer connections between smaller, more specialized clusters
            source_size = cluster_stats['cluster_sizes'][source_cluster]
            target_size = cluster_stats['cluster_sizes'][target_cluster]
            
            # Smaller clusters get higher diversity scores
            size_factor = 1.0 / (1.0 + 0.1 * (source_size + target_size))
            
            # Type diversity within clusters
            source_type_diversity = self.compute_cluster_type_diversity(source_cluster, clustering_method)
            target_type_diversity = self.compute_cluster_type_diversity(target_cluster, clustering_method)
            
            diversity_score = 0.4 * size_factor + 0.6 * (source_type_diversity + target_type_diversity) / 2
        
        return {
            'cross_cluster_bonus': cross_cluster_bonus,
            'diversity_score': min(1.0, diversity_score),  # Cap at 1.0
            'source_cluster': source_cluster,
            'target_cluster': target_cluster
        }
    
    def compute_cluster_type_diversity(self, cluster_id: int, clustering_method: str) -> float:
        """Compute type diversity within a cluster"""
        if clustering_method not in self.cluster_statistics:
            return 0.5
            
        type_dist = self.cluster_statistics[clustering_method]['type_distribution'].get(cluster_id, {})
        
        if not type_dist:
            return 0.5
            
        # Calculate Shannon diversity index
        total_nodes = sum(type_dist.values())
        if total_nodes <= 1:
            return 0.0
            
        diversity = 0
        for count in type_dist.values():
            if count > 0:
                p = count / total_nodes
                diversity -= p * np.log2(p)
                
        # Normalize by maximum possible diversity
        max_diversity = np.log2(len(type_dist))
        
        return diversity / max_diversity if max_diversity > 0 else 0.5
        
    def compute_structural_score(self, node1: str, node2: str) -> float:
        """Compute structural similarity score"""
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
        """Compute type affinity for serendipity discovery"""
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
        """Normalize all scores using Min-Max scaling"""
        print("\n📏 Normalizing scores...")
        
        if not self.candidates:
            print("No candidates to normalize")
            return
            
        # Extract all score types
        score_types = ['official_h2gcn_similarity', 'structural_score', 'type_affinity', 
                      'cluster_cross_bonus', 'cluster_diversity', 'combined_score',
                      'cross_cluster_score', 'cluster_diversity_score', 'clustering_enhanced_score']
        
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
        self.candidates.sort(key=lambda x: x.get('clustering_enhanced_score_norm', x['clustering_enhanced_score']), reverse=True)
        
        print(f"Scores normalized for {len(score_types)} score types")
        
    def save_results(self, output_file: str = "official_h2gcn_clustering_serendipity.csv"):
        """Save serendipity candidates with clustering analysis"""
        print(f"\nSaving clustering-enhanced serendipity results to {output_file}...")
        
        if not self.candidates:
            print("No candidates to save")
            return
            
        # Create results directory
        os.makedirs("results/clustering_analysis", exist_ok=True)
        output_path = f"results/clustering_analysis/{output_file}"
        
        # Convert to DataFrame and save
        df = pd.DataFrame(self.candidates)
        df.to_csv(output_path, index=False)
        
        print(f"Saved {len(self.candidates)} clustering-enhanced serendipity candidates to {output_path}")
        
        # Save clustering analysis results
        clustering_summary_path = f"results/clustering_analysis/clustering_summary.json"
        clustering_summary = {
            'cluster_statistics': self.cluster_statistics,
            'best_clustering_method': self.select_best_clustering_method(),
            'analysis_timestamp': pd.Timestamp.now().isoformat()
        }
        
        with open(clustering_summary_path, 'w', encoding='utf-8') as f:
            json.dump(clustering_summary, f, indent=2, ensure_ascii=False)
        print(f"Clustering summary saved to {clustering_summary_path}")
        
        # Show top results with detailed score breakdown
        print(f"\nTop 5 clustering-enhanced serendipity candidates:")
        print("=" * 100)
        for i, candidate in enumerate(self.candidates[:5]):
            print(f"   {i+1}. {candidate['source_name']} → {candidate['target_name']}")
            print(f"      LINK PREDICTION ANALYSIS:")
            print(f"         Pure H2GCN Prediction: {candidate['h2gcn_link_prediction']:.4f}")
            print(f"         🏗Graph Enhanced: {candidate['graph_enhanced_score']:.4f}")
            print(f"         Domain Enhanced: {candidate['domain_enhanced_score']:.4f}")
            print(f"         Experimental: {candidate['experimental_score']:.4f}")
            print(f"      🆕 CLUSTERING-ENHANCED SCORES:")
            print(f"         Cross-Cluster Score: {candidate['cross_cluster_score']:.4f}")
            print(f"         Cluster Diversity Score: {candidate['cluster_diversity_score']:.4f}")
            print(f"         Clustering Enhanced (Primary): {candidate['clustering_enhanced_score']:.4f}")
            print(f"      COMPONENT SCORES:")
            print(f"         Structural: {candidate['structural_score']:.4f}")
            print(f"         Type Affinity: {candidate['type_affinity']:.4f}")
            print(f"         Cross-Cluster Bonus: {candidate['cluster_cross_bonus']:.4f}")
            print(f"         Cluster Diversity: {candidate['cluster_diversity']:.4f}")
            print(f"      Pattern: {candidate['source_type']} → {candidate['target_type']}")
            print(f"      🏘Clusters: {candidate['source_cluster']} → {candidate['target_cluster']}")
            print("=" * 100)
            
        return output_path


def main():
    """Main execution function for official H2GCN clustering serendipity detection"""
    print("=" * 90)
    print("Official Implementation Serendipity Detection System")
    print("Using Original H2GCN-PyTorch Repository with Clustering Analysis")
    print("=" * 90)
    
    try:
        # Initialize detector
        detector = OfficialH2GCNClusteringSerendipityDetector()
        
        # Load serendipity discovery data
        success = detector.load_from_json()
        if not success:
            print("Failed to load serendipity data")
            return None
            
        # Compute official H2GCN embeddings
        embeddings = detector.compute_official_h2gcn_embeddings()
        
        # Perform clustering analysis
        detector.perform_clustering_analysis(embeddings)
        
        # Find serendipity candidates with clustering information
        candidates = detector.find_serendipity_candidates(embeddings, top_k=None)
        
        # Normalize scores
        detector.normalize_scores()
        
        # Save results
        output_path = detector.save_results()
        
        print("\n" + "=" * 90)
        print("Official implementation serendipity detection completed successfully!")
        print(f"Found {len(candidates)} candidates using official implementation + clustering")
        print("Enhanced with multiple clustering methods and cross-cluster serendipity scoring")
        print("Ready for comparative pattern mining analysis")
        print("=" * 90)
        
        return output_path
        
    except Exception as e:
        print(f"\nError during execution: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    main()
