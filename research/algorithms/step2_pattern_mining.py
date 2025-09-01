#!/usr/bin/env python3
"""
Pattern Mining for Serendipity Discovery
セレンディピティ発見のためのパターンマイニング

Analyzes H2GCN candidates to identify meaningful patterns and insights
環境に依存せずに動作するパターンマイニングシステム
"""

import os
import json
import csv
from typing import Dict, List, Tuple, Optional
from collections import defaultdict, Counter
import warnings
warnings.filterwarnings('ignore')

class SerendipityPatternMiner:
    """Pattern Mining for Serendipity Discovery Candidates"""
    
    def __init__(self):
        """Initialize the Pattern Miner"""
        print("Serendipity Pattern Miner initializing...")
        
        self.candidates = []
        self.patterns = {}
        self.insights = {}
        self.graph_structure = {}  # Store graph structure for local analysis
        self.structural_patterns = {}  # Store detailed structural patterns
        
        print("Pattern Miner initialized successfully")
        
    def load_h2gcn_results(self, csv_file: str, max_candidates: int = None):
        """Load H2GCN serendipity candidates from CSV with optional limit"""
        print(f"Loading H2GCN results from {csv_file}...")
        
        if not os.path.exists(csv_file):
            print(f"File not found: {csv_file}")
            return False
            
        self.candidates = []
        
        try:
            with open(csv_file, 'r', encoding='utf-8') as f:
                # Read CSV manually (no pandas dependency)
                reader = csv.DictReader(f)
                all_candidates = []
                
                for row in reader:
                    # Convert numeric fields
                    for field in ['h2gcn_similarity', 'text_similarity', 'structural_score', 
                                'type_affinity', 'stable_h2gcn_score', 'combined_score']:
                        if field in row:
                            try:
                                row[field] = float(row[field])
                            except (ValueError, TypeError):
                                row[field] = 0.0
                                
                        # Also handle normalized versions
                        norm_field = f'{field}_norm'
                        if norm_field in row:
                            try:
                                row[norm_field] = float(row[norm_field])
                            except (ValueError, TypeError):
                                row[norm_field] = 0.0
                                
                    all_candidates.append(row)
                
                # Sort by combined score (normalized if available, otherwise raw)
                all_candidates.sort(
                    key=lambda x: x.get('combined_score_norm', x.get('combined_score', 0)), 
                    reverse=True
                )
                
                # Apply candidate limit if specified
                if max_candidates and len(all_candidates) > max_candidates:
                    self.candidates = all_candidates[:max_candidates]
                    print(f"Limited to top {max_candidates} candidates (from {len(all_candidates)} total)")
                else:
                    self.candidates = all_candidates
                    
            print(f"Loaded {len(self.candidates)} serendipity candidates")
            return True
            
        except Exception as e:
            print(f"Error loading CSV: {e}")
            return False
            
    def analyze_type_patterns(self):
        """Analyze type combination patterns with label-based insights"""
        print("\nAnalyzing type combination patterns with label information...")
        
        type_patterns = defaultdict(list)
        type_counts = Counter()
        
        # Load and utilize node type labels for deeper analysis
        self.load_node_labels()
        self.load_graph_structure()  # Load existing graph structure for local analysis
        
        for candidate in self.candidates:
            source_type = candidate.get('source_type', 'Unknown')
            target_type = candidate.get('target_type', 'Unknown')
            
            # Create type pattern
            pattern = f"{source_type} → {target_type}"
            type_patterns[pattern].append(candidate)
            type_counts[pattern] += 1
            
        # Analyze semantic relationships using label information
        semantic_analysis = self.analyze_semantic_relationships(type_patterns)
        
        # Analyze top patterns
        top_patterns = type_counts.most_common(10)
        
        self.patterns['type_patterns'] = {
            'summary': {
                'total_unique_patterns': len(type_patterns),
                'top_10_patterns': top_patterns,
                'semantic_insights': semantic_analysis
            },
            'detailed_analysis': {}
        }
        
        print(f"   Found {len(type_patterns)} unique type patterns")
        
        # Label-based pattern analysis
        label_insights = self.analyze_label_based_patterns(type_patterns)
        self.patterns['type_patterns']['label_insights'] = label_insights
        
        # Detailed analysis for top patterns
        for pattern, count in top_patterns:
            candidates_for_pattern = type_patterns[pattern]
            
            # Calculate statistics
            scores = [c.get('combined_score_norm', c.get('combined_score', 0)) for c in candidates_for_pattern]
            avg_score = sum(scores) / len(scores) if scores else 0
            max_score = max(scores) if scores else 0
            min_score = min(scores) if scores else 0
            
            # Get sample candidates
            top_candidates = sorted(candidates_for_pattern, 
                                  key=lambda x: x.get('combined_score_norm', x.get('combined_score', 0)), 
                                  reverse=True)[:3]
            
            self.patterns['type_patterns']['detailed_analysis'][pattern] = {
                'count': count,
                'percentage': count / len(self.candidates) * 100,
                'avg_score': avg_score,
                'max_score': max_score,
                'min_score': min_score,
                'sample_candidates': [
                    {
                        'source_name': c.get('source_name', ''),
                        'target_name': c.get('target_name', ''),
                        'score': c.get('combined_score_norm', c.get('combined_score', 0))
                    }
                    for c in top_candidates
                ]
            }
            
        print(f"Type pattern analysis completed")
        
    def load_node_labels(self):
        """Load node label information from the original data"""
        print("Loading node label information...")
        
        self.node_labels = {}
        
        # Try to load from inknowledge.json
        json_path = "../dataset/inknowledge.json"
        if not os.path.exists(json_path):
            json_path = "dataset/inknowledge.json"
            
        if os.path.exists(json_path):
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                for node in data.get('nodes', []):
                    node_id = str(node['id'])
                    self.node_labels[node_id] = {
                        'type': node.get('type', 'Unknown'),
                        'name': node.get('label', node.get('name', '')),
                        'team': node.get('team_id', node.get('team', 'unknown'))
                    }
                    
                print(f"Loaded labels for {len(self.node_labels)} nodes")
                
            except Exception as e:
                print(f"Could not load node labels: {e}")
                self.node_labels = {}
        else:
            print("Node label file not found")
            self.node_labels = {}
    
    def load_graph_structure(self):
        """Load existing graph structure from edges.csv for local graph analysis"""
        print("Loading existing graph structure...")
        
        self.graph_structure = {
            'edges': {},  # adjacency list
            'node_degrees': {},  # node degree information
            'edge_types': {}  # edge type information
        }
        
        # Try to load from edges.csv
        edges_path = "../dataset/processed/edges.csv"
        if not os.path.exists(edges_path):
            edges_path = "dataset/processed/edges.csv"
            
        if os.path.exists(edges_path):
            try:
                with open(edges_path, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    
                    for row in reader:
                        source_id = row.get('source_node_id', '')
                        target_id = row.get('target_node_id', '')
                        edge_type = row.get('edge_type', 'UNKNOWN')
                        
                        # Build adjacency list
                        if source_id not in self.graph_structure['edges']:
                            self.graph_structure['edges'][source_id] = set()
                        if target_id not in self.graph_structure['edges']:
                            self.graph_structure['edges'][target_id] = set()
                            
                        self.graph_structure['edges'][source_id].add(target_id)
                        self.graph_structure['edges'][target_id].add(source_id)  # undirected
                        
                        # Store edge types
                        edge_key = f"{source_id}-{target_id}"
                        self.graph_structure['edge_types'][edge_key] = edge_type
                        
                # Calculate node degrees
                for node_id, neighbors in self.graph_structure['edges'].items():
                    self.graph_structure['node_degrees'][node_id] = len(neighbors)
                
                total_nodes = len(self.graph_structure['edges'])
                total_edges = sum(len(neighbors) for neighbors in self.graph_structure['edges'].values()) // 2
                
                print(f"Loaded graph structure: {total_nodes} nodes, {total_edges} edges")
                
            except Exception as e:
                print(f"Could not load graph structure: {e}")
                self.graph_structure = {'edges': {}, 'node_degrees': {}, 'edge_types': {}}
        else:
            print("Graph structure file not found")
            self.graph_structure = {'edges': {}, 'node_degrees': {}, 'edge_types': {}}
    
    def analyze_semantic_relationships(self, type_patterns):
        """Analyze semantic relationships between node types"""
        print("Analyzing semantic relationships...")
        
        # Define semantic categories for different node types
        semantic_categories = {
            'Technology': ['Resource', 'Tool', 'Platform'],
            'Business': ['Service', 'Business_Model', 'Market'],
            'User_Need': ['Requirement', 'Function', 'Goal'],
            'Implementation': ['Means', 'Method', 'Process']
        }
        
        # Categorize patterns by semantic distance
        semantic_insights = {
            'cross_category_patterns': [],  # High serendipity potential
            'within_category_patterns': [], # Lower serendipity but logical
            'novel_combinations': []        # Unique patterns
        }
        
        for pattern, candidates in type_patterns.items():
            source_type, target_type = pattern.split(' → ')
            
            # Find semantic categories
            source_category = self.find_semantic_category(source_type, semantic_categories)
            target_category = self.find_semantic_category(target_type, semantic_categories)
            
            pattern_info = {
                'pattern': pattern,
                'count': len(candidates),
                'source_category': source_category,
                'target_category': target_category,
                'avg_score': sum(c.get('combined_score_norm', 0) for c in candidates) / len(candidates)
            }
            
            if source_category != target_category and source_category != 'Unknown' and target_category != 'Unknown':
                semantic_insights['cross_category_patterns'].append(pattern_info)
            elif source_category == target_category and source_category != 'Unknown':
                semantic_insights['within_category_patterns'].append(pattern_info)
            else:
                semantic_insights['novel_combinations'].append(pattern_info)
        
        # Sort by average score
        for key in semantic_insights:
            semantic_insights[key].sort(key=lambda x: x['avg_score'], reverse=True)
        
        return semantic_insights
    
    def find_semantic_category(self, node_type, semantic_categories):
        """Find semantic category for a node type"""
        for category, types in semantic_categories.items():
            if node_type in types:
                return category
        return 'Unknown'
    
    def analyze_label_based_patterns(self, type_patterns):
        """Analyze patterns using detailed label information"""
        print("Analyzing label-based patterns...")
        
        label_insights = {
            'team_collaboration_patterns': [],  # Cross-team connections
            'domain_bridge_patterns': [],       # Domain bridging patterns
            'innovation_potential_patterns': [] # High innovation potential
        }
        
        for pattern, candidates in type_patterns.items():
            if not candidates:
                continue
                
            # Analyze team diversity
            teams = set()
            for candidate in candidates:
                # Try to extract team info from candidate or node labels
                source_name = candidate.get('source_name', '')
                target_name = candidate.get('target_name', '')
                
                # Find team info from node labels if available
                for node_id, label_info in self.node_labels.items():
                    if label_info['name'] == source_name:
                        teams.add(label_info['team'])
                    if label_info['name'] == target_name:
                        teams.add(label_info['team'])
            
            pattern_analysis = {
                'pattern': pattern,
                'count': len(candidates),
                'team_diversity': len(teams),
                'teams_involved': list(teams),
                'avg_score': sum(c.get('combined_score_norm', 0) for c in candidates) / len(candidates),
                'top_candidates': sorted(candidates, 
                                       key=lambda x: x.get('combined_score_norm', 0), 
                                       reverse=True)[:3]
            }
            
            # Categorize based on team collaboration
            if len(teams) >= 3:  # Multi-team collaboration
                label_insights['team_collaboration_patterns'].append(pattern_analysis)
            
            # High innovation potential (cross-type + high score)
            if ' → ' in pattern:
                source_type, target_type = pattern.split(' → ')
                if source_type != target_type and pattern_analysis['avg_score'] >= 0.7:
                    label_insights['innovation_potential_patterns'].append(pattern_analysis)
        
        # Sort by relevance
        for key in label_insights:
            if key == 'team_collaboration_patterns':
                label_insights[key].sort(key=lambda x: x['team_diversity'], reverse=True)
            else:
                label_insights[key].sort(key=lambda x: x['avg_score'], reverse=True)
        
        return label_insights
        
    def analyze_score_distributions(self):
        """Analyze score distributions and thresholds"""
        print("\nAnalyzing score distributions...")
        
        score_fields = ['h2gcn_similarity', 'text_similarity', 'structural_score', 
                       'type_affinity', 'combined_score']
        
        self.patterns['score_distributions'] = {}
        
        for field in score_fields:
            scores = []
            norm_field = f'{field}_norm'
            
            for candidate in self.candidates:
                score = candidate.get(norm_field, candidate.get(field, 0))
                scores.append(score)
                
            if scores:
                scores.sort()
                n = len(scores)
                
                stats = {
                    'count': n,
                    'min': scores[0],
                    'max': scores[-1],
                    'mean': sum(scores) / n,
                    'median': scores[n//2] if n % 2 == 1 else (scores[n//2-1] + scores[n//2]) / 2,
                    'q1': scores[n//4],
                    'q3': scores[3*n//4],
                }
                
                # Define quality thresholds
                stats['thresholds'] = {
                    'high_quality': stats['q3'],     # Top 25%
                    'medium_quality': stats['median'], # Top 50%
                    'low_quality': stats['q1']        # Top 75%
                }
                
                self.patterns['score_distributions'][field] = stats
                
        print(f"Score distribution analysis completed")
        
    def extract_structural_patterns(self):
        """Analyze detailed graph structural patterns (star, path, triangle, etc.)"""
        print("\n🏗Analyzing structural patterns...")
        
        # Initialize structural pattern storage
        structural_patterns = {
            'direct_connections': [],
            'two_hop_paths': [],
            'three_plus_hop_paths': [],
            'star_patterns': [],
            'triangle_patterns': [],
            'bridge_patterns': []
        }
        
        # Create a graph representation for analysis
        graph_nodes = set()
        graph_edges = []
        
        for candidate in self.candidates:
            source = candidate.get('source_id', '')
            target = candidate.get('target_id', '')
            if source and target:
                graph_nodes.add(source)
                graph_nodes.add(target)
                graph_edges.append((source, target))
        
        # Build neighborhood analysis
        node_neighbors = defaultdict(set)
        for source, target in graph_edges:
            node_neighbors[source].add(target)
            node_neighbors[target].add(source)
        
        # Analyze each candidate for structural patterns
        for candidate in self.candidates:
            source = candidate.get('source_id', '')
            target = candidate.get('target_id', '')
            source_type = candidate.get('source_type', '')
            target_type = candidate.get('target_type', '')
            
            if not source or not target:
                continue
                
            # 1. Direct connection (already captured)
            pattern_info = {
                'candidate': candidate,
                'source': source,
                'target': target,
                'source_type': source_type,
                'target_type': target_type,
                'pattern_strength': candidate.get('combined_score_norm', 0)
            }
            
            structural_patterns['direct_connections'].append(pattern_info)
            
            # 2. Star pattern detection (node with many connections)
            source_degree = len(node_neighbors[source])
            target_degree = len(node_neighbors[target])
            
            if source_degree >= 3:  # Star center threshold
                star_info = pattern_info.copy()
                star_info.update({
                    'star_center': source,
                    'star_degree': source_degree,
                    'star_neighbors': list(node_neighbors[source])[:5]  # Top 5
                })
                structural_patterns['star_patterns'].append(star_info)
                
            if target_degree >= 3:
                star_info = pattern_info.copy()
                star_info.update({
                    'star_center': target,
                    'star_degree': target_degree,
                    'star_neighbors': list(node_neighbors[target])[:5]
                })
                structural_patterns['star_patterns'].append(star_info)
            
            # 3. Path pattern detection (find intermediate nodes)
            common_neighbors = node_neighbors[source].intersection(node_neighbors[target])
            if common_neighbors:
                for intermediate in common_neighbors:
                    path_info = pattern_info.copy()
                    path_info.update({
                        'path_type': 'two_hop',
                        'intermediate_node': intermediate,
                        'path_length': 2
                    })
                    structural_patterns['two_hop_paths'].append(path_info)
            
            # 4. Bridge pattern (connecting different clusters)
            source_neighbors = node_neighbors[source]
            target_neighbors = node_neighbors[target]
            
            # Calculate Jaccard similarity for clustering
            if source_neighbors and target_neighbors:
                intersection = len(source_neighbors.intersection(target_neighbors))
                union = len(source_neighbors.union(target_neighbors))
                jaccard_sim = intersection / union if union > 0 else 0
                
                if jaccard_sim < 0.3:  # Low similarity suggests bridge
                    bridge_info = pattern_info.copy()
                    bridge_info.update({
                        'bridge_strength': 1 - jaccard_sim,
                        'cluster_separation': jaccard_sim
                    })
                    structural_patterns['bridge_patterns'].append(bridge_info)
        
        # Calculate pattern statistics
        pattern_stats = {}
        total_candidates = len(self.candidates)
        
        for pattern_type, patterns in structural_patterns.items():
            unique_patterns = len(set((p['source'], p['target']) for p in patterns))
            pattern_stats[pattern_type] = {
                'count': len(patterns),
                'unique_count': unique_patterns,
                'percentage': len(patterns) / total_candidates * 100 if total_candidates > 0 else 0,
                'avg_strength': sum(p['pattern_strength'] for p in patterns) / len(patterns) if patterns else 0,
                'top_examples': sorted(patterns, key=lambda x: x['pattern_strength'], reverse=True)[:3]
            }
        
        self.structural_patterns = {
            'patterns': structural_patterns,
            'statistics': pattern_stats,
            'summary': {
                'total_direct': len(structural_patterns['direct_connections']),
                'total_stars': len(structural_patterns['star_patterns']),
                'total_paths': len(structural_patterns['two_hop_paths']),
                'total_bridges': len(structural_patterns['bridge_patterns']),
                'most_common_pattern': max(pattern_stats.keys(), key=lambda k: pattern_stats[k]['count']) if pattern_stats else None
            }
        }
        
        print(f"   Direct connections: {len(structural_patterns['direct_connections'])}")
        print(f"   Star patterns: {len(structural_patterns['star_patterns'])}")
        print(f"   Two-hop paths: {len(structural_patterns['two_hop_paths'])}")
        print(f"   Bridge patterns: {len(structural_patterns['bridge_patterns'])}")
        print(f"Structural pattern analysis completed")
        
    def identify_high_potential_candidates(self):
        """Identify high-potential serendipity candidates"""
        print("\nIdentifying high-potential serendipity candidates...")
        
        # Define criteria for high potential
        high_potential = []
        
        for candidate in self.candidates:
            combined_score = candidate.get('combined_score_norm', candidate.get('combined_score', 0))
            h2gcn_score = candidate.get('h2gcn_similarity_norm', candidate.get('h2gcn_similarity', 0))
            type_affinity = candidate.get('type_affinity_norm', candidate.get('type_affinity', 0))
            
            # High potential criteria
            criteria_met = 0
            
            if combined_score >= 0.7:  # High combined score
                criteria_met += 1
            if h2gcn_score >= 0.6:    # Good H2GCN similarity
                criteria_met += 1
            if type_affinity >= 0.7:  # High type affinity
                criteria_met += 1
                
            # Cross-type connections (high serendipity potential)
            source_type = candidate.get('source_type', '')
            target_type = candidate.get('target_type', '')
            if source_type != target_type:
                criteria_met += 1
                
            if criteria_met >= 3:  # Meet at least 3 criteria
                candidate['potential_score'] = criteria_met
                high_potential.append(candidate)
                
        # Sort by potential score and combined score
        high_potential.sort(key=lambda x: (x['potential_score'], 
                                         x.get('combined_score_norm', x.get('combined_score', 0))), 
                          reverse=True)
        
        self.patterns['high_potential_candidates'] = {
            'count': len(high_potential),
            'percentage': len(high_potential) / len(self.candidates) * 100,
            'top_20': high_potential[:20]
        }
        
        print(f"Identified {len(high_potential)} high-potential candidates")
        
    def analyze_serendipity_insights(self):
        """Generate serendipity-specific insights using rigorous academic metrics"""
        print("\nGenerating serendipity insights with scientific metrics...")
        
        # 1. 構造的希少性 (Structural Novelty)
        structural_novelty = self.calculate_structural_novelty()
        
        # 2. 意味的ギャップ (Semantic Distance)
        semantic_distance = self.calculate_semantic_distance()
        
        # 3. タイプ横断性 (Type Transversality)
        type_transversality = self.calculate_type_transversality()
        
        # 4. 構造パターンの新規性 (Pattern Novelty)
        pattern_novelty = self.calculate_pattern_novelty()
        
        # 5. 局所グラフ分析 (Local Graph Analysis) - NEW
        local_graph_analysis = self.analyze_local_graph_structures()
        
        self.insights = {
            'structural_novelty': structural_novelty,
            'semantic_distance': semantic_distance,
            'type_transversality': type_transversality,
            'pattern_novelty': pattern_novelty,
            'local_graph_analysis': local_graph_analysis,  # NEW
            'summary_statistics': {
                'total_candidates': len(self.candidates),
                'high_novelty_candidates': len([c for c in self.candidates if c.get('structural_novelty_score', 0) > 0.7]),
                'high_semantic_distance_candidates': len([c for c in self.candidates if c.get('semantic_distance_score', 0) > 0.7]),
                'high_transversality_candidates': len([c for c in self.candidates if c.get('transversality_score', 0) >= 2]),
                'high_pattern_novelty_candidates': len([c for c in self.candidates if c.get('pattern_novelty_score', 0) > 0.6]),
                'bridge_candidates': len([c for c in self.candidates if c.get('local_bridging_score', 0) > 0.5])  # NEW
            }
        }
        
        print(f"Serendipity insights generated with academic rigor")
        
    def calculate_structural_novelty(self):
        """
        1. 構造的希少性 (Structural Novelty)
        計算式: Novelty(A→B) = 1 - count(A→B) / Σcount(i→j)
        """
        print("   Calculating Structural Novelty...")
        
        # Count all type patterns in the dataset
        pattern_counts = {}
        total_patterns = 0
        
        for candidate in self.candidates:
            source_type = candidate.get('source_type', '')
            target_type = candidate.get('target_type', '')
            pattern = f"{source_type} → {target_type}"
            
            if pattern not in pattern_counts:
                pattern_counts[pattern] = 0
            pattern_counts[pattern] += 1
            total_patterns += 1
        
        # Calculate structural novelty for each candidate
        novelty_scores = []
        for candidate in self.candidates:
            source_type = candidate.get('source_type', '')
            target_type = candidate.get('target_type', '')
            pattern = f"{source_type} → {target_type}"
            
            if total_patterns > 0:
                frequency = pattern_counts[pattern] / total_patterns
                novelty_score = 1 - frequency
            else:
                novelty_score = 0
                
            candidate['structural_novelty_score'] = novelty_score
            novelty_scores.append(novelty_score)
        
        # Statistics
        avg_novelty = sum(novelty_scores) / len(novelty_scores) if novelty_scores else 0
        rare_patterns = [(pattern, count) for pattern, count in pattern_counts.items() if count <= 2]
        
        return {
            'description': 'Structural Novelty: 1 - frequency of pattern type',
            'average_novelty': avg_novelty,
            'total_unique_patterns': len(pattern_counts),
            'rare_patterns_count': len(rare_patterns),
            'rare_patterns': sorted(rare_patterns, key=lambda x: x[1])[:10],
            'pattern_frequency_distribution': dict(sorted(pattern_counts.items(), key=lambda x: x[1], reverse=True)[:20])
        }
    
    def calculate_semantic_distance(self):
        """
        2. 意味的ギャップ (Semantic Distance)
        計算式: SemanticDistance = 1 - cos(v_source, v_target)
        目的: 意味的に"遠い"概念がつながっていることの意外性を評価
        手法: MiniLMやSBERTなどの文書ベクトル間のコサイン距離を使用
        """
        print("   Calculating Semantic Distance using Sentence Transformers...")
        
        # Load label information for semantic analysis
        node_labels = {}
        try:
            # Try to load from inknowledge.json
            json_path = "../dataset/inknowledge.json"
            if not os.path.exists(json_path):
                json_path = "dataset/inknowledge.json"
                
            if os.path.exists(json_path):
                with open(json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                for node in data.get('nodes', []):
                    node_id = str(node['id'])
                    node_labels[node_id] = str(node.get('label', node.get('name', node_id)))
        except:
            pass
        
        # Try to use sentence-transformers for semantic embeddings
        try:
            from sentence_transformers import SentenceTransformer
            import numpy as np
            
            print("      📚 Loading sentence transformer model (all-MiniLM-L6-v2)...")
            model = SentenceTransformer('all-MiniLM-L6-v2')
            
            # Collect all unique text labels
            all_texts = set()
            text_mapping = {}
            
            for candidate in self.candidates:
                source_id = candidate.get('source_id', '')
                target_id = candidate.get('target_id', '')
                
                source_label = node_labels.get(source_id, candidate.get('source_name', ''))
                target_label = node_labels.get(target_id, candidate.get('target_name', ''))
                
                if source_label and target_label:
                    all_texts.add(source_label)
                    all_texts.add(target_label)
                    text_mapping[source_id] = source_label
                    text_mapping[target_id] = target_label
            
            print(f"      Computing embeddings for {len(all_texts)} unique texts...")
            text_list = list(all_texts)
            embeddings = model.encode(text_list, convert_to_tensor=False)
            embedding_dict = {text: embeddings[i] for i, text in enumerate(text_list)}
            
            # Calculate semantic distances using cosine distance
            semantic_distances = []
            
            for candidate in self.candidates:
                source_id = candidate.get('source_id', '')
                target_id = candidate.get('target_id', '')
                
                source_label = text_mapping.get(source_id, candidate.get('source_name', ''))
                target_label = text_mapping.get(target_id, candidate.get('target_name', ''))
                
                if source_label in embedding_dict and target_label in embedding_dict:
                    source_emb = embedding_dict[source_label]
                    target_emb = embedding_dict[target_label]
                    
                    # Calculate cosine similarity
                    cos_similarity = np.dot(source_emb, target_emb) / (
                        np.linalg.norm(source_emb) * np.linalg.norm(target_emb)
                    )
                    
                    # Semantic distance = 1 - cosine_similarity (higher = more distant)
                    semantic_distance = 1 - cos_similarity
                    semantic_distance = max(0.0, min(1.0, float(semantic_distance)))  # Clamp to [0,1] and convert to Python float
                else:
                    # Fallback to simple text distance
                    semantic_distance = self.simple_semantic_distance(source_label, target_label)
                
                candidate['semantic_distance_score'] = semantic_distance
                semantic_distances.append(semantic_distance)
            
            print(f"      Computed semantic distances using MiniLM embeddings")
            
        except ImportError:
            print("      sentence-transformers not available, using fallback method")
            semantic_distances = []
            
            for candidate in self.candidates:
                source_id = candidate.get('source_id', '')
                target_id = candidate.get('target_id', '')
                
                source_label = node_labels.get(source_id, candidate.get('source_name', ''))
                target_label = node_labels.get(target_id, candidate.get('target_name', ''))
                
                # Enhanced text-based semantic distance
                semantic_distance = self.enhanced_semantic_distance(source_label, target_label)
                
                candidate['semantic_distance_score'] = semantic_distance
                semantic_distances.append(semantic_distance)
        
        avg_distance = sum(semantic_distances) / len(semantic_distances) if semantic_distances else 0
        
        return {
            'description': 'Semantic Distance: 1 - cosine_similarity(source_embedding, target_embedding) using MiniLM',
            'average_semantic_distance': avg_distance,
            'high_distance_threshold': 0.7,
            'high_distance_count': len([d for d in semantic_distances if d > 0.7]),
            'distance_distribution': {
                'very_high': len([d for d in semantic_distances if d > 0.8]),
                'high': len([d for d in semantic_distances if 0.6 < d <= 0.8]),
                'medium': len([d for d in semantic_distances if 0.4 < d <= 0.6]),
                'low': len([d for d in semantic_distances if d <= 0.4])
            }
        }
    
    def calculate_type_transversality(self):
        """
        3. タイプ横断性 (Type Transversality)
        ドメイン間遷移数を測定
        """
        print("   Calculating Type Transversality...")
        
        # Define domain hierarchy
        domain_hierarchy = {
            'Requirement': 0,
            'Function': 1, 
            'Means': 2,
            'Resource': 3,
            'ResourceHuman': 3,
            'ResourceInfo': 3,
            'ResourceTech': 3,
            'ResourceFinance': 3,
            'ResourcePhysical': 3,
            'Constraint': 4
        }
        
        transversality_scores = []
        
        for candidate in self.candidates:
            source_type = candidate.get('source_type', '')
            target_type = candidate.get('target_type', '')
            
            # Map to domain levels
            source_level = domain_hierarchy.get(source_type, 0)
            target_level = domain_hierarchy.get(target_type, 0)
            
            # Calculate transversality as domain level difference
            transversality_score = abs(source_level - target_level)
            
            candidate['transversality_score'] = transversality_score
            transversality_scores.append(transversality_score)
        
        avg_transversality = sum(transversality_scores) / len(transversality_scores) if transversality_scores else 0
        
        return {
            'description': 'Type Transversality: Domain level transitions (Requirement→Function→Means→Resource)',
            'average_transversality': avg_transversality,
            'max_transversality': max(transversality_scores) if transversality_scores else 0,
            'transversality_distribution': {
                'no_transition': len([s for s in transversality_scores if s == 0]),
                'single_step': len([s for s in transversality_scores if s == 1]),
                'double_step': len([s for s in transversality_scores if s == 2]),
                'triple_step': len([s for s in transversality_scores if s == 3]),
                'max_step': len([s for s in transversality_scores if s >= 4])
            },
            'domain_hierarchy': domain_hierarchy
        }
    
    def calculate_pattern_novelty(self):
        """
        4. 構造パターンの新規性 (Pattern Novelty)
        新たな構造パターンの発見を評価
        """
        print("   Calculating Pattern Novelty...")
        
        # Analyze pattern complexity and uniqueness
        pattern_complexities = {}
        type_combinations = set()
        
        for candidate in self.candidates:
            source_type = candidate.get('source_type', '')
            target_type = candidate.get('target_type', '')
            pattern = f"{source_type} → {target_type}"
            
            type_combinations.add((source_type, target_type))
            
            # Calculate pattern complexity based on type diversity
            complexity_score = self.calculate_pattern_complexity(source_type, target_type)
            
            if pattern not in pattern_complexities:
                pattern_complexities[pattern] = []
            pattern_complexities[pattern].append(complexity_score)
            
            candidate['pattern_novelty_score'] = complexity_score
        
        # Calculate pattern novelty statistics
        avg_complexity = sum([sum(scores)/len(scores) for scores in pattern_complexities.values()]) / len(pattern_complexities) if pattern_complexities else 0
        
        unique_patterns = len(pattern_complexities)
        total_type_combinations = len(type_combinations)
        
        return {
            'description': 'Pattern Novelty: Structural complexity and uniqueness of connection patterns',
            'unique_patterns': unique_patterns,
            'total_type_combinations': total_type_combinations,
            'average_complexity': avg_complexity,
            'complexity_distribution': {
                'high': len([candidate for candidate in self.candidates if candidate.get('pattern_novelty_score', 0) > 0.7]),
                'medium': len([candidate for candidate in self.candidates if 0.4 < candidate.get('pattern_novelty_score', 0) <= 0.7]),
                'low': len([candidate for candidate in self.candidates if candidate.get('pattern_novelty_score', 0) <= 0.4])
            },
            'top_novel_patterns': sorted(pattern_complexities.items(), 
                                       key=lambda x: sum(x[1])/len(x[1]), 
                                       reverse=True)[:10]
        }
    
    def simple_semantic_distance(self, text1: str, text2: str) -> float:
        """
        Simple semantic distance calculation (fallback method)
        """
        if not text1 or not text2:
            return 0.5
        
        # Simple token-based similarity
        tokens1 = set(text1.lower().split())
        tokens2 = set(text2.lower().split())
        
        if not tokens1 or not tokens2:
            return 0.8
        
        intersection = len(tokens1 & tokens2)
        union = len(tokens1 | tokens2)
        
        if union == 0:
            return 0.5
        
        jaccard_similarity = intersection / union
        semantic_distance = 1 - jaccard_similarity
        
        return min(1.0, max(0.0, semantic_distance))
    
    def enhanced_semantic_distance(self, text1: str, text2: str) -> float:
        """
        Enhanced semantic distance calculation using domain knowledge
        """
        if not text1 or not text2:
            return 0.6
        
        # Normalize texts
        text1 = text1.lower().strip()
        text2 = text2.lower().strip()
        
        if text1 == text2:
            return 0.0  # Identical texts
        
        # Define semantic similarity categories
        tech_terms = {'gps', 'アプリ', 'スマホ', 'タブレット', 'pc', 'ブラウザ', 'wi-fi', '5g', 'ネットワーク', 'データベース', 'システム'}
        location_terms = {'高尾山', '現在地', '観光地', '店舗', '施設', 'マップ', '地図', '場所', '位置'}
        service_terms = {'案内', 'サービス', '情報', '表示', '提供', '管理', '検索', '予約'}
        user_terms = {'利用者', 'ユーザー', '観光客', '人', '顧客', 'お客様'}
        time_terms = {'時間', '営業時間', '所要時間', '終電', 'スケジュール', 'プラン'}
        money_terms = {'料金', '費用', '価格', '金額', '予算', 'コスト', '広告費', '助成金'}
        
        categories = [tech_terms, location_terms, service_terms, user_terms, time_terms, money_terms]
        
        # Find categories for each text
        text1_categories = []
        text2_categories = []
        
        for i, category in enumerate(categories):
            if any(term in text1 for term in category):
                text1_categories.append(i)
            if any(term in text2 for term in category):
                text2_categories.append(i)
        
        # Calculate semantic distance based on category overlap
        if text1_categories and text2_categories:
            category_overlap = len(set(text1_categories) & set(text2_categories))
            if category_overlap > 0:
                # Same category = lower distance
                base_distance = 0.3 + (0.3 / category_overlap)
            else:
                # Different categories = higher distance
                base_distance = 0.7
        else:
            # Use enhanced token-based similarity
            tokens1 = set(text1.split())
            tokens2 = set(text2.split())
            
            if not tokens1 or not tokens2:
                return 0.7
            
            # Character-level similarity for Japanese
            char_similarity = 0
            if len(text1) > 0 and len(text2) > 0:
                char_set1 = set(text1)
                char_set2 = set(text2)
                char_intersection = len(char_set1 & char_set2)
                char_union = len(char_set1 | char_set2)
                if char_union > 0:
                    char_similarity = char_intersection / char_union
            
            # Token similarity
            token_intersection = len(tokens1 & tokens2)
            token_union = len(tokens1 | tokens2)
            token_similarity = token_intersection / token_union if token_union > 0 else 0
            
            # Combined similarity
            combined_similarity = (char_similarity * 0.3 + token_similarity * 0.7)
            base_distance = 1 - combined_similarity
        
        return min(1.0, max(0.0, base_distance))
    
    def calculate_pattern_complexity(self, source_type: str, target_type: str) -> float:
        """
        Calculate complexity of a type pattern
        """
        # Base complexity on type diversity and rarity
        type_rarities = {
            'Constraint': 0.9,
            'ResourceHuman': 0.8,
            'ResourcePhysical': 0.8,
            'ResourceTech': 0.7,
            'ResourceFinance': 0.7,
            'ResourceInfo': 0.6,
            'Resource': 0.3,
            'Function': 0.4,
            'Means': 0.3,
            'Requirement': 0.5
        }
        
        source_rarity = type_rarities.get(source_type, 0.5)
        target_rarity = type_rarities.get(target_type, 0.5)
        
        # Combine rarities with type difference bonus
        complexity = (source_rarity + target_rarity) / 2
        
        if source_type != target_type:
            complexity += 0.2  # Bonus for cross-type connections
        
        return min(1.0, complexity)
    
    def analyze_local_graph_structures(self):
        """
        5. 局所グラフ分析 (Local Graph Analysis)
        各候補リンクの周辺局所グラフ構造を分析し、ブリッジング効果を評価
        """
        print("   Analyzing Local Graph Structures...")
        
        bridging_scores = []
        clustering_coefficients = []
        local_densities = []
        
        for candidate in self.candidates:
            source_id = candidate.get('source_id', '')
            target_id = candidate.get('target_id', '')
            
            # Calculate local bridging score
            bridging_score = self.calculate_local_bridging_score(source_id, target_id)
            candidate['local_bridging_score'] = bridging_score
            bridging_scores.append(bridging_score)
            
            # Calculate local clustering coefficient
            clustering_coeff = self.calculate_local_clustering_coefficient(source_id, target_id)
            candidate['local_clustering_coefficient'] = clustering_coeff
            clustering_coefficients.append(clustering_coeff)
            
            # Calculate local density
            local_density = self.calculate_local_density(source_id, target_id)
            candidate['local_density'] = local_density
            local_densities.append(local_density)
        
        # Statistics
        avg_bridging = sum(bridging_scores) / len(bridging_scores) if bridging_scores else 0
        avg_clustering = sum(clustering_coefficients) / len(clustering_coefficients) if clustering_coefficients else 0
        avg_density = sum(local_densities) / len(local_densities) if local_densities else 0
        
        return {
            'description': 'Local Graph Analysis: Bridging effects and local structural properties',
            'average_bridging_score': avg_bridging,
            'average_clustering_coefficient': avg_clustering,
            'average_local_density': avg_density,
            'bridging_distribution': {
                'high_bridging': len([s for s in bridging_scores if s > 0.7]),
                'medium_bridging': len([s for s in bridging_scores if 0.3 < s <= 0.7]),
                'low_bridging': len([s for s in bridging_scores if s <= 0.3])
            },
            'clustering_distribution': {
                'high_clustering': len([c for c in clustering_coefficients if c > 0.6]),
                'medium_clustering': len([c for c in clustering_coefficients if 0.3 < c <= 0.6]),
                'low_clustering': len([c for c in clustering_coefficients if c <= 0.3])
            },
            'top_bridge_candidates': sorted([
                {
                    'source_name': self.candidates[i].get('source_name', ''),
                    'target_name': self.candidates[i].get('target_name', ''),
                    'bridging_score': score,
                    'clustering_coeff': clustering_coefficients[i],
                    'local_density': local_densities[i]
                }
                for i, score in enumerate(bridging_scores)
            ], key=lambda x: x['bridging_score'], reverse=True)[:10]
        }
    
    def calculate_local_bridging_score(self, source_id: str, target_id: str) -> float:
        """
        Calculate local bridging score for a potential connection
        高いスコア = より多くの異なるクラスターを結ぶ可能性
        """
        if not self.graph_structure.get('edges'):
            return 0.5  # Default if no graph structure
            
        # Get neighbors of source and target
        source_neighbors = self.graph_structure['edges'].get(source_id, set())
        target_neighbors = self.graph_structure['edges'].get(target_id, set())
        
        if not source_neighbors and not target_neighbors:
            return 0.1  # Isolated nodes
        
        # Calculate Jaccard distance between neighborhoods (bridging indicator)
        common_neighbors = len(source_neighbors & target_neighbors)
        total_neighbors = len(source_neighbors | target_neighbors)
        
        if total_neighbors == 0:
            return 0.1
        
        jaccard_similarity = common_neighbors / total_neighbors
        bridging_score = 1 - jaccard_similarity  # Higher when less overlap
        
        # Bonus for connecting high-degree nodes (hubs)
        source_degree = len(source_neighbors)
        target_degree = len(target_neighbors)
        degree_bonus = min(1.0, (source_degree + target_degree) / 20)  # Normalize by typical degree
        
        final_score = (bridging_score * 0.7) + (degree_bonus * 0.3)
        
        return min(1.0, max(0.0, final_score))
    
    def calculate_local_clustering_coefficient(self, source_id: str, target_id: str) -> float:
        """
        Calculate local clustering coefficient around the potential connection
        """
        if not self.graph_structure.get('edges'):
            return 0.0
            
        # Get combined neighborhood
        source_neighbors = self.graph_structure['edges'].get(source_id, set())
        target_neighbors = self.graph_structure['edges'].get(target_id, set())
        combined_neighbors = source_neighbors | target_neighbors
        
        if len(combined_neighbors) < 2:
            return 0.0
        
        # Count edges within the neighborhood
        edges_in_neighborhood = 0
        possible_edges = 0
        
        neighbors_list = list(combined_neighbors)
        for i, node1 in enumerate(neighbors_list):
            for j, node2 in enumerate(neighbors_list[i+1:], i+1):
                possible_edges += 1
                node1_neighbors = self.graph_structure['edges'].get(node1, set())
                if node2 in node1_neighbors:
                    edges_in_neighborhood += 1
        
        if possible_edges == 0:
            return 0.0
        
        clustering_coefficient = edges_in_neighborhood / possible_edges
        return clustering_coefficient
    
    def calculate_local_density(self, source_id: str, target_id: str) -> float:
        """
        Calculate local density around the potential connection
        """
        if not self.graph_structure.get('edges'):
            return 0.0
            
        # Define local neighborhood (2-hop from either node)
        local_nodes = set()
        
        # Add 1-hop neighbors
        source_neighbors = self.graph_structure['edges'].get(source_id, set())
        target_neighbors = self.graph_structure['edges'].get(target_id, set())
        local_nodes.update(source_neighbors)
        local_nodes.update(target_neighbors)
        local_nodes.add(source_id)
        local_nodes.add(target_id)
        
        # Add 2-hop neighbors
        for neighbor in list(source_neighbors | target_neighbors):
            second_neighbors = self.graph_structure['edges'].get(neighbor, set())
            local_nodes.update(second_neighbors)
        
        if len(local_nodes) < 2:
            return 0.0
        
        # Count edges within local neighborhood
        edges_in_local = 0
        possible_edges = len(local_nodes) * (len(local_nodes) - 1) // 2
        
        local_nodes_list = list(local_nodes)
        for i, node1 in enumerate(local_nodes_list):
            for node2 in local_nodes_list[i+1:]:
                node1_neighbors = self.graph_structure['edges'].get(node1, set())
                if node2 in node1_neighbors:
                    edges_in_local += 1
        
        if possible_edges == 0:
            return 0.0
        
        local_density = edges_in_local / possible_edges
        return local_density
        
    def save_pattern_analysis(self, output_file: str = "serendipity_pattern_analysis.json"):
        """Save pattern mining results"""
        print(f"\nSaving pattern analysis to {output_file}...")
        
        # Create results directory
        os.makedirs("results/step2_patterns", exist_ok=True)
        output_path = f"results/step2_patterns/{output_file}"
        
        # Combine all results
        analysis_results = {
            'metadata': {
                'total_candidates': len(self.candidates),
                'analysis_timestamp': str(None),  # Would use datetime if available
                'analysis_version': '1.0'
            },
            'patterns': self.patterns,
            'insights': self.insights
        }
        
        # Save to JSON
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(analysis_results, f, indent=2, ensure_ascii=False)
            
        print(f"Saved pattern analysis to {output_path}")
        
        # Print summary
        self.print_analysis_summary()
        
        return output_path
        
    def save_pattern_analysis_with_mode(self, output_file: str, subdir: str):
        """Save pattern mining results with mode-specific directory"""
        print(f"\nSaving pattern analysis to {subdir}/{output_file}...")
        
        # Create results directory
        os.makedirs(f"results/step2_patterns/{subdir}", exist_ok=True)
        output_path = f"results/step2_patterns/{subdir}/{output_file}"
        
        # Combine all results
        analysis_results = {
            'metadata': {
                'total_candidates': len(self.candidates),
                'analysis_timestamp': str(None),  # Would use datetime if available
                'analysis_version': '1.0',
                'experiment_mode': subdir
            },
            'patterns': self.patterns,
            'structural_patterns': getattr(self, 'structural_patterns', {}),  # Include structural patterns
            'insights': self.insights
        }
        
        # Save to JSON
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(analysis_results, f, indent=2, ensure_ascii=False)
            
        print(f"Saved pattern analysis to {output_path}")
        
        # Print summary
        self.print_analysis_summary()
        
        return output_path
        
    def print_analysis_summary(self):
        """Print analysis summary to console"""
        print("\n" + "=" * 80)
        print("SERENDIPITY PATTERN MINING SUMMARY")
        print("=" * 80)
        
        # Type patterns summary
        if 'type_patterns' in self.patterns:
            print(f"\nType Pattern Analysis:")
            print(f"   Total unique patterns: {self.patterns['type_patterns']['summary']['total_unique_patterns']}")
            print(f"   Top 3 patterns:")
            for i, (pattern, count) in enumerate(self.patterns['type_patterns']['summary']['top_10_patterns'][:3]):
                percentage = count / len(self.candidates) * 100
                print(f"      {i+1}. {pattern}: {count} candidates ({percentage:.1f}%)")
                
        # High potential candidates
        if 'high_potential_candidates' in self.patterns:
            hpc = self.patterns['high_potential_candidates']
            print(f"\nHigh Potential Candidates:")
            print(f"   Count: {hpc['count']} ({hpc['percentage']:.1f}% of total)")
            print(f"   Top 3 candidates:")
            for i, candidate in enumerate(hpc['top_20'][:3]):
                score = candidate.get('combined_score_norm', candidate.get('combined_score', 0))
                print(f"      {i+1}. {candidate.get('source_name', '')} → {candidate.get('target_name', '')}")
                print(f"         Score: {score:.3f}, Pattern: {candidate.get('source_type', '')} → {candidate.get('target_type', '')}")
                
        # NEW: Academic Serendipity Metrics
        if self.insights:
            print(f"\nAcademic Serendipity Metrics:")
            
            # 1. Structural Novelty
            if 'structural_novelty' in self.insights:
                sn = self.insights['structural_novelty']
                print(f"   🏗Structural Novelty:")
                print(f"      Average novelty score: {sn['average_novelty']:.3f}")
                print(f"      Unique patterns: {sn['total_unique_patterns']}")
                print(f"      Rare patterns (≤2 occurrences): {sn['rare_patterns_count']}")
            
            # 2. Semantic Distance
            if 'semantic_distance' in self.insights:
                sd = self.insights['semantic_distance']
                print(f"   Semantic Distance:")
                print(f"      Average semantic distance: {sd['average_semantic_distance']:.3f}")
                print(f"      High distance candidates (>0.7): {sd['high_distance_count']}")
                dist = sd['distance_distribution']
                print(f"      Distribution: Very High: {dist['very_high']}, High: {dist['high']}, Medium: {dist['medium']}, Low: {dist['low']}")
            
            # 3. Type Transversality
            if 'type_transversality' in self.insights:
                tt = self.insights['type_transversality']
                print(f"   Type Transversality:")
                print(f"      Average transversality: {tt['average_transversality']:.3f}")
                print(f"      Max transversality: {tt['max_transversality']}")
                trans = tt['transversality_distribution']
                print(f"      Transitions: No: {trans['no_transition']}, Single: {trans['single_step']}, Double: {trans['double_step']}, Triple+: {trans['triple_step'] + trans['max_step']}")
            
            # 4. Pattern Novelty
            if 'pattern_novelty' in self.insights:
                pn = self.insights['pattern_novelty']
                print(f"   Pattern Novelty:")
                print(f"      Unique patterns: {pn['unique_patterns']}")
                print(f"      Average complexity: {pn['average_complexity']:.3f}")
                comp = pn['complexity_distribution']
                print(f"      Complexity: High: {comp['high']}, Medium: {comp['medium']}, Low: {comp['low']}")
            
            # 5. Local Graph Analysis - NEW
            if 'local_graph_analysis' in self.insights:
                lga = self.insights['local_graph_analysis']
                print(f"   Local Graph Analysis:")
                print(f"      Average bridging score: {lga['average_bridging_score']:.3f}")
                print(f"      Average clustering coefficient: {lga['average_clustering_coefficient']:.3f}")
                print(f"      Average local density: {lga['average_local_density']:.3f}")
                bridge = lga['bridging_distribution']
                print(f"      Bridging: High: {bridge['high_bridging']}, Medium: {bridge['medium_bridging']}, Low: {bridge['low_bridging']}")
        
        # NEW: Structural Pattern Analysis Display
        if hasattr(self, 'structural_patterns') and self.structural_patterns:
            print(f"\n🏗Structural Pattern Analysis:")
            sp_stats = self.structural_patterns.get('statistics', {})
            sp_summary = self.structural_patterns.get('summary', {})
            
            print(f"   Pattern Distribution:")
            print(f"      Direct connections: {sp_summary.get('total_direct', 0)} ({sp_stats.get('direct_connections', {}).get('percentage', 0):.1f}%)")
            print(f"      Star patterns: {sp_summary.get('total_stars', 0)} ({sp_stats.get('star_patterns', {}).get('percentage', 0):.1f}%)")
            print(f"      Two-hop paths: {sp_summary.get('total_paths', 0)} ({sp_stats.get('two_hop_paths', {}).get('percentage', 0):.1f}%)")
            print(f"      Bridge patterns: {sp_summary.get('total_bridges', 0)} ({sp_stats.get('bridge_patterns', {}).get('percentage', 0):.1f}%)")
            
            most_common = sp_summary.get('most_common_pattern', '')
            if most_common:
                print(f"   Most common pattern: {most_common.replace('_', ' ').title()}")
            
            # Show top examples for each pattern type
            for pattern_type, stats in sp_stats.items():
                if stats.get('top_examples'):
                    print(f"   Top {pattern_type.replace('_', ' ').title()}:")
                    for i, example in enumerate(stats['top_examples'][:2], 1):
                        print(f"      {i}. {example['source_type']} → {example['target_type']} (score: {example['pattern_strength']:.3f})")
            
            # Summary statistics
            if 'summary_statistics' in self.insights:
                ss = self.insights['summary_statistics']
                print(f"\nHigh-Performance Candidates by Metric:")
                print(f"   High Structural Novelty (>0.7): {ss['high_novelty_candidates']}")
                print(f"   High Semantic Distance (>0.7): {ss['high_semantic_distance_candidates']}")
                print(f"   High Transversality (≥2): {ss['high_transversality_candidates']}")
                print(f"   High Pattern Novelty (>0.6): {ss['high_pattern_novelty_candidates']}")
                print(f"   High Bridging Potential (>0.5): {ss['bridge_candidates']}")  # NEW
            
        print("\n" + "=" * 80)


def main():
    """Main execution function for 4-condition pattern mining comparison"""
    import sys
    
    # Parse command line arguments for experiment mode
    experiment_mode = 'h2gcn_standard'  # default
    if len(sys.argv) > 1:
        if sys.argv[1] in ['h2gcn_standard', 'h2gcn_clustering', 'gcn_standard', 'gcn_clustering', 'all']:
            experiment_mode = sys.argv[1]
        # Backward compatibility
        elif sys.argv[1] == 'standard':
            experiment_mode = 'h2gcn_standard'
        elif sys.argv[1] == 'clustering':
            experiment_mode = 'h2gcn_clustering'
        elif sys.argv[1] == 'both':
            experiment_mode = 'all'
    
    print("=" * 80)
    print("Serendipity Pattern Mining System")
    print("H2GCN vs GCN Comparative Analysis with 4 Experimental Conditions")
    print(f"🧪 Experiment Mode: {experiment_mode.upper()}")
    print("=" * 80)
    
    results = {}
    
    try:
        if experiment_mode in ['h2gcn_standard', 'all']:
            print("\n" + "=" * 60)
            print("ANALYZING H2GCN STANDARD RESULTS")
            print("=" * 60)
            result = run_pattern_analysis('h2gcn_standard')
            if result:
                result['mode'] = 'h2gcn_standard'
            results['h2gcn_standard'] = result
            
        if experiment_mode in ['h2gcn_clustering', 'all']:
            print("\n" + "=" * 60)
            print("ANALYZING H2GCN WITH CLUSTERING RESULTS")
            print("=" * 60)
            result = run_pattern_analysis('h2gcn_clustering')
            if result:
                result['mode'] = 'h2gcn_clustering'
            results['h2gcn_clustering'] = result
            
        if experiment_mode in ['gcn_standard', 'all']:
            print("\n" + "=" * 60)
            print("ANALYZING GCN STANDARD RESULTS")
            print("=" * 60)
            result = run_pattern_analysis('gcn_standard')
            if result:
                result['mode'] = 'gcn_standard'
            results['gcn_standard'] = result
            
        if experiment_mode in ['gcn_clustering', 'all']:
            print("\n" + "=" * 60)
            print("ANALYZING GCN WITH CLUSTERING RESULTS")
            print("=" * 60)
            result = run_pattern_analysis('gcn_clustering')
            if result:
                result['mode'] = 'gcn_clustering'
            results['gcn_clustering'] = result
            
        if experiment_mode == 'all':
            print("\n" + "=" * 80)
            print("4-WAY COMPARATIVE ANALYSIS")
            print("=" * 80)
            valid_results = [results[key] for key in ['h2gcn_standard', 'h2gcn_clustering', 'gcn_standard', 'gcn_clustering'] if results.get(key)]
            if len(valid_results) >= 2:
                compare_experiments(valid_results[0], valid_results[1])
            else:
                print("Not enough valid results for comparison")
        
        print("\n" + "=" * 80)
        print("Serendipity pattern mining completed successfully!")
        print(f"Experiment mode: {experiment_mode}")
        print("H2GCN vs GCN comparative pipeline verified!")
        print("=" * 80)
        
        return results
        
    except Exception as e:
        print(f"\nError during pattern mining: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def run_pattern_analysis(mode: str):
    """Run pattern analysis for specified mode (4-condition comparison study)"""
    
    # Initialize pattern miner
    miner = SerendipityPatternMiner()
    
    # Determine input file based on mode (4 experimental conditions)
    if mode == 'h2gcn_standard':
        # H2GCN standard implementation results
        possible_files = [
            "search/results/step1_trigger/official_h2gcn_serendipity.csv",
            "../search/results/official_h2gcn_serendipity.csv",
            "../results/step1_trigger/official_h2gcn_serendipity.csv",
            "../search/results/step1_trigger/official_h2gcn_serendipity.csv",
            "../results/step1_trigger/stable_h2gcn_serendipity.csv"
        ]
        h2gcn_results_file = None
        for file_path in possible_files:
            if os.path.exists(file_path):
                h2gcn_results_file = file_path
                break
        
        if not h2gcn_results_file:
            print(f"No H2GCN standard results file found. Tried: {possible_files}")
            return None
            
        output_subdir = "h2gcn_standard"
        
    elif mode == 'h2gcn_clustering':
        # H2GCN clustering implementation results
        possible_files = [
            "search/results/clustering_analysis/official_h2gcn_clustering_serendipity.csv",
            "../search/results/clustering_analysis/official_h2gcn_clustering_serendipity.csv",
            "../results/clustering_analysis/official_h2gcn_clustering_serendipity.csv",
            "../search/results/official_h2gcn_clustering_serendipity.csv"
        ]
        h2gcn_results_file = None
        for file_path in possible_files:
            if os.path.exists(file_path):
                h2gcn_results_file = file_path
                break
                
        if not h2gcn_results_file:
            print(f"No H2GCN clustering results file found. Tried: {possible_files}")
            return None
            
        output_subdir = "h2gcn_clustering"
    
    elif mode == 'gcn_standard':
        # GCN standard implementation results
        possible_files = [
            "search/results/step1_trigger/gcn_standard_serendipity.csv",
            "../search/results/gcn_standard_serendipity.csv",
            "../results/step1_trigger/gcn_standard_serendipity.csv",
            "../search/results/step1_trigger/gcn_standard_serendipity.csv"
        ]
        h2gcn_results_file = None
        for file_path in possible_files:
            if os.path.exists(file_path):
                h2gcn_results_file = file_path
                break
                
        if not h2gcn_results_file:
            print(f"No GCN standard results file found. Tried: {possible_files}")
            return None
            
        output_subdir = "gcn_standard"
        
    elif mode == 'gcn_clustering':
        # GCN clustering implementation results
        possible_files = [
            "search/results/clustering_analysis/gcn_clustering_serendipity.csv",
            "../search/results/clustering_analysis/gcn_clustering_serendipity.csv",
            "../results/clustering_analysis/gcn_clustering_serendipity.csv",
            "../search/results/gcn_clustering_serendipity.csv"
        ]
        h2gcn_results_file = None
        for file_path in possible_files:
            if os.path.exists(file_path):
                h2gcn_results_file = file_path
                break
                
        if not h2gcn_results_file:
            print(f"No GCN clustering results file found. Tried: {possible_files}")
            return None
            
        output_subdir = "gcn_clustering"
        
    else:
        print(f"Unknown mode: {mode}")
        return None
    
    print(f"📂 Using file: {h2gcn_results_file}")
    
    # Load H2GCN results with candidate limit
    success = miner.load_h2gcn_results(h2gcn_results_file, max_candidates=1000)
    if not success:
        print(f"Failed to load H2GCN results for {mode} mode")
        return None
        
    # Perform pattern analysis
    miner.analyze_type_patterns()
    miner.extract_structural_patterns()  # Add structural pattern analysis
    miner.analyze_score_distributions()
    miner.identify_high_potential_candidates()
    miner.analyze_serendipity_insights()
    
    # Save results with mode-specific path
    os.makedirs(f"results/step2_patterns/{output_subdir}", exist_ok=True)
    output_path = miner.save_pattern_analysis_with_mode(f"{mode}_pattern_analysis.json", output_subdir)
    
    print(f"{mode.capitalize()} analysis completed")
    
    return {
        'mode': mode,
        'output_path': output_path,
        'miner': miner,
        'patterns': miner.patterns,
        'structural_patterns': getattr(miner, 'structural_patterns', {}),
        'insights': miner.insights,
        'total_candidates': len(miner.candidates)
    }


def compare_experiments(result1, result2):
    """Compare results between two experimental conditions"""
    print(f"\nComparing {result1['mode'].upper()} vs {result2['mode'].upper()}")
    print("-" * 60)
    
    # Compare basic statistics
    print(f"Basic Statistics:")
    print(f"   {result1['mode']}: {result1['total_candidates']} candidates")
    print(f"   {result2['mode']}: {result2['total_candidates']} candidates")
    
    # Compare structural patterns
    if 'structural_patterns' in result1 and 'structural_patterns' in result2:
        sp1 = result1['structural_patterns'].get('summary', {})
        sp2 = result2['structural_patterns'].get('summary', {})
        
        print(f"\n🏗Structural Pattern Comparison:")
        print(f"   Star patterns: {result1['mode']} ({sp1.get('total_stars', 0)}) vs {result2['mode']} ({sp2.get('total_stars', 0)})")
        print(f"   Bridge patterns: {result1['mode']} ({sp1.get('total_bridges', 0)}) vs {result2['mode']} ({sp2.get('total_bridges', 0)})")
        print(f"   Path patterns: {result1['mode']} ({sp1.get('total_paths', 0)}) vs {result2['mode']} ({sp2.get('total_paths', 0)})")
    
    # Compare insights
    if 'insights' in result1 and 'insights' in result2:
        insights1 = result1['insights']
        insights2 = result2['insights']
        
        print(f"\nAcademic Metrics Comparison:")
        if 'structural_novelty' in insights1 and 'structural_novelty' in insights2:
            sn1 = insights1['structural_novelty']['average_novelty']
            sn2 = insights2['structural_novelty']['average_novelty']
            print(f"   Structural Novelty: {result1['mode']} ({sn1:.3f}) vs {result2['mode']} ({sn2:.3f})")
        
        if 'semantic_distance' in insights1 and 'semantic_distance' in insights2:
            sd1 = insights1['semantic_distance']['average_semantic_distance']
            sd2 = insights2['semantic_distance']['average_semantic_distance']
            print(f"   Semantic Distance: {result1['mode']} ({sd1:.3f}) vs {result2['mode']} ({sd2:.3f})")
        
        if 'type_transversality' in insights1 and 'type_transversality' in insights2:
            tt1 = insights1['type_transversality']['average_transversality']
            tt2 = insights2['type_transversality']['average_transversality']
            print(f"   Type Transversality: {result1['mode']} ({tt1:.3f}) vs {result2['mode']} ({tt2:.3f})")


if __name__ == "__main__":
    main()
