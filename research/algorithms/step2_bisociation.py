#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step2: 構造パターンの抽出 (Bisociation) (src/step2_bisociation.py)

目的: トリガー候補に構造的な文脈を与え、解釈可能なパターンへと昇華させる。
"""

import os
import json
import pandas as pd
import yaml
import networkx as nx
from typing import List, Dict, Any, Set
import logging
from collections import defaultdict
import tempfile
import subprocess

# ログ設定
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BisociationExtractor:
    """構造パターン抽出クラス"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """設定ファイルを読み込んで初期化"""
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # 設定値
        self.k_hop = self.config['step2']['k_hop']
        self.min_support_percentage = self.config['step2']['gspan']['min_support_percentage']
        
        # パス設定
        self.nodes_path = self.config['dataset']['nodes_path']
        self.edges_path = self.config['dataset']['edges_path']
        # H2GCNの結果を使用
        self.candidates_path = "results/step1_trigger/official_h2gcn_serendipity.csv"
        self.patterns_output = self.config['results']['step2_patterns_output']
        
        logger.info(f"Bisociation抽出モジュール初期化完了")
        logger.info(f"k-hop: {self.k_hop}")
        logger.info(f"最小支持度: {self.min_support_percentage}%")
    
    def load_data(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """データを読み込み"""
        logger.info("データ読み込み開始...")
        
        nodes_df = pd.read_csv(self.nodes_path)
        edges_df = pd.read_csv(self.edges_path)
        candidates_df = pd.read_csv(self.candidates_path)
        
        logger.info(f"ノード数: {len(nodes_df)}")
        logger.info(f"エッジ数: {len(edges_df)}")
        logger.info(f"候補数: {len(candidates_df)}")
        
        return nodes_df, edges_df, candidates_df
    
    def build_networkx_graph(self, nodes_df: pd.DataFrame, edges_df: pd.DataFrame) -> nx.Graph:
        """NetworkXグラフを構築"""
        logger.info("NetworkXグラフ構築開始...")
        
        G = nx.Graph()
        
        # ノード追加
        for _, node in nodes_df.iterrows():
            G.add_node(node['node_id'], 
                      node_type=node['node_type'],
                      node_text=node['node_text'],
                      description=node.get('description', ''))
        
        # エッジ追加
        for _, edge in edges_df.iterrows():
            G.add_edge(edge['source_node_id'], edge['target_node_id'],
                      edge_type=edge['edge_type'])
        
        logger.info(f"グラフ構築完了: ノード={G.number_of_nodes()}, エッジ={G.number_of_edges()}")
        return G
    
    def extract_local_subgraph(self, graph: nx.Graph, trigger_pair: tuple, 
                              k_hop: int) -> nx.Graph:
        """トリガーペア周辺のk-hop局所グラフを抽出"""
        u, v = trigger_pair
        
        # k-hop近傍ノードを取得
        neighbors_u = set()
        neighbors_v = set()
        
        if u in graph:
            try:
                neighbors_u = set(nx.single_source_shortest_path_length(graph, u, cutoff=k_hop).keys())
            except:
                neighbors_u = {u}
        
        if v in graph:
            try:
                neighbors_v = set(nx.single_source_shortest_path_length(graph, v, cutoff=k_hop).keys())
            except:
                neighbors_v = {v}
        
        # 統合近傍
        all_neighbors = neighbors_u.union(neighbors_v)
        
        # 局所グラフ作成
        subgraph = graph.subgraph(all_neighbors).copy()
        
        # トリガーペアのエッジを追加（仮想的に）
        if u in subgraph.nodes() and v in subgraph.nodes():
            subgraph.add_edge(u, v, edge_type='TRIGGER', is_trigger=True)
        
        return subgraph
    
    def subgraph_to_gspan_format(self, subgraph: nx.Graph, graph_id: int) -> str:
        """局所グラフをgSpan形式に変換"""
        if subgraph.number_of_nodes() == 0:
            return ""
        
        lines = [f"t # {graph_id}"]
        
        # ノードマッピング
        node_mapping = {node: i for i, node in enumerate(subgraph.nodes())}
        
        # ノード出力
        for node, node_id in node_mapping.items():
            node_data = subgraph.nodes[node]
            node_type = node_data.get('node_type', 'Unknown')
            lines.append(f"v {node_id} {node_type}")
        
        # エッジ出力
        for u, v, edge_data in subgraph.edges(data=True):
            u_id = node_mapping[u]
            v_id = node_mapping[v]
            edge_type = edge_data.get('edge_type', 'RELATED')
            if u_id < v_id:  # 重複を避ける
                lines.append(f"e {u_id} {v_id} {edge_type}")
        
        return "\n".join(lines)
    
    def run_gspan_mining(self, gspan_data: str, min_support: int) -> List[Dict[str, Any]]:
        """高次構造パターンマイニングを実行（3ノード以上に限定）"""
        logger.info("高次構造パターンマイニング開始...")
        logger.info(f"最小ノード数: 3 (2ノードペアは除外)")
        
        patterns = []
        
        # グラフデータを解析
        graphs = gspan_data.split("t #")
        graph_data = []
        
        for graph_id, graph_str in enumerate(graphs[1:]):  # 最初は空
            if not graph_str.strip():
                continue
            
            lines = graph_str.strip().split('\n')
            nodes = {}
            edges = []
            
            for line in lines[1:]:  # グラフIDラインをスキップ
                if line.startswith('v '):
                    parts = line.split()
                    node_id, node_type = int(parts[1]), parts[2]
                    nodes[node_id] = node_type
                elif line.startswith('e '):
                    parts = line.split()
                    u, v, edge_type = int(parts[1]), int(parts[2]), parts[3]
                    edges.append((u, v, edge_type))
            
            graph_data.append({
                'graph_id': graph_id,
                'nodes': nodes,
                'edges': edges
            })
        
        total_graphs = len(graph_data)
        
        # 1. トライアングル構造パターン（3ノード）
        triangles = defaultdict(lambda: {'count': 0, 'graph_ids': set(), 'examples': []})
        
        for graph in graph_data:
            nodes, edges = graph['nodes'], graph['edges']
            graph_id = graph['graph_id']
            
            if len(nodes) >= 3 and len(edges) >= 3:
                edge_dict = defaultdict(set)
                for u, v, edge_type in edges:
                    edge_dict[u].add((v, edge_type))
                    edge_dict[v].add((u, edge_type))
                
                # トライアングル検出
                for u in edge_dict:
                    for v_info in edge_dict[u]:
                        v, edge_type_uv = v_info
                        if v > u:  # 重複回避
                            for w_info in edge_dict[v]:
                                w, edge_type_vw = w_info
                                if w > v and any(w_edge[0] == w for w_edge in edge_dict[u]):
                                    # トライアングル発見
                                    triangle_types = tuple(sorted([
                                        nodes.get(u, 'Unknown'), 
                                        nodes.get(v, 'Unknown'), 
                                        nodes.get(w, 'Unknown')
                                    ]))
                                    
                                    triangles[triangle_types]['count'] += 1
                                    triangles[triangle_types]['graph_ids'].add(graph_id)
                                    
                                    # 例として保存（最初の5個まで）
                                    if len(triangles[triangle_types]['examples']) < 5:
                                        triangles[triangle_types]['examples'].append({
                                            'graph_id': graph_id,
                                            'nodes': [u, v, w],
                                            'node_types': [nodes.get(u), nodes.get(v), nodes.get(w)]
                                        })
        
        # 2. パス構造パターン（3ノード直線）
        paths = defaultdict(lambda: {'count': 0, 'graph_ids': set(), 'examples': []})
        
        for graph in graph_data:
            nodes, edges = graph['nodes'], graph['edges']
            graph_id = graph['graph_id']
            
            if len(nodes) >= 3 and len(edges) >= 2:
                edge_dict = defaultdict(list)
                for u, v, edge_type in edges:
                    edge_dict[u].append((v, edge_type))
                    edge_dict[v].append((u, edge_type))
                
                # パス検出（A-B-C構造）
                for middle_node in edge_dict:
                    if len(edge_dict[middle_node]) >= 2:
                        neighbors = edge_dict[middle_node]
                        for i, (node1, edge_type1) in enumerate(neighbors):
                            for j, (node2, edge_type2) in enumerate(neighbors):
                                if i < j and node1 != node2:
                                    # node1-middle_node-node2 のパス
                                    # 直接接続されていないことを確認
                                    direct_connected = any(
                                        neighbor[0] == node2 for neighbor in edge_dict[node1]
                                    )
                                    
                                    if not direct_connected:
                                        path_types = tuple(sorted([
                                            nodes.get(node1, 'Unknown'),
                                            nodes.get(middle_node, 'Unknown'), 
                                            nodes.get(node2, 'Unknown')
                                        ]))
                                        
                                        paths[path_types]['count'] += 1
                                        paths[path_types]['graph_ids'].add(graph_id)
                                        
                                        if len(paths[path_types]['examples']) < 5:
                                            paths[path_types]['examples'].append({
                                                'graph_id': graph_id,
                                                'path': [node1, middle_node, node2],
                                                'node_types': [
                                                    nodes.get(node1), 
                                                    nodes.get(middle_node), 
                                                    nodes.get(node2)
                                                ]
                                            })
        
        # 3. スター構造パターン（中心ノード + 3つ以上の葉）
        stars = defaultdict(lambda: {'count': 0, 'graph_ids': set(), 'examples': []})
        
        for graph in graph_data:
            nodes, edges = graph['nodes'], graph['edges']
            graph_id = graph['graph_id']
            
            if len(nodes) >= 4:  # 中心1 + 葉3以上
                edge_dict = defaultdict(list)
                for u, v, edge_type in edges:
                    edge_dict[u].append(v)
                    edge_dict[v].append(u)
                
                # 度数3以上のノードを中心とするスター
                for center_node in edge_dict:
                    if len(edge_dict[center_node]) >= 3:
                        leaf_nodes = edge_dict[center_node]
                        
                        # 葉ノード間に直接接続がないことを確認
                        is_star = True
                        for i, leaf1 in enumerate(leaf_nodes):
                            for j, leaf2 in enumerate(leaf_nodes):
                                if i < j and leaf2 in edge_dict[leaf1]:
                                    is_star = False
                                    break
                            if not is_star:
                                break
                        
                        if is_star:
                            star_types = tuple(sorted([
                                nodes.get(center_node, 'Unknown')
                            ] + [nodes.get(leaf, 'Unknown') for leaf in leaf_nodes[:3]]))
                            
                            stars[star_types]['count'] += 1
                            stars[star_types]['graph_ids'].add(graph_id)
                            
                            if len(stars[star_types]['examples']) < 5:
                                stars[star_types]['examples'].append({
                                    'graph_id': graph_id,
                                    'center': center_node,
                                    'leaves': leaf_nodes[:3],
                                    'center_type': nodes.get(center_node),
                                    'leaf_types': [nodes.get(leaf) for leaf in leaf_nodes[:3]]
                                })
        
        # 支持度計算と結果生成
        min_support_percentage = min_support
        
        # トライアングルパターン追加
        for pattern_types, data in triangles.items():
            unique_graphs = len(data['graph_ids'])
            support_percentage = (unique_graphs / total_graphs) * 100
            
            if support_percentage >= min_support_percentage:
                patterns.append({
                    'type': 'triangle',
                    'pattern': pattern_types,
                    'support': unique_graphs,
                    'support_percentage': support_percentage,
                    'examples': data['examples']
                })
        
        # パスパターン追加
        for pattern_types, data in paths.items():
            unique_graphs = len(data['graph_ids'])
            support_percentage = (unique_graphs / total_graphs) * 100
            
            if support_percentage >= min_support_percentage:
                patterns.append({
                    'type': 'path',
                    'pattern': pattern_types,
                    'support': unique_graphs,
                    'support_percentage': support_percentage,
                    'examples': data['examples']
                })
        
        # スターパターン追加
        for pattern_types, data in stars.items():
            unique_graphs = len(data['graph_ids'])
            support_percentage = (unique_graphs / total_graphs) * 100
            
            if support_percentage >= min_support_percentage:
                patterns.append({
                    'type': 'star',
                    'pattern': pattern_types,
                    'support': unique_graphs,
                    'support_percentage': support_percentage,
                    'examples': data['examples']
                })
        
        logger.info(f"高次構造パターンマイニング完了:")
        logger.info(f"  - トライアングル: {len([p for p in patterns if p['type'] == 'triangle'])}個")
        logger.info(f"  - パス構造: {len([p for p in patterns if p['type'] == 'path'])}個") 
        logger.info(f"  - スター構造: {len([p for p in patterns if p['type'] == 'star'])}個")
        logger.info(f"  - 総パターン数: {len(patterns)}個")
        
        return patterns
    
    def extract_structural_patterns(self, nodes_df: pd.DataFrame, edges_df: pd.DataFrame, 
                                   candidates_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """構造パターンを抽出"""
        logger.info("構造パターン抽出開始...")
        
        # NetworkXグラフ構築
        graph = self.build_networkx_graph(nodes_df, edges_df)
        
        # 局所グラフ生成
        local_graphs = []
        gspan_parts = []
        
        for idx, candidate in candidates_df.iterrows():
            trigger_pair = (candidate['source_id'], candidate['target_id'])
            
            # k-hop局所グラフ抽出
            local_graph = self.extract_local_subgraph(graph, trigger_pair, self.k_hop)
            
            if local_graph.number_of_nodes() > 1:
                local_graphs.append({
                    'graph_id': idx,
                    'trigger_pair': trigger_pair,
                    'subgraph': local_graph,
                    'candidate_data': candidate
                })
                
                # gSpan形式に変換
                gspan_str = self.subgraph_to_gspan_format(local_graph, idx)
                if gspan_str:
                    gspan_parts.append(gspan_str)
        
        logger.info(f"局所グラフ生成完了: {len(local_graphs)}個")
        
        # gSpanマイニング実行
        if gspan_parts:
            gspan_data = "\n".join(gspan_parts)
            min_support = max(1, int(len(local_graphs) * self.min_support_percentage / 100))
            
            raw_patterns = self.run_gspan_mining(gspan_data, min_support)
            
            # パターンを構造化
            structured_patterns = []
            for i, pattern_data in enumerate(raw_patterns):
                
                # パターンの詳細情報を構築
                pattern_info = {
                    'pattern_id': f"P{i+1:03d}",
                    'pattern_type': pattern_data['type'],
                    'pattern_description': self.describe_pattern(pattern_data),
                    'support_count': pattern_data['support'],
                    'support_percentage': pattern_data['support_percentage'],
                    'source_trigger_count': pattern_data['support'],
                    'pattern_details': pattern_data['pattern'],
                    'structural_complexity': len(pattern_data['pattern'])  # ノード数で複雑度判定
                }
                
                # 代表的なトリガー候補を特定（例情報から）
                related_triggers = []
                if 'examples' in pattern_data:
                    for example in pattern_data['examples'][:5]:  # 最大5個の例
                        # グラフIDから対応するトリガー候補を探す
                        example_graph_id = example['graph_id']
                        if example_graph_id < len(local_graphs):
                            lg = local_graphs[example_graph_id]
                            related_triggers.append({
                                'trigger_pair': lg['trigger_pair'],
                                'h2gcn_similarity': lg['candidate_data'].get('h2gcn_similarity', 0.0),
                                'structural_score': lg['candidate_data'].get('structural_score', 0.0),
                                'integrated_score': lg['candidate_data'].get('integrated_score', 0.0),
                                'source_text': lg['candidate_data'].get('source_text', ''),
                                'target_text': lg['candidate_data'].get('target_text', ''),
                                'pattern_context': example  # パターン内での具体的な構造
                            })
                
                pattern_info['related_triggers'] = related_triggers
                structured_patterns.append(pattern_info)
        
        else:
            structured_patterns = []
        
        logger.info(f"構造パターン抽出完了: {len(structured_patterns)}個")
        return structured_patterns
    
    def describe_pattern(self, pattern_data: Dict[str, Any]) -> str:
        """パターンの説明を生成（高次構造対応）"""
        pattern_type = pattern_data['type']
        types = pattern_data['pattern']
        
        if pattern_type == 'triangle':
            return f"{'-'.join(types)}のトライアングル構造"
        elif pattern_type == 'path':
            return f"{'-'.join(types)}の直線パス構造"
        elif pattern_type == 'star':
            center = types[0]
            leaves = types[1:]
            return f"{center}を中心とした{'-'.join(leaves)}のスター構造"
        else:
            return "未知の高次構造パターン"
    
    def save_patterns(self, patterns: List[Dict[str, Any]]):
        """パターンを保存"""
        logger.info("パターン保存開始...")
        
        # 出力ディレクトリ作成
        os.makedirs(os.path.dirname(self.patterns_output), exist_ok=True)
        
        # JSON形式で保存
        with open(self.patterns_output, 'w', encoding='utf-8') as f:
            json.dump(patterns, f, ensure_ascii=False, indent=2)
        
        logger.info(f"パターン保存完了: {self.patterns_output}")
    
    def run_bisociation_extraction(self):
        """Bisociation抽出の全プロセスを実行"""
        logger.info("Bisociation抽出開始")
        
        # 1. データ読み込み
        nodes_df, edges_df, candidates_df = self.load_data()
        
        # 2. 構造パターン抽出
        patterns = self.extract_structural_patterns(nodes_df, edges_df, candidates_df)
        
        # 3. パターン保存
        self.save_patterns(patterns)
        
        # 4. 統計表示
        self.print_statistics(patterns)
        
        logger.info("Bisociation抽出完了")
    
    def print_statistics(self, patterns: List[Dict[str, Any]]):
        """統計情報を表示"""
        logger.info(f"\n{'='*50}")
        logger.info(f"Bisociation抽出結果統計")
        logger.info(f"{'='*50}")
        
        logger.info(f"総パターン数: {len(patterns)}")
        
        if patterns:
            # パターンタイプ別統計
            type_counts = defaultdict(int)
            complexity_stats = defaultdict(list)
            
            for pattern in patterns:
                ptype = pattern['pattern_type']
                type_counts[ptype] += 1
                complexity_stats[ptype].append(pattern.get('structural_complexity', 0))
            
            logger.info(f"\n高次構造パターン統計:")
            for ptype, count in type_counts.items():
                avg_complexity = np.mean(complexity_stats[ptype]) if complexity_stats[ptype] else 0
                logger.info(f"  {ptype}: {count}個 (平均複雑度: {avg_complexity:.1f}ノード)")
            
            # 支持度統計
            supports = [p['support_percentage'] for p in patterns]
            logger.info(f"\n支持度統計:")
            logger.info(f"  平均: {np.mean(supports):.2f}%")
            logger.info(f"  最大: {max(supports):.2f}%")
            logger.info(f"  最小: {min(supports):.2f}%")
            
            # 上位パターン表示（複雑度と支持度の両方を考慮）
            logger.info(f"\n上位高次構造パターン:")
            sorted_patterns = sorted(patterns, 
                                   key=lambda x: (x.get('structural_complexity', 0), x['support_percentage']), 
                                   reverse=True)
            
            for i, pattern in enumerate(sorted_patterns[:5]):
                related_count = len(pattern.get('related_triggers', []))
                logger.info(f"  {i+1}. {pattern['pattern_description']}")
                logger.info(f"     支持度: {pattern['support_percentage']:.1f}% | "
                          f"複雑度: {pattern.get('structural_complexity', 0)}ノード | "
                          f"関連トリガー: {related_count}個")
                
                # 代表的なトリガー例を表示
                if pattern.get('related_triggers'):
                    best_trigger = max(pattern['related_triggers'], 
                                     key=lambda x: x.get('integrated_score', 0))
                    logger.info(f"     代表例: {best_trigger.get('source_text', 'N/A')[:30]}... → "
                              f"{best_trigger.get('target_text', 'N/A')[:30]}...")
        
        logger.info(f"\n改良効果: 2ノードペアを除外し、3ノード以上の意味ある構造パターンのみを発見")


def main():
    """メイン実行関数"""
    extractor = BisociationExtractor()
    extractor.run_bisociation_extraction()


if __name__ == "__main__":
    import numpy as np  # 統計計算用
    main()
