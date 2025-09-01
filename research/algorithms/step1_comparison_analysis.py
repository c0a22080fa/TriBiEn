#!/usr/bin/env python3
"""
Research Version: Step1 H2GCN vs GCN Comparison Analysis
研究用バージョン：Step1 H2GCN対GCN比較分析

Compares H2GCN and GCN performance for link prediction in serendipity discovery.
This is the main analysis script for Step1 research.
"""

import sys
import os
import json
import time
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Import our research algorithms
from step1_h2gcn_link_prediction import ResearchH2GCNLinkPredictor
from step1_gcn_link_prediction import ResearchGCNLinkPredictor

class Step1ComparisonAnalysis:
    """Step1 H2GCN vs GCN Comparison Analysis"""
    
    def __init__(self):
        print("🔬 Step1 H2GCN vs GCN Comparison Analysis")
        print("=" * 60)
        self.results = {}
        
    def run_h2gcn_analysis(self):
        """Run H2GCN analysis"""
        print("\n🚀 Running H2GCN Link Prediction Analysis...")
        start_time = time.time()
        
        h2gcn_predictor = ResearchH2GCNLinkPredictor()
        h2gcn_results = h2gcn_predictor.run_step1_analysis()
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        if h2gcn_results:
            h2gcn_results['execution_time'] = execution_time
            self.results['h2gcn'] = h2gcn_results
            print(f"✅ H2GCN analysis completed in {execution_time:.2f} seconds")
        else:
            print("❌ H2GCN analysis failed")
            
        return h2gcn_results
        
    def run_gcn_analysis(self):
        """Run GCN analysis"""
        print("\n🚀 Running GCN Link Prediction Analysis...")
        start_time = time.time()
        
        gcn_predictor = ResearchGCNLinkPredictor()
        gcn_results = gcn_predictor.run_step1_analysis()
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        if gcn_results:
            gcn_results['execution_time'] = execution_time
            self.results['gcn'] = gcn_results
            print(f"✅ GCN analysis completed in {execution_time:.2f} seconds")
        else:
            print("❌ GCN analysis failed")
            
        return gcn_results
        
    def compare_results(self):
        """Compare H2GCN and GCN results"""
        if 'h2gcn' not in self.results or 'gcn' not in self.results:
            print("❌ Cannot compare - missing results")
            return
            
        print("\n" + "=" * 60)
        print("📊 STEP1 COMPARISON RESULTS")
        print("=" * 60)
        
        h2gcn = self.results['h2gcn']
        gcn = self.results['gcn']
        
        print(f"\n🏆 Performance Comparison:")
        print(f"   H2GCN Predictions: {h2gcn['total_predictions']}")
        print(f"   GCN Predictions:   {gcn['total_predictions']}")
        print(f"   H2GCN Time:        {h2gcn['execution_time']:.2f}s")
        print(f"   GCN Time:          {gcn['execution_time']:.2f}s")
        
        # Analyze prediction overlap
        h2gcn_pairs = set()
        gcn_pairs = set()
        
        for pred in h2gcn['top_predictions'][:10]:
            pair = (pred['source'], pred['target'])
            h2gcn_pairs.add(pair)
            
        for pred in gcn['top_predictions'][:10]:
            pair = (pred['source'], pred['target'])
            gcn_pairs.add(pair)
            
        overlap = h2gcn_pairs.intersection(gcn_pairs)
        h2gcn_unique = h2gcn_pairs - gcn_pairs
        gcn_unique = gcn_pairs - h2gcn_pairs
        
        print(f"\n🔍 Top 10 Prediction Analysis:")
        print(f"   Overlapping predictions: {len(overlap)}")
        print(f"   H2GCN unique predictions: {len(h2gcn_unique)}")
        print(f"   GCN unique predictions: {len(gcn_unique)}")
        
        # Create comparison summary
        comparison = {
            'timestamp': datetime.now().isoformat(),
            'h2gcn_summary': {
                'algorithm': 'H2GCN',
                'total_predictions': h2gcn['total_predictions'],
                'execution_time': h2gcn['execution_time'],
                'top_predictions': h2gcn['top_predictions'][:10]
            },
            'gcn_summary': {
                'algorithm': 'GCN',
                'total_predictions': gcn['total_predictions'],
                'execution_time': gcn['execution_time'],
                'top_predictions': gcn['top_predictions'][:10]
            },
            'comparison_metrics': {
                'overlap_count': len(overlap),
                'h2gcn_unique_count': len(h2gcn_unique),
                'gcn_unique_count': len(gcn_unique),
                'performance_ratio': h2gcn['total_predictions'] / gcn['total_predictions'] if gcn['total_predictions'] > 0 else 0,
                'time_ratio': h2gcn['execution_time'] / gcn['execution_time'] if gcn['execution_time'] > 0 else 0
            }
        }
        
        # Save comparison results
        os.makedirs("../results/step1_link_prediction", exist_ok=True)
        comparison_file = "../results/step1_link_prediction/step1_h2gcn_vs_gcn_comparison.json"
        
        with open(comparison_file, 'w', encoding='utf-8') as f:
            json.dump(comparison, f, ensure_ascii=False, indent=2)
            
        print(f"✅ Comparison results saved to: {comparison_file}")
        
        return comparison
        
    def generate_visualization(self):
        """Generate visualization for Step1 comparison"""
        if 'h2gcn' not in self.results or 'gcn' not in self.results:
            print("❌ Cannot visualize - missing results")
            return
            
        print("\n📈 Generating Step1 comparison visualization...")
        
        # Create comparison plot
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Predictions count comparison
        algorithms = ['H2GCN', 'GCN']
        predictions = [self.results['h2gcn']['total_predictions'], 
                      self.results['gcn']['total_predictions']]
        
        ax1.bar(algorithms, predictions, color=['#FF6B6B', '#4ECDC4'])
        ax1.set_title('Step1: Total Link Predictions')
        ax1.set_ylabel('Number of Predictions')
        
        # Execution time comparison
        times = [self.results['h2gcn']['execution_time'], 
                self.results['gcn']['execution_time']]
        
        ax2.bar(algorithms, times, color=['#FF6B6B', '#4ECDC4'])
        ax2.set_title('Step1: Execution Time')
        ax2.set_ylabel('Time (seconds)')
        
        # Top prediction similarities (H2GCN)
        h2gcn_sims = [pred['similarity'] for pred in self.results['h2gcn']['top_predictions'][:10]]
        ax3.plot(range(1, len(h2gcn_sims) + 1), h2gcn_sims, 'o-', color='#FF6B6B', label='H2GCN')
        ax3.set_title('H2GCN: Top 10 Prediction Similarities')
        ax3.set_xlabel('Prediction Rank')
        ax3.set_ylabel('Similarity Score')
        
        # Top prediction similarities (GCN)
        gcn_sims = [pred['similarity'] for pred in self.results['gcn']['top_predictions'][:10]]
        ax4.plot(range(1, len(gcn_sims) + 1), gcn_sims, 's-', color='#4ECDC4', label='GCN')
        ax4.set_title('GCN: Top 10 Prediction Similarities')
        ax4.set_xlabel('Prediction Rank')
        ax4.set_ylabel('Similarity Score')
        
        plt.tight_layout()
        
        # Save visualization
        os.makedirs("../results/step1_link_prediction", exist_ok=True)
        viz_file = "../results/step1_link_prediction/step1_h2gcn_vs_gcn_visualization.png"
        plt.savefig(viz_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Visualization saved to: {viz_file}")
        
    def run_complete_analysis(self):
        """Run complete Step1 comparison analysis"""
        print("🔬 Starting Complete Step1 H2GCN vs GCN Analysis")
        print("=" * 60)
        
        # Run both analyses
        h2gcn_results = self.run_h2gcn_analysis()
        gcn_results = self.run_gcn_analysis()
        
        if h2gcn_results and gcn_results:
            # Compare results
            comparison = self.compare_results()
            
            # Generate visualization
            self.generate_visualization()
            
            print("\n" + "=" * 60)
            print("🎉 STEP1 ANALYSIS COMPLETED SUCCESSFULLY!")
            print("=" * 60)
            print("📁 Results saved in: research/results/step1_link_prediction/")
            print("   - h2gcn_research_results.json")
            print("   - gcn_research_results.json") 
            print("   - step1_h2gcn_vs_gcn_comparison.json")
            print("   - step1_h2gcn_vs_gcn_visualization.png")
            
            return comparison
        else:
            print("\n❌ Step1 analysis failed")
            return None

def main():
    """Main execution function"""
    analysis = Step1ComparisonAnalysis()
    analysis.run_complete_analysis()

if __name__ == "__main__":
    main()
