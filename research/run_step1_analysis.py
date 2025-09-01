#!/usr/bin/env python3
"""
Research Execution Script: Step1 Link Prediction Analysis
研究実行スクリプト：Step1リンク予測分析

Main execution script for running Step1 H2GCN vs GCN comparison analysis
for academic research purposes.
"""

import os
import sys
from datetime import datetime

def main():
    """Main execution function for research Step1 analysis"""
    print("RESEARCH EXECUTION: Step1 Link Prediction Analysis")
    print("=" * 70)
    print(f"📅 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # Change to algorithms directory
    os.chdir('/home/c0a22080fa/neo4j_project/soturon/serendipity_discovery/research/algorithms')
    
    print("📁 Working directory:", os.getcwd())
    print("Files in algorithms directory:")
    for file in sorted(os.listdir('.')):
        if file.endswith('.py'):
            print(f"   - {file}")
    
    print("\nStarting Step1 Comparison Analysis...")
    
    # Import and run the comparison analysis
    try:
        sys.path.append('/home/c0a22080fa/neo4j_project/soturon/serendipity_discovery/research/algorithms')
        from step1_comparison_analysis import Step1ComparisonAnalysis
        
        analysis = Step1ComparisonAnalysis()
        results = analysis.run_complete_analysis()
        
        if results:
            print("\nRESEARCH ANALYSIS COMPLETED SUCCESSFULLY!")
            print("=" * 70)
            print("Summary of Results:")
            print(f"   H2GCN Total Predictions: {results['h2gcn_summary']['total_predictions']}")
            print(f"   GCN Total Predictions:   {results['gcn_summary']['total_predictions']}")
            print(f"   H2GCN Execution Time:    {results['h2gcn_summary']['execution_time']:.2f}s")
            print(f"   GCN Execution Time:      {results['gcn_summary']['execution_time']:.2f}s")
            print(f"   Prediction Overlap:      {results['comparison_metrics']['overlap_count']}")
            print(f"   Performance Ratio:       {results['comparison_metrics']['performance_ratio']:.3f}")
            print("=" * 70)
        else:
            print("\nResearch analysis failed")
            
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
