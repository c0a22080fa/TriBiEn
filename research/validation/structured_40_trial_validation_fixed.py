#!/usr/bin/env python3
"""
Structured 40-Trial Validation System (FIXED VERSION)
H2GCN-based Serendipity Discovery System

40回の実際の実行 (4条件 × 10回):
- H2GCN Standard × 10
- H2GCN Clustering × 10  
- GCN Standard × 10
- GCN Clustering × 10

各実行結果を個別ファイルとして保存し、条件別に分析・評価

Author: Research Team
Date: 2025-07-31
FIXED: Added proper import statements to avoid NameError
"""

import os
import json
import subprocess
import shutil
import time
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
import sys

class Structured40TrialValidator:
    def __init__(self, workspace_path="/home/c0a22080fa/neo4j_project/soturon/serendipity_discovery"):
        self.workspace_path = Path(workspace_path)
        self.validation_workspace = self.workspace_path / "validation_workspace"
        self.trial_results_path = self.validation_workspace / "trial_results"
        
        # Python executable path (virtual environment)
        self.python_executable = self.workspace_path / ".venv/bin/python"
        
        # Condition configurations
        self.conditions = {
            "h2gcn_standard": {
                "name": "H2GCN Standard",
                "step1_script": "search/step1_official_h2gcn_serendipity.py",
                "step2_script": "src/step2_pattern_mining.py",
                "model_type": "h2gcn",
                "clustering": False
            },
            "h2gcn_clustering": {
                "name": "H2GCN Clustering", 
                "step1_script": "search/step1_official_h2gcn_clustering_serendipity.py",
                "step2_script": "src/step2_pattern_mining.py",
                "model_type": "h2gcn",
                "clustering": True
            },
            "gcn_standard": {
                "name": "GCN Standard",
                "step1_script": "search/step1_official_h2gcn_serendipity.py",  # Modified for GCN
                "step2_script": "src/step2_pattern_mining.py",
                "model_type": "gcn", 
                "clustering": False
            },
            "gcn_clustering": {
                "name": "GCN Clustering",
                "step1_script": "search/step1_official_h2gcn_clustering_serendipity.py",  # Modified for GCN
                "step2_script": "src/step2_pattern_mining.py", 
                "model_type": "gcn",
                "clustering": True
            }
        }
        
        self.trials_per_condition = 10
        self.total_trials = len(self.conditions) * self.trials_per_condition
        
    def setup_workspace(self):
        """Set up validation workspace"""
        print("🔧 Setting up validation workspace...")
        
        # Ensure all directories exist
        for condition_id in self.conditions.keys():
            condition_dir = self.trial_results_path / condition_id
            condition_dir.mkdir(parents=True, exist_ok=True)
            print(f"   Directory created: {condition_dir}")
        
        # Check Python executable
        if not self.python_executable.exists():
            print(f"   Python executable not found: {self.python_executable}")
            print("   Please ensure virtual environment is set up correctly")
            return False
            
        print(f"   Python executable: {self.python_executable}")
        return True
    
    def modify_script_for_condition(self, condition_id, trial_num):
        """Modify scripts for specific condition and trial (FIXED: proper imports)"""
        condition = self.conditions[condition_id]
        temp_dir = self.validation_workspace / f"temp_{condition_id}_trial_{trial_num}"
        temp_dir.mkdir(exist_ok=True)

        # Prepare unique output file names for this trial
        trial_id = f"{condition_id}_trial_{trial_num:02d}"
        trial_output_dir = self.trial_results_path / condition_id
        trial_output_file = trial_output_dir / f"output_{trial_id}.json"

        # Copy and modify Step1 script
        original_step1 = self.workspace_path / condition["step1_script"]
        temp_step1 = temp_dir / f"step1_{condition_id}_trial_{trial_num}.py"
        if original_step1.exists():
            with open(original_step1, 'r', encoding='utf-8') as f:
                step1_content = f.read()
            # Modify for GCN if needed
            if condition["model_type"] == "gcn":
                step1_content = step1_content.replace("H2GCN", "GCN")
                step1_content = step1_content.replace("h2gcn", "gcn")
            # Add trial-specific output path and trial id
            output_modification = f"""
# Trial-specific output path and trial id
import os
TRIAL_ID = '{trial_id}'
TRIAL_OUTPUT_DIR = '{trial_output_dir}'
TRIAL_OUTPUT_FILE = '{trial_output_file}'
os.makedirs(TRIAL_OUTPUT_DIR, exist_ok=True)
"""
            step1_content = output_modification + step1_content
            with open(temp_step1, 'w', encoding='utf-8') as f:
                f.write(step1_content)

        # Copy and modify Step2 script (FIXED: Added import os)
        original_step2 = self.workspace_path / condition["step2_script"]
        temp_step2 = temp_dir / f"step2_{condition_id}_trial_{trial_num}.py"
        if original_step2.exists():
            with open(original_step2, 'r', encoding='utf-8') as f:
                step2_content = f.read()
            # Add trial-specific configuration with proper imports
            trial_modification = f"""
# Trial-specific configuration (FIXED: import os added)
import os
TRIAL_ID = '{trial_id}'
TRIAL_OUTPUT_DIR = '{trial_output_dir}'
TRIAL_OUTPUT_FILE = '{trial_output_file}'
os.makedirs(TRIAL_OUTPUT_DIR, exist_ok=True)
"""
            step2_content = trial_modification + step2_content
            with open(temp_step2, 'w', encoding='utf-8') as f:
                f.write(step2_content)

        return temp_step1, temp_step2, temp_dir
    
    def execute_single_trial(self, condition_id, trial_num):
        """Execute a single trial for given condition (with skip logic)"""
        condition = self.conditions[condition_id]
        trial_id = f"{condition_id}_trial_{trial_num:02d}"
        trial_output_dir = self.trial_results_path / condition_id
        trial_output_file = trial_output_dir / f"output_{trial_id}.json"
        trial_file = trial_output_dir / f"trial_{trial_num:02d}.json"

        # Skip trial if output file already exists
        if trial_output_file.exists() and trial_file.exists():
            print(f"   ⏩ Skipping Trial {trial_num}/10 for {condition['name']} (output exists)")
            return None

        print(f"\nExecuting Trial {trial_num}/10 for {condition['name']}")
        print(f"   Condition: {condition_id}")

        # Prepare trial-specific scripts
        temp_step1, temp_step2, temp_dir = self.modify_script_for_condition(condition_id, trial_num)

        # Trial result storage
        trial_result = {
            "condition_id": condition_id,
            "condition_name": condition['name'],
            "trial_number": trial_num,
            "timestamp": datetime.now().isoformat(),
            "model_type": condition["model_type"],
            "clustering": condition["clustering"],
            "results": {}
        }

        try:
            # Execute Step1 (Link Prediction)
            print(f"   Running Step1 - Link Prediction...")
            start_time = time.time()

            step1_cmd = [
                str(self.python_executable),
                str(temp_step1)
            ]

            step1_result = subprocess.run(
                step1_cmd,
                cwd=str(self.workspace_path),
                capture_output=True,
                text=True,
                timeout=600  # 10 minute timeout
            )

            step1_duration = time.time() - start_time

            if step1_result.returncode == 0:
                print(f"   Step1 completed successfully ({step1_duration:.1f}s)")
                trial_result["results"]["step1"] = {
                    "status": "success",
                    "duration": step1_duration,
                    "output": step1_result.stdout,
                    "error": step1_result.stderr if step1_result.stderr else None
                }
            else:
                print(f"   Step1 failed ({step1_duration:.1f}s)")
                trial_result["results"]["step1"] = {
                    "status": "failed",
                    "duration": step1_duration,
                    "output": step1_result.stdout,
                    "error": step1_result.stderr
                }
                raise Exception(f"Step1 failed: {step1_result.stderr}")

            # Execute Step2 (Pattern Mining)
            print(f"   Running Step2 - Pattern Mining...")
            step2_start = time.time()

            step2_cmd = [
                str(self.python_executable),
                str(temp_step2)
            ]

            step2_result = subprocess.run(
                step2_cmd,
                cwd=str(self.workspace_path),
                capture_output=True,
                text=True,
                timeout=900  # 15 minute timeout
            )

            step2_duration = time.time() - step2_start

            if step2_result.returncode == 0:
                print(f"   Step2 completed successfully ({step2_duration:.1f}s)")
                trial_result["results"]["step2"] = {
                    "status": "success",
                    "duration": step2_duration,
                    "output": step2_result.stdout,
                    "error": step2_result.stderr if step2_result.stderr else None
                }
            else:
                print(f"   Step2 failed ({step2_duration:.1f}s)")
                trial_result["results"]["step2"] = {
                    "status": "failed",
                    "duration": step2_duration,
                    "output": step2_result.stdout,
                    "error": step2_result.stderr
                }
                raise Exception(f"Step2 failed: {step2_result.stderr}")

            # Extract performance metrics from outputs
            trial_result["results"]["metrics"] = self.extract_metrics_from_outputs(
                step1_result.stdout, step2_result.stdout
            )

            total_duration = step1_duration + step2_duration
            print(f"   ⏱Total execution time: {total_duration:.1f}s")
            trial_result["results"]["total_duration"] = total_duration

        except subprocess.TimeoutExpired:
            print(f"   ⏰ Trial {trial_num} timed out")
            trial_result["results"]["status"] = "timeout"
            trial_result["results"]["error"] = "Execution timed out"

        except Exception as e:
            print(f"   Trial {trial_num} failed: {str(e)}")
            trial_result["results"]["status"] = "error"
            trial_result["results"]["error"] = str(e)

        finally:
            # Clean up temporary files
            if temp_dir.exists():
                shutil.rmtree(temp_dir)

        # Save individual trial result
        with open(trial_file, 'w', encoding='utf-8') as f:
            json.dump(trial_result, f, indent=2, ensure_ascii=False)

        print(f"   Trial result saved: {trial_file}")
        return trial_result
    
    def extract_metrics_from_outputs(self, step1_output, step2_output):
        """Extract performance metrics from script outputs"""
        metrics = {}
        
        # Extract H2GCN training metrics from Step1 output
        try:
            lines = step1_output.split('\n')
            for line in lines:
                # Extract H2GCN training loss
                if 'Best loss:' in line:
                    metrics['best_loss'] = float(line.split('Best loss:')[1].strip())
                elif 'Found' in line and 'serendipity candidates' in line:
                    # Extract candidate count: "Found 45365 serendipity candidates"
                    parts = line.split()
                    for i, part in enumerate(parts):
                        if part == 'Found' and i+1 < len(parts):
                            metrics['candidate_count'] = int(parts[i+1])
                            break
                elif 'Pure H2GCN Prediction:' in line:
                    # Extract prediction accuracy
                    try:
                        metrics['prediction_accuracy'] = float(line.split(':')[1].strip())
                    except:
                        pass
        except Exception as e:
            print(f"   Warning: Could not extract Step1 metrics: {e}")

        # Extract pattern mining metrics from Step2 output
        try:
            step2_lines = step2_output.split('\n')
            for line in step2_lines:
                if 'Total unique patterns:' in line:
                    metrics['unique_patterns'] = int(line.split(':')[1].strip())
                elif 'High potential candidates:' in line and 'count' in line:
                    # Parse high potential count
                    try:
                        parts = line.split()
                        metrics['high_potential_count'] = int(parts[-1])
                    except:
                        pass
                elif 'Average novelty score:' in line:
                    try:
                        metrics['avg_novelty_score'] = float(line.split(':')[1].strip())
                    except:
                        pass
        except Exception as e:
            print(f"   Warning: Could not extract Step2 metrics: {e}")

        return metrics

    def execute_condition(self, condition_id, num_trials=10):
        """Execute all trials for a specific condition"""
        condition = self.conditions[condition_id]
        print(f"\n{'='*60}")
        print(f"🧪 EXECUTING CONDITION: {condition['name']}")
        print(f"📈 Target trials: {num_trials}")
        print(f"{'='*60}")

        condition_results = []
        successful_trials = 0
        
        for trial_num in range(1, num_trials + 1):
            trial_result = self.execute_single_trial(condition_id, trial_num)
            if trial_result:
                condition_results.append(trial_result)
                if trial_result.get('results', {}).get('status') != 'error':
                    successful_trials += 1

        print(f"\n{condition['name']} Summary:")
        print(f"   Successful trials: {successful_trials}/{num_trials}")
        print(f"   Success rate: {successful_trials/num_trials*100:.1f}%")

        # Save condition summary
        condition_summary = {
            "condition_id": condition_id,
            "condition_name": condition['name'],
            "total_trials": num_trials,
            "successful_trials": successful_trials,
            "success_rate": successful_trials/num_trials,
            "trials": condition_results,
            "summary_timestamp": datetime.now().isoformat()
        }

        summary_file = self.trial_results_path / condition_id / "condition_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(condition_summary, f, indent=2, ensure_ascii=False)
        
        print(f"   Condition summary saved: {summary_file}")
        return condition_summary

    def run_full_validation(self):
        """Run complete 40-trial validation across all conditions"""
        print("Starting 40-Trial Structured Validation")
        print(f"Conditions: {len(self.conditions)}")
        print(f"Trials per condition: {self.trials_per_condition}")
        print(f"📈 Total trials: {self.total_trials}")
        print("="*80)

        if not self.setup_workspace():
            print("Workspace setup failed")
            return None

        all_results = {}
        overall_start = time.time()

        # Execute each condition
        for condition_id in self.conditions.keys():
            condition_summary = self.execute_condition(condition_id, self.trials_per_condition)
            all_results[condition_id] = condition_summary

        overall_duration = time.time() - overall_start

        # Generate final validation report
        validation_report = self.generate_validation_report(all_results, overall_duration)
        
        report_file = self.validation_workspace / "validation_report.json"
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(validation_report, f, indent=2, ensure_ascii=False)

        print(f"\n{'='*80}")
        print("40-TRIAL VALIDATION COMPLETED")
        print(f"⏱Total execution time: {overall_duration/60:.1f} minutes")
        print(f"Final report: {report_file}")
        print("="*80)

        return validation_report

    def generate_validation_report(self, all_results, total_duration):
        """Generate comprehensive validation report"""
        print("\nGenerating validation report...")

        report = {
            "validation_metadata": {
                "total_conditions": len(self.conditions),
                "trials_per_condition": self.trials_per_condition,
                "total_trials": self.total_trials,
                "total_duration_minutes": total_duration / 60,
                "report_timestamp": datetime.now().isoformat()
            },
            "condition_summaries": {},
            "comparative_analysis": {},
            "overall_statistics": {}
        }

        # Process each condition
        total_successful = 0
        condition_metrics = {}

        for condition_id, condition_data in all_results.items():
            successful = condition_data['successful_trials']
            total_successful += successful
            
            # Extract metrics across trials
            trial_metrics = []
            for trial in condition_data.get('trials', []):
                if trial.get('results', {}).get('metrics'):
                    trial_metrics.append(trial['results']['metrics'])

            if trial_metrics:
                # Calculate aggregate metrics
                condition_metrics[condition_id] = self.calculate_condition_metrics(trial_metrics)
            
            report["condition_summaries"][condition_id] = {
                "name": condition_data['condition_name'],
                "success_rate": condition_data['success_rate'],
                "successful_trials": successful,
                "total_trials": condition_data['total_trials'],
                "metrics": condition_metrics.get(condition_id, {})
            }

        # Overall statistics
        report["overall_statistics"] = {
            "total_successful_trials": total_successful,
            "overall_success_rate": total_successful / self.total_trials,
            "conditions_completed": len(all_results),
            "validation_status": "COMPLETE" if total_successful >= self.total_trials * 0.8 else "PARTIAL"
        }

        # Comparative analysis
        if len(condition_metrics) >= 2:
            report["comparative_analysis"] = self.generate_comparative_analysis(condition_metrics)

        return report

    def calculate_condition_metrics(self, trial_metrics):
        """Calculate aggregate metrics for a condition"""
        if not trial_metrics:
            return {}

        metrics = {}
        
        # Calculate means and standard deviations for numerical metrics
        numerical_fields = ['candidate_count', 'unique_patterns', 'high_potential_count', 'avg_novelty_score']
        
        for field in numerical_fields:
            values = [m.get(field) for m in trial_metrics if m.get(field) is not None]
            if values:
                metrics[f"{field}_mean"] = np.mean(values)
                metrics[f"{field}_std"] = np.std(values)
                metrics[f"{field}_min"] = np.min(values)
                metrics[f"{field}_max"] = np.max(values)

        return metrics

    def generate_comparative_analysis(self, condition_metrics):
        """Generate comparative analysis between conditions"""
        analysis = {
            "h2gcn_vs_gcn": {},
            "standard_vs_clustering": {},
            "cross_condition_comparison": {}
        }

        # H2GCN vs GCN comparison
        h2gcn_standard = condition_metrics.get('h2gcn_standard', {})
        gcn_standard = condition_metrics.get('gcn_standard', {})
        
        if h2gcn_standard and gcn_standard:
            analysis["h2gcn_vs_gcn"]["standard_mode"] = self.compare_two_conditions(
                h2gcn_standard, gcn_standard, "H2GCN Standard", "GCN Standard"
            )

        h2gcn_clustering = condition_metrics.get('h2gcn_clustering', {})
        gcn_clustering = condition_metrics.get('gcn_clustering', {})
        
        if h2gcn_clustering and gcn_clustering:
            analysis["h2gcn_vs_gcn"]["clustering_mode"] = self.compare_two_conditions(
                h2gcn_clustering, gcn_clustering, "H2GCN Clustering", "GCN Clustering"
            )

        # Standard vs Clustering comparison
        if h2gcn_standard and h2gcn_clustering:
            analysis["standard_vs_clustering"]["h2gcn_mode"] = self.compare_two_conditions(
                h2gcn_standard, h2gcn_clustering, "H2GCN Standard", "H2GCN Clustering"
            )

        if gcn_standard and gcn_clustering:
            analysis["standard_vs_clustering"]["gcn_mode"] = self.compare_two_conditions(
                gcn_standard, gcn_clustering, "GCN Standard", "GCN Clustering"
            )

        return analysis

    def compare_two_conditions(self, metrics1, metrics2, name1, name2):
        """Compare metrics between two conditions"""
        comparison = {
            "condition_1": name1,
            "condition_2": name2,
            "differences": {}
        }

        # Compare key metrics
        for metric in ['candidate_count_mean', 'unique_patterns_mean', 'high_potential_count_mean']:
            if metric in metrics1 and metric in metrics2:
                diff = metrics1[metric] - metrics2[metric]
                percent_diff = (diff / metrics2[metric] * 100) if metrics2[metric] != 0 else 0
                
                comparison["differences"][metric] = {
                    "absolute_difference": diff,
                    "percentage_difference": percent_diff,
                    f"{name1}_value": metrics1[metric],
                    f"{name2}_value": metrics2[metric]
                }

        return comparison

    def run_single_condition(self, condition_id, num_trials=10):
        """Run validation for a single condition only"""
        if condition_id not in self.conditions:
            print(f"Invalid condition: {condition_id}")
            print(f"Available conditions: {list(self.conditions.keys())}")
            return None
            
        print(f"Running single condition validation: {condition_id}")
        
        if not self.setup_workspace():
            print("Workspace setup failed")
            return None
            
        return self.execute_condition(condition_id, num_trials)

    def analyze_existing_results(self):
        """Analyze existing trial results"""
        print("Analyzing existing trial results...")
        
        if not self.trial_results_path.exists():
            print("No trial results found")
            return None

        existing_results = {}
        
        for condition_id in self.conditions.keys():
            condition_dir = self.trial_results_path / condition_id
            if condition_dir.exists():
                trials = []
                for trial_file in condition_dir.glob("trial_*.json"):
                    try:
                        with open(trial_file, 'r', encoding='utf-8') as f:
                            trial_data = json.load(f)
                            trials.append(trial_data)
                    except Exception as e:
                        print(f"   Error loading {trial_file}: {e}")
                
                if trials:
                    existing_results[condition_id] = trials
                    print(f"   {condition_id}: {len(trials)} trials found")

        if existing_results:
            analysis_report = self.generate_analysis_from_existing(existing_results)
            
            analysis_file = self.validation_workspace / "existing_results_analysis.json"
            with open(analysis_file, 'w', encoding='utf-8') as f:
                json.dump(analysis_report, f, indent=2, ensure_ascii=False)
            
            print(f"   Analysis saved: {analysis_file}")
            return analysis_report
        else:
            print("   No valid trial data found")
            return None

    def generate_analysis_from_existing(self, existing_results):
        """Generate analysis from existing trial results"""
        analysis = {
            "metadata": {
                "analysis_timestamp": datetime.now().isoformat(),
                "conditions_analyzed": list(existing_results.keys()),
                "total_trials_found": sum(len(trials) for trials in existing_results.values())
            },
            "condition_analysis": {},
            "cross_condition_comparison": {}
        }

        # Analyze each condition
        for condition_id, trials in existing_results.items():
            condition_analysis = {
                "trial_count": len(trials),
                "successful_trials": len([t for t in trials if t.get('results', {}).get('status') != 'error']),
                "metrics_summary": {}
            }

            # Extract metrics from successful trials
            successful_trials = [t for t in trials if t.get('results', {}).get('metrics')]
            if successful_trials:
                all_metrics = [t['results']['metrics'] for t in successful_trials]
                condition_analysis["metrics_summary"] = self.calculate_condition_metrics(all_metrics)

            analysis["condition_analysis"][condition_id] = condition_analysis

        return analysis

def main():
    """Main execution function"""
    validator = Structured40TrialValidator()
    
    # Parse command line arguments
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        if command == "analyze":
            # Analyze existing results
            validator.analyze_existing_results()
            
        elif command in validator.conditions:
            # Run single condition
            num_trials = 10
            if len(sys.argv) > 2:
                try:
                    num_trials = int(sys.argv[2])
                except ValueError:
                    print("Invalid trial count, using default: 10")
            
            validator.run_single_condition(command, num_trials)
            
        elif command == "all":
            # Run full validation
            validator.run_full_validation()
            
        else:
            print(f"Unknown command: {command}")
            print("Available commands:")
            print("  analyze - Analyze existing results")
            print("  all - Run full 40-trial validation")
            print("  h2gcn_standard - Run H2GCN standard condition only")
            print("  h2gcn_clustering - Run H2GCN clustering condition only")
            print("  gcn_standard - Run GCN standard condition only")
            print("  gcn_clustering - Run GCN clustering condition only")
    else:
        print("Interactive mode - Starting single condition")
        print("Available conditions:", list(validator.conditions.keys()))
        condition = input("Enter condition ID (or 'all' for full validation): ").strip()
        
        if condition == "all":
            validator.run_full_validation()
        elif condition in validator.conditions:
            validator.run_single_condition(condition)
        else:
            print(f"Invalid condition: {condition}")

if __name__ == "__main__":
    main()
