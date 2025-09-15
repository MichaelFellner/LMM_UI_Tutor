"""
Meta-Evaluation System with OpenAI Integration
Automatically audits and improves the evaluator every 1000 evaluations
"""

import numpy as np
import json
import base64
import io
import os
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field, asdict
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
import openai
import time
import pickle
from collections import deque

from models import Canvas, UIElement, ElementType
from advanced_evaluation import AdvancedUIEvaluator
from visualizations import UIVisualizer


@dataclass
class EvaluationRecord:
    """Record of a single evaluation"""
    timestamp: datetime
    canvas_before: Canvas
    canvas_after: Canvas
    scores_before: Dict[str, float]
    scores_after: Dict[str, float]
    optimization_method: str
    iterations: int
    improvement: float
    decisions_made: List[str]
    metric_weights: Dict[str, float]


@dataclass
class CheckpointData:
    """Data collected at each checkpoint for meta-evaluation"""
    checkpoint_number: int
    total_evaluations: int
    evaluation_records: List[EvaluationRecord]
    average_improvement: float
    success_rate: float
    metric_performance: Dict[str, Dict[str, float]]
    visual_evidence: Dict[str, Any]
    evaluator_config: Dict[str, Any]
    timestamp: datetime


class MetaEvaluator:
    """
    Meta-evaluation system that uses OpenAI to audit and improve the evaluator
    """
    
    def __init__(self, api_key: str, model: str = "gpt-4-vision-preview"):
        """
        Initialize the meta-evaluator with OpenAI API
        
        Args:
            api_key: OpenAI API key
            model: OpenAI model to use (should support vision for image analysis)
        """
        openai.api_key = api_key
        self.model = model
        self.evaluation_history = deque(maxlen=1000)
        self.checkpoint_history = []
        self.current_evaluation_count = 0
        self.evaluator = AdvancedUIEvaluator(use_neural=True)
        self.visualizer = UIVisualizer()
        
        # Adaptive parameters that will be modified based on LLM feedback
        self.adaptive_config = {
            'metric_weights': {
                'alignment': 0.15,
                'balance': 0.15,
                'visual_saliency': 0.15,
                'color_harmony': 0.10,
                'gestalt_proximity': 0.10,
                'gestalt_similarity': 0.10,
                'gestalt_continuity': 0.10,
                'gestalt_closure': 0.10,
                'consistency': 0.05
            },
            'evaluation_thresholds': {
                'min_improvement': 0.05,
                'good_score': 0.7,
                'excellent_score': 0.85
            },
            'optimization_params': {
                'focus_weak_metrics': True,
                'diversity_bonus': 0.1,
                'consistency_penalty': 0.05
            }
        }
        
        # Track meta-metrics
        self.meta_metrics = {
            'evaluator_performance': [],
            'llm_feedback_scores': [],
            'adaptation_success': []
        }
    
    def record_evaluation(self, canvas_before: Canvas, canvas_after: Canvas,
                         optimization_method: str, iterations: int,
                         decisions_made: List[str] = None):
        """Record an evaluation for later meta-analysis"""
        
        scores_before = self.evaluator.evaluate(canvas_before)
        scores_after = self.evaluator.evaluate(canvas_after)
        
        improvement = scores_after['overall'] - scores_before['overall']
        
        record = EvaluationRecord(
            timestamp=datetime.now(),
            canvas_before=canvas_before,
            canvas_after=canvas_after,
            scores_before=scores_before,
            scores_after=scores_after,
            optimization_method=optimization_method,
            iterations=iterations,
            improvement=improvement,
            decisions_made=decisions_made or [],
            metric_weights=self.adaptive_config['metric_weights'].copy()
        )
        
        self.evaluation_history.append(record)
        self.current_evaluation_count += 1
        
        # Check if we need to run meta-evaluation
        if self.current_evaluation_count % 1000 == 0:
            self.run_meta_evaluation()
        
        return scores_after
    
    def run_meta_evaluation(self):
        """Run comprehensive meta-evaluation using OpenAI"""
        print(f"\n{'='*60}")
        print(f"META-EVALUATION CHECKPOINT {len(self.checkpoint_history) + 1}")
        print(f"Evaluations completed: {self.current_evaluation_count}")
        print(f"{'='*60}\n")
        
        # Prepare checkpoint data
        checkpoint_data = self.prepare_checkpoint_data()
        
        # Generate visual evidence
        visual_report_path = self.generate_visual_evidence(checkpoint_data)
        
        # Get LLM audit
        llm_feedback = self.get_llm_audit(checkpoint_data, visual_report_path)
        
        # Apply improvements based on LLM feedback
        self.apply_llm_recommendations(llm_feedback)
        
        # Save checkpoint
        checkpoint_data.llm_feedback = llm_feedback
        self.checkpoint_history.append(checkpoint_data)
        
        # Save checkpoint to disk
        self.save_checkpoint(checkpoint_data)
        
        print(f"\nMeta-evaluation complete. Evaluator updated based on LLM feedback.")
        print(f"Next checkpoint at evaluation {self.current_evaluation_count + 1000}\n")
    
    def prepare_checkpoint_data(self) -> CheckpointData:
        """Prepare comprehensive data for checkpoint analysis"""
        
        records = list(self.evaluation_history)
        
        # Calculate statistics
        improvements = [r.improvement for r in records]
        average_improvement = np.mean(improvements)
        success_rate = sum(1 for i in improvements if i > 0) / len(improvements)
        
        # Analyze metric performance
        metric_performance = self.analyze_metric_performance(records)
        
        # Select best and worst cases
        best_cases = sorted(records, key=lambda r: r.improvement, reverse=True)[:5]
        worst_cases = sorted(records, key=lambda r: r.improvement)[:5]
        
        checkpoint_data = CheckpointData(
            checkpoint_number=len(self.checkpoint_history) + 1,
            total_evaluations=self.current_evaluation_count,
            evaluation_records=records,
            average_improvement=average_improvement,
            success_rate=success_rate,
            metric_performance=metric_performance,
            visual_evidence={
                'best_cases': best_cases,
                'worst_cases': worst_cases,
                'sample_cases': records[::100][:10]  # Sample every 100th evaluation
            },
            evaluator_config=self.adaptive_config.copy(),
            timestamp=datetime.now()
        )
        
        return checkpoint_data
    
    def analyze_metric_performance(self, records: List[EvaluationRecord]) -> Dict:
        """Analyze how each metric contributed to improvements"""
        
        metric_performance = {}
        
        for metric in self.adaptive_config['metric_weights'].keys():
            improvements = []
            
            for record in records:
                if metric in record.scores_before and metric in record.scores_after:
                    metric_improvement = record.scores_after[metric] - record.scores_before[metric]
                    improvements.append(metric_improvement)
            
            if improvements:
                metric_performance[metric] = {
                    'avg_improvement': np.mean(improvements),
                    'std_improvement': np.std(improvements),
                    'correlation_with_overall': np.corrcoef(
                        improvements,
                        [r.improvement for r in records[:len(improvements)]]
                    )[0, 1] if len(improvements) > 1 else 0
                }
            else:
                metric_performance[metric] = {
                    'avg_improvement': 0,
                    'std_improvement': 0,
                    'correlation_with_overall': 0
                }
        
        return metric_performance
    
    def generate_visual_evidence(self, checkpoint_data: CheckpointData) -> str:
        """Generate comprehensive visual report for LLM analysis"""
        
        fig = plt.figure(figsize=(20, 28))
        gs = gridspec.GridSpec(5, 2, figure=fig, hspace=0.3, wspace=0.2)
        
        # Section 1: Before/After Comparison Grid
        print("Generating before/after comparison grid...")
        for i, record in enumerate(checkpoint_data.visual_evidence['sample_cases'][:5]):
            # Before
            ax_before = fig.add_subplot(gs[i, 0])
            self.visualizer.visualize_canvas(
                record.canvas_before, 
                ax=ax_before,
                title=f"Before (Score: {record.scores_before['overall']:.3f})"
            )
            
            # After
            ax_after = fig.add_subplot(gs[i, 1])
            self.visualizer.visualize_canvas(
                record.canvas_after,
                ax=ax_after,
                title=f"After (Score: {record.scores_after['overall']:.3f})\nImprovement: {record.improvement:.3f}"
            )
        
        # Add statistics text
        fig.text(0.5, 0.02, 
                f"Checkpoint {checkpoint_data.checkpoint_number} | "
                f"Evaluations: {checkpoint_data.total_evaluations} | "
                f"Avg Improvement: {checkpoint_data.average_improvement:.3f} | "
                f"Success Rate: {checkpoint_data.success_rate:.1%}",
                ha='center', fontsize=12, weight='bold')
        
        # Save figure
        visual_path = f"checkpoint_{checkpoint_data.checkpoint_number}_visual.png"
        plt.savefig(visual_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Visual evidence saved to {visual_path}")
        return visual_path
    
    def get_llm_audit(self, checkpoint_data: CheckpointData, visual_report_path: str) -> Dict:
        """Get comprehensive audit from OpenAI LLM"""
        
        print("Requesting LLM audit from OpenAI...")
        
        # Encode the image
        with open(visual_report_path, "rb") as image_file:
            base64_image = base64.b64encode(image_file.read()).decode('utf-8')
        
        # Prepare the audit prompt
        audit_prompt = self.create_audit_prompt(checkpoint_data)
        
        try:
            # Try the newer API format first
            try:
                from openai import OpenAI
                client = OpenAI(api_key=openai.api_key)
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are an expert UI/UX designer and evaluator auditing an automated UI evaluation system. Provide specific, actionable feedback to improve the evaluator's performance."
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": audit_prompt
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{base64_image}",
                                        "detail": "high"
                                    }
                                }
                            ]
                        }
                    ],
                    max_tokens=2000,
                    temperature=0.7
                )
                llm_response = response.choices[0].message.content
            except:
                # Fall back to older API format
                response = openai.ChatCompletion.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are an expert UI/UX designer and evaluator auditing an automated UI evaluation system. Provide specific, actionable feedback to improve the evaluator's performance."
                        },
                        {
                            "role": "user",
                            "content": audit_prompt  # Simplified for older API
                        }
                    ],
                    max_tokens=2000,
                    temperature=0.7
                )
                llm_response = response.choices[0].message.content
            
            # Parse the response
            feedback = self.parse_llm_feedback(llm_response)
            
            print("LLM audit received and parsed successfully")
            
            # Display key recommendations
            print("\nKEY LLM RECOMMENDATIONS:")
            for i, rec in enumerate(feedback.get('recommendations', [])[:3], 1):
                print(f"{i}. {rec}")
            
            return feedback
            
        except Exception as e:
            print(f"Error getting LLM audit: {e}")
            # Return default feedback if API call fails
            return self.get_default_feedback()
    
    def create_audit_prompt(self, checkpoint_data: CheckpointData) -> str:
        """Create comprehensive audit prompt for the LLM"""
        
        # Calculate additional statistics
        metric_summary = []
        for metric, performance in checkpoint_data.metric_performance.items():
            metric_summary.append(
                f"- {metric}: avg_improvement={performance['avg_improvement']:.3f}, "
                f"correlation={performance['correlation_with_overall']:.3f}"
            )
        
        prompt = f"""
        EVALUATION SYSTEM AUDIT - Checkpoint {checkpoint_data.checkpoint_number}
        
        You are auditing an automated UI evaluation system after {checkpoint_data.total_evaluations} evaluations.
        
        PERFORMANCE SUMMARY:
        - Average improvement: {checkpoint_data.average_improvement:.3f}
        - Success rate: {checkpoint_data.success_rate:.1%}
        - Evaluations since last checkpoint: {len(checkpoint_data.evaluation_records)}
        
        CURRENT METRIC WEIGHTS:
        {json.dumps(checkpoint_data.evaluator_config['metric_weights'], indent=2)}
        
        METRIC PERFORMANCE ANALYSIS:
        {chr(10).join(metric_summary)}
        
        VISUAL EVIDENCE:
        The attached image shows 5 before/after UI examples from this checkpoint period.
        Each pair shows the UI before optimization (left) and after optimization (right).
        
        Please analyze and provide:
        
        1. EVALUATOR EFFECTIVENESS SCORE (1-10):
           - Are the "improved" designs actually better?
           - Is the evaluator making meaningful improvements?
           - Rate with explanation
        
        2. SPECIFIC OBSERVATIONS:
           - Which improvements in the image are good?
           - Which changes made things worse?
           - What obvious issues were missed?
        
        3. METRIC WEIGHT ADJUSTMENTS:
           Provide new weights (must sum to 1.0) in JSON format:
           {{
               "alignment": 0.15,
               "balance": 0.15,
               ...
           }}
        
        4. BIAS DETECTION:
           - Is the evaluator showing any consistent biases?
           - Are certain design patterns being favored unfairly?
        
        5. RECOMMENDATIONS:
           - List 3-5 specific improvements for the evaluator
           - What new evaluation criteria should be added?
           - What thresholds need adjustment?
        
        6. TREND PREDICTION:
           - Based on current performance, predict the next 1000 evaluations
           - Will performance improve or degrade?
           - What issues might emerge?
        
        Provide your response in a structured format that can be parsed.
        """
        
        return prompt
    
    def parse_llm_feedback(self, llm_response: str) -> Dict:
        """Parse structured feedback from LLM response"""
        
        feedback = {
            'effectiveness_score': 5.0,
            'observations': [],
            'new_weights': None,
            'biases_detected': [],
            'recommendations': [],
            'trend_prediction': '',
            'raw_response': llm_response
        }
        
        try:
            # Extract effectiveness score
            if "EFFECTIVENESS SCORE:" in llm_response or "effectiveness score:" in llm_response.lower():
                lines = llm_response.split('\n')
                for line in lines:
                    if 'effectiveness' in line.lower() and any(str(i) in line for i in range(1, 11)):
                        # Extract number from line
                        for i in range(10, 0, -1):
                            if str(i) in line:
                                feedback['effectiveness_score'] = float(i)
                                break
            
            # Extract metric weights if present (look for JSON block)
            import re
            json_pattern = r'\{[^}]*"alignment"[^}]*\}'
            json_matches = re.findall(json_pattern, llm_response, re.DOTALL)
            if json_matches:
                try:
                    new_weights = json.loads(json_matches[0])
                    # Normalize weights to sum to 1.0
                    total = sum(new_weights.values())
                    if total > 0:
                        new_weights = {k: v/total for k, v in new_weights.items()}
                    feedback['new_weights'] = new_weights
                except:
                    pass
            
            # Extract recommendations (look for numbered lists or bullet points)
            if "RECOMMENDATIONS:" in llm_response or "recommendations:" in llm_response.lower():
                rec_section = llm_response.split("RECOMMENDATIONS")[1] if "RECOMMENDATIONS" in llm_response else llm_response.split("recommendations")[1]
                lines = rec_section.split('\n')[:10]  # Look at next 10 lines
                for line in lines:
                    line = line.strip()
                    if line and (line[0].isdigit() or line.startswith('-') or line.startswith('•')):
                        # Clean up the line
                        clean_line = re.sub(r'^[\d\-•.\s]+', '', line).strip()
                        if clean_line:
                            feedback['recommendations'].append(clean_line)
            
            # Extract observations
            if "OBSERVATIONS:" in llm_response or "observations:" in llm_response.lower():
                obs_section = llm_response.split("OBSERVATIONS")[1] if "OBSERVATIONS" in llm_response else llm_response.split("observations")[1]
                obs_section = obs_section.split("METRIC")[0]  # Stop at next section
                lines = obs_section.split('\n')[:10]
                for line in lines:
                    line = line.strip()
                    if line and len(line) > 10:
                        feedback['observations'].append(line)
            
        except Exception as e:
            print(f"Error parsing LLM feedback: {e}")
        
        return feedback
    
    def apply_llm_recommendations(self, feedback: Dict):
        """Apply the LLM's recommendations to improve the evaluator"""
        
        print("\nApplying LLM recommendations...")
        
        # 1. Update metric weights if provided
        if feedback.get('new_weights'):
            old_weights = self.adaptive_config['metric_weights'].copy()
            
            # Blend new weights with old (to avoid drastic changes)
            blend_factor = 0.5  # How much to trust LLM suggestions
            for metric, new_weight in feedback['new_weights'].items():
                if metric in self.adaptive_config['metric_weights']:
                    old_weight = self.adaptive_config['metric_weights'][metric]
                    blended_weight = old_weight * (1 - blend_factor) + new_weight * blend_factor
                    self.adaptive_config['metric_weights'][metric] = blended_weight
            
            # Normalize to ensure sum = 1.0
            total = sum(self.adaptive_config['metric_weights'].values())
            self.adaptive_config['metric_weights'] = {
                k: v/total for k, v in self.adaptive_config['metric_weights'].items()
            }
            
            print("Updated metric weights:")
            for metric, weight in self.adaptive_config['metric_weights'].items():
                old = old_weights.get(metric, 0)
                change = weight - old
                symbol = "↑" if change > 0.01 else "↓" if change < -0.01 else "="
                print(f"  {metric}: {weight:.3f} ({symbol} {abs(change):.3f})")
        
        # 2. Adjust evaluation thresholds based on effectiveness score
        effectiveness = feedback.get('effectiveness_score', 5.0)
        if effectiveness < 5:
            # Evaluator is performing poorly, relax thresholds
            self.adaptive_config['evaluation_thresholds']['min_improvement'] *= 0.9
            print(f"Relaxed improvement threshold to {self.adaptive_config['evaluation_thresholds']['min_improvement']:.3f}")
        elif effectiveness > 7:
            # Evaluator is performing well, raise standards
            self.adaptive_config['evaluation_thresholds']['min_improvement'] *= 1.1
            print(f"Raised improvement threshold to {self.adaptive_config['evaluation_thresholds']['min_improvement']:.3f}")
        
        # 3. Apply specific recommendations
        for rec in feedback.get('recommendations', []):
            self.apply_specific_recommendation(rec)
        
        # 4. Update the actual evaluator with new configuration
        self.update_evaluator_weights()
        
        # 5. Track adaptation success
        self.meta_metrics['llm_feedback_scores'].append(effectiveness)
        self.meta_metrics['evaluator_performance'].append({
            'checkpoint': len(self.checkpoint_history) + 1,
            'effectiveness': effectiveness,
            'weights': self.adaptive_config['metric_weights'].copy()
        })
        
        print(f"LLM Effectiveness Score: {effectiveness}/10")
    
    def apply_specific_recommendation(self, recommendation: str):
        """Apply a specific recommendation from the LLM"""
        
        rec_lower = recommendation.lower()
        
        # Parse common recommendation patterns
        if "diversity" in rec_lower:
            self.adaptive_config['optimization_params']['diversity_bonus'] *= 1.2
            print(f"Increased diversity bonus to {self.adaptive_config['optimization_params']['diversity_bonus']:.3f}")
        
        if "consistency" in rec_lower and "penalty" in rec_lower:
            self.adaptive_config['optimization_params']['consistency_penalty'] *= 1.2
            print(f"Increased consistency penalty to {self.adaptive_config['optimization_params']['consistency_penalty']:.3f}")
        
        if "focus" in rec_lower and "weak" in rec_lower:
            self.adaptive_config['optimization_params']['focus_weak_metrics'] = True
            print("Enabled focus on weak metrics")
        
        # Add more specific recommendation handlers as needed
    
    def update_evaluator_weights(self):
        """Update the actual evaluator with new weights"""
        
        # Create a new evaluation function that uses adaptive weights
        original_evaluate = self.evaluator.evaluate
        
        def weighted_evaluate(canvas):
            scores = original_evaluate(canvas)
            
            # Recalculate overall score with new weights
            weighted_sum = 0
            total_weight = 0
            
            for metric, weight in self.adaptive_config['metric_weights'].items():
                if metric in scores:
                    weighted_sum += scores[metric] * weight
                    total_weight += weight
            
            if total_weight > 0:
                scores['overall'] = weighted_sum / total_weight
            
            return scores
        
        # Replace the evaluate method
        self.evaluator.evaluate = weighted_evaluate
    
    def get_default_feedback(self) -> Dict:
        """Provide default feedback if LLM call fails"""
        
        return {
            'effectiveness_score': 5.0,
            'observations': ['Unable to get LLM feedback, using default configuration'],
            'new_weights': None,
            'biases_detected': [],
            'recommendations': [
                'Continue monitoring performance',
                'Maintain current weight balance',
                'Focus on consistency'
            ],
            'trend_prediction': 'Performance expected to remain stable',
            'raw_response': 'LLM API call failed - using defaults'
        }
    
    def save_checkpoint(self, checkpoint_data: CheckpointData):
        """Save checkpoint data to disk"""
        
        checkpoint_dir = "meta_evaluation_checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        filename = f"{checkpoint_dir}/checkpoint_{checkpoint_data.checkpoint_number}.pkl"
        
        # Save as pickle (you could also save as JSON for some parts)
        with open(filename, 'wb') as f:
            pickle.dump(checkpoint_data, f)
        
        print(f"Checkpoint saved to {filename}")
    
    def generate_evolution_report(self) -> str:
        """Generate a report showing how the evaluator has evolved"""
        
        if not self.checkpoint_history:
            return "No checkpoints available yet."
        
        report = []
        report.append("="*60)
        report.append("EVALUATOR EVOLUTION REPORT")
        report.append("="*60)
        report.append(f"Total Evaluations: {self.current_evaluation_count}")
        report.append(f"Checkpoints: {len(self.checkpoint_history)}")
        report.append("")
        
        # Show evolution of effectiveness scores
        report.append("Effectiveness Score Evolution:")
        for i, score in enumerate(self.meta_metrics['llm_feedback_scores'], 1):
            report.append(f"  Checkpoint {i}: {score:.1f}/10")
        
        if len(self.meta_metrics['llm_feedback_scores']) > 1:
            trend = np.polyfit(range(len(self.meta_metrics['llm_feedback_scores'])), 
                              self.meta_metrics['llm_feedback_scores'], 1)[0]
            trend_str = "improving" if trend > 0 else "declining" if trend < 0 else "stable"
            report.append(f"  Overall trend: {trend_str}")
        
        report.append("")
        report.append("Metric Weight Evolution:")
        
        # Show how weights have changed
        if self.checkpoint_history:
            first_checkpoint = self.checkpoint_history[0]
            last_checkpoint = self.checkpoint_history[-1]
            
            for metric in self.adaptive_config['metric_weights'].keys():
                if metric in first_checkpoint.evaluator_config['metric_weights']:
                    first_weight = first_checkpoint.evaluator_config['metric_weights'][metric]
                    current_weight = self.adaptive_config['metric_weights'][metric]
                    change = current_weight - first_weight
                    
                    symbol = "↑" if change > 0.01 else "↓" if change < -0.01 else "→"
                    report.append(f"  {metric}: {first_weight:.3f} → {current_weight:.3f} ({symbol})")
        
        report.append("")
        report.append("Performance Metrics:")
        
        # Show improvement in average scores
        if len(self.checkpoint_history) > 1:
            first_avg = self.checkpoint_history[0].average_improvement
            last_avg = self.checkpoint_history[-1].average_improvement
            
            report.append(f"  Avg Improvement: {first_avg:.3f} → {last_avg:.3f}")
            report.append(f"  Success Rate: {self.checkpoint_history[0].success_rate:.1%} → {self.checkpoint_history[-1].success_rate:.1%}")
        
        return "\n".join(report)


class AdaptiveUIOptimizer:
    """
    UI Optimizer that uses the meta-evaluation system to continuously improve
    """
    
    def __init__(self, openai_api_key: str):
        """
        Initialize with OpenAI API key for meta-evaluation
        
        Args:
            openai_api_key: Your OpenAI API key
        """
        self.meta_evaluator = MetaEvaluator(openai_api_key)
        self.optimization_count = 0
    
    def optimize_with_evolution(self, canvas: Canvas, method: str = "genetic",
                               iterations: int = 100) -> Tuple[Canvas, Dict]:
        """
        Optimize a canvas while evolving the evaluator
        
        Args:
            canvas: Initial canvas to optimize
            method: Optimization method ("genetic", "simulated_annealing", "ppo")
            iterations: Number of optimization iterations
        
        Returns:
            Optimized canvas and optimization history
        """
        
        print(f"Starting optimization with {method} method...")
        print(f"Current evaluation count: {self.meta_evaluator.current_evaluation_count}")
        
        # Import optimization methods
        from optimization import GeneticAlgorithmOptimizer, SimulatedAnnealingOptimizer
        
        # Create optimizer with current evaluator
        if method == "genetic":
            optimizer = GeneticAlgorithmOptimizer(
                evaluator=self.meta_evaluator.evaluator,
                population_size=20,
                mutation_rate=0.15
            )
        elif method == "simulated_annealing":
            optimizer = SimulatedAnnealingOptimizer(
                evaluator=self.meta_evaluator.evaluator,
                initial_temp=1.0,
                cooling_rate=0.995
            )
        else:
            raise ValueError(f"Unknown optimization method: {method}")
        
        # Run optimization
        optimized_canvas, results = optimizer.optimize(canvas, iterations=iterations)
        
        # Record this optimization for meta-evaluation
        decisions_made = [
            f"Method: {method}",
            f"Iterations: {iterations}",
            f"Final score: {results['final_scores']['overall']:.3f}"
        ]
        
        self.meta_evaluator.record_evaluation(
            canvas_before=canvas,
            canvas_after=optimized_canvas,
            optimization_method=method,
            iterations=iterations,
            decisions_made=decisions_made
        )
        
        self.optimization_count += 1
        
        # Add evolution status to results
        results['evolution_status'] = {
            'total_evaluations': self.meta_evaluator.current_evaluation_count,
            'checkpoints_completed': len(self.meta_evaluator.checkpoint_history),
            'next_checkpoint_in': 1000 - (self.meta_evaluator.current_evaluation_count % 1000)
        }
        
        return optimized_canvas, results
    
    def batch_optimize_with_evolution(self, canvases: List[Canvas], 
                                     total_iterations: int = 10000) -> Dict:
        """
        Optimize multiple canvases over many iterations to trigger evolution
        
        Args:
            canvases: List of canvases to optimize
            total_iterations: Total optimization iterations to run
        
        Returns:
            Results dictionary with optimized canvases and evolution history
        """
        
        print(f"\n{'='*60}")
        print(f"BATCH OPTIMIZATION WITH EVOLUTION")
        print(f"Target iterations: {total_iterations}")
        print(f"Expected checkpoints: {total_iterations // 1000}")
        print(f"{'='*60}\n")
        
        results = {
            'optimized_canvases': [],
            'evolution_history': [],
            'final_report': None
        }
        
        iterations_per_canvas = max(50, total_iterations // (len(canvases) * 10))
        
        canvas_idx = 0
        while self.meta_evaluator.current_evaluation_count < total_iterations:
            # Select canvas to optimize
            canvas = canvases[canvas_idx % len(canvases)]
            
            # Alternate between optimization methods
            methods = ['genetic', 'simulated_annealing']
            method = methods[(canvas_idx // len(canvases)) % len(methods)]
            
            # Optimize
            optimized, opt_results = self.optimize_with_evolution(
                canvas=canvas,
                method=method,
                iterations=iterations_per_canvas
            )
            
            results['optimized_canvases'].append({
                'original': canvas,
                'optimized': optimized,
                'results': opt_results
            })
            
            canvas_idx += 1
            
            # Show progress
            progress = self.meta_evaluator.current_evaluation_count / total_iterations
            print(f"Progress: {progress:.1%} ({self.meta_evaluator.current_evaluation_count}/{total_iterations})")
        
        # Generate final evolution report
        results['final_report'] = self.meta_evaluator.generate_evolution_report()
        results['evolution_history'] = self.meta_evaluator.checkpoint_history
        
        print("\n" + results['final_report'])
        
        return results


def demonstrate_evolving_evaluator(api_key: str):
    """
    Demonstrate the evolving evaluator system
    
    Args:
        api_key: OpenAI API key
    """
    
    print("\n" + "="*60)
    print("EVOLVING EVALUATOR DEMONSTRATION")
    print("="*60 + "\n")
    
    # Create optimizer with evolution
    optimizer = AdaptiveUIOptimizer(api_key)
    
    # Generate test canvases
    from generators import UIGenerator
    generator = UIGenerator()
    
    test_canvases = []
    print("Generating test canvases...")
    
    # Create diverse test cases
    for i in range(5):
        if i == 0:
            canvas = generator.generate_random_layout(n_elements=6)
        elif i == 1:
            canvas = generator.generate_grid_layout(rows=2, cols=3)
        elif i == 2:
            canvas = generator.generate_flow_layout(n_elements=5)
        elif i == 3:
            canvas = generator.generate_hierarchical_layout(n_sections=3)
        else:
            canvas = generator.generate_random_layout(n_elements=8)
        
        test_canvases.append(canvas)
    
    print(f"Created {len(test_canvases)} test canvases\n")
    
    # Run batch optimization with evolution
    # This will trigger multiple checkpoints and LLM evaluations
    results = optimizer.batch_optimize_with_evolution(
        canvases=test_canvases,
        total_iterations=3000  # Will trigger 3 checkpoints
    )
    
    # Display results
    print("\n" + "="*60)
    print("EVOLUTION COMPLETE")
    print("="*60 + "\n")
    
    print(f"Total optimizations performed: {len(results['optimized_canvases'])}")
    print(f"Checkpoints completed: {len(results['evolution_history'])}")
    
    # Show improvement over time
    if results['evolution_history']:
        first_checkpoint = results['evolution_history'][0]
        last_checkpoint = results['evolution_history'][-1]
        
        print(f"\nImprovement from first to last checkpoint:")
        print(f"  Average improvement: {first_checkpoint.average_improvement:.3f} → {last_checkpoint.average_improvement:.3f}")
        print(f"  Success rate: {first_checkpoint.success_rate:.1%} → {last_checkpoint.success_rate:.1%}")
    
    return results


if __name__ == "__main__":
    # To use this system, provide your OpenAI API key
    print("Meta-Evaluation System with OpenAI Integration")
    print("="*60)
    print("\nTo use this system, you need to provide an OpenAI API key.")
    print("The system will automatically evolve the evaluator every 1000 evaluations")
    print("using GPT-4 Vision to analyze the results and suggest improvements.\n")
    
    # Example usage (replace with your actual API key)
    # api_key = "your-openai-api-key-here"
    # results = demonstrate_evolving_evaluator(api_key)
    
    print("To run the demo, uncomment the lines above and add your API key.")
    print("\nFeatures:")
    print("1. Automatic checkpoint every 1000 evaluations")
    print("2. Visual evidence generation (before/after comparisons)")
    print("3. LLM analysis of evaluator performance")
    print("4. Automatic weight adjustment based on LLM feedback")
    print("5. Evolution tracking and reporting")
    print("6. Continuous improvement through meta-learning")
