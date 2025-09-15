"""
Enhanced Main Script for Advanced Recursive UI System
Demonstrates improved evaluation and learning capabilities
"""
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple
import json
import time
from datetime import datetime

# Import the improved modules
from models import Canvas, UIElement, ElementType
from advanced_evaluation import AdvancedUIEvaluator, MultiObjectiveEvaluator
from advanced_models import (
    UIGeneratorNetwork, PPOAgent, UIEnvironment, 
    HierarchicalRLSystem, create_advanced_ui_system
)
from generators import UIGenerator
from optimization import GeneticAlgorithmOptimizer, SimulatedAnnealingOptimizer
from visualizations import UIVisualizer


class AdvancedUITrainer:
    """Advanced training system for UI generation"""
    
    def __init__(self):
        self.system = create_advanced_ui_system()
        self.visualizer = UIVisualizer()
        self.training_history = []
        
    def train_with_ppo(self, episodes: int = 1000, save_interval: int = 100):
        """Train the UI generator using PPO reinforcement learning"""
        print("Starting PPO Training...")
        env = self.system['environment']
        agent = self.system['ppo_agent']
        
        episode_rewards = []
        best_reward = -float('inf')
        best_canvas = None
        
        for episode in range(episodes):
            state = env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                # Select action
                action, log_prob, value = agent.select_action(state)
                
                # Take action
                next_state, reward, done, info = env.step(action)
                
                # Store transition
                agent.store_transition(state, action, log_prob, reward, next_state, done, value)
                
                state = next_state
                episode_reward += reward
            
            # Update agent
            agent.update()
            
            episode_rewards.append(episode_reward)
            
            # Track best design
            if episode_reward > best_reward:
                best_reward = episode_reward
                best_canvas = env.canvas
            
            # Print progress
            if episode % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                print(f"Episode {episode}: Avg Reward = {avg_reward:.3f}, Best = {best_reward:.3f}")
                
            # Save checkpoint
            if episode % save_interval == 0 and episode > 0:
                self._save_checkpoint(episode, agent, best_canvas)
        
        return best_canvas, episode_rewards
    
    def train_hierarchical_system(self, training_specs: List[Dict], epochs: int = 50):
        """Train the hierarchical RL system"""
        print("Starting Hierarchical System Training...")
        hierarchical_system = self.system['hierarchical_system']
        
        training_results = []
        
        for epoch in range(epochs):
            epoch_results = []
            
            for spec in training_specs:
                # Generate layout using current policy
                canvas = hierarchical_system.generate_layout(spec)
                
                # Evaluate
                scores = self.system['evaluator'].evaluate(canvas)
                
                epoch_results.append({
                    'spec': spec,
                    'canvas': canvas,
                    'scores': scores
                })
            
            # Calculate average scores
            avg_overall = np.mean([r['scores']['overall'] for r in epoch_results])
            
            training_results.append({
                'epoch': epoch,
                'avg_overall': avg_overall,
                'results': epoch_results
            })
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Average Score = {avg_overall:.3f}")
        
        return training_results
    
    def run_multi_objective_optimization(self, initial_canvas: Canvas, 
                                        objectives: List[str] = None,
                                        population_size: int = 50,
                                        generations: int = 100):
        """Run multi-objective optimization to find Pareto-optimal designs"""
        print("Starting Multi-Objective Optimization...")
        
        if objectives is None:
            objectives = ['alignment', 'balance', 'visual_saliency', 'color_harmony']
        
        multi_evaluator = MultiObjectiveEvaluator(objectives)
        
        # Initialize population
        population = [self._mutate_canvas(initial_canvas) for _ in range(population_size)]
        
        pareto_history = []
        
        for generation in range(generations):
            # Evaluate population
            results = multi_evaluator.evaluate_pareto(population)
            
            # Extract Pareto frontier
            pareto_designs = [(d, s) for d, s, is_pareto in results if is_pareto]
            pareto_history.append(len(pareto_designs))
            
            if generation % 20 == 0:
                print(f"Generation {generation}: Pareto Frontier Size = {len(pareto_designs)}")
            
            # Create next generation
            new_population = []
            
            # Keep Pareto optimal solutions
            for design, _ in pareto_designs:
                new_population.append(design)
            
            # Fill rest with offspring
            while len(new_population) < population_size:
                # Tournament selection
                parent1 = self._tournament_select(results)
                parent2 = self._tournament_select(results)
                
                # Crossover and mutation
                child = self._crossover(parent1, parent2)
                child = self._mutate_canvas(child)
                
                new_population.append(child)
            
            population = new_population[:population_size]
        
        # Final evaluation
        final_results = multi_evaluator.evaluate_pareto(population)
        pareto_optimal = [(d, s) for d, s, is_pareto in final_results if is_pareto]
        
        return pareto_optimal, pareto_history
    
    def benchmark_evaluators(self, test_canvases: List[Canvas]):
        """Benchmark different evaluation methods"""
        print("Benchmarking Evaluators...")
        
        # Traditional evaluator
        from evaluation import UIEvaluator
        traditional_evaluator = UIEvaluator()
        
        # Advanced evaluator
        advanced_evaluator = self.system['evaluator']
        
        results = []
        
        for i, canvas in enumerate(test_canvases):
            print(f"Evaluating canvas {i+1}/{len(test_canvases)}...")
            
            # Traditional evaluation
            start_time = time.time()
            trad_scores = traditional_evaluator.evaluate(canvas)
            trad_time = time.time() - start_time
            
            # Advanced evaluation
            start_time = time.time()
            adv_scores = advanced_evaluator.evaluate(canvas)
            adv_time = time.time() - start_time
            
            results.append({
                'canvas_id': i,
                'traditional_scores': trad_scores,
                'traditional_time': trad_time,
                'advanced_scores': adv_scores,
                'advanced_time': adv_time
            })
        
        # Analyze results
        avg_trad_time = np.mean([r['traditional_time'] for r in results])
        avg_adv_time = np.mean([r['advanced_time'] for r in results])
        
        print(f"\nBenchmark Results:")
        print(f"Traditional Evaluator: {avg_trad_time:.4f}s per canvas")
        print(f"Advanced Evaluator: {avg_adv_time:.4f}s per canvas")
        print(f"Advanced evaluator is {avg_adv_time/avg_trad_time:.2f}x slower but provides {len(adv_scores)} metrics vs {len(trad_scores)}")
        
        return results
    
    def generate_comparison_report(self, canvases: Dict[str, Canvas]):
        """Generate comprehensive comparison report for different approaches"""
        print("Generating Comparison Report...")
        
        evaluator = self.system['evaluator']
        report = {
            'timestamp': datetime.now().isoformat(),
            'methods': {},
            'comparative_analysis': {}
        }
        
        # Evaluate each canvas
        for method_name, canvas in canvases.items():
            scores = evaluator.evaluate(canvas)
            
            report['methods'][method_name] = {
                'scores': scores,
                'element_count': len(canvas.elements),
                'canvas_size': (canvas.width, canvas.height)
            }
        
        # Comparative analysis
        all_scores = {method: data['scores'] for method, data in report['methods'].items()}
        
        # Find best method for each metric
        metrics = list(next(iter(all_scores.values())).keys())
        for metric in metrics:
            metric_scores = {method: scores.get(metric, 0) for method, scores in all_scores.items()}
            best_method = max(metric_scores, key=metric_scores.get)
            report['comparative_analysis'][metric] = {
                'best_method': best_method,
                'best_score': metric_scores[best_method],
                'all_scores': metric_scores
            }
        
        return report
    
    def _mutate_canvas(self, canvas: Canvas) -> Canvas:
        """Apply random mutations to a canvas"""
        from copy import deepcopy
        import random
        
        mutated = deepcopy(canvas)
        
        if mutated.elements and random.random() < 0.8:
            # Select random element
            element = random.choice(mutated.elements)
            
            mutation_type = random.choice(['move', 'resize', 'recolor'])
            
            if mutation_type == 'move':
                element.x = max(0, min(mutated.width - element.width,
                                      element.x + random.randint(-30, 30)))
                element.y = max(0, min(mutated.height - element.height,
                                      element.y + random.randint(-30, 30)))
            elif mutation_type == 'resize':
                element.width = max(30, min(200, element.width + random.randint(-20, 20)))
                element.height = max(20, min(150, element.height + random.randint(-20, 20)))
                # Ensure still in bounds
                element.x = min(element.x, mutated.width - element.width)
                element.y = min(element.y, mutated.height - element.height)
            else:  # recolor
                colors = ['#3498DB', '#2ECC71', '#E74C3C', '#F39C12', '#9B59B6', '#1ABC9C']
                element.color = random.choice(colors)
        
        return mutated
    
    def _crossover(self, parent1: Canvas, parent2: Canvas) -> Canvas:
        """Perform crossover between two canvases"""
        from copy import deepcopy
        import random
        
        child = Canvas(width=parent1.width, height=parent1.height)
        
        # Combine elements from both parents
        all_elements = deepcopy(parent1.elements) + deepcopy(parent2.elements)
        random.shuffle(all_elements)
        
        # Add non-overlapping elements
        for element in all_elements[:len(all_elements)//2]:
            child.add_element(element)
        
        return child
    
    def _tournament_select(self, results: List[Tuple], tournament_size: int = 3):
        """Tournament selection for genetic algorithm"""
        import random
        
        tournament = random.sample(results, min(tournament_size, len(results)))
        
        # Select based on overall score
        best = max(tournament, key=lambda x: np.mean(x[1]))
        return best[0]
    
    def _save_checkpoint(self, episode: int, agent, canvas: Canvas):
        """Save training checkpoint"""
        import torch
        import os
        
        checkpoint_dir = "checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        checkpoint = {
            'episode': episode,
            'model_state': agent.policy.state_dict(),
            'optimizer_state': agent.optimizer.state_dict(),
            'canvas': canvas.to_dict() if canvas else None
        }
        
        path = f"{checkpoint_dir}/checkpoint_episode_{episode}.pt"
        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")


def demonstrate_improvements():
    """Demonstrate the improvements in evaluation and learning"""
    print("=" * 60)
    print("RECURSIVE UI SYSTEM - ADVANCED DEMONSTRATION")
    print("=" * 60)
    
    trainer = AdvancedUITrainer()
    generator = UIGenerator()
    
    # 1. Generate test canvases using different methods
    print("\n1. Generating Test Canvases...")
    test_canvases = {}
    
    # Random generation
    random_canvas = generator.generate_random_layout(n_elements=8)
    test_canvases['Random'] = random_canvas
    
    # Grid layout
    grid_canvas = generator.generate_grid_layout(rows=2, cols=3)
    test_canvases['Grid'] = grid_canvas
    
    # Hierarchical layout
    hierarchical_req = {
        'n_elements': 7,
        'element_types': [ElementType.HEADER, ElementType.NAVBAR, ElementType.SIDEBAR,
                         ElementType.CARD, ElementType.CARD, ElementType.BUTTON, ElementType.FOOTER],
        'prefer_hierarchy': 0.9
    }
    hierarchical_canvas = trainer.system['hierarchical_system'].generate_layout(hierarchical_req)
    test_canvases['Hierarchical'] = hierarchical_canvas
    
    # 2. Benchmark evaluators
    print("\n2. Benchmarking Evaluation Systems...")
    benchmark_results = trainer.benchmark_evaluators(list(test_canvases.values()))
    
    # 3. Multi-objective optimization
    print("\n3. Running Multi-Objective Optimization...")
    pareto_designs, pareto_history = trainer.run_multi_objective_optimization(
        random_canvas,
        objectives=['alignment', 'balance', 'visual_saliency', 'gestalt_proximity'],
        population_size=30,
        generations=50
    )
    
    print(f"Found {len(pareto_designs)} Pareto-optimal designs")
    
    # Add best Pareto design to test canvases
    if pareto_designs:
        best_pareto = max(pareto_designs, key=lambda x: np.mean(x[1]))
        test_canvases['Pareto_Optimal'] = best_pareto[0]
    
    # 4. Optimize with genetic algorithm using advanced evaluator
    print("\n4. Optimizing with Genetic Algorithm (Advanced Evaluation)...")
    ga_optimizer = GeneticAlgorithmOptimizer(
        population_size=20,
        mutation_rate=0.15,
        evaluator=trainer.system['evaluator']
    )
    optimized_canvas, ga_results = ga_optimizer.optimize(random_canvas, iterations=50)
    test_canvases['GA_Optimized'] = optimized_canvas
    
    # 5. Train with PPO (abbreviated for demo)
    print("\n5. Training with PPO (abbreviated)...")
    ppo_canvas, ppo_rewards = trainer.train_with_ppo(episodes=100)
    if ppo_canvas:
        test_canvases['PPO_Trained'] = ppo_canvas
    
    # 6. Generate comparison report
    print("\n6. Generating Comprehensive Comparison Report...")
    report = trainer.generate_comparison_report(test_canvases)
    
    # 7. Display results
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    
    for method, data in report['methods'].items():
        print(f"\n{method}:")
        print(f"  Overall Score: {data['scores'].get('overall', 0):.3f}")
        print(f"  Element Count: {data['element_count']}")
        
        # Show top 3 metrics
        sorted_scores = sorted(data['scores'].items(), key=lambda x: x[1], reverse=True)
        print("  Top Metrics:")
        for metric, score in sorted_scores[:3]:
            if metric != 'overall':
                print(f"    - {metric}: {score:.3f}")
    
    print("\n" + "=" * 60)
    print("BEST PERFORMERS BY METRIC")
    print("=" * 60)
    
    for metric, analysis in report['comparative_analysis'].items():
        if metric != 'overall':
            print(f"{metric:20s}: {analysis['best_method']:15s} (score: {analysis['best_score']:.3f})")
    
    # 8. Visualize best designs
    print("\n8. Visualizing Top Designs...")
    visualizer = UIVisualizer()
    
    # Find top 3 methods by overall score
    method_scores = [(method, data['scores'].get('overall', 0)) 
                    for method, data in report['methods'].items()]
    top_methods = sorted(method_scores, key=lambda x: x[1], reverse=True)[:3]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for i, (method, score) in enumerate(top_methods):
        canvas = test_canvases[method]
        visualizer.visualize_canvas(canvas, ax=axes[i], title=f"{method}\nScore: {score:.3f}")
    
    plt.tight_layout()
    plt.savefig('advanced_ui_comparison.png', dpi=150, bbox_inches='tight')
    print("Saved visualization to 'advanced_ui_comparison.png'")
    
    # 9. Save detailed report
    with open('advanced_ui_report.json', 'w') as f:
        # Convert numpy values to Python types for JSON serialization
        json_report = json.dumps(report, default=lambda x: float(x) if isinstance(x, np.number) else str(x), indent=2)
        f.write(json_report)
    print("Saved detailed report to 'advanced_ui_report.json'")
    
    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETE")
    print("=" * 60)
    print("\nKey Improvements Demonstrated:")
    print("1. Neural network-based evaluation with attention mechanisms")
    print("2. Perceptual metrics based on human visual perception")
    print("3. Gestalt principles evaluation")
    print("4. Multi-objective Pareto optimization")
    print("5. PPO reinforcement learning for UI generation")
    print("6. Hierarchical RL system with strategy selection")
    print("7. Transformer-based UI element generation")
    print("8. Graph neural networks for relationship modeling")
    
    return report, test_canvases


if __name__ == "__main__":
    # Run the demonstration
    report, canvases = demonstrate_improvements()
    
    # Additional analysis
    print("\n" + "=" * 60)
    print("ADDITIONAL INSIGHTS")
    print("=" * 60)
    
    # Calculate improvement percentages
    if 'Random' in report['methods'] and 'PPO_Trained' in report['methods']:
        random_score = report['methods']['Random']['scores'].get('overall', 0)
        ppo_score = report['methods']['PPO_Trained']['scores'].get('overall', 0)
        improvement = ((ppo_score - random_score) / random_score) * 100
        print(f"\nPPO Training Improvement: {improvement:.1f}% over random generation")
    
    if 'Random' in report['methods'] and 'GA_Optimized' in report['methods']:
        random_score = report['methods']['Random']['scores'].get('overall', 0)
        ga_score = report['methods']['GA_Optimized']['scores'].get('overall', 0)
        improvement = ((ga_score - random_score) / random_score) * 100
        print(f"GA Optimization Improvement: {improvement:.1f}% over random generation")
    
    # Show which method is best for different use cases
    print("\n" + "=" * 60)
    print("RECOMMENDATIONS BY USE CASE")
    print("=" * 60)
    
    print("\nFor Clean, Aligned Layouts:")
    alignment_best = report['comparative_analysis'].get('alignment', {}).get('best_method', 'Unknown')
    print(f"  Recommended: {alignment_best}")
    
    print("\nFor Visually Appealing Designs:")
    if 'visual_saliency' in report['comparative_analysis']:
        saliency_best = report['comparative_analysis']['visual_saliency']['best_method']
        print(f"  Recommended: {saliency_best}")
    
    print("\nFor Balanced Compositions:")
    balance_best = report['comparative_analysis'].get('balance', {}).get('best_method', 'Unknown')
    print(f"  Recommended: {balance_best}")
    
    print("\n" + "=" * 60)
    print("System ready for production use!")
    print("=" * 60)
