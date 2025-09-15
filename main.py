"""
Main module for the Recursive UI Generation System
"""
import random
import numpy as np
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt

from models import Canvas, UIElement, ElementType, DesignPattern
from generators import (
    RandomUIGenerator, 
    GridUIGenerator, 
    HierarchicalUIGenerator,
    PatternBasedGenerator,
    RecursiveUIGenerator
)
from evaluation import UIEvaluator, ComputerVisionEvaluator
from optimization import (
    GeneticAlgorithmOptimizer,
    SimulatedAnnealingOptimizer,
    ReinforcementLearningOptimizer
)
from visualizations import UIVisualizer


class RecursiveUISystem:
    """Main system for generating and optimizing UI designs"""
    
    def __init__(self, canvas_width: int = 800, canvas_height: int = 600):
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        
        # Initialize components
        self.generators = {
            'random': RandomUIGenerator(canvas_width, canvas_height),
            'grid': GridUIGenerator(canvas_width, canvas_height),
            'hierarchical': HierarchicalUIGenerator(canvas_width, canvas_height),
            'pattern': PatternBasedGenerator(canvas_width, canvas_height),
            'recursive': RecursiveUIGenerator(canvas_width, canvas_height)
        }
        
        self.evaluator = UIEvaluator()
        self.cv_evaluator = ComputerVisionEvaluator()
        self.visualizer = UIVisualizer()
        
        self.optimizers = {
            'genetic': GeneticAlgorithmOptimizer(evaluator=self.evaluator),
            'annealing': SimulatedAnnealingOptimizer(evaluator=self.evaluator),
            'reinforcement': ReinforcementLearningOptimizer(evaluator=self.evaluator)
        }
    
    def generate(self, method: str = 'hierarchical', num_elements: int = 10) -> Canvas:
        """Generate a UI design using specified method"""
        if method not in self.generators:
            raise ValueError(f"Unknown generation method: {method}")
        
        generator = self.generators[method]
        return generator.generate(num_elements)
    
    def evaluate(self, canvas: Canvas) -> Dict[str, float]:
        """Evaluate a UI design"""
        return self.evaluator.evaluate(canvas)
    
    def optimize(self, canvas: Canvas, method: str = 'genetic', 
                 iterations: int = 100) -> Tuple[Canvas, Dict]:
        """Optimize a UI design using specified method"""
        if method not in self.optimizers:
            raise ValueError(f"Unknown optimization method: {method}")
        
        optimizer = self.optimizers[method]
        return optimizer.optimize(canvas, iterations)
    
    def generate_and_optimize(self, generation_method: str = 'hierarchical',
                             optimization_method: str = 'genetic',
                             num_elements: int = 10,
                             iterations: int = 100) -> Tuple[Canvas, Canvas, Dict]:
        """Generate and then optimize a UI design"""
        # Generate initial design
        initial_canvas = self.generate(generation_method, num_elements)
        initial_scores = self.evaluate(initial_canvas)
        
        # Optimize
        optimized_canvas, optimization_results = self.optimize(
            initial_canvas, optimization_method, iterations
        )
        
        return initial_canvas, optimized_canvas, {
            'initial_scores': initial_scores,
            'optimization_results': optimization_results
        }
    
    def compare_generators(self, num_elements: int = 10) -> Dict:
        """Compare all generation methods"""
        results = {}
        canvases = []
        
        for method_name, generator in self.generators.items():
            canvas = generator.generate(num_elements)
            scores = self.evaluate(canvas)
            
            results[method_name] = {
                'canvas': canvas,
                'scores': scores
            }
            canvases.append(canvas)
        
        # Visualize all
        titles = [f"{method}\n(Score: {results[method]['scores']['overall']:.3f})" 
                 for method in results.keys()]
        fig = self.visualizer.visualize_multiple(canvases, titles)
        
        return results
    
    def compare_optimizers(self, initial_canvas: Canvas = None, 
                          iterations: int = 100) -> Dict:
        """Compare all optimization methods"""
        if initial_canvas is None:
            initial_canvas = self.generate('hierarchical', 10)
        
        results = {}
        
        for method_name, optimizer in self.optimizers.items():
            # Reset optimizer
            optimizer.best_canvas = None
            optimizer.best_score = -float('inf')
            optimizer.history = []
            
            # Optimize
            optimized_canvas, opt_results = optimizer.optimize(initial_canvas, iterations)
            
            results[method_name] = {
                'canvas': optimized_canvas,
                'results': opt_results,
                'improvement': opt_results['final_scores']['overall'] - self.evaluate(initial_canvas)['overall']
            }
        
        return results
    
    def recursive_generation(self, depth: int = 3, base_elements: int = 5) -> List[Canvas]:
        """Generate UI designs recursively with increasing complexity"""
        canvases = []
        current_canvas = Canvas(width=self.canvas_width, height=self.canvas_height)
        
        for level in range(depth):
            # Generate elements for this level
            num_elements = base_elements * (2 ** level)
            
            # Use recursive generator
            generator = RecursiveUIGenerator(
                self.canvas_width, 
                self.canvas_height,
                min_size=max(30, 200 // (2 ** level)),
                split_probability=0.7 - (level * 0.1)
            )
            
            new_canvas = generator.generate(num_elements)
            
            # Evaluate and optimize
            scores = self.evaluate(new_canvas)
            
            if scores['overall'] < 0.5:  # If score is too low, optimize
                optimizer = SimulatedAnnealingOptimizer(evaluator=self.evaluator)
                new_canvas, _ = optimizer.optimize(new_canvas, iterations=50)
            
            canvases.append(new_canvas)
        
        return canvases
    
    def adaptive_generation(self, target_scores: Dict[str, float] = None,
                          max_attempts: int = 50) -> Canvas:
        """Generate UI that meets target score criteria"""
        if target_scores is None:
            target_scores = {
                'alignment': 0.7,
                'balance': 0.7,
                'density': 0.6,
                'consistency': 0.7
            }
        
        best_canvas = None
        best_distance = float('inf')
        
        for attempt in range(max_attempts):
            # Try different generators
            method = random.choice(list(self.generators.keys()))
            canvas = self.generate(method, random.randint(5, 15))
            
            # Evaluate
            scores = self.evaluate(canvas)
            
            # Calculate distance from target
            distance = sum(abs(scores.get(metric, 0) - target) 
                         for metric, target in target_scores.items())
            
            if distance < best_distance:
                best_distance = distance
                best_canvas = canvas
                
                # If close enough, optimize and return
                if distance < 0.2:
                    optimizer = SimulatedAnnealingOptimizer(evaluator=self.evaluator)
                    optimized, _ = optimizer.optimize(best_canvas, iterations=50)
                    return optimized
        
        return best_canvas


def example_basic_generation():
    """Example: Generate basic UI designs"""
    print("=== Basic UI Generation Example ===")
    
    system = RecursiveUISystem()
    
    # Generate using different methods
    methods = ['random', 'grid', 'hierarchical', 'pattern', 'recursive']
    
    for method in methods:
        print(f"\nGenerating with {method} method...")
        canvas = system.generate(method, num_elements=10)
        scores = system.evaluate(canvas)
        
        print(f"  Elements: {len(canvas.elements)}")
        print(f"  Overall Score: {scores['overall']:.3f}")
        for metric, score in scores.items():
            if metric != 'overall':
                print(f"    {metric}: {score:.3f}")
        
        # Visualize
        fig = system.visualizer.visualize(canvas, 
                                         title=f"{method.capitalize()} Generation",
                                         scores=scores)
        plt.show()


def example_optimization():
    """Example: Optimize UI designs"""
    print("=== UI Optimization Example ===")
    
    system = RecursiveUISystem()
    
    # Generate initial design
    print("Generating initial design...")
    initial_canvas = system.generate('hierarchical', num_elements=12)
    initial_scores = system.evaluate(initial_canvas)
    print(f"Initial Overall Score: {initial_scores['overall']:.3f}")
    
    # Try different optimizers
    optimizers = ['genetic', 'annealing', 'reinforcement']
    
    for optimizer in optimizers:
        print(f"\nOptimizing with {optimizer}...")
        optimized_canvas, results = system.optimize(initial_canvas, optimizer, iterations=100)
        final_scores = results['final_scores']
        
        improvement = final_scores['overall'] - initial_scores['overall']
        print(f"  Final Score: {final_scores['overall']:.3f}")
        print(f"  Improvement: {improvement:+.3f}")
        
        # Visualize comparison
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Initial
        system.visualizer._draw_canvas(ax1, initial_canvas)
        ax1.set_title(f"Initial (Score: {initial_scores['overall']:.3f})")
        
        # Optimized
        system.visualizer._draw_canvas(ax2, optimized_canvas)
        ax2.set_title(f"{optimizer.capitalize()} Optimized (Score: {final_scores['overall']:.3f})")
        
        plt.tight_layout()
        plt.show()


def example_recursive_generation():
    """Example: Recursive UI generation with increasing complexity"""
    print("=== Recursive Generation Example ===")
    
    system = RecursiveUISystem()
    
    print("Generating recursive UI hierarchy...")
    canvases = system.recursive_generation(depth=4, base_elements=3)
    
    # Visualize evolution
    titles = [f"Level {i+1} ({len(c.elements)} elements)" 
             for i, c in enumerate(canvases)]
    
    fig = system.visualizer.visualize_multiple(canvases, titles)
    plt.suptitle("Recursive UI Generation", fontsize=16)
    plt.show()
    
    # Create animation
    print("Creating animation...")
    system.visualizer.create_animation(canvases, "recursive_evolution.gif")
    print("Animation saved as 'recursive_evolution.gif'")


def example_adaptive_generation():
    """Example: Generate UI that meets specific criteria"""
    print("=== Adaptive Generation Example ===")
    
    system = RecursiveUISystem()
    
    # Define target criteria
    target_scores = {
        'alignment': 0.8,
        'balance': 0.75,
        'density': 0.5,
        'consistency': 0.7,
        'whitespace': 0.6
    }
    
    print("Target scores:")
    for metric, target in target_scores.items():
        print(f"  {metric}: {target:.2f}")
    
    print("\nGenerating adaptive UI...")
    canvas = system.adaptive_generation(target_scores, max_attempts=30)
    
    # Evaluate result
    scores = system.evaluate(canvas)
    
    print("\nAchieved scores:")
    for metric, target in target_scores.items():
        achieved = scores.get(metric, 0)
        diff = achieved - target
        print(f"  {metric}: {achieved:.3f} (target: {target:.2f}, diff: {diff:+.3f})")
    
    print(f"\nOverall Score: {scores['overall']:.3f}")
    
    # Visualize
    fig = system.visualizer.visualize(canvas, 
                                     title="Adaptive Generation Result",
                                     scores=scores)
    plt.show()


def example_comparison():
    """Example: Compare different generation and optimization methods"""
    print("=== Method Comparison Example ===")
    
    system = RecursiveUISystem()
    
    print("Comparing generation methods...")
    gen_results = system.compare_generators(num_elements=10)
    
    print("\nGeneration Method Scores:")
    for method, data in gen_results.items():
        print(f"  {method}: {data['scores']['overall']:.3f}")
    
    # Find best initial canvas
    best_method = max(gen_results.items(), 
                     key=lambda x: x[1]['scores']['overall'])
    print(f"\nBest generation method: {best_method[0]}")
    
    print("\nComparing optimization methods...")
    initial_canvas = best_method[1]['canvas']
    opt_results = system.compare_optimizers(initial_canvas, iterations=100)
    
    print("\nOptimization Results:")
    for method, data in opt_results.items():
        print(f"  {method}:")
        print(f"    Final Score: {data['results']['final_scores']['overall']:.3f}")
        print(f"    Improvement: {data['improvement']:+.3f}")


def example_custom_pattern():
    """Example: Create and use custom design patterns"""
    print("=== Custom Pattern Example ===")
    
    # Create custom pattern
    dashboard_pattern = DesignPattern(
        name="Dashboard",
        description="A dashboard layout with widgets",
        elements=[
            # Header
            {'type': 'header', 'x': 0, 'y': 0, 'width': 800, 'height': 60, 'color': '#2C3E50'},
            # Sidebar
            {'type': 'sidebar', 'x': 0, 'y': 60, 'width': 200, 'height': 540, 'color': '#34495E'},
            # Widget 1
            {'type': 'card', 'x': 220, 'y': 80, 'width': 250, 'height': 150, 'color': '#3498DB'},
            # Widget 2
            {'type': 'card', 'x': 490, 'y': 80, 'width': 250, 'height': 150, 'color': '#2ECC71'},
            # Widget 3
            {'type': 'card', 'x': 220, 'y': 250, 'width': 250, 'height': 150, 'color': '#E74C3C'},
            # Widget 4
            {'type': 'card', 'x': 490, 'y': 250, 'width': 250, 'height': 150, 'color': '#F39C12'},
            # Main content
            {'type': 'container', 'x': 220, 'y': 420, 'width': 520, 'height': 160, 'color': '#95A5A6'}
        ]
    )
    
    # Create canvas with pattern
    canvas = Canvas(width=800, height=600)
    elements = dashboard_pattern.instantiate(0, 0, scale=1.0)
    
    for element in elements:
        canvas.add_element(element)
    
    # Evaluate
    system = RecursiveUISystem()
    scores = system.evaluate(canvas)
    
    print(f"Dashboard Pattern Score: {scores['overall']:.3f}")
    for metric, score in scores.items():
        if metric != 'overall':
            print(f"  {metric}: {score:.3f}")
    
    # Visualize
    fig = system.visualizer.visualize(canvas, 
                                     title="Custom Dashboard Pattern",
                                     scores=scores)
    plt.show()


if __name__ == "__main__":
    # Run examples
    print("Recursive UI Generation System Examples\n")
    print("=" * 50)
    
    # Uncomment the examples you want to run:
    
    # example_basic_generation()
    # example_optimization()
    # example_recursive_generation()
    # example_adaptive_generation()
    # example_comparison()
    # example_custom_pattern()
    
    # Quick demo
    print("\nQuick Demo: Generating and optimizing a UI design...\n")
    
    system = RecursiveUISystem()
    
    # Generate
    canvas = system.generate('hierarchical', num_elements=10)
    initial_scores = system.evaluate(canvas)
    print(f"Initial Score: {initial_scores['overall']:.3f}")
    
    # Optimize
    optimized, results = system.optimize(canvas, 'genetic', iterations=50)
    final_scores = results['final_scores']
    print(f"Optimized Score: {final_scores['overall']:.3f}")
    print(f"Improvement: {final_scores['overall'] - initial_scores['overall']:+.3f}")
    
    # Visualize
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    system.visualizer._draw_canvas(ax1, canvas)
    ax1.set_title(f"Initial (Score: {initial_scores['overall']:.3f})")
    system.visualizer._draw_canvas(ax2, optimized)
    ax2.set_title(f"Optimized (Score: {final_scores['overall']:.3f})")
    plt.tight_layout()
    plt.show()
