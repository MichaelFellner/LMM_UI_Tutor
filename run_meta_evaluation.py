"""
Example script demonstrating the evolving evaluator with OpenAI integration
"""

import os
from models import Canvas, UIElement, ElementType
from generators import UIGenerator
from meta_evaluation import AdaptiveUIOptimizer, MetaEvaluator
import matplotlib.pyplot as plt


def run_evolving_optimization(api_key: str):
    """
    Run a complete example of the evolving optimization system
    
    Args:
        api_key: Your OpenAI API key
    """
    
    print("\n" + "="*70)
    print(" SELF-IMPROVING UI EVALUATOR - POWERED BY OPENAI ")
    print("="*70 + "\n")
    
    # Initialize the adaptive optimizer
    print("Initializing adaptive optimizer with OpenAI integration...")
    optimizer = AdaptiveUIOptimizer(openai_api_key=api_key)
    
    # Create a UI generator
    generator = UIGenerator()
    
    # Generate initial test canvases
    print("\nGenerating diverse test canvases...")
    test_canvases = []
    
    # 1. Random layout
    canvas1 = generator.generate_random_layout(n_elements=7)
    test_canvases.append(("Random Layout", canvas1))
    
    # 2. Grid layout
    canvas2 = generator.generate_grid_layout(rows=3, cols=3)
    test_canvases.append(("Grid Layout", canvas2))
    
    # 3. Flow layout
    canvas3 = generator.generate_flow_layout(n_elements=6)
    test_canvases.append(("Flow Layout", canvas3))
    
    # 4. Hierarchical layout
    canvas4 = generator.generate_hierarchical_layout(n_sections=4)
    test_canvases.append(("Hierarchical Layout", canvas4))
    
    # 5. Dashboard layout
    canvas5 = Canvas(width=800, height=600)
    canvas5.add_element(UIElement(ElementType.HEADER, 0, 0, 800, 60, "#2C3E50"))
    canvas5.add_element(UIElement(ElementType.SIDEBAR, 0, 60, 200, 540, "#34495E"))
    canvas5.add_element(UIElement(ElementType.CARD, 220, 80, 250, 150, "#3498DB"))
    canvas5.add_element(UIElement(ElementType.CARD, 490, 80, 250, 150, "#2ECC71"))
    canvas5.add_element(UIElement(ElementType.CARD, 220, 250, 520, 200, "#E74C3C"))
    test_canvases.append(("Dashboard Layout", canvas5))
    
    print(f"Created {len(test_canvases)} test layouts\n")
    
    # Optimization settings
    total_evaluations_target = 2500  # This will trigger 2 checkpoints
    iterations_per_optimization = 50
    
    print(f"Target: {total_evaluations_target} total evaluations")
    print(f"This will trigger {total_evaluations_target // 1000} evolution checkpoints")
    print(f"Each checkpoint will use OpenAI to analyze and improve the evaluator\n")
    
    print("="*70)
    print(" Starting Optimization Loop ")
    print("="*70 + "\n")
    
    results_history = []
    canvas_index = 0
    
    while optimizer.meta_evaluator.current_evaluation_count < total_evaluations_target:
        # Select next canvas to optimize
        layout_name, canvas = test_canvases[canvas_index % len(test_canvases)]
        
        # Choose optimization method (alternate between methods)
        method = "genetic" if canvas_index % 2 == 0 else "simulated_annealing"
        
        print(f"\nOptimization #{canvas_index + 1}")
        print(f"Layout: {layout_name}")
        print(f"Method: {method}")
        print(f"Current evaluations: {optimizer.meta_evaluator.current_evaluation_count}")
        
        # Run optimization
        optimized_canvas, results = optimizer.optimize_with_evolution(
            canvas=canvas,
            method=method,
            iterations=iterations_per_optimization
        )
        
        # Store results
        results_history.append({
            'optimization_num': canvas_index + 1,
            'layout_name': layout_name,
            'method': method,
            'initial_score': results['final_scores']['overall'] - results['history'][-1]['best_score'] + results['history'][0]['best_score'],
            'final_score': results['final_scores']['overall'],
            'improvement': results['history'][-1]['best_score'] - results['history'][0]['best_score'],
            'checkpoint_num': len(optimizer.meta_evaluator.checkpoint_history)
        })
        
        # Display progress
        print(f"Improvement: {results_history[-1]['improvement']:.3f}")
        print(f"Final score: {results_history[-1]['final_score']:.3f}")
        
        # Check if we're close to a checkpoint
        evals_until_checkpoint = 1000 - (optimizer.meta_evaluator.current_evaluation_count % 1000)
        if evals_until_checkpoint < 100:
            print(f"\n⚠️  Approaching checkpoint in {evals_until_checkpoint} evaluations...")
        
        canvas_index += 1
    
    print("\n" + "="*70)
    print(" Optimization Complete - Generating Final Report ")
    print("="*70 + "\n")
    
    # Generate evolution report
    evolution_report = optimizer.meta_evaluator.generate_evolution_report()
    print(evolution_report)
    
    # Analyze results
    print("\n" + "="*70)
    print(" Performance Analysis ")
    print("="*70 + "\n")
    
    # Group results by checkpoint
    checkpoints_data = {}
    for result in results_history:
        cp_num = result['checkpoint_num']
        if cp_num not in checkpoints_data:
            checkpoints_data[cp_num] = []
        checkpoints_data[cp_num].append(result)
    
    # Calculate average improvement per checkpoint
    print("Average Improvement by Checkpoint Period:")
    for cp_num in sorted(checkpoints_data.keys()):
        cp_results = checkpoints_data[cp_num]
        avg_improvement = sum(r['improvement'] for r in cp_results) / len(cp_results)
        print(f"  Checkpoint {cp_num}: {avg_improvement:.3f} average improvement")
    
    # Show method comparison
    print("\nPerformance by Optimization Method:")
    for method in ["genetic", "simulated_annealing"]:
        method_results = [r for r in results_history if r['method'] == method]
        if method_results:
            avg_improvement = sum(r['improvement'] for r in method_results) / len(method_results)
            print(f"  {method}: {avg_improvement:.3f} average improvement")
    
    # Create visualization
    print("\nGenerating performance visualization...")
    create_performance_visualization(results_history, optimizer.meta_evaluator)
    
    return results_history, optimizer


def create_performance_visualization(results_history, meta_evaluator):
    """Create a visualization showing the evolution of the evaluator"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Improvement over time
    ax1 = axes[0, 0]
    improvements = [r['improvement'] for r in results_history]
    ax1.plot(improvements, 'b-', alpha=0.6)
    ax1.plot(smooth_curve(improvements, 5), 'b-', linewidth=2, label='Smoothed')
    
    # Mark checkpoint boundaries
    for checkpoint in meta_evaluator.checkpoint_history:
        checkpoint_idx = next((i for i, r in enumerate(results_history) 
                              if r['checkpoint_num'] > len(meta_evaluator.checkpoint_history) - 1), len(results_history))
        ax1.axvline(x=checkpoint_idx, color='r', linestyle='--', alpha=0.5)
    
    ax1.set_xlabel('Optimization Number')
    ax1.set_ylabel('Improvement Score')
    ax1.set_title('Improvement Over Time (Red lines = Checkpoints)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Final scores over time
    ax2 = axes[0, 1]
    final_scores = [r['final_score'] for r in results_history]
    ax2.plot(final_scores, 'g-', alpha=0.6)
    ax2.plot(smooth_curve(final_scores, 5), 'g-', linewidth=2)
    ax2.set_xlabel('Optimization Number')
    ax2.set_ylabel('Final Score')
    ax2.set_title('Final Scores Over Time')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: LLM Effectiveness Scores
    ax3 = axes[1, 0]
    if meta_evaluator.meta_metrics['llm_feedback_scores']:
        checkpoints = range(1, len(meta_evaluator.meta_metrics['llm_feedback_scores']) + 1)
        ax3.bar(checkpoints, meta_evaluator.meta_metrics['llm_feedback_scores'], color='purple', alpha=0.7)
        ax3.set_xlabel('Checkpoint Number')
        ax3.set_ylabel('LLM Effectiveness Score (1-10)')
        ax3.set_title('LLM Evaluation of Evaluator Performance')
        ax3.set_ylim([0, 10])
        ax3.grid(True, alpha=0.3)
    
    # Plot 4: Metric weight evolution
    ax4 = axes[1, 1]
    if meta_evaluator.checkpoint_history:
        metrics_to_plot = list(meta_evaluator.adaptive_config['metric_weights'].keys())[:5]  # Top 5 metrics
        
        for metric in metrics_to_plot:
            weights = []
            for checkpoint in meta_evaluator.checkpoint_history:
                if metric in checkpoint.evaluator_config['metric_weights']:
                    weights.append(checkpoint.evaluator_config['metric_weights'][metric])
            
            if weights:
                ax4.plot(range(1, len(weights) + 1), weights, 'o-', label=metric, alpha=0.7)
        
        ax4.set_xlabel('Checkpoint Number')
        ax4.set_ylabel('Weight')
        ax4.set_title('Evolution of Metric Weights')
        ax4.legend(loc='best', fontsize=8)
        ax4.grid(True, alpha=0.3)
    
    plt.suptitle('Evaluator Evolution Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save the figure
    filename = 'evaluator_evolution.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Visualization saved to {filename}")
    
    plt.show()


def smooth_curve(values, window_size):
    """Apply moving average smoothing to a curve"""
    import numpy as np
    if len(values) < window_size:
        return values
    
    smoothed = []
    for i in range(len(values)):
        start = max(0, i - window_size // 2)
        end = min(len(values), i + window_size // 2 + 1)
        smoothed.append(np.mean(values[start:end]))
    
    return smoothed


def main():
    """Main function to run the evolving evaluator demo"""
    
    print("\n" + "="*70)
    print(" SELF-IMPROVING UI EVALUATOR WITH OPENAI ")
    print("="*70)
    print("\nThis system will:")
    print("1. Optimize UI layouts using various methods")
    print("2. Every 1000 evaluations, generate a visual report")
    print("3. Send the report to OpenAI for analysis")
    print("4. Automatically adjust the evaluator based on AI feedback")
    print("5. Continue optimizing with the improved evaluator")
    print("\nThe evaluator literally gets better at its job over time!")
    
    # Check for API key
    api_key = os.environ.get('OPENAI_API_KEY')
    
    if not api_key:
        print("\n⚠️  No OpenAI API key found!")
        print("Please set your API key in one of these ways:")
        print("1. Environment variable: export OPENAI_API_KEY='your-key-here'")
        print("2. Direct input below")
        
        api_key = input("\nEnter your OpenAI API key (or press Enter to skip): ").strip()
        
        if not api_key:
            print("\nRunning in demo mode without OpenAI integration.")
            print("The evaluator will not evolve based on AI feedback.")
            return
    
    # Run the evolving optimization
    try:
        results, optimizer = run_evolving_optimization(api_key)
        
        print("\n" + "="*70)
        print(" Summary ")
        print("="*70)
        print(f"\nTotal optimizations performed: {len(results)}")
        print(f"Total evaluations: {optimizer.meta_evaluator.current_evaluation_count}")
        print(f"Checkpoints completed: {len(optimizer.meta_evaluator.checkpoint_history)}")
        
        if optimizer.meta_evaluator.meta_metrics['llm_feedback_scores']:
            avg_effectiveness = sum(optimizer.meta_evaluator.meta_metrics['llm_feedback_scores']) / len(optimizer.meta_evaluator.meta_metrics['llm_feedback_scores'])
            print(f"Average LLM effectiveness score: {avg_effectiveness:.1f}/10")
        
        print("\nThe evaluator has successfully evolved based on AI feedback!")
        print("Check 'evaluator_evolution.png' for a visual analysis.")
        
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        print("Please check your API key and try again.")


if __name__ == "__main__":
    main()
