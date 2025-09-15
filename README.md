# Recursive UI Generation System

A Python framework for generating, evaluating, and optimizing user interface layouts using various algorithms including genetic algorithms, simulated annealing, and reinforcement learning.

## Project Structure

```
recursiveUI/
├── models.py           # Data models (Canvas, UIElement, DesignPattern)
├── generators.py       # UI generation algorithms
├── evaluation.py       # Evaluation metrics and scoring
├── optimization.py     # Optimization algorithms
├── visualizations.py   # Visualization utilities
├── main.py            # Main system and examples
└── requirements.txt   # Project dependencies
```

## Features

### Generation Methods
- **Random**: Completely random element placement
- **Grid**: Grid-based layout system
- **Hierarchical**: Structured layouts with header, sidebar, footer
- **Pattern-based**: Uses predefined design patterns
- **Recursive**: Recursive subdivision of space

### Evaluation Metrics
- **Alignment**: How well elements align with each other
- **Balance**: Visual weight distribution
- **Density**: Element coverage vs whitespace
- **Consistency**: Uniformity in sizes and spacing
- **Whitespace**: Quality of negative space
- **Hierarchy**: Visual importance structure

### Optimization Algorithms
- **Genetic Algorithm**: Evolution-based optimization
- **Simulated Annealing**: Temperature-based optimization
- **Reinforcement Learning**: Q-learning approach

### Computer Vision Features
- Edge detection analysis
- Corner detection
- Texture analysis
- Symmetry evaluation
- Visual feature extraction

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from main import RecursiveUISystem

# Initialize system
system = RecursiveUISystem(canvas_width=800, canvas_height=600)

# Generate a UI design
canvas = system.generate('hierarchical', num_elements=10)

# Evaluate the design
scores = system.evaluate(canvas)
print(f"Overall Score: {scores['overall']:.3f}")

# Optimize the design
optimized_canvas, results = system.optimize(canvas, 'genetic', iterations=100)
print(f"Optimized Score: {results['final_scores']['overall']:.3f}")

# Visualize
fig = system.visualizer.visualize(optimized_canvas, scores=results['final_scores'])
```

## Examples

### Basic Generation
```python
from main import example_basic_generation
example_basic_generation()
```

### Optimization Comparison
```python
from main import example_optimization
example_optimization()
```

### Recursive Generation
```python
from main import example_recursive_generation
example_recursive_generation()
```

### Adaptive Generation
```python
from main import example_adaptive_generation
example_adaptive_generation()
```

### Custom Patterns
```python
from models import DesignPattern

# Create custom pattern
pattern = DesignPattern(
    name="MyPattern",
    description="Custom layout pattern",
    elements=[
        {'type': 'header', 'x': 0, 'y': 0, 'width': 800, 'height': 60, 'color': '#333'},
        {'type': 'content', 'x': 50, 'y': 100, 'width': 700, 'height': 400, 'color': '#fff'}
    ]
)

# Use pattern
elements = pattern.instantiate(x=0, y=0, scale=1.0)
```

## Module Details

### models.py
- `UIElement`: Individual UI component
- `Canvas`: Container for UI elements
- `DesignPattern`: Reusable design templates
- `ElementType`: Enum of UI element types

### generators.py
- `UIGenerator`: Base class for generators
- `RandomUIGenerator`: Random placement
- `GridUIGenerator`: Grid-based layouts
- `HierarchicalUIGenerator`: Structured layouts
- `PatternBasedGenerator`: Pattern-based generation
- `RecursiveUIGenerator`: Recursive subdivision

### evaluation.py
- `UIEvaluator`: Multi-metric evaluation
- `ComputerVisionEvaluator`: CV-based analysis
- Individual metric functions for each aspect

### optimization.py
- `UIOptimizer`: Base optimization class
- `GeneticAlgorithmOptimizer`: GA-based optimization
- `SimulatedAnnealingOptimizer`: SA-based optimization
- `ReinforcementLearningOptimizer`: RL-based optimization

### visualizations.py
- `UIVisualizer`: Visualization utilities
- Single and multiple canvas visualization
- Metrics visualization over time
- Animation generation

## Advanced Usage

### Custom Evaluator
```python
from evaluation import UIEvaluator

class CustomEvaluator(UIEvaluator):
    def __init__(self):
        super().__init__()
        self.metrics['custom_metric'] = self.evaluate_custom
    
    def evaluate_custom(self, canvas):
        # Custom evaluation logic
        return score
```

### Custom Generator
```python
from generators import UIGenerator

class CustomGenerator(UIGenerator):
    def generate(self, num_elements=10):
        canvas = Canvas(self.canvas_width, self.canvas_height)
        # Custom generation logic
        return canvas
```

### Batch Processing
```python
# Generate multiple designs
designs = []
for i in range(10):
    canvas = system.generate('random', num_elements=15)
    optimized, _ = system.optimize(canvas, 'genetic', iterations=50)
    designs.append(optimized)

# Compare designs
scores = [system.evaluate(d)['overall'] for d in designs]
best_design = designs[np.argmax(scores)]
```

## Configuration

### Canvas Settings
- Width: Default 800px
- Height: Default 600px
- Background color: Customizable

### Optimization Parameters
- Population size (Genetic Algorithm)
- Temperature and cooling rate (Simulated Annealing)
- Learning rate and epsilon (Reinforcement Learning)

### Evaluation Weights
Customize metric weights in evaluation:
```python
evaluator = UIEvaluator()
evaluator.metric_weights = {
    'alignment': 1.5,
    'balance': 1.0,
    'density': 0.8,
    # ...
}
```

## Performance Tips

1. **Reduce iterations** for faster results
2. **Use smaller canvas** for quicker processing
3. **Limit element count** for simpler designs
4. **Cache evaluations** when comparing methods
5. **Use multiprocessing** for batch generation

## Future Enhancements

- [ ] Neural network-based evaluation
- [ ] Deep learning generators (GANs)
- [ ] Export to HTML/CSS
- [ ] Interactive editing interface
- [ ] Design system integration
- [ ] Responsive design support
- [ ] Accessibility evaluation
- [ ] User preference learning

## Contributing

Feel free to extend the system with:
- New generation algorithms
- Additional evaluation metrics
- Novel optimization techniques
- Export formats
- UI frameworks integration

## License

MIT License - Feel free to use and modify for your projects.

## Acknowledgments

This system demonstrates various AI techniques applied to UI design:
- Evolutionary computation
- Metaheuristic optimization
- Computer vision analysis
- Reinforcement learning
- Recursive algorithms

For questions or suggestions, please open an issue or submit a pull request.
