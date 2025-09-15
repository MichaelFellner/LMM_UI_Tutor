"""
Optimization algorithms for improving UI designs
"""
import random
import numpy as np
from typing import List, Tuple, Dict, Callable, Optional
from copy import deepcopy
from models import Canvas, UIElement, ElementType
from generators import UIGenerator
from evaluation import UIEvaluator


class UIOptimizer:
    """Base class for UI optimization algorithms"""
    
    def __init__(self, evaluator: UIEvaluator = None):
        self.evaluator = evaluator or UIEvaluator()
        self.best_canvas = None
        self.best_score = -float('inf')
        self.history = []
    
    def optimize(self, initial_canvas: Canvas, iterations: int = 100) -> Tuple[Canvas, Dict]:
        """Optimize a canvas design"""
        raise NotImplementedError("Subclasses must implement optimize method")
    
    def evaluate_canvas(self, canvas: Canvas) -> float:
        """Evaluate a canvas and return overall score"""
        scores = self.evaluator.evaluate(canvas)
        return scores['overall']


class GeneticAlgorithmOptimizer(UIOptimizer):
    """Optimize UI using genetic algorithm"""
    
    def __init__(self, population_size: int = 20, mutation_rate: float = 0.1, 
                 crossover_rate: float = 0.7, evaluator: UIEvaluator = None):
        super().__init__(evaluator)
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
    
    def optimize(self, initial_canvas: Canvas, iterations: int = 100) -> Tuple[Canvas, Dict]:
        """Optimize using genetic algorithm"""
        # Initialize population
        population = self._initialize_population(initial_canvas)
        
        for generation in range(iterations):
            # Evaluate fitness
            fitness_scores = [self.evaluate_canvas(canvas) for canvas in population]
            
            # Track best
            best_idx = np.argmax(fitness_scores)
            if fitness_scores[best_idx] > self.best_score:
                self.best_score = fitness_scores[best_idx]
                self.best_canvas = deepcopy(population[best_idx])
            
            self.history.append({
                'generation': generation,
                'best_score': self.best_score,
                'avg_score': np.mean(fitness_scores),
                'scores': self.evaluator.evaluate(self.best_canvas)
            })
            
            # Selection
            parents = self._selection(population, fitness_scores)
            
            # Crossover and mutation
            offspring = []
            for i in range(0, len(parents), 2):
                if i + 1 < len(parents):
                    if random.random() < self.crossover_rate:
                        child1, child2 = self._crossover(parents[i], parents[i + 1])
                    else:
                        child1, child2 = deepcopy(parents[i]), deepcopy(parents[i + 1])
                    
                    offspring.extend([child1, child2])
            
            # Mutation
            for child in offspring:
                if random.random() < self.mutation_rate:
                    self._mutate(child)
            
            # Update population
            population = offspring[:self.population_size]
        
        return self.best_canvas, {'history': self.history, 'final_scores': self.evaluator.evaluate(self.best_canvas)}
    
    def _initialize_population(self, template: Canvas) -> List[Canvas]:
        """Create initial population based on template"""
        population = [deepcopy(template)]
        
        for _ in range(self.population_size - 1):
            canvas = deepcopy(template)
            # Randomly modify some elements
            for element in canvas.elements:
                if random.random() < 0.3:
                    # Random position adjustment
                    element.x = max(0, min(canvas.width - element.width, 
                                          element.x + random.randint(-20, 20)))
                    element.y = max(0, min(canvas.height - element.height,
                                          element.y + random.randint(-20, 20)))
            population.append(canvas)
        
        return population
    
    def _selection(self, population: List[Canvas], fitness_scores: List[float]) -> List[Canvas]:
        """Tournament selection"""
        parents = []
        tournament_size = 3
        
        for _ in range(self.population_size):
            tournament_idx = random.sample(range(len(population)), tournament_size)
            tournament_fitness = [fitness_scores[i] for i in tournament_idx]
            winner_idx = tournament_idx[np.argmax(tournament_fitness)]
            parents.append(deepcopy(population[winner_idx]))
        
        return parents
    
    def _crossover(self, parent1: Canvas, parent2: Canvas) -> Tuple[Canvas, Canvas]:
        """Uniform crossover between two canvases"""
        child1 = Canvas(width=parent1.width, height=parent1.height,
                       background_color=parent1.background_color)
        child2 = Canvas(width=parent2.width, height=parent2.height,
                       background_color=parent2.background_color)
        
        all_elements = parent1.elements + parent2.elements
        random.shuffle(all_elements)
        
        for element in all_elements:
            if random.random() < 0.5:
                child1.add_element(deepcopy(element))
            else:
                child2.add_element(deepcopy(element))
        
        return child1, child2
    
    def _mutate(self, canvas: Canvas):
        """Apply random mutations to canvas"""
        if not canvas.elements:
            return
        
        mutation_type = random.choice(['move', 'resize', 'recolor', 'swap'])
        
        if mutation_type == 'move':
            element = random.choice(canvas.elements)
            element.x = max(0, min(canvas.width - element.width,
                                  element.x + random.randint(-30, 30)))
            element.y = max(0, min(canvas.height - element.height,
                                  element.y + random.randint(-30, 30)))
        
        elif mutation_type == 'resize':
            element = random.choice(canvas.elements)
            new_width = max(20, element.width + random.randint(-20, 20))
            new_height = max(20, element.height + random.randint(-20, 20))
            
            if element.x + new_width <= canvas.width:
                element.width = new_width
            if element.y + new_height <= canvas.height:
                element.height = new_height
        
        elif mutation_type == 'recolor':
            element = random.choice(canvas.elements)
            colors = ['#3498DB', '#2ECC71', '#E74C3C', '#F39C12', '#9B59B6', '#1ABC9C', '#34495E', '#95A5A6']
            element.color = random.choice(colors)
        
        elif mutation_type == 'swap' and len(canvas.elements) >= 2:
            elem1, elem2 = random.sample(canvas.elements, 2)
            elem1.x, elem2.x = elem2.x, elem1.x
            elem1.y, elem2.y = elem2.y, elem1.y


class SimulatedAnnealingOptimizer(UIOptimizer):
    """Optimize UI using simulated annealing"""
    
    def __init__(self, initial_temp: float = 1.0, cooling_rate: float = 0.995,
                 min_temp: float = 0.01, evaluator: UIEvaluator = None):
        super().__init__(evaluator)
        self.initial_temp = initial_temp
        self.cooling_rate = cooling_rate
        self.min_temp = min_temp
    
    def optimize(self, initial_canvas: Canvas, iterations: int = 1000) -> Tuple[Canvas, Dict]:
        """Optimize using simulated annealing"""
        current_canvas = deepcopy(initial_canvas)
        current_score = self.evaluate_canvas(current_canvas)
        
        self.best_canvas = deepcopy(current_canvas)
        self.best_score = current_score
        
        temp = self.initial_temp
        
        for iteration in range(iterations):
            # Generate neighbor
            neighbor = self._generate_neighbor(current_canvas)
            neighbor_score = self.evaluate_canvas(neighbor)
            
            # Calculate acceptance probability
            delta = neighbor_score - current_score
            
            if delta > 0 or random.random() < np.exp(delta / temp):
                current_canvas = neighbor
                current_score = neighbor_score
                
                if current_score > self.best_score:
                    self.best_canvas = deepcopy(current_canvas)
                    self.best_score = current_score
            
            # Cool down
            temp *= self.cooling_rate
            if temp < self.min_temp:
                temp = self.min_temp
            
            # Track history
            if iteration % 10 == 0:
                self.history.append({
                    'iteration': iteration,
                    'current_score': current_score,
                    'best_score': self.best_score,
                    'temperature': temp,
                    'scores': self.evaluator.evaluate(self.best_canvas)
                })
        
        return self.best_canvas, {'history': self.history, 'final_scores': self.evaluator.evaluate(self.best_canvas)}
    
    def _generate_neighbor(self, canvas: Canvas) -> Canvas:
        """Generate a neighbor solution"""
        neighbor = deepcopy(canvas)
        
        if not neighbor.elements:
            return neighbor
        
        # Apply random small change
        change_type = random.choice(['move', 'resize', 'swap', 'align'])
        
        if change_type == 'move':
            element = random.choice(neighbor.elements)
            element.x = max(0, min(neighbor.width - element.width,
                                  element.x + random.randint(-10, 10)))
            element.y = max(0, min(neighbor.height - element.height,
                                  element.y + random.randint(-10, 10)))
        
        elif change_type == 'resize':
            element = random.choice(neighbor.elements)
            new_width = max(20, element.width + random.randint(-10, 10))
            new_height = max(20, element.height + random.randint(-10, 10))
            
            if element.x + new_width <= neighbor.width:
                element.width = new_width
            if element.y + new_height <= neighbor.height:
                element.height = new_height
        
        elif change_type == 'swap' and len(neighbor.elements) >= 2:
            elem1, elem2 = random.sample(neighbor.elements, 2)
            elem1.x, elem2.x = elem2.x, elem1.x
            elem1.y, elem2.y = elem2.y, elem1.y
        
        elif change_type == 'align' and len(neighbor.elements) >= 2:
            # Align two random elements
            elem1, elem2 = random.sample(neighbor.elements, 2)
            if random.random() < 0.5:
                # Align horizontally
                elem2.y = elem1.y
            else:
                # Align vertically
                elem2.x = elem1.x
        
        return neighbor


class ReinforcementLearningOptimizer(UIOptimizer):
    """Optimize UI using reinforcement learning approach"""
    
    def __init__(self, learning_rate: float = 0.1, epsilon: float = 0.2,
                 discount_factor: float = 0.95, evaluator: UIEvaluator = None):
        super().__init__(evaluator)
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.discount_factor = discount_factor
        self.q_table = {}
    
    def optimize(self, initial_canvas: Canvas, iterations: int = 500) -> Tuple[Canvas, Dict]:
        """Optimize using Q-learning approach"""
        current_canvas = deepcopy(initial_canvas)
        
        for episode in range(iterations):
            # Epsilon decay
            epsilon = self.epsilon * (0.99 ** episode)
            
            # Get current state
            state = self._get_state(current_canvas)
            
            # Choose action
            if random.random() < epsilon:
                action = self._random_action()
            else:
                action = self._best_action(state)
            
            # Apply action
            new_canvas = self._apply_action(current_canvas, action)
            new_state = self._get_state(new_canvas)
            
            # Calculate reward
            old_score = self.evaluate_canvas(current_canvas)
            new_score = self.evaluate_canvas(new_canvas)
            reward = new_score - old_score
            
            # Update Q-table
            self._update_q_table(state, action, reward, new_state)
            
            # Update best
            if new_score > self.best_score:
                self.best_score = new_score
                self.best_canvas = deepcopy(new_canvas)
            
            # Move to new state
            if reward > 0:
                current_canvas = new_canvas
            
            # Track history
            if episode % 10 == 0:
                self.history.append({
                    'episode': episode,
                    'score': new_score,
                    'best_score': self.best_score,
                    'epsilon': epsilon,
                    'scores': self.evaluator.evaluate(self.best_canvas)
                })
        
        return self.best_canvas, {'history': self.history, 'final_scores': self.evaluator.evaluate(self.best_canvas)}
    
    def _get_state(self, canvas: Canvas) -> str:
        """Convert canvas to state representation"""
        # Simple grid-based state representation
        grid_size = 4
        state = []
        
        cell_width = canvas.width // grid_size
        cell_height = canvas.height // grid_size
        
        for row in range(grid_size):
            for col in range(grid_size):
                cell_x = col * cell_width
                cell_y = row * cell_height
                
                # Check if any element is in this cell
                occupied = False
                for element in canvas.elements:
                    if (element.x < cell_x + cell_width and 
                        element.x + element.width > cell_x and
                        element.y < cell_y + cell_height and
                        element.y + element.height > cell_y):
                        occupied = True
                        break
                
                state.append('1' if occupied else '0')
        
        return ''.join(state)
    
    def _random_action(self) -> str:
        """Generate random action"""
        actions = ['move_up', 'move_down', 'move_left', 'move_right',
                  'resize_increase', 'resize_decrease', 'align_horizontal', 'align_vertical']
        return random.choice(actions)
    
    def _best_action(self, state: str) -> str:
        """Get best action for state from Q-table"""
        if state not in self.q_table:
            return self._random_action()
        
        state_actions = self.q_table[state]
        return max(state_actions, key=state_actions.get)
    
    def _apply_action(self, canvas: Canvas, action: str) -> Canvas:
        """Apply action to canvas"""
        new_canvas = deepcopy(canvas)
        
        if not new_canvas.elements:
            return new_canvas
        
        element = random.choice(new_canvas.elements)
        
        if action == 'move_up':
            element.y = max(0, element.y - 10)
        elif action == 'move_down':
            element.y = min(new_canvas.height - element.height, element.y + 10)
        elif action == 'move_left':
            element.x = max(0, element.x - 10)
        elif action == 'move_right':
            element.x = min(new_canvas.width - element.width, element.x + 10)
        elif action == 'resize_increase':
            if element.x + element.width + 10 <= new_canvas.width:
                element.width += 10
            if element.y + element.height + 10 <= new_canvas.height:
                element.height += 10
        elif action == 'resize_decrease':
            element.width = max(20, element.width - 10)
            element.height = max(20, element.height - 10)
        elif action in ['align_horizontal', 'align_vertical'] and len(new_canvas.elements) >= 2:
            elem1, elem2 = random.sample(new_canvas.elements, 2)
            if action == 'align_horizontal':
                elem2.y = elem1.y
            else:
                elem2.x = elem1.x
        
        return new_canvas
    
    def _update_q_table(self, state: str, action: str, reward: float, new_state: str):
        """Update Q-table using Q-learning formula"""
        if state not in self.q_table:
            self.q_table[state] = {}
        
        if action not in self.q_table[state]:
            self.q_table[state][action] = 0
        
        # Get max Q-value for new state
        if new_state in self.q_table:
            max_q_new = max(self.q_table[new_state].values())
        else:
            max_q_new = 0
        
        # Q-learning update
        old_q = self.q_table[state][action]
        self.q_table[state][action] = old_q + self.learning_rate * (
            reward + self.discount_factor * max_q_new - old_q
        )
