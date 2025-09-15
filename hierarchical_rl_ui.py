"""
Hierarchical Recursive UI Generator with Reinforcement Learning
"""
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
import random
from copy import deepcopy


@dataclass
class UIElement:
    """Represents a UI element to be placed"""
    id: str
    type: str  # 'button', 'text', 'image', 'container', etc.
    width: int
    height: int
    priority: float = 1.0  # importance for placement
    children: List['UIElement'] = field(default_factory=list)
    
    # Placement properties (set by generator)
    x: int = 0
    y: int = 0
    level: int = 0  # hierarchy level
    parent_id: Optional[str] = None


@dataclass
class UIRegion:
    """Represents a region in the UI that can contain elements"""
    x: int
    y: int
    width: int
    height: int
    level: int
    parent_id: Optional[str] = None
    element_id: Optional[str] = None  # ID of element placed here
    children: List['UIRegion'] = field(default_factory=list)
    
    def can_fit(self, element: UIElement) -> bool:
        """Check if an element can fit in this region"""
        return element.width <= self.width and element.height <= self.height
    
    def split(self, split_type: str = 'auto') -> List['UIRegion']:
        """Recursively split region into sub-regions"""
        if split_type == 'auto':
            # Decide split based on aspect ratio
            if self.width > self.height * 1.5:
                split_type = 'vertical'
            elif self.height > self.width * 1.5:
                split_type = 'horizontal'
            else:
                split_type = 'quad'
        
        if split_type == 'vertical':
            mid_x = self.x + self.width // 2
            return [
                UIRegion(self.x, self.y, self.width // 2, self.height, self.level + 1, self.element_id),
                UIRegion(mid_x, self.y, self.width - self.width // 2, self.height, self.level + 1, self.element_id)
            ]
        elif split_type == 'horizontal':
            mid_y = self.y + self.height // 2
            return [
                UIRegion(self.x, self.y, self.width, self.height // 2, self.level + 1, self.element_id),
                UIRegion(self.x, mid_y, self.width, self.height - self.height // 2, self.level + 1, self.element_id)
            ]
        else:  # quad
            mid_x = self.x + self.width // 2
            mid_y = self.y + self.height // 2
            return [
                UIRegion(self.x, self.y, self.width // 2, self.height // 2, self.level + 1, self.element_id),
                UIRegion(mid_x, self.y, self.width - self.width // 2, self.height // 2, self.level + 1, self.element_id),
                UIRegion(self.x, mid_y, self.width // 2, self.height - self.height // 2, self.level + 1, self.element_id),
                UIRegion(mid_x, mid_y, self.width - self.width // 2, self.height - self.height // 2, self.level + 1, self.element_id)
            ]


class HierarchicalUIGenerator:
    """Generates hierarchical UI layouts recursively"""
    
    def __init__(self, canvas_width: int = 800, canvas_height: int = 600):
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.max_depth = 5
        self.min_region_size = 50
    
    def generate(self, elements: List[UIElement]) -> Dict:
        """
        Generate hierarchical UI layout for given elements
        
        Args:
            elements: List of UI elements to place
            
        Returns:
            Dictionary with placed elements and hierarchy structure
        """
        # Sort elements by priority and size
        sorted_elements = sorted(elements, 
                               key=lambda e: (e.priority, e.width * e.height), 
                               reverse=True)
        
        # Create root region
        root_region = UIRegion(0, 0, self.canvas_width, self.canvas_height, 0)
        
        # Recursively place elements
        placed_elements = []
        hierarchy = self._recursive_placement(root_region, sorted_elements, placed_elements)
        
        return {
            'elements': placed_elements,
            'hierarchy': hierarchy,
            'canvas_width': self.canvas_width,
            'canvas_height': self.canvas_height
        }
    
    def _recursive_placement(self, region: UIRegion, elements: List[UIElement], 
                           placed: List[UIElement], depth: int = 0) -> UIRegion:
        """Recursively place elements in regions"""
        if not elements or depth > self.max_depth:
            return region
        
        # Try to place an element in this region
        for i, element in enumerate(elements):
            if region.can_fit(element):
                # Place element
                element.x = region.x
                element.y = region.y
                element.level = region.level
                element.parent_id = region.parent_id
                region.element_id = element.id
                placed.append(element)
                
                # Remove from list
                remaining = elements[:i] + elements[i+1:]
                
                # Decide if we should split this region further
                if remaining and self._should_split(region, remaining):
                    # Split region and distribute remaining elements
                    sub_regions = region.split()
                    region.children = sub_regions
                    
                    # Recursively place in sub-regions
                    for sub_region in sub_regions:
                        if remaining:
                            self._recursive_placement(sub_region, remaining, placed, depth + 1)
                
                break
        
        return region
    
    def _should_split(self, region: UIRegion, remaining_elements: List[UIElement]) -> bool:
        """Decide whether to split a region further"""
        # Don't split if region is too small
        if region.width < self.min_region_size * 2 or region.height < self.min_region_size * 2:
            return False
        
        # Split if we have elements that could fit in smaller regions
        min_element_size = min((e.width * e.height for e in remaining_elements), default=0)
        region_size = region.width * region.height
        
        return min_element_size < region_size / 4


class RLUIOptimizer:
    """Reinforcement Learning optimizer for UI layouts"""
    
    def __init__(self, state_size: int = 20, action_size: int = 8, learning_rate: float = 0.001):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        
        # Q-network (simplified - in practice, use neural network)
        self.q_table = {}
        self.epsilon = 1.0  # exploration rate
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01
        self.gamma = 0.95  # discount factor
        
        # Memory for experience replay
        self.memory = []
        self.max_memory = 1000
        
        # Actions: different ways to modify layout
        self.actions = [
            'swap_priority',
            'split_vertical',
            'split_horizontal', 
            'split_quad',
            'merge_regions',
            'resize_element',
            'reorder_siblings',
            'adjust_spacing'
        ]
    
    def get_state(self, layout: Dict) -> str:
        """Convert layout to state representation"""
        # Simple state: grid-based occupancy + metrics
        grid_size = 4
        grid = np.zeros((grid_size, grid_size))
        
        cell_w = layout['canvas_width'] / grid_size
        cell_h = layout['canvas_height'] / grid_size
        
        for element in layout['elements']:
            # Mark occupied cells
            start_x = int(element.x / cell_w)
            start_y = int(element.y / cell_h)
            end_x = min(grid_size - 1, int((element.x + element.width) / cell_w))
            end_y = min(grid_size - 1, int((element.y + element.height) / cell_h))
            
            for x in range(start_x, end_x + 1):
                for y in range(start_y, end_y + 1):
                    grid[y, x] = 1
        
        # Add metrics to state
        metrics = self.calculate_metrics(layout)
        state_vector = np.concatenate([
            grid.flatten(),
            [metrics['density'], metrics['balance'], metrics['alignment']]
        ])
        
        # Convert to string for Q-table lookup
        return ','.join([str(int(x * 10)) for x in state_vector])
    
    def calculate_metrics(self, layout: Dict) -> Dict[str, float]:
        """Calculate quality metrics for a layout"""
        elements = layout['elements']
        if not elements:
            return {'density': 0, 'balance': 0, 'alignment': 0, 'overall': 0}
        
        canvas_w = layout['canvas_width']
        canvas_h = layout['canvas_height']
        
        # Density: how much of canvas is used
        total_area = sum(e.width * e.height for e in elements)
        canvas_area = canvas_w * canvas_h
        density = total_area / canvas_area
        
        # Balance: center of mass vs center of canvas
        cx, cy = canvas_w / 2, canvas_h / 2
        mass_x = sum(e.x + e.width/2 for e in elements) / len(elements)
        mass_y = sum(e.y + e.height/2 for e in elements) / len(elements)
        distance = np.sqrt((mass_x - cx)**2 + (mass_y - cy)**2)
        max_distance = np.sqrt(cx**2 + cy**2)
        balance = 1.0 - (distance / max_distance)
        
        # Alignment: how well elements align with each other
        alignment_score = 0
        for i, e1 in enumerate(elements):
            for e2 in elements[i+1:]:
                # Check edge alignments
                if abs(e1.x - e2.x) < 5:  # left edges
                    alignment_score += 1
                if abs(e1.y - e2.y) < 5:  # top edges
                    alignment_score += 1
                if abs((e1.x + e1.width) - (e2.x + e2.width)) < 5:  # right edges
                    alignment_score += 1
                if abs((e1.y + e1.height) - (e2.y + e2.height)) < 5:  # bottom edges
                    alignment_score += 1
        
        max_alignments = len(elements) * (len(elements) - 1) * 2
        alignment = alignment_score / max_alignments if max_alignments > 0 else 0
        
        # Overall score
        overall = (density * 0.3 + balance * 0.3 + alignment * 0.4)
        
        return {
            'density': density,
            'balance': balance,
            'alignment': alignment,
            'overall': overall
        }
    
    def choose_action(self, state: str) -> int:
        """Choose action using epsilon-greedy policy"""
        if np.random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.action_size)
        
        return np.argmax(self.q_table[state])
    
    def apply_action(self, layout: Dict, action_idx: int) -> Dict:
        """Apply an action to modify the layout"""
        action = self.actions[action_idx]
        new_layout = deepcopy(layout)
        elements = new_layout['elements']
        
        if not elements:
            return new_layout
        
        if action == 'swap_priority':
            # Swap priorities of two random elements
            if len(elements) >= 2:
                i, j = random.sample(range(len(elements)), 2)
                elements[i].priority, elements[j].priority = elements[j].priority, elements[i].priority
        
        elif action == 'reorder_siblings':
            # Reorder elements at the same level
            levels = {}
            for e in elements:
                if e.level not in levels:
                    levels[e.level] = []
                levels[e.level].append(e)
            
            # Shuffle one level
            if levels:
                level = random.choice(list(levels.keys()))
                random.shuffle(levels[level])
        
        elif action == 'adjust_spacing':
            # Add spacing between elements
            for element in elements:
                element.x += random.randint(-5, 5)
                element.y += random.randint(-5, 5)
                # Keep within bounds
                element.x = max(0, min(element.x, layout['canvas_width'] - element.width))
                element.y = max(0, min(element.y, layout['canvas_height'] - element.height))
        
        # Re-generate layout with modified parameters
        generator = HierarchicalUIGenerator(layout['canvas_width'], layout['canvas_height'])
        new_layout = generator.generate(elements)
        
        return new_layout
    
    def remember(self, state: str, action: int, reward: float, next_state: str, done: bool):
        """Store experience in memory"""
        self.memory.append((state, action, reward, next_state, done))
        if len(self.memory) > self.max_memory:
            self.memory.pop(0)
    
    def replay(self, batch_size: int = 32):
        """Train on batch of experiences"""
        if len(self.memory) < batch_size:
            return
        
        batch = random.sample(self.memory, batch_size)
        
        for state, action, reward, next_state, done in batch:
            if state not in self.q_table:
                self.q_table[state] = np.zeros(self.action_size)
            
            target = reward
            if not done:
                if next_state not in self.q_table:
                    self.q_table[next_state] = np.zeros(self.action_size)
                target = reward + self.gamma * np.max(self.q_table[next_state])
            
            self.q_table[state][action] = (1 - self.learning_rate) * self.q_table[state][action] + \
                                         self.learning_rate * target
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def train(self, elements: List[UIElement], episodes: int = 100) -> Dict:
        """Train the RL agent to optimize layouts"""
        generator = HierarchicalUIGenerator()
        best_layout = None
        best_score = -float('inf')
        history = []
        
        for episode in range(episodes):
            # Generate initial layout
            layout = generator.generate(elements)
            state = self.get_state(layout)
            
            for step in range(10):  # Max steps per episode
                # Choose and apply action
                action = self.choose_action(state)
                new_layout = self.apply_action(layout, action)
                next_state = self.get_state(new_layout)
                
                # Calculate reward
                old_metrics = self.calculate_metrics(layout)
                new_metrics = self.calculate_metrics(new_layout)
                reward = new_metrics['overall'] - old_metrics['overall']
                
                # Store experience
                done = step == 9 or new_metrics['overall'] > 0.9
                self.remember(state, action, reward, next_state, done)
                
                # Update best
                if new_metrics['overall'] > best_score:
                    best_score = new_metrics['overall']
                    best_layout = new_layout
                
                # Move to next state
                layout = new_layout
                state = next_state
                
                if done:
                    break
            
            # Learn from experience
            if episode > 10:
                self.replay()
            
            # Track progress
            if episode % 10 == 0:
                current_metrics = self.calculate_metrics(layout)
                history.append({
                    'episode': episode,
                    'score': current_metrics['overall'],
                    'best_score': best_score,
                    'epsilon': self.epsilon
                })
                print(f"Episode {episode}: Score={current_metrics['overall']:.3f}, Best={best_score:.3f}, ε={self.epsilon:.3f}")
        
        return {
            'best_layout': best_layout,
            'best_score': best_score,
            'history': history
        }


class RecursiveUISystem:
    """Main system for hierarchical recursive UI generation with RL"""
    
    def __init__(self, canvas_width: int = 800, canvas_height: int = 600):
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.generator = HierarchicalUIGenerator(canvas_width, canvas_height)
        self.optimizer = RLUIOptimizer()
    
    def create_elements(self, element_specs: List[Dict]) -> List[UIElement]:
        """Create UI elements from specifications"""
        elements = []
        for i, spec in enumerate(element_specs):
            element = UIElement(
                id=spec.get('id', f'elem_{i}'),
                type=spec.get('type', 'container'),
                width=spec.get('width', 100),
                height=spec.get('height', 50),
                priority=spec.get('priority', 1.0),
                children=[]
            )
            elements.append(element)
        return elements
    
    def generate_layout(self, elements: List[UIElement]) -> Dict:
        """Generate hierarchical layout for elements"""
        return self.generator.generate(elements)
    
    def optimize_layout(self, elements: List[UIElement], episodes: int = 50) -> Dict:
        """Optimize layout using reinforcement learning"""
        return self.optimizer.train(elements, episodes)
    
    def evaluate_layout(self, layout: Dict) -> Dict[str, float]:
        """Evaluate layout quality"""
        return self.optimizer.calculate_metrics(layout)
