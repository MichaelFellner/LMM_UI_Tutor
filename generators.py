"""
UI Generation algorithms and strategies
"""
import random
from typing import List, Tuple, Optional, Dict
from models import Canvas, UIElement, ElementType, DesignPattern
import numpy as np


class UIGenerator:
    """Base class for UI generation strategies with convenience methods"""
    
    def __init__(self, canvas_width: int = 800, canvas_height: int = 600):
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.color_palette = [
            '#3498DB',  # Blue
            '#2ECC71',  # Green
            '#E74C3C',  # Red
            '#F39C12',  # Orange
            '#9B59B6',  # Purple
            '#1ABC9C',  # Turquoise
            '#34495E',  # Dark Gray
            '#95A5A6',  # Light Gray
        ]
        
        # Initialize sub-generators
        self.random_generator = None
        self.grid_generator = None
        self.hierarchical_generator = None
        self.pattern_generator = None
        self.recursive_generator = None
    
    def generate(self, num_elements: int = 10) -> Canvas:
        """Generate a UI canvas with specified number of elements"""
        raise NotImplementedError("Subclasses must implement generate method")
    
    def random_color(self) -> str:
        """Get a random color from the palette"""
        return random.choice(self.color_palette)
    
    def random_element_type(self) -> ElementType:
        """Get a random element type"""
        return random.choice(list(ElementType))
    
    # Convenience methods for different generation strategies
    def generate_random_layout(self, n_elements: int = 10) -> Canvas:
        """Generate a random UI layout"""
        if self.random_generator is None:
            self.random_generator = RandomUIGenerator(self.canvas_width, self.canvas_height)
        return self.random_generator.generate(n_elements)
    
    def generate_grid_layout(self, rows: int = 3, cols: int = 3, n_elements: int = None) -> Canvas:
        """Generate a grid-based UI layout"""
        if self.grid_generator is None:
            self.grid_generator = GridUIGenerator(self.canvas_width, self.canvas_height, cols, rows)
        if n_elements is None:
            n_elements = rows * cols
        return self.grid_generator.generate(n_elements)
    
    def generate_hierarchical_layout(self, n_sections: int = 5, n_elements: int = None) -> Canvas:
        """Generate a hierarchical UI layout"""
        if self.hierarchical_generator is None:
            self.hierarchical_generator = HierarchicalUIGenerator(self.canvas_width, self.canvas_height)
        if n_elements is None:
            n_elements = n_sections + 4  # Add 4 for header, navbar, sidebar, footer
        return self.hierarchical_generator.generate(n_elements)
    
    def generate_flow_layout(self, n_elements: int = 6) -> Canvas:
        """Generate a flow/list-based UI layout"""
        canvas = Canvas(width=self.canvas_width, height=self.canvas_height)
        
        # Create elements in a vertical flow
        y_position = 10
        element_height = 80
        spacing = 10
        
        for i in range(n_elements):
            element = UIElement(
                type=self.random_element_type(),
                x=10,
                y=y_position,
                width=self.canvas_width - 20,
                height=element_height,
                color=self.random_color()
            )
            canvas.add_element(element)
            y_position += element_height + spacing
        
        return canvas
    
    def generate_dashboard_layout(self) -> Canvas:
        """Generate a dashboard-style layout"""
        canvas = Canvas(width=self.canvas_width, height=self.canvas_height)
        
        # Header
        canvas.add_element(UIElement(ElementType.HEADER, 0, 0, self.canvas_width, 60, "#2C3E50"))
        
        # Sidebar
        canvas.add_element(UIElement(ElementType.SIDEBAR, 0, 60, 200, self.canvas_height - 60, "#34495E"))
        
        # Main content cards
        card_positions = [
            (220, 80, 250, 150),
            (490, 80, 250, 150),
            (220, 250, 250, 150),
            (490, 250, 250, 150),
            (220, 420, 520, 120)
        ]
        
        colors = ['#3498DB', '#2ECC71', '#E74C3C', '#F39C12', '#9B59B6']
        
        for i, (x, y, w, h) in enumerate(card_positions):
            canvas.add_element(UIElement(ElementType.CARD, x, y, w, h, colors[i % len(colors)]))
        
        return canvas


class RandomUIGenerator(UIGenerator):
    """Generates completely random UI layouts"""
    
    def generate(self, num_elements: int = 10) -> Canvas:
        canvas = Canvas(width=self.canvas_width, height=self.canvas_height)
        canvas.metadata['allow_overlaps'] = False
        
        attempts = 0
        max_attempts = num_elements * 100
        
        while len(canvas.elements) < num_elements and attempts < max_attempts:
            element = self._create_random_element()
            canvas.add_element(element)
            attempts += 1
        
        return canvas
    
    def _create_random_element(self) -> UIElement:
        """Create a single random UI element"""
        width = random.randint(50, 200)
        height = random.randint(30, 150)
        x = random.randint(0, self.canvas_width - width)
        y = random.randint(0, self.canvas_height - height)
        
        return UIElement(
            type=self.random_element_type(),
            x=x, y=y,
            width=width, height=height,
            color=self.random_color()
        )


class GridUIGenerator(UIGenerator):
    """Generates UI layouts based on a grid system"""
    
    def __init__(self, canvas_width: int = 800, canvas_height: int = 600, 
                 columns: int = 12, rows: int = 8):
        super().__init__(canvas_width, canvas_height)
        self.columns = columns
        self.rows = rows
        self.cell_width = canvas_width // columns
        self.cell_height = canvas_height // rows
        self.padding = 5
    
    def generate(self, num_elements: int = 10) -> Canvas:
        canvas = Canvas(width=self.canvas_width, height=self.canvas_height)
        grid_positions = [(r, c) for r in range(self.rows) for c in range(self.columns)]
        random.shuffle(grid_positions)
        
        for i in range(min(num_elements, len(grid_positions))):
            row, col = grid_positions[i]
            element = self._create_grid_element(row, col)
            canvas.add_element(element)
        
        return canvas
    
    def _create_grid_element(self, row: int, col: int) -> UIElement:
        """Create an element that fits in the grid"""
        # Random span for variety
        col_span = random.randint(1, min(3, self.columns - col))
        row_span = random.randint(1, min(2, self.rows - row))
        
        x = col * self.cell_width + self.padding
        y = row * self.cell_height + self.padding
        width = col_span * self.cell_width - 2 * self.padding
        height = row_span * self.cell_height - 2 * self.padding
        
        return UIElement(
            type=self.random_element_type(),
            x=x, y=y,
            width=width, height=height,
            color=self.random_color()
        )


class HierarchicalUIGenerator(UIGenerator):
    """Generates UI layouts with hierarchical structure (header, body, footer, etc.)"""
    
    def generate(self, num_elements: int = 10) -> Canvas:
        canvas = Canvas(width=self.canvas_width, height=self.canvas_height)
        
        # Create main structure
        self._add_header(canvas)
        self._add_navbar(canvas)
        self._add_sidebar(canvas)
        self._add_main_content(canvas, num_elements - 4)  # Reserve 4 for structure
        self._add_footer(canvas)
        
        return canvas
    
    def _add_header(self, canvas: Canvas):
        """Add a header element"""
        header = UIElement(
            type=ElementType.HEADER,
            x=0, y=0,
            width=self.canvas_width,
            height=60,
            color='#2C3E50'
        )
        canvas.add_element(header)
    
    def _add_navbar(self, canvas: Canvas):
        """Add a navigation bar"""
        navbar = UIElement(
            type=ElementType.NAVBAR,
            x=0, y=60,
            width=self.canvas_width,
            height=40,
            color='#34495E'
        )
        canvas.add_element(navbar)
    
    def _add_sidebar(self, canvas: Canvas):
        """Add a sidebar"""
        sidebar = UIElement(
            type=ElementType.SIDEBAR,
            x=0, y=100,
            width=200,
            height=self.canvas_height - 160,
            color='#95A5A6'
        )
        canvas.add_element(sidebar)
    
    def _add_main_content(self, canvas: Canvas, num_elements: int):
        """Add elements to main content area"""
        content_x = 210
        content_y = 110
        content_width = self.canvas_width - 220
        content_height = self.canvas_height - 170
        
        # Create a grid within the content area
        cols = 3
        rows = (num_elements + cols - 1) // cols
        
        if rows > 0:
            cell_width = content_width // cols
            cell_height = content_height // rows
            
            for i in range(num_elements):
                row = i // cols
                col = i % cols
                
                x = content_x + col * cell_width + 5
                y = content_y + row * cell_height + 5
                width = cell_width - 10
                height = cell_height - 10
                
                element = UIElement(
                    type=ElementType.CARD,
                    x=x, y=y,
                    width=width, height=height,
                    color=self.random_color()
                )
                canvas.add_element(element)
    
    def _add_footer(self, canvas: Canvas):
        """Add a footer element"""
        footer = UIElement(
            type=ElementType.FOOTER,
            x=0,
            y=self.canvas_height - 60,
            width=self.canvas_width,
            height=60,
            color='#2C3E50'
        )
        canvas.add_element(footer)


class PatternBasedGenerator(UIGenerator):
    """Generates UI using predefined design patterns"""
    
    def __init__(self, canvas_width: int = 800, canvas_height: int = 600):
        super().__init__(canvas_width, canvas_height)
        self.patterns = self._initialize_patterns()
    
    def _initialize_patterns(self) -> List[DesignPattern]:
        """Initialize common design patterns"""
        patterns = []
        
        # Card pattern
        card_pattern = DesignPattern(
            name="Card",
            description="A card with title and content",
            elements=[
                {'type': 'container', 'x': 0, 'y': 0, 'width': 200, 'height': 250, 'color': '#FFFFFF'},
                {'type': 'image', 'x': 10, 'y': 10, 'width': 180, 'height': 120, 'color': '#E0E0E0'},
                {'type': 'text', 'x': 10, 'y': 140, 'width': 180, 'height': 30, 'color': '#333333'},
                {'type': 'text', 'x': 10, 'y': 180, 'width': 180, 'height': 60, 'color': '#666666'},
            ]
        )
        patterns.append(card_pattern)
        
        # Form pattern
        form_pattern = DesignPattern(
            name="Form",
            description="A form with inputs and button",
            elements=[
                {'type': 'container', 'x': 0, 'y': 0, 'width': 300, 'height': 200, 'color': '#F5F5F5'},
                {'type': 'input', 'x': 20, 'y': 20, 'width': 260, 'height': 40, 'color': '#FFFFFF'},
                {'type': 'input', 'x': 20, 'y': 70, 'width': 260, 'height': 40, 'color': '#FFFFFF'},
                {'type': 'button', 'x': 20, 'y': 140, 'width': 260, 'height': 40, 'color': '#3498DB'},
            ]
        )
        patterns.append(form_pattern)
        
        return patterns
    
    def generate(self, num_elements: int = 10) -> Canvas:
        canvas = Canvas(width=self.canvas_width, height=self.canvas_height)
        
        # Place patterns randomly
        for _ in range(num_elements // 4):  # Each pattern has ~4 elements
            pattern = random.choice(self.patterns)
            x = random.randint(0, self.canvas_width - 300)
            y = random.randint(0, self.canvas_height - 250)
            
            elements = pattern.instantiate(x, y)
            for element in elements:
                canvas.add_element(element)
        
        return canvas


class RecursiveUIGenerator(UIGenerator):
    """Generates UI layouts using recursive subdivision"""
    
    def __init__(self, canvas_width: int = 800, canvas_height: int = 600,
                 min_size: int = 50, split_probability: float = 0.7):
        super().__init__(canvas_width, canvas_height)
        self.min_size = min_size
        self.split_probability = split_probability
    
    def generate(self, num_elements: int = 10) -> Canvas:
        canvas = Canvas(width=self.canvas_width, height=self.canvas_height)
        
        # Start recursive subdivision
        self._recursive_subdivide(
            canvas, 0, 0, self.canvas_width, self.canvas_height, num_elements
        )
        
        return canvas
    
    def _recursive_subdivide(self, canvas: Canvas, x: int, y: int, 
                           width: int, height: int, remaining: int):
        """Recursively subdivide the space and add elements"""
        if remaining <= 0:
            return
        
        # Check if we should stop subdividing
        if (width < self.min_size * 2 or height < self.min_size * 2 or
            random.random() > self.split_probability):
            # Add element to this region
            padding = 5
            element = UIElement(
                type=self.random_element_type(),
                x=x + padding,
                y=y + padding,
                width=width - 2 * padding,
                height=height - 2 * padding,
                color=self.random_color()
            )
            if canvas.add_element(element):
                remaining -= 1
            return
        
        # Decide split direction
        if width > height:
            # Split vertically
            split_x = x + random.randint(int(width * 0.3), int(width * 0.7))
            self._recursive_subdivide(canvas, x, y, split_x - x, height, remaining // 2)
            self._recursive_subdivide(canvas, split_x, y, x + width - split_x, height, remaining - remaining // 2)
        else:
            # Split horizontally
            split_y = y + random.randint(int(height * 0.3), int(height * 0.7))
            self._recursive_subdivide(canvas, x, y, width, split_y - y, remaining // 2)
            self._recursive_subdivide(canvas, x, split_y, width, y + height - split_y, remaining - remaining // 2)
