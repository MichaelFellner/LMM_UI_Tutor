"""
Data models and classes for the Recursive UI system
"""
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from enum import Enum
import random
import numpy as np


class ElementType(Enum):
    """Types of UI elements that can be generated"""
    HEADER = "header"
    BUTTON = "button"
    TEXT = "text"
    IMAGE = "image"
    CONTAINER = "container"
    NAVBAR = "navbar"
    SIDEBAR = "sidebar"
    FOOTER = "footer"
    CARD = "card"
    FORM = "form"
    INPUT = "input"
    DROPDOWN = "dropdown"


@dataclass
class UIElement:
    """Represents a single UI element with its properties"""
    type: ElementType
    x: int
    y: int
    width: int
    height: int
    color: str
    id: str = field(default_factory=lambda: f"element_{random.randint(1000, 9999)}")
    children: List['UIElement'] = field(default_factory=list)
    properties: Dict = field(default_factory=dict)
    
    def contains_point(self, x: int, y: int) -> bool:
        """Check if a point is within this element's bounds"""
        return (self.x <= x <= self.x + self.width and 
                self.y <= y <= self.y + self.height)
    
    def overlaps_with(self, other: 'UIElement') -> bool:
        """Check if this element overlaps with another"""
        return not (self.x + self.width <= other.x or 
                   other.x + other.width <= self.x or
                   self.y + self.height <= other.y or
                   other.y + other.height <= self.y)
    
    def to_dict(self) -> Dict:
        """Convert element to dictionary representation"""
        return {
            'type': self.type.value,
            'x': self.x,
            'y': self.y,
            'width': self.width,
            'height': self.height,
            'color': self.color,
            'id': self.id,
            'properties': self.properties,
            'children': [child.to_dict() for child in self.children]
        }


@dataclass
class Canvas:
    """Represents the main canvas containing UI elements"""
    width: int = 800
    height: int = 600
    elements: List[UIElement] = field(default_factory=list)
    background_color: str = "#FFFFFF"
    metadata: Dict = field(default_factory=dict)
    
    def add_element(self, element: UIElement) -> bool:
        """Add an element to the canvas if it fits and doesn't overlap"""
        # Check bounds
        if (element.x < 0 or element.y < 0 or 
            element.x + element.width > self.width or 
            element.y + element.height > self.height):
            return False
        
        # Check overlaps (optional - can be disabled for layered designs)
        if self.metadata.get('allow_overlaps', False):
            self.elements.append(element)
            return True
        
        for existing in self.elements:
            if element.overlaps_with(existing):
                return False
        
        self.elements.append(element)
        return True
    
    def remove_element(self, element_id: str) -> bool:
        """Remove an element by its ID"""
        for i, element in enumerate(self.elements):
            if element.id == element_id:
                del self.elements[i]
                return True
        return False
    
    def clear(self):
        """Clear all elements from the canvas"""
        self.elements = []
    
    def to_image(self, resolution: int = 800) -> np.ndarray:
        """Convert canvas to a numpy array image representation"""
        from PIL import Image, ImageDraw
        
        # Create image
        scale = resolution / max(self.width, self.height)
        img_width = int(self.width * scale)
        img_height = int(self.height * scale)
        
        img = Image.new('RGB', (img_width, img_height), self.background_color)
        draw = ImageDraw.Draw(img)
        
        # Draw elements
        for element in self.elements:
            x1 = int(element.x * scale)
            y1 = int(element.y * scale)
            x2 = int((element.x + element.width) * scale)
            y2 = int((element.y + element.height) * scale)
            
            draw.rectangle([x1, y1, x2, y2], fill=element.color)
        
        return np.array(img)
    
    def to_dict(self) -> Dict:
        """Convert canvas to dictionary representation"""
        return {
            'width': self.width,
            'height': self.height,
            'background_color': self.background_color,
            'elements': [element.to_dict() for element in self.elements],
            'metadata': self.metadata
        }


@dataclass
class DesignPattern:
    """Represents a reusable design pattern"""
    name: str
    description: str
    elements: List[Dict]  # Template elements with relative positions
    constraints: Dict = field(default_factory=dict)
    
    def instantiate(self, x: int = 0, y: int = 0, scale: float = 1.0) -> List[UIElement]:
        """Create concrete elements from this pattern"""
        instances = []
        for template in self.elements:
            element = UIElement(
                type=ElementType(template['type']),
                x=int(x + template['x'] * scale),
                y=int(y + template['y'] * scale),
                width=int(template['width'] * scale),
                height=int(template['height'] * scale),
                color=template.get('color', '#808080'),
                properties=template.get('properties', {})
            )
            instances.append(element)
        return instances
