"""
Visualization utilities for UI designs
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Dict, List, Optional
import numpy as np
from models import Canvas, UIElement
import seaborn as sns


class UIVisualizer:
    """Handles visualization of UI designs"""
    
    def __init__(self):
        self.style = 'default'
        try:
            sns.set_style('whitegrid')
        except:
            pass  # Seaborn is optional
    
    def visualize_canvas(self, canvas: Canvas, ax=None, title: str = "Generated UI", show_labels: bool = True):
        """Visualize a canvas on a given axis or create a new figure"""
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))
        
        # Draw background
        ax.add_patch(patches.Rectangle((0, 0), canvas.width, canvas.height, 
                                       linewidth=2, edgecolor='black', 
                                       facecolor=canvas.background_color if hasattr(canvas, 'background_color') else '#FFFFFF'))
        
        # Draw elements
        for element in canvas.elements:
            rect = patches.Rectangle(
                (element.x, element.y),
                element.width,
                element.height,
                linewidth=1,
                edgecolor='darkgray',
                facecolor=element.color,
                alpha=0.8
            )
            ax.add_patch(rect)
            
            # Add element type label if requested
            if show_labels:
                ax.text(element.x + element.width/2, 
                       element.y + element.height/2,
                       element.type.value[:3].upper(),  # Shortened label
                       ha='center', va='center',
                       fontsize=8, color='white',
                       weight='bold')
        
        ax.set_xlim(0, canvas.width)
        ax.set_ylim(0, canvas.height)
        ax.set_aspect('equal')
        ax.set_title(title, fontsize=12, weight='bold')
        ax.grid(True, alpha=0.2)
        ax.invert_yaxis()  # Invert y-axis to match typical UI coordinate system
        
        return ax
    
    def visualize(self, canvas: Canvas, title: str = "Generated UI Diagram", scores: Dict = None):
        """Visualize the canvas with optional scores"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Main canvas visualization
        ax1.add_patch(patches.Rectangle((0, 0), canvas.width, canvas.height, 
                                        linewidth=2, edgecolor='black', 
                                        facecolor='#ECF0F1'))
        
        for element in canvas.elements:
            rect = patches.Rectangle(
                (element.x, element.y),
                element.width,
                element.height,
                linewidth=1,
                edgecolor='white',
                facecolor=element.color,
                alpha=0.8
            )
            ax1.add_patch(rect)
            
            ax1.text(element.x + element.width/2, 
                    element.y + element.height/2,
                    element.type.value.upper(),
                    ha='center', va='center',
                    fontsize=10, color='white',
                    weight='bold')
        
        ax1.set_xlim(0, canvas.width)
        ax1.set_ylim(0, canvas.height)
        ax1.set_aspect('equal')
        ax1.set_title(title, fontsize=14, weight='bold')
        ax1.grid(True, alpha=0.3)
        
        # CV analysis visualization
        img = canvas.to_image(resolution=400)
        ax2.imshow(img)
        ax2.set_title("Computer Vision Analysis", fontsize=14, weight='bold')
        ax2.axis('off')
        
        # Add scores if provided
        if scores:
            score_text = "Design Metrics:\n" + "-" * 20 + "\n"
            for k, v in scores.items():
                if k != 'overall':
                    score_text += f"{k.capitalize()}: {v:.3f}\n"
            score_text += "-" * 20 + f"\nOverall: {scores['overall']:.3f}"
            
            fig.text(0.95, 0.5, score_text, fontsize=10, va='center',
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.7))
        
        plt.tight_layout()
        return fig
    
    def visualize_multiple(self, canvases: List[Canvas], titles: List[str] = None):
        """Visualize multiple canvases in a grid"""
        n = len(canvases)
        cols = min(3, n)
        rows = (n + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 6*rows))
        if n == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for i, canvas in enumerate(canvases):
            ax = axes[i]
            self._draw_canvas(ax, canvas)
            
            if titles and i < len(titles):
                ax.set_title(titles[i])
            else:
                ax.set_title(f"Design {i+1}")
        
        # Hide extra subplots
        for i in range(n, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        return fig
    
    def _draw_canvas(self, ax, canvas: Canvas):
        """Draw a canvas on a matplotlib axis"""
        # Draw background
        ax.add_patch(patches.Rectangle((0, 0), canvas.width, canvas.height, 
                                       linewidth=2, edgecolor='black', 
                                       facecolor=canvas.background_color))
        
        # Draw elements
        for element in canvas.elements:
            rect = patches.Rectangle(
                (element.x, element.y),
                element.width,
                element.height,
                linewidth=1,
                edgecolor='white',
                facecolor=element.color,
                alpha=0.8
            )
            ax.add_patch(rect)
            
            # Add element type label
            ax.text(element.x + element.width/2, 
                   element.y + element.height/2,
                   element.type.value.upper(),
                   ha='center', va='center',
                   fontsize=8, color='white',
                   weight='bold')
        
        ax.set_xlim(0, canvas.width)
        ax.set_ylim(0, canvas.height)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
    
    def visualize_metrics(self, scores_history: List[Dict], title: str = "Metrics Over Time"):
        """Visualize metrics evolution over time"""
        if not scores_history:
            return None
        
        metrics = list(scores_history[0].keys())
        metrics.remove('overall') if 'overall' in metrics else None
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics[:6]):
            ax = axes[i]
            values = [scores[metric] for scores in scores_history]
            ax.plot(values, marker='o')
            ax.set_title(metric.capitalize())
            ax.set_xlabel('Iteration')
            ax.set_ylabel('Score')
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
        
        # Hide extra subplots
        for i in range(len(metrics), 6):
            axes[i].set_visible(False)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig
    
    def create_animation(self, canvases: List[Canvas], filename: str = "ui_evolution.gif"):
        """Create an animation showing UI evolution"""
        from matplotlib.animation import FuncAnimation, PillowWriter
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        def update(frame):
            ax.clear()
            self._draw_canvas(ax, canvases[frame])
            ax.set_title(f"Iteration {frame + 1}")
        
        anim = FuncAnimation(fig, update, frames=len(canvases), interval=500)
        
        writer = PillowWriter(fps=2)
        anim.save(filename, writer=writer)
        plt.close()
        
        return filename
