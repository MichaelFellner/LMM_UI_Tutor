"""
Visualization for Hierarchical Recursive UI System
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle, FancyBboxPatch
import numpy as np
from typing import Dict, List, Optional
try:
    import networkx as nx
except ImportError:
    print("Warning: networkx not installed. Hierarchy tree visualization will be disabled.")
    print("Install with: pip install networkx")
    nx = None


def visualize_layout(layout: Dict, title: str = "Hierarchical UI Layout", 
                    show_hierarchy: bool = True, figsize: tuple = (15, 8)):
    """
    Visualize the hierarchical UI layout
    
    Args:
        layout: Layout dictionary from HierarchicalUIGenerator
        title: Title for the visualization
        show_hierarchy: Whether to show hierarchy tree
        figsize: Figure size
    """
    if show_hierarchy:
        fig = plt.figure(figsize=figsize)
        # Layout view
        ax1 = plt.subplot(121)
        # Hierarchy tree view
        ax2 = plt.subplot(122)
    else:
        fig, ax1 = plt.subplots(figsize=(figsize[0]/2, figsize[1]))
        ax2 = None
    
    # Draw canvas
    canvas_w = layout['canvas_width']
    canvas_h = layout['canvas_height']
    
    ax1.add_patch(Rectangle((0, 0), canvas_w, canvas_h, 
                           fill=False, edgecolor='black', linewidth=2))
    
    # Color scheme based on hierarchy level
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c']
    
    # Draw elements
    elements = layout.get('elements', [])
    for element in elements:
        level = element.level if hasattr(element, 'level') else 0
        color = colors[level % len(colors)]
        
        # Draw element rectangle
        rect = FancyBboxPatch(
            (element.x, element.y),
            element.width,
            element.height,
            boxstyle="round,pad=2",
            facecolor=color,
            edgecolor='white',
            alpha=0.7,
            linewidth=2
        )
        ax1.add_patch(rect)
        
        # Add label
        label = f"{element.type}\n{element.id}\nP:{element.priority:.1f}"
        ax1.text(element.x + element.width/2, 
                element.y + element.height/2,
                label,
                ha='center', va='center',
                fontsize=8, 
                color='white',
                weight='bold')
    
    ax1.set_xlim(0, canvas_w)
    ax1.set_ylim(0, canvas_h)
    ax1.set_aspect('equal')
    ax1.invert_yaxis()  # Flip y-axis to match typical UI coordinates
    ax1.set_title("Layout View", fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # Draw hierarchy tree if requested
    if show_hierarchy and ax2 and 'hierarchy' in layout:
        if nx is not None:
            draw_hierarchy_tree(ax2, layout['hierarchy'], elements)
            ax2.set_title("Hierarchy Tree", fontsize=12)
        else:
            ax2.text(0.5, 0.5, "NetworkX not installed\nHierarchy tree unavailable", 
                    ha='center', va='center', fontsize=12)
            ax2.set_title("Hierarchy Tree", fontsize=12)
            ax2.axis('off')
    
    plt.suptitle(title, fontsize=14, weight='bold')
    plt.tight_layout()
    return fig


def draw_hierarchy_tree(ax, hierarchy, elements):
    """Draw the hierarchy tree structure"""
    G = nx.DiGraph()
    pos = {}
    labels = {}
    node_colors = {}
    
    # Build graph from hierarchy
    def add_nodes(region, parent=None, x=0.5, y=1.0, width=1.0, level=0):
        node_id = region.element_id if region.element_id else f"region_{id(region)}"
        G.add_node(node_id)
        
        # Find element for this node
        element = next((e for e in elements if e.id == region.element_id), None)
        if element:
            labels[node_id] = f"{element.type}\n{element.id}"
            node_colors[node_id] = '#3498db'
        else:
            labels[node_id] = "Empty"
            node_colors[node_id] = '#cccccc'
        
        pos[node_id] = (x, y)
        
        if parent:
            G.add_edge(parent, node_id)
        
        # Add children
        if region.children:
            child_width = width / len(region.children)
            for i, child in enumerate(region.children):
                child_x = x - width/2 + child_width/2 + i * child_width
                add_nodes(child, node_id, child_x, y - 0.2, child_width, level + 1)
        
        return node_id
    
    if hierarchy:
        add_nodes(hierarchy)
    
    # Draw the tree
    if G.nodes():
        # Make sure node_colors list matches the order of nodes in G
        node_color_list = [node_colors.get(node, '#cccccc') for node in G.nodes()]
        
        nx.draw(G, pos, ax=ax, 
               labels=labels, 
               node_color=node_color_list,
               node_size=2000,
               font_size=8,
               font_weight='bold',
               arrows=True,
               edge_color='gray',
               node_shape='s')
    
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    ax.axis('off')


def visualize_training_progress(history: List[Dict], figsize: tuple = (12, 8)):
    """
    Visualize RL training progress
    
    Args:
        history: Training history from RLUIOptimizer
        figsize: Figure size
    """
    if not history:
        print("No training history to visualize")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    episodes = [h['episode'] for h in history]
    scores = [h['score'] for h in history]
    best_scores = [h['best_score'] for h in history]
    epsilons = [h['epsilon'] for h in history]
    
    # Score progression
    ax = axes[0, 0]
    ax.plot(episodes, scores, 'b-', label='Current Score', alpha=0.6)
    ax.plot(episodes, best_scores, 'r-', label='Best Score', linewidth=2)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Score')
    ax.set_title('Layout Quality Score')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Score improvement
    ax = axes[0, 1]
    improvements = [best_scores[i] - best_scores[0] for i in range(len(best_scores))]
    ax.plot(episodes, improvements, 'g-', linewidth=2)
    ax.fill_between(episodes, 0, improvements, alpha=0.3, color='green')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Improvement')
    ax.set_title('Score Improvement from Baseline')
    ax.grid(True, alpha=0.3)
    
    # Exploration rate
    ax = axes[1, 0]
    ax.plot(episodes, epsilons, 'orange', linewidth=2)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Epsilon')
    ax.set_title('Exploration Rate (ε)')
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3)
    
    # Learning curve smoothing
    ax = axes[1, 1]
    window = min(10, len(scores) // 5)
    if window > 1:
        smoothed = np.convolve(scores, np.ones(window)/window, mode='valid')
        smooth_episodes = episodes[window-1:]
        ax.plot(smooth_episodes, smoothed, 'purple', linewidth=2, label=f'{window}-episode average')
    ax.plot(episodes, scores, 'purple', alpha=0.3, label='Raw scores')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Score')
    ax.set_title('Smoothed Learning Curve')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('Reinforcement Learning Training Progress', fontsize=14, weight='bold')
    plt.tight_layout()
    return fig


def compare_layouts(layouts: List[Dict], titles: List[str] = None, figsize: tuple = (15, 5)):
    """
    Compare multiple layouts side by side
    
    Args:
        layouts: List of layout dictionaries
        titles: Optional titles for each layout
        figsize: Figure size
    """
    n = len(layouts)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    
    if n == 1:
        axes = [axes]
    
    for i, (layout, ax) in enumerate(zip(layouts, axes)):
        # Draw canvas
        canvas_w = layout['canvas_width']
        canvas_h = layout['canvas_height']
        
        ax.add_patch(Rectangle((0, 0), canvas_w, canvas_h, 
                              fill=False, edgecolor='black', linewidth=2))
        
        # Draw elements
        colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c']
        
        for element in layout.get('elements', []):
            level = element.level if hasattr(element, 'level') else 0
            color = colors[level % len(colors)]
            
            rect = Rectangle(
                (element.x, element.y),
                element.width,
                element.height,
                facecolor=color,
                edgecolor='white',
                alpha=0.7,
                linewidth=1
            )
            ax.add_patch(rect)
            
            # Simple label
            ax.text(element.x + element.width/2, 
                   element.y + element.height/2,
                   element.type[:3].upper(),
                   ha='center', va='center',
                   fontsize=8, 
                   color='white',
                   weight='bold')
        
        ax.set_xlim(0, canvas_w)
        ax.set_ylim(0, canvas_h)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        
        title = titles[i] if titles and i < len(titles) else f"Layout {i+1}"
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Layout Comparison', fontsize=14, weight='bold')
    plt.tight_layout()
    return fig


def visualize_metrics(metrics: Dict, title: str = "Layout Metrics"):
    """
    Visualize layout quality metrics as a radar chart
    
    Args:
        metrics: Dictionary of metric values
        title: Chart title
    """
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
    
    # Remove 'overall' for individual metrics
    individual_metrics = {k: v for k, v in metrics.items() if k != 'overall'}
    
    if not individual_metrics:
        return fig
    
    # Prepare data
    categories = list(individual_metrics.keys())
    values = list(individual_metrics.values())
    
    # Compute angle for each axis
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    values += values[:1]  # Complete the circle
    angles += angles[:1]
    
    # Plot
    ax.plot(angles, values, 'o-', linewidth=2, color='#3498db')
    ax.fill(angles, values, alpha=0.25, color='#3498db')
    
    # Set labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([cat.capitalize() for cat in categories])
    ax.set_ylim(0, 1)
    
    # Add grid
    ax.set_rticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'])
    ax.grid(True)
    
    # Add overall score in the center
    if 'overall' in metrics:
        ax.text(0, 0, f"Overall\n{metrics['overall']:.2f}", 
               ha='center', va='center', fontsize=14, weight='bold',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.title(title, fontsize=14, weight='bold', pad=20)
    return fig
