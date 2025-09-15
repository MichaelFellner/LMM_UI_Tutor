"""
Evaluation metrics and scoring functions for UI designs
"""
import numpy as np
from typing import Dict, List, Tuple, Optional
from models import Canvas, UIElement
from scipy.spatial.distance import cdist
import cv2


class UIEvaluator:
    """Evaluates UI designs based on various metrics"""
    
    def __init__(self):
        self.metrics = {
            'alignment': self.evaluate_alignment,
            'balance': self.evaluate_balance,
            'density': self.evaluate_density,
            'consistency': self.evaluate_consistency,
            'whitespace': self.evaluate_whitespace,
            'hierarchy': self.evaluate_hierarchy,
        }
    
    def evaluate(self, canvas: Canvas) -> Dict[str, float]:
        """Evaluate a canvas using all metrics"""
        scores = {}
        for metric_name, metric_func in self.metrics.items():
            scores[metric_name] = metric_func(canvas)
        
        # Calculate overall score
        scores['overall'] = np.mean(list(scores.values()))
        return scores
    
    def evaluate_alignment(self, canvas: Canvas) -> float:
        """
        Evaluate how well elements are aligned with each other
        Returns a score between 0 and 1 (1 being perfect alignment)
        """
        if len(canvas.elements) < 2:
            return 1.0
        
        # Check horizontal and vertical alignments
        x_positions = []
        y_positions = []
        x_ends = []
        y_ends = []
        
        for element in canvas.elements:
            x_positions.append(element.x)
            y_positions.append(element.y)
            x_ends.append(element.x + element.width)
            y_ends.append(element.y + element.height)
        
        # Count aligned edges (with tolerance)
        tolerance = 5
        alignment_count = 0
        total_pairs = len(canvas.elements) * (len(canvas.elements) - 1)
        
        for i in range(len(canvas.elements)):
            for j in range(i + 1, len(canvas.elements)):
                # Check various alignments
                if abs(x_positions[i] - x_positions[j]) <= tolerance:
                    alignment_count += 1
                if abs(y_positions[i] - y_positions[j]) <= tolerance:
                    alignment_count += 1
                if abs(x_ends[i] - x_ends[j]) <= tolerance:
                    alignment_count += 1
                if abs(y_ends[i] - y_ends[j]) <= tolerance:
                    alignment_count += 1
                if abs(x_positions[i] - x_ends[j]) <= tolerance:
                    alignment_count += 1
                if abs(y_positions[i] - y_ends[j]) <= tolerance:
                    alignment_count += 1
        
        # Normalize score
        max_alignments = total_pairs * 3  # Maximum possible alignments
        score = min(1.0, alignment_count / max_alignments)
        return score
    
    def evaluate_balance(self, canvas: Canvas) -> float:
        """
        Evaluate visual balance of the layout
        Returns a score between 0 and 1 (1 being perfectly balanced)
        """
        if not canvas.elements:
            return 1.0
        
        # Calculate center of mass
        center_x = canvas.width / 2
        center_y = canvas.height / 2
        
        # Calculate weighted positions
        total_area = 0
        weighted_x = 0
        weighted_y = 0
        
        for element in canvas.elements:
            area = element.width * element.height
            element_center_x = element.x + element.width / 2
            element_center_y = element.y + element.height / 2
            
            weighted_x += element_center_x * area
            weighted_y += element_center_y * area
            total_area += area
        
        if total_area == 0:
            return 1.0
        
        # Calculate center of visual mass
        visual_center_x = weighted_x / total_area
        visual_center_y = weighted_y / total_area
        
        # Calculate distance from ideal center
        distance = np.sqrt((visual_center_x - center_x) ** 2 + 
                          (visual_center_y - center_y) ** 2)
        max_distance = np.sqrt(center_x ** 2 + center_y ** 2)
        
        # Convert to score (closer to center = higher score)
        score = 1.0 - (distance / max_distance)
        return max(0.0, min(1.0, score))
    
    def evaluate_density(self, canvas: Canvas) -> float:
        """
        Evaluate the density of elements (not too sparse, not too crowded)
        Returns a score between 0 and 1
        """
        if not canvas.elements:
            return 0.5
        
        # Calculate total area covered by elements
        covered_area = 0
        for element in canvas.elements:
            covered_area += element.width * element.height
        
        total_area = canvas.width * canvas.height
        density = covered_area / total_area
        
        # Ideal density is around 0.4-0.6
        if 0.4 <= density <= 0.6:
            return 1.0
        elif density < 0.4:
            return density / 0.4
        else:
            return max(0.0, 1.0 - (density - 0.6) / 0.4)
    
    def evaluate_consistency(self, canvas: Canvas) -> float:
        """
        Evaluate consistency in element sizes and spacing
        Returns a score between 0 and 1
        """
        if len(canvas.elements) < 2:
            return 1.0
        
        # Analyze size consistency
        widths = [e.width for e in canvas.elements]
        heights = [e.height for e in canvas.elements]
        
        # Calculate coefficient of variation (lower is more consistent)
        width_cv = np.std(widths) / np.mean(widths) if np.mean(widths) > 0 else 0
        height_cv = np.std(heights) / np.mean(heights) if np.mean(heights) > 0 else 0
        
        # Convert to score (lower CV = higher score)
        size_score = max(0.0, 1.0 - (width_cv + height_cv) / 2)
        
        # Analyze spacing consistency
        if len(canvas.elements) > 2:
            positions = np.array([[e.x + e.width/2, e.y + e.height/2] 
                                 for e in canvas.elements])
            distances = cdist(positions, positions)
            
            # Get non-zero distances
            non_zero_distances = distances[distances > 0]
            if len(non_zero_distances) > 0:
                spacing_cv = np.std(non_zero_distances) / np.mean(non_zero_distances)
                spacing_score = max(0.0, 1.0 - spacing_cv)
            else:
                spacing_score = 1.0
        else:
            spacing_score = 1.0
        
        # Combine scores
        return (size_score + spacing_score) / 2
    
    def evaluate_whitespace(self, canvas: Canvas) -> float:
        """
        Evaluate the distribution and quality of whitespace
        Returns a score between 0 and 1
        """
        if not canvas.elements:
            return 0.0  # Empty canvas has too much whitespace
        
        # Create a binary mask of the canvas
        mask = np.zeros((canvas.height, canvas.width), dtype=np.uint8)
        
        for element in canvas.elements:
            mask[element.y:element.y + element.height, 
                 element.x:element.x + element.width] = 255
        
        # Calculate whitespace percentage
        whitespace_ratio = 1.0 - (np.sum(mask > 0) / (canvas.width * canvas.height))
        
        # Ideal whitespace is around 30-50%
        if 0.3 <= whitespace_ratio <= 0.5:
            whitespace_score = 1.0
        elif whitespace_ratio < 0.3:
            whitespace_score = whitespace_ratio / 0.3
        else:
            whitespace_score = max(0.0, 1.0 - (whitespace_ratio - 0.5) / 0.5)
        
        # Analyze whitespace distribution using connected components
        inverted_mask = 255 - mask
        num_labels, labels = cv2.connectedComponents(inverted_mask)
        
        if num_labels > 1:
            # Calculate sizes of whitespace regions
            region_sizes = []
            for label in range(1, num_labels):
                region_size = np.sum(labels == label)
                if region_size > 100:  # Ignore tiny regions
                    region_sizes.append(region_size)
            
            if region_sizes:
                # Check if whitespace is well-distributed (not all in one place)
                distribution_cv = np.std(region_sizes) / np.mean(region_sizes)
                distribution_score = max(0.0, 1.0 - distribution_cv / 2)
            else:
                distribution_score = 0.5
        else:
            distribution_score = 0.5
        
        return (whitespace_score + distribution_score) / 2
    
    def evaluate_hierarchy(self, canvas: Canvas) -> float:
        """
        Evaluate visual hierarchy based on element sizes and positions
        Returns a score between 0 and 1
        """
        if not canvas.elements:
            return 0.0
        
        # Analyze size hierarchy
        sizes = [e.width * e.height for e in canvas.elements]
        unique_sizes = len(set(sizes))
        
        # Good hierarchy has 3-5 distinct size levels
        if 3 <= unique_sizes <= 5:
            size_hierarchy_score = 1.0
        elif unique_sizes < 3:
            size_hierarchy_score = unique_sizes / 3
        else:
            size_hierarchy_score = max(0.0, 1.0 - (unique_sizes - 5) / 5)
        
        # Analyze position hierarchy (top elements should be larger/important)
        position_scores = []
        for element in canvas.elements:
            # Elements at top and left are typically more important
            position_importance = 1.0 - (element.y / canvas.height) * 0.5
            position_importance *= 1.0 - (element.x / canvas.width) * 0.3
            
            # Size importance
            size_importance = (element.width * element.height) / (canvas.width * canvas.height)
            
            # Check if position and size importance align
            alignment = 1.0 - abs(position_importance - size_importance * 10)
            position_scores.append(max(0.0, alignment))
        
        position_hierarchy_score = np.mean(position_scores) if position_scores else 0.5
        
        return (size_hierarchy_score + position_hierarchy_score) / 2


class ComputerVisionEvaluator:
    """Evaluates UI designs using computer vision techniques"""
    
    def __init__(self):
        self.target_features = None
    
    def extract_features(self, canvas: Canvas) -> np.ndarray:
        """Extract visual features from a canvas"""
        # Convert canvas to image
        img = canvas.to_image(resolution=400)
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # Extract features
        features = []
        
        # 1. Edge detection features
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        features.append(edge_density)
        
        # 2. Corner detection features
        corners = cv2.goodFeaturesToTrack(gray, maxCorners=100, qualityLevel=0.01, minDistance=10)
        corner_count = len(corners) if corners is not None else 0
        features.append(corner_count / 100.0)  # Normalize
        
        # 3. Histogram features
        hist = cv2.calcHist([gray], [0], None, [16], [0, 256])
        hist = hist.flatten() / hist.sum()  # Normalize
        features.extend(hist.tolist())
        
        # 4. Texture features (using Laplacian variance)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        texture_score = laplacian.var() / 1000.0  # Normalize
        features.append(texture_score)
        
        # 5. Symmetry features
        symmetry_score = self._calculate_symmetry(gray)
        features.append(symmetry_score)
        
        return np.array(features)
    
    def _calculate_symmetry(self, img: np.ndarray) -> float:
        """Calculate symmetry score for an image"""
        h, w = img.shape
        
        # Vertical symmetry
        left_half = img[:, :w//2]
        right_half = img[:, w//2:w//2*2]
        right_flipped = np.fliplr(right_half)
        
        if left_half.shape == right_flipped.shape:
            vertical_symmetry = 1.0 - np.mean(np.abs(left_half - right_flipped)) / 255.0
        else:
            vertical_symmetry = 0.0
        
        # Horizontal symmetry
        top_half = img[:h//2, :]
        bottom_half = img[h//2:h//2*2, :]
        bottom_flipped = np.flipud(bottom_half)
        
        if top_half.shape == bottom_flipped.shape:
            horizontal_symmetry = 1.0 - np.mean(np.abs(top_half - bottom_flipped)) / 255.0
        else:
            horizontal_symmetry = 0.0
        
        return (vertical_symmetry + horizontal_symmetry) / 2
    
    def compare_designs(self, canvas1: Canvas, canvas2: Canvas) -> float:
        """Compare two designs and return similarity score"""
        features1 = self.extract_features(canvas1)
        features2 = self.extract_features(canvas2)
        
        # Calculate cosine similarity
        similarity = np.dot(features1, features2) / (np.linalg.norm(features1) * np.linalg.norm(features2))
        return max(0.0, min(1.0, similarity))
