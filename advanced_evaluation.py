"""
Advanced Evaluation System for UI Designs with Neural Network-based Assessment
"""
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from scipy.stats import entropy
try:
    from skimage.metrics import structural_similarity as ssim
except ImportError:
    from skimage.measure import compare_ssim as ssim
import cv2
import warnings
warnings.filterwarnings('ignore')

from models import Canvas, UIElement, ElementType


class PerceptualMetrics:
    """Advanced perceptual metrics based on human visual perception"""
    
    @staticmethod
    def visual_saliency(image: np.ndarray) -> float:
        """Calculate visual saliency score using spectral residual approach"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Spectral Residual approach
        img_float = gray.astype(np.float32)
        myFFT = np.fft.fft2(img_float)
        myLogAmplitude = np.log(np.abs(myFFT) + 1e-10)
        myPhase = np.angle(myFFT)
        
        # Spectral residual
        mySpectralResidual = myLogAmplitude - cv2.boxFilter(myLogAmplitude, -1, (3, 3))
        
        # Saliency map
        saliencyMap = np.abs(np.fft.ifft2(np.exp(mySpectralResidual + 1j * myPhase)))
        saliencyMap = cv2.GaussianBlur(saliencyMap, (11, 11), 2.5)
        saliencyMap = (saliencyMap - saliencyMap.min()) / (saliencyMap.max() - saliencyMap.min() + 1e-10)
        
        # Calculate saliency score (entropy of saliency distribution)
        hist, _ = np.histogram(saliencyMap.flatten(), bins=50, density=True)
        saliency_entropy = entropy(hist + 1e-10)
        
        return float(saliency_entropy / np.log(50))  # Normalize by max entropy
    
    @staticmethod
    def color_harmony(canvas: Canvas) -> float:
        """Evaluate color harmony using color theory principles"""
        if not canvas.elements:
            return 0.5
        
        # Extract colors from elements
        colors = []
        for element in canvas.elements:
            # Convert hex to RGB
            color = element.color.lstrip('#')
            rgb = tuple(int(color[i:i+2], 16) for i in (0, 2, 4))
            colors.append(rgb)
        
        if len(colors) < 2:
            return 1.0
        
        # Convert to HSV for better color analysis
        hsv_colors = []
        for rgb in colors:
            hsv = cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2HSV)[0][0]
            hsv_colors.append(hsv)
        
        # Analyze hue relationships
        hues = [hsv[0] for hsv in hsv_colors]
        hue_diffs = []
        
        for i in range(len(hues)):
            for j in range(i + 1, len(hues)):
                diff = abs(hues[i] - hues[j])
                diff = min(diff, 360 - diff)  # Circular difference
                hue_diffs.append(diff)
        
        # Check for color harmony patterns
        harmony_score = 0
        
        # Complementary (180° apart)
        complementary = sum(1 for d in hue_diffs if 170 <= d <= 190) / len(hue_diffs)
        
        # Analogous (30° apart)
        analogous = sum(1 for d in hue_diffs if 20 <= d <= 40) / len(hue_diffs)
        
        # Triadic (120° apart)
        triadic = sum(1 for d in hue_diffs if 110 <= d <= 130) / len(hue_diffs)
        
        # Monochromatic (same hue)
        monochromatic = sum(1 for d in hue_diffs if d <= 10) / len(hue_diffs)
        
        harmony_score = max(complementary, analogous, triadic, monochromatic)
        
        # Also consider saturation and value consistency
        saturations = [hsv[1] for hsv in hsv_colors]
        values = [hsv[2] for hsv in hsv_colors]
        
        sat_consistency = 1.0 - (np.std(saturations) / 255.0)
        val_consistency = 1.0 - (np.std(values) / 255.0)
        
        return float(harmony_score * 0.6 + sat_consistency * 0.2 + val_consistency * 0.2)
    
    @staticmethod
    def gestalt_principles(canvas: Canvas) -> Dict[str, float]:
        """Evaluate design based on Gestalt principles"""
        if not canvas.elements:
            return {'proximity': 0, 'similarity': 0, 'continuity': 0, 'closure': 0}
        
        scores = {}
        
        # Proximity: Elements close together are perceived as groups
        positions = np.array([[e.x + e.width/2, e.y + e.height/2] for e in canvas.elements])
        if len(positions) > 1:
            distances = cdist(positions, positions)
            np.fill_diagonal(distances, np.inf)
            min_distances = distances.min(axis=1)
            
            # Good proximity has consistent spacing
            proximity_std = np.std(min_distances)
            max_std = np.sqrt(canvas.width**2 + canvas.height**2) / 4
            scores['proximity'] = max(0, 1.0 - proximity_std / max_std)
        else:
            scores['proximity'] = 1.0
        
        # Similarity: Similar elements are perceived as related
        sizes = [(e.width, e.height) for e in canvas.elements]
        size_groups = {}
        for size in sizes:
            key = f"{size[0]//20}_{size[1]//20}"  # Group by approximate size
            size_groups[key] = size_groups.get(key, 0) + 1
        
        # More grouped sizes = better similarity
        if len(size_groups) > 0:
            max_group = max(size_groups.values())
            scores['similarity'] = max_group / len(canvas.elements)
        else:
            scores['similarity'] = 0.5
        
        # Continuity: Elements aligned on a line or curve
        alignment_score = 0
        for i, e1 in enumerate(canvas.elements):
            for e2 in canvas.elements[i+1:]:
                # Check horizontal alignment
                if abs(e1.y - e2.y) < 10 or abs((e1.y + e1.height) - (e2.y + e2.height)) < 10:
                    alignment_score += 1
                # Check vertical alignment
                if abs(e1.x - e2.x) < 10 or abs((e1.x + e1.width) - (e2.x + e2.width)) < 10:
                    alignment_score += 1
        
        max_alignments = len(canvas.elements) * (len(canvas.elements) - 1)
        scores['continuity'] = alignment_score / max_alignments if max_alignments > 0 else 0
        
        # Closure: Tendency to see complete figures
        # Check if elements form enclosed regions
        img = canvas.to_image(resolution=200)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # More closed contours = better closure
        closed_contours = sum(1 for c in contours if cv2.contourArea(c) > 100)
        scores['closure'] = min(1.0, closed_contours / max(1, len(canvas.elements)))
        
        return scores


class NeuralEvaluator(nn.Module):
    """Neural network-based UI evaluator"""
    
    def __init__(self, input_size: int = 128, hidden_sizes: List[int] = [256, 128, 64]):
        super().__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_size = hidden_size
        
        # Output layer for multiple metrics
        self.feature_extractor = nn.Sequential(*layers)
        self.metric_heads = nn.ModuleDict({
            'aesthetics': nn.Linear(prev_size, 1),
            'usability': nn.Linear(prev_size, 1),
            'consistency': nn.Linear(prev_size, 1),
            'innovation': nn.Linear(prev_size, 1),
            'overall': nn.Linear(prev_size, 1)
        })
        
        # Attention mechanism for feature importance
        self.attention = nn.Sequential(
            nn.Linear(prev_size, prev_size // 2),
            nn.Tanh(),
            nn.Linear(prev_size // 2, prev_size),
            nn.Softmax(dim=-1)
        )
    
    def forward(self, x):
        # Extract features
        features = self.feature_extractor(x)
        
        # Apply attention
        attention_weights = self.attention(features)
        attended_features = features * attention_weights
        
        # Generate metric predictions
        metrics = {}
        for metric_name, head in self.metric_heads.items():
            metrics[metric_name] = torch.sigmoid(head(attended_features))
        
        return metrics


class AdvancedUIEvaluator:
    """Advanced evaluation system combining multiple evaluation techniques"""
    
    def __init__(self, use_neural: bool = True, neural_model_path: Optional[str] = None):
        self.use_neural = use_neural
        self.perceptual = PerceptualMetrics()
        
        # Initialize neural evaluator if requested
        if use_neural:
            self.neural_evaluator = NeuralEvaluator()
            if neural_model_path:
                self.load_neural_model(neural_model_path)
            else:
                self._initialize_neural_weights()
        
        # Feature extractor for neural network
        self.feature_dim = 128
        
        # Cached reference designs for comparison
        self.reference_designs = []
        
    def _initialize_neural_weights(self):
        """Initialize neural network with sensible weights"""
        for module in self.neural_evaluator.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def extract_features(self, canvas: Canvas) -> np.ndarray:
        """Extract comprehensive feature vector from canvas"""
        features = []
        
        # 1. Basic layout features
        if canvas.elements:
            # Element count and density
            features.append(len(canvas.elements) / 20.0)  # Normalized by typical max
            
            total_area = sum(e.width * e.height for e in canvas.elements)
            canvas_area = canvas.width * canvas.height
            features.append(total_area / canvas_area)
            
            # Position statistics
            x_positions = [e.x + e.width/2 for e in canvas.elements]
            y_positions = [e.y + e.height/2 for e in canvas.elements]
            
            features.extend([
                np.mean(x_positions) / canvas.width,
                np.mean(y_positions) / canvas.height,
                np.std(x_positions) / canvas.width,
                np.std(y_positions) / canvas.height
            ])
            
            # Size statistics
            widths = [e.width for e in canvas.elements]
            heights = [e.height for e in canvas.elements]
            
            features.extend([
                np.mean(widths) / canvas.width,
                np.mean(heights) / canvas.height,
                np.std(widths) / canvas.width if len(widths) > 1 else 0,
                np.std(heights) / canvas.height if len(heights) > 1 else 0
            ])
        else:
            features.extend([0] * 10)
        
        # 2. Visual features from image representation
        img = canvas.to_image(resolution=200)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # Edge features
        edges = cv2.Canny(gray, 50, 150)
        features.append(np.sum(edges > 0) / edges.size)
        
        # Texture features (Gabor filters)
        kernels = []
        for theta in np.arange(0, np.pi, np.pi / 4):
            kernel = cv2.getGaborKernel((5, 5), 1.0, theta, 5.0, 0.5, 0)
            kernels.append(kernel)
        
        gabor_features = []
        for kernel in kernels:
            filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)
            gabor_features.append(filtered.mean())
            gabor_features.append(filtered.std())
        
        features.extend(np.array(gabor_features) / 255.0)
        
        # 3. Histogram of Oriented Gradients (HOG) features
        try:
            from skimage.feature import hog
            hog_features = hog(gray, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
            
            # Simply truncate or pad HOG features to 20 dimensions
            if len(hog_features) > 20:
                hog_features = hog_features[:20]
            elif len(hog_features) < 20:
                # Pad with zeros if needed
                hog_features = np.pad(hog_features, (0, 20 - len(hog_features)))
            
            features.extend(hog_features)
        except Exception as e:
            # If HOG fails, use placeholder features
            features.extend([0] * 20)
        
        # 4. Color distribution features
        if len(img.shape) == 3:
            for channel in range(3):
                hist = cv2.calcHist([img], [channel], None, [8], [0, 256])
                hist = hist.flatten() / hist.sum()
                features.extend(hist)
        
        # 5. Perceptual metrics
        features.append(self.perceptual.visual_saliency(img))
        features.append(self.perceptual.color_harmony(canvas))
        
        gestalt_scores = self.perceptual.gestalt_principles(canvas)
        features.extend(list(gestalt_scores.values()))
        
        # 6. Graph-based features (element relationships)
        if len(canvas.elements) > 1:
            # Build adjacency matrix based on proximity
            positions = np.array([[e.x + e.width/2, e.y + e.height/2] for e in canvas.elements])
            distances = cdist(positions, positions)
            
            # Graph metrics
            avg_distance = distances[distances > 0].mean()
            features.append(avg_distance / np.sqrt(canvas.width**2 + canvas.height**2))
            
            # Clustering coefficient (how grouped elements are)
            threshold = avg_distance
            adjacency = (distances < threshold).astype(float)
            np.fill_diagonal(adjacency, 0)
            
            degrees = adjacency.sum(axis=0)
            clustering = 0
            for i in range(len(adjacency)):
                if degrees[i] > 1:
                    neighbors = np.where(adjacency[i] > 0)[0]
                    subgraph = adjacency[np.ix_(neighbors, neighbors)]
                    possible_edges = degrees[i] * (degrees[i] - 1) / 2
                    actual_edges = subgraph.sum() / 2
                    clustering += actual_edges / possible_edges if possible_edges > 0 else 0
            
            features.append(clustering / len(canvas.elements) if len(canvas.elements) > 0 else 0)
        else:
            features.extend([0, 0])
        
        # Pad or truncate to fixed size
        features = np.array(features)
        if len(features) < self.feature_dim:
            features = np.pad(features, (0, self.feature_dim - len(features)))
        else:
            features = features[:self.feature_dim]
        
        return features
    
    def evaluate(self, canvas: Canvas) -> Dict[str, float]:
        """Comprehensive evaluation of UI design"""
        scores = {}
        
        # Extract features
        features = self.extract_features(canvas)
        
        # Neural network evaluation
        if self.use_neural:
            features_tensor = torch.FloatTensor(features).unsqueeze(0)
            
            with torch.no_grad():
                neural_scores = self.neural_evaluator(features_tensor)
                
            for metric, score in neural_scores.items():
                scores[f'neural_{metric}'] = float(score.squeeze().item())
        
        # Traditional metrics
        scores.update(self._evaluate_traditional(canvas))
        
        # Perceptual metrics
        scores['visual_saliency'] = self.perceptual.visual_saliency(canvas.to_image())
        scores['color_harmony'] = self.perceptual.color_harmony(canvas)
        
        gestalt_scores = self.perceptual.gestalt_principles(canvas)
        for key, value in gestalt_scores.items():
            scores[f'gestalt_{key}'] = value
        
        # Comparison with reference designs
        if self.reference_designs:
            scores['similarity_to_references'] = self._compare_to_references(canvas)
        
        # Calculate weighted overall score
        weights = {
            'neural_overall': 0.3,
            'alignment': 0.1,
            'balance': 0.1,
            'visual_saliency': 0.1,
            'color_harmony': 0.1,
            'gestalt_proximity': 0.075,
            'gestalt_similarity': 0.075,
            'gestalt_continuity': 0.075,
            'gestalt_closure': 0.075
        }
        
        overall = 0
        total_weight = 0
        for metric, weight in weights.items():
            if metric in scores:
                overall += scores[metric] * weight
                total_weight += weight
        
        scores['overall'] = overall / total_weight if total_weight > 0 else 0
        
        return scores
    
    def _evaluate_traditional(self, canvas: Canvas) -> Dict[str, float]:
        """Traditional rule-based evaluation metrics"""
        scores = {}
        
        if not canvas.elements:
            return {'alignment': 0, 'balance': 0, 'consistency': 0}
        
        # Alignment score
        alignment_count = 0
        total_pairs = 0
        
        for i, e1 in enumerate(canvas.elements):
            for e2 in canvas.elements[i+1:]:
                total_pairs += 1
                
                # Check various alignments with tolerance
                tolerance = 5
                if abs(e1.x - e2.x) <= tolerance:  # Left alignment
                    alignment_count += 0.25
                if abs(e1.y - e2.y) <= tolerance:  # Top alignment
                    alignment_count += 0.25
                if abs((e1.x + e1.width) - (e2.x + e2.width)) <= tolerance:  # Right
                    alignment_count += 0.25
                if abs((e1.y + e1.height) - (e2.y + e2.height)) <= tolerance:  # Bottom
                    alignment_count += 0.25
        
        scores['alignment'] = alignment_count / total_pairs if total_pairs > 0 else 1.0
        
        # Balance score
        center_x, center_y = canvas.width / 2, canvas.height / 2
        weighted_x, weighted_y = 0, 0
        total_weight = 0
        
        for element in canvas.elements:
            weight = element.width * element.height
            weighted_x += (element.x + element.width / 2) * weight
            weighted_y += (element.y + element.height / 2) * weight
            total_weight += weight
        
        if total_weight > 0:
            visual_center_x = weighted_x / total_weight
            visual_center_y = weighted_y / total_weight
            
            distance = np.sqrt((visual_center_x - center_x)**2 + (visual_center_y - center_y)**2)
            max_distance = np.sqrt(center_x**2 + center_y**2)
            scores['balance'] = 1.0 - min(1.0, distance / max_distance)
        else:
            scores['balance'] = 0.5
        
        # Consistency score
        if len(canvas.elements) > 1:
            widths = [e.width for e in canvas.elements]
            heights = [e.height for e in canvas.elements]
            
            width_cv = np.std(widths) / np.mean(widths) if np.mean(widths) > 0 else 0
            height_cv = np.std(heights) / np.mean(heights) if np.mean(heights) > 0 else 0
            
            scores['consistency'] = max(0, 1.0 - (width_cv + height_cv) / 2)
        else:
            scores['consistency'] = 1.0
        
        return scores
    
    def _compare_to_references(self, canvas: Canvas) -> float:
        """Compare design to reference designs"""
        if not self.reference_designs:
            return 0.5
        
        similarities = []
        canvas_features = self.extract_features(canvas)
        
        for ref_canvas in self.reference_designs:
            ref_features = self.extract_features(ref_canvas)
            
            # Cosine similarity
            similarity = np.dot(canvas_features, ref_features) / (
                np.linalg.norm(canvas_features) * np.linalg.norm(ref_features) + 1e-10
            )
            similarities.append(similarity)
        
        return float(np.mean(similarities))
    
    def add_reference_design(self, canvas: Canvas):
        """Add a reference design for comparison"""
        self.reference_designs.append(canvas)
    
    def train_neural_evaluator(self, training_data: List[Tuple[Canvas, Dict[str, float]]], 
                              epochs: int = 100, learning_rate: float = 0.001):
        """Train the neural evaluator on labeled data"""
        if not self.use_neural:
            raise ValueError("Neural evaluator is not enabled")
        
        optimizer = torch.optim.Adam(self.neural_evaluator.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()
        
        for epoch in range(epochs):
            total_loss = 0
            
            for canvas, target_scores in training_data:
                # Extract features
                features = self.extract_features(canvas)
                features_tensor = torch.FloatTensor(features).unsqueeze(0)
                
                # Forward pass
                predictions = self.neural_evaluator(features_tensor)
                
                # Calculate loss for each metric
                loss = 0
                for metric in predictions.keys():
                    if metric in target_scores:
                        target = torch.FloatTensor([target_scores[metric]])
                        loss += criterion(predictions[metric].squeeze(), target)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch}, Loss: {total_loss / len(training_data):.4f}")
    
    def save_neural_model(self, path: str):
        """Save the trained neural evaluator"""
        if self.use_neural:
            torch.save(self.neural_evaluator.state_dict(), path)
    
    def load_neural_model(self, path: str):
        """Load a trained neural evaluator"""
        if self.use_neural:
            self.neural_evaluator.load_state_dict(torch.load(path))
            self.neural_evaluator.eval()


class MultiObjectiveEvaluator:
    """Evaluator for multi-objective optimization"""
    
    def __init__(self, objectives: List[str] = None):
        self.evaluator = AdvancedUIEvaluator()
        self.objectives = objectives or ['aesthetics', 'usability', 'innovation']
        
    def evaluate_pareto(self, designs: List[Canvas]) -> List[Tuple[Canvas, np.ndarray, bool]]:
        """
        Evaluate designs and identify Pareto frontier
        
        Returns:
            List of (design, scores, is_pareto) tuples
        """
        results = []
        scores_matrix = []
        
        # Evaluate all designs
        for design in designs:
            scores = self.evaluator.evaluate(design)
            objective_scores = np.array([scores.get(obj, 0) for obj in self.objectives])
            scores_matrix.append(objective_scores)
            results.append((design, objective_scores, False))
        
        scores_matrix = np.array(scores_matrix)
        
        # Identify Pareto frontier
        pareto_mask = self._find_pareto_frontier(scores_matrix)
        
        # Update results with Pareto information
        for i, is_pareto in enumerate(pareto_mask):
            results[i] = (results[i][0], results[i][1], is_pareto)
        
        return results
    
    def _find_pareto_frontier(self, scores: np.ndarray) -> np.ndarray:
        """Find Pareto optimal solutions"""
        n_points = scores.shape[0]
        pareto_mask = np.ones(n_points, dtype=bool)
        
        for i in range(n_points):
            for j in range(n_points):
                if i != j:
                    # Check if j dominates i
                    if np.all(scores[j] >= scores[i]) and np.any(scores[j] > scores[i]):
                        pareto_mask[i] = False
                        break
        
        return pareto_mask
