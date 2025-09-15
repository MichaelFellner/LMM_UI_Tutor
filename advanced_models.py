"""
Advanced Neural Network Models for UI Generation and Optimization
"""
import numpy as np
from typing import List, Dict, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
from collections import deque
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import gym
from gym import spaces

from models import Canvas, UIElement, ElementType
from advanced_evaluation import AdvancedUIEvaluator


class TransformerBlock(nn.Module):
    """Transformer block for processing UI element sequences"""
    
    def __init__(self, d_model: int, n_heads: int = 8, d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x, mask=None):
        # Self-attention
        attn_out, _ = self.attention(x, x, x, attn_mask=mask)
        x = self.norm1(x + attn_out)
        
        # Feed-forward
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        
        return x


class UITransformerEncoder(nn.Module):
    """Transformer encoder for UI layouts"""
    
    def __init__(self, input_dim: int, d_model: int = 256, n_heads: int = 8, 
                 n_layers: int = 6, max_elements: int = 100):
        super().__init__()
        
        self.d_model = d_model
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.positional_encoding = nn.Parameter(torch.randn(max_elements, d_model))
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads) for _ in range(n_layers)
        ])
        
        self.output_norm = nn.LayerNorm(d_model)
    
    def forward(self, element_features):
        # element_features: [batch_size, seq_len, input_dim]
        batch_size, seq_len, _ = element_features.shape
        
        # Project input
        x = self.input_projection(element_features)
        
        # Add positional encoding
        x = x + self.positional_encoding[:seq_len].unsqueeze(0)
        
        # Apply transformer layers
        x = x.transpose(0, 1)  # [seq_len, batch_size, d_model]
        
        for layer in self.layers:
            x = layer(x)
        
        x = x.transpose(0, 1)  # [batch_size, seq_len, d_model]
        x = self.output_norm(x)
        
        return x


class GraphConvolutionLayer(nn.Module):
    """Graph convolution layer for processing UI element relationships"""
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
    
    def forward(self, features, adjacency):
        # features: [batch_size, n_nodes, in_features]
        # adjacency: [batch_size, n_nodes, n_nodes]
        
        # Graph convolution: A * X * W
        support = self.linear(features)
        output = torch.bmm(adjacency, support)
        
        if self.bias is not None:
            output = output + self.bias
        
        return output


class UIGraphNetwork(nn.Module):
    """Graph neural network for UI layout understanding"""
    
    def __init__(self, node_features: int, hidden_dim: int = 128, n_layers: int = 3):
        super().__init__()
        
        self.layers = nn.ModuleList()
        
        # First layer
        self.layers.append(GraphConvolutionLayer(node_features, hidden_dim))
        
        # Hidden layers
        for _ in range(n_layers - 2):
            self.layers.append(GraphConvolutionLayer(hidden_dim, hidden_dim))
        
        # Output layer
        self.layers.append(GraphConvolutionLayer(hidden_dim, hidden_dim))
        
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, node_features, adjacency):
        x = node_features
        
        for i, layer in enumerate(self.layers):
            x = layer(x, adjacency)
            if i < len(self.layers) - 1:
                x = self.activation(x)
                x = self.dropout(x)
        
        return x


class VariationalAutoEncoder(nn.Module):
    """VAE for learning UI design latent space"""
    
    def __init__(self, input_dim: int, latent_dim: int = 64, hidden_dims: List[int] = [256, 128]):
        super().__init__()
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim)
            ])
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Latent space
        self.mu_layer = nn.Linear(prev_dim, latent_dim)
        self.logvar_layer = nn.Linear(prev_dim, latent_dim)
        
        # Decoder
        decoder_layers = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim)
            ])
            prev_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
    
    def encode(self, x):
        h = self.encoder(x)
        mu = self.mu_layer(h)
        logvar = self.logvar_layer(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z)
        return reconstruction, mu, logvar


class PPOActorCritic(nn.Module):
    """Actor-Critic network for PPO algorithm"""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = [256, 128]):
        super().__init__()
        
        # Shared layers
        shared_layers = []
        prev_dim = state_dim
        
        for hidden_dim in hidden_dims:
            shared_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim)
            ])
            prev_dim = hidden_dim
        
        self.shared = nn.Sequential(*shared_layers)
        
        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(prev_dim, action_dim),
            nn.Softmax(dim=-1)
        )
        
        # Critic head (value function)
        self.critic = nn.Linear(prev_dim, 1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.zeros_(module.bias)
    
    def forward(self, state):
        features = self.shared(state)
        action_probs = self.actor(features)
        value = self.critic(features)
        return action_probs, value
    
    def act(self, state):
        action_probs, value = self.forward(state)
        dist = Categorical(action_probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value


class UIGeneratorNetwork(nn.Module):
    """Advanced neural network for generating UI layouts"""
    
    def __init__(self, n_element_types: int = 12, canvas_size: Tuple[int, int] = (800, 600),
                 latent_dim: int = 128, use_attention: bool = True):
        super().__init__()
        
        self.n_element_types = n_element_types
        self.canvas_width, self.canvas_height = canvas_size
        self.latent_dim = latent_dim
        self.use_attention = use_attention
        
        # Element type embedding
        self.type_embedding = nn.Embedding(n_element_types, 64)
        
        # Position encoding
        self.position_encoder = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 64)
        )
        
        # Size encoding
        self.size_encoder = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 64)
        )
        
        # Main generation network
        if use_attention:
            self.generator = UITransformerEncoder(
                input_dim=192,  # type_emb + position + size
                d_model=256,
                n_heads=8,
                n_layers=4
            )
        else:
            self.generator = nn.LSTM(
                input_size=192,
                hidden_size=256,
                num_layers=3,
                batch_first=True,
                dropout=0.2
            )
        
        # Output heads
        self.type_predictor = nn.Linear(256, n_element_types)
        self.position_predictor = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
            nn.Sigmoid()  # Normalize to [0, 1]
        )
        self.size_predictor = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
            nn.Sigmoid()  # Normalize to [0, 1]
        )
    
    def forward(self, context=None, n_elements=5):
        batch_size = 1 if context is None else context.shape[0]
        
        # Initialize with random noise or context
        if context is None:
            context = torch.randn(batch_size, self.latent_dim)
        
        elements = []
        hidden = None
        
        for i in range(n_elements):
            # Start token or previous element
            if i == 0:
                # Start with a special token
                type_emb = self.type_embedding(torch.zeros(batch_size, 1, dtype=torch.long))
                pos_emb = self.position_encoder(torch.zeros(batch_size, 1, 2))
                size_emb = self.size_encoder(torch.ones(batch_size, 1, 2) * 0.1)
            else:
                prev_element = elements[-1]
                type_emb = self.type_embedding(prev_element['type'])
                pos_emb = self.position_encoder(prev_element['position'])
                size_emb = self.size_encoder(prev_element['size'])
            
            # Combine embeddings
            element_input = torch.cat([type_emb, pos_emb, size_emb], dim=-1)
            
            # Generate next element
            if self.use_attention:
                if i == 0:
                    sequence = element_input
                else:
                    sequence = torch.cat([sequence, element_input], dim=1)
                output = self.generator(sequence)
                element_features = output[:, -1:, :]
            else:
                element_features, hidden = self.generator(element_input, hidden)
            
            # Predict element properties
            element_type = self.type_predictor(element_features)
            position = self.position_predictor(element_features)
            size = self.size_predictor(element_features)
            
            elements.append({
                'type': torch.argmax(element_type, dim=-1),
                'position': position,
                'size': size,
                'features': element_features
            })
        
        return elements
    
    def generate_canvas(self, n_elements: int = 5) -> Canvas:
        """Generate a complete canvas with elements"""
        self.eval()
        
        with torch.no_grad():
            elements = self.forward(n_elements=n_elements)
        
        canvas = Canvas(width=self.canvas_width, height=self.canvas_height)
        
        for element_dict in elements:
            element_type = int(element_dict['type'].item())
            position = element_dict['position'].squeeze().cpu().numpy()
            size = element_dict['size'].squeeze().cpu().numpy()
            
            # Convert normalized values to actual coordinates
            x = int(position[0] * self.canvas_width)
            y = int(position[1] * self.canvas_height)
            width = int(size[0] * self.canvas_width * 0.5)  # Max 50% width
            height = int(size[1] * self.canvas_height * 0.5)  # Max 50% height
            
            # Ensure minimum size
            width = max(50, width)
            height = max(30, height)
            
            # Ensure within bounds
            x = min(x, self.canvas_width - width)
            y = min(y, self.canvas_height - height)
            
            element = UIElement(
                type=ElementType(list(ElementType)[element_type % len(ElementType)]),
                x=x, y=y, width=width, height=height,
                color=self._get_color_for_type(element_type)
            )
            
            canvas.add_element(element)
        
        return canvas
    
    def _get_color_for_type(self, type_idx: int) -> str:
        """Get color based on element type"""
        colors = [
            '#3498DB',  # Blue
            '#2ECC71',  # Green
            '#E74C3C',  # Red
            '#F39C12',  # Orange
            '#9B59B6',  # Purple
            '#1ABC9C',  # Turquoise
            '#34495E',  # Dark gray
            '#95A5A6',  # Light gray
            '#E67E22',  # Carrot
            '#16A085',  # Green sea
            '#2980B9',  # Belize blue
            '#8E44AD'   # Wisteria
        ]
        return colors[type_idx % len(colors)]


class UIEnvironment(gym.Env):
    """Gym environment for UI design optimization"""
    
    def __init__(self, canvas_size: Tuple[int, int] = (800, 600), max_elements: int = 10):
        super().__init__()
        
        self.canvas_width, self.canvas_height = canvas_size
        self.max_elements = max_elements
        self.evaluator = AdvancedUIEvaluator(use_neural=False)  # Start with traditional metrics
        
        # Action space: [add_element, remove_element, move, resize, change_type, done]
        self.action_space = spaces.Discrete(6)
        
        # Observation space: flattened canvas representation
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(self.canvas_width * self.canvas_height,), dtype=np.float32
        )
        
        self.reset()
    
    def reset(self):
        """Reset the environment"""
        self.canvas = Canvas(width=self.canvas_width, height=self.canvas_height)
        self.steps = 0
        self.max_steps = 50
        return self._get_observation()
    
    def step(self, action: int):
        """Execute action and return (observation, reward, done, info)"""
        self.steps += 1
        
        # Execute action
        if action == 0:  # Add element
            self._add_random_element()
        elif action == 1:  # Remove element
            self._remove_random_element()
        elif action == 2:  # Move element
            self._move_random_element()
        elif action == 3:  # Resize element
            self._resize_random_element()
        elif action == 4:  # Change type
            self._change_random_element_type()
        elif action == 5:  # Done
            pass
        
        # Calculate reward
        scores = self.evaluator.evaluate(self.canvas)
        reward = scores['overall']
        
        # Check if done
        done = action == 5 or self.steps >= self.max_steps or len(self.canvas.elements) >= self.max_elements
        
        # Get observation
        observation = self._get_observation()
        
        info = {'scores': scores, 'n_elements': len(self.canvas.elements)}
        
        return observation, reward, done, info
    
    def _get_observation(self):
        """Get current state observation"""
        # Simple grid-based representation
        grid = np.zeros((self.canvas_height // 10, self.canvas_width // 10))
        
        for element in self.canvas.elements:
            start_x = element.x // 10
            end_x = (element.x + element.width) // 10
            start_y = element.y // 10
            end_y = (element.y + element.height) // 10
            
            grid[start_y:end_y, start_x:end_x] = 1
        
        return grid.flatten()
    
    def _add_random_element(self):
        """Add a random element to the canvas"""
        if len(self.canvas.elements) >= self.max_elements:
            return
        
        element = UIElement(
            type=random.choice(list(ElementType)),
            x=random.randint(0, self.canvas_width - 100),
            y=random.randint(0, self.canvas_height - 50),
            width=random.randint(50, 200),
            height=random.randint(30, 100),
            color=f"#{random.randint(0, 0xFFFFFF):06x}"
        )
        
        self.canvas.add_element(element)
    
    def _remove_random_element(self):
        """Remove a random element from the canvas"""
        if self.canvas.elements:
            element = random.choice(self.canvas.elements)
            self.canvas.remove_element(element.id)
    
    def _move_random_element(self):
        """Move a random element"""
        if self.canvas.elements:
            element = random.choice(self.canvas.elements)
            element.x = max(0, min(self.canvas_width - element.width, 
                                  element.x + random.randint(-20, 20)))
            element.y = max(0, min(self.canvas_height - element.height,
                                  element.y + random.randint(-20, 20)))
    
    def _resize_random_element(self):
        """Resize a random element"""
        if self.canvas.elements:
            element = random.choice(self.canvas.elements)
            element.width = max(30, min(300, element.width + random.randint(-20, 20)))
            element.height = max(20, min(200, element.height + random.randint(-20, 20)))
            
            # Ensure still within bounds
            element.x = min(element.x, self.canvas_width - element.width)
            element.y = min(element.y, self.canvas_height - element.height)
    
    def _change_random_element_type(self):
        """Change the type of a random element"""
        if self.canvas.elements:
            element = random.choice(self.canvas.elements)
            element.type = random.choice(list(ElementType))
    
    def render(self, mode='rgb_array'):
        """Render the current canvas"""
        return self.canvas.to_image()


class PPOAgent:
    """PPO agent for UI optimization"""
    
    def __init__(self, state_dim: int, action_dim: int, lr: float = 3e-4,
                 gamma: float = 0.99, eps_clip: float = 0.2, k_epochs: int = 4):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs
        
        self.policy = PPOActorCritic(state_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        
        self.memory = []
    
    def select_action(self, state):
        """Select action using current policy"""
        state = torch.FloatTensor(state).unsqueeze(0)
        
        with torch.no_grad():
            action, log_prob, value = self.policy.act(state)
        
        return action.item(), log_prob.item(), value.item()
    
    def store_transition(self, state, action, log_prob, reward, next_state, done, value):
        """Store transition in memory"""
        self.memory.append({
            'state': state,
            'action': action,
            'log_prob': log_prob,
            'reward': reward,
            'next_state': next_state,
            'done': done,
            'value': value
        })
    
    def update(self):
        """Update policy using PPO"""
        if not self.memory:
            return
        
        # Convert memory to tensors
        states = torch.FloatTensor([t['state'] for t in self.memory])
        actions = torch.LongTensor([t['action'] for t in self.memory])
        old_log_probs = torch.FloatTensor([t['log_prob'] for t in self.memory])
        rewards = torch.FloatTensor([t['reward'] for t in self.memory])
        dones = torch.FloatTensor([t['done'] for t in self.memory])
        values = torch.FloatTensor([t['value'] for t in self.memory])
        
        # Calculate returns and advantages
        returns = []
        discounted_reward = 0
        for reward, done in zip(reversed(rewards), reversed(dones)):
            if done:
                discounted_reward = 0
            discounted_reward = reward + self.gamma * discounted_reward
            returns.insert(0, discounted_reward)
        
        returns = torch.FloatTensor(returns)
        advantages = returns - values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO update
        for _ in range(self.k_epochs):
            # Get current policy outputs
            action_probs, new_values = self.policy(states)
            dist = Categorical(action_probs)
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy()
            
            # Calculate ratio
            ratio = torch.exp(new_log_probs - old_log_probs)
            
            # Clipped surrogate loss
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            
            # Value loss
            value_loss = F.mse_loss(new_values.squeeze(), returns)
            
            # Total loss
            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy.mean()
            
            # Update
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()
        
        # Clear memory
        self.memory = []


class HierarchicalRLSystem:
    """Hierarchical RL system for complex UI generation"""
    
    def __init__(self, canvas_size: Tuple[int, int] = (800, 600)):
        self.canvas_size = canvas_size
        
        # High-level policy (decides layout structure)
        self.high_level_policy = PPOActorCritic(
            state_dim=64,  # Canvas features
            action_dim=5   # Layout strategies
        )
        
        # Low-level policies (execute specific layout strategies)
        self.low_level_policies = {
            'grid': PPOActorCritic(state_dim=128, action_dim=6),
            'flow': PPOActorCritic(state_dim=128, action_dim=6),
            'hierarchical': PPOActorCritic(state_dim=128, action_dim=6),
            'radial': PPOActorCritic(state_dim=128, action_dim=6),
            'freeform': PPOActorCritic(state_dim=128, action_dim=6)
        }
        
        # Optimizers
        self.high_optimizer = optim.Adam(self.high_level_policy.parameters(), lr=1e-3)
        self.low_optimizers = {
            name: optim.Adam(policy.parameters(), lr=3e-4)
            for name, policy in self.low_level_policies.items()
        }
        
        self.evaluator = AdvancedUIEvaluator()
    
    def generate_layout(self, requirements: Dict) -> Canvas:
        """Generate layout using hierarchical policies"""
        # Extract high-level features from requirements
        high_level_state = self._extract_high_level_features(requirements)
        high_level_state = torch.FloatTensor(high_level_state).unsqueeze(0)
        
        # High-level decision
        with torch.no_grad():
            action_probs, _ = self.high_level_policy(high_level_state)
            strategy_idx = torch.argmax(action_probs).item()
        
        strategy_names = list(self.low_level_policies.keys())
        selected_strategy = strategy_names[strategy_idx]
        
        # Execute low-level strategy
        canvas = self._execute_strategy(selected_strategy, requirements)
        
        return canvas
    
    def _extract_high_level_features(self, requirements: Dict) -> np.ndarray:
        """Extract features for high-level decision"""
        features = []
        
        # Number of elements
        features.append(requirements.get('n_elements', 5) / 20)
        
        # Element types distribution
        element_types = requirements.get('element_types', [])
        type_counts = {t: 0 for t in ElementType}
        for t in element_types:
            if t in type_counts:
                type_counts[t] += 1
        
        for count in type_counts.values():
            features.append(count / max(1, len(element_types)))
        
        # Design preferences
        features.append(requirements.get('prefer_symmetry', 0.5))
        features.append(requirements.get('prefer_minimalism', 0.5))
        features.append(requirements.get('prefer_hierarchy', 0.5))
        
        # Pad to fixed size
        while len(features) < 64:
            features.append(0)
        
        return np.array(features[:64])
    
    def _execute_strategy(self, strategy: str, requirements: Dict) -> Canvas:
        """Execute a specific layout strategy"""
        canvas = Canvas(width=self.canvas_size[0], height=self.canvas_size[1])
        policy = self.low_level_policies[strategy]
        
        # Generate elements based on strategy
        n_elements = requirements.get('n_elements', 5)
        
        for i in range(n_elements):
            # Get current state
            state = self._extract_canvas_features(canvas)
            state = torch.FloatTensor(state).unsqueeze(0)
            
            # Generate element
            with torch.no_grad():
                action_probs, _ = policy(state)
                action = torch.argmax(action_probs).item()
            
            # Create element based on action and strategy
            element = self._create_element_for_strategy(strategy, action, i, canvas)
            canvas.add_element(element)
        
        return canvas
    
    def _extract_canvas_features(self, canvas: Canvas) -> np.ndarray:
        """Extract features from current canvas state"""
        features = []
        
        # Basic statistics
        features.append(len(canvas.elements) / 20)
        
        if canvas.elements:
            # Position statistics
            x_positions = [e.x for e in canvas.elements]
            y_positions = [e.y for e in canvas.elements]
            
            features.extend([
                np.mean(x_positions) / canvas.width,
                np.std(x_positions) / canvas.width,
                np.mean(y_positions) / canvas.height,
                np.std(y_positions) / canvas.height
            ])
            
            # Size statistics  
            widths = [e.width for e in canvas.elements]
            heights = [e.height for e in canvas.elements]
            
            features.extend([
                np.mean(widths) / canvas.width,
                np.std(widths) / canvas.width,
                np.mean(heights) / canvas.height,
                np.std(heights) / canvas.height
            ])
        else:
            features.extend([0] * 8)
        
        # Pad to fixed size
        while len(features) < 128:
            features.append(0)
        
        return np.array(features[:128])
    
    def _create_element_for_strategy(self, strategy: str, action: int, 
                                    index: int, canvas: Canvas) -> UIElement:
        """Create element based on strategy and action"""
        if strategy == 'grid':
            # Grid layout
            cols = 3
            row = index // cols
            col = index % cols
            
            cell_width = canvas.width // cols
            cell_height = canvas.height // 4
            
            x = col * cell_width + 10
            y = row * cell_height + 10
            width = cell_width - 20
            height = cell_height - 20
            
        elif strategy == 'flow':
            # Flow layout
            x = 10
            y = index * 80 + 10
            width = canvas.width - 20
            height = 60
            
        elif strategy == 'hierarchical':
            # Hierarchical layout
            if index == 0:
                # Main element
                x, y = 10, 10
                width, height = canvas.width - 20, 100
            else:
                # Sub-elements
                x = ((index - 1) % 3) * (canvas.width // 3) + 10
                y = 120 + ((index - 1) // 3) * 100
                width = canvas.width // 3 - 20
                height = 80
                
        elif strategy == 'radial':
            # Radial layout
            if index == 0:
                # Center element
                x = canvas.width // 2 - 50
                y = canvas.height // 2 - 50
                width, height = 100, 100
            else:
                # Surrounding elements
                angle = (index - 1) * (2 * np.pi / 8)
                radius = 150
                x = int(canvas.width // 2 + radius * np.cos(angle) - 40)
                y = int(canvas.height // 2 + radius * np.sin(angle) - 30)
                width, height = 80, 60
                
        else:  # freeform
            # Random placement with some constraints
            x = random.randint(0, canvas.width - 100)
            y = random.randint(0, canvas.height - 50)
            width = random.randint(50, 150)
            height = random.randint(30, 100)
        
        # Create element
        element_type = list(ElementType)[action % len(ElementType)]
        colors = ['#3498DB', '#2ECC71', '#E74C3C', '#F39C12', '#9B59B6', '#1ABC9C']
        
        return UIElement(
            type=element_type,
            x=max(0, min(x, canvas.width - width)),
            y=max(0, min(y, canvas.height - height)),
            width=width,
            height=height,
            color=colors[index % len(colors)]
        )
    
    def train(self, training_data: List[Dict], epochs: int = 100):
        """Train the hierarchical system"""
        for epoch in range(epochs):
            total_reward = 0
            
            for requirements in training_data:
                # Generate layout
                canvas = self.generate_layout(requirements)
                
                # Evaluate
                scores = self.evaluator.evaluate(canvas)
                reward = scores['overall']
                total_reward += reward
                
                # Update policies (simplified - in practice, use proper RL training loop)
                # This is just a placeholder for the actual training logic
                
            if epoch % 10 == 0:
                avg_reward = total_reward / len(training_data)
                print(f"Epoch {epoch}: Average Reward = {avg_reward:.3f}")


# Utility function to create and train a complete system
def create_advanced_ui_system():
    """Create a complete advanced UI generation system"""
    return {
        'generator': UIGeneratorNetwork(),
        'environment': UIEnvironment(),
        'ppo_agent': PPOAgent(state_dim=4800, action_dim=6),  # Based on default env observation size
        'hierarchical_system': HierarchicalRLSystem(),
        'evaluator': AdvancedUIEvaluator(use_neural=True)
    }
