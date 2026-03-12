"""
Capsule Network for Sign Language Recognition
Architecture based on Sabour et al., 2017 — "Dynamic Routing Between Capsules"

Layers:
  1. Convolution Layer — feature extraction from input images
  2. Primary Capsules — first capsule layer converting scalar features to capsule vectors
  3. Digit Capsules (Sign Capsules) — higher-level capsules representing sign classes
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .dynamic_routing import squash, dynamic_routing


# ---------------------------------------------------------------------------
# Sign language gesture classes (ASL alphabet A-Z + space/delete/nothing)
# ---------------------------------------------------------------------------
SIGN_CLASSES = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z", "space", "delete", "nothing",
]
NUM_CLASSES = len(SIGN_CLASSES)


# ---------------------------------------------------------------------------
# Primary Capsules Layer
# ---------------------------------------------------------------------------
class PrimaryCapsules(nn.Module):
    """
    Primary Capsules layer.
    
    Converts convolutional feature maps into capsule vectors using a
    single convolution with (num_capsules * capsule_dim) output channels.
    
    Each primary capsule is an 8-dimensional vector whose length represents
    the probability that a particular low-level feature is present.
    """
    
    def __init__(
        self,
        in_channels: int = 256,
        num_capsules: int = 32,
        capsule_dim: int = 8,
        kernel_size: int = 9,
        stride: int = 2,
    ):
        super(PrimaryCapsules, self).__init__()
        self.num_capsules = num_capsules
        self.capsule_dim = capsule_dim
        
        # Single conv producing all capsule channels at once
        # out_channels = num_capsules * capsule_dim = 32 * 8 = 256
        self.conv = nn.Conv2d(
            in_channels,
            num_capsules * capsule_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Conv feature maps [batch, in_channels, H, W]
            
        Returns:
            Capsule outputs [batch, num_capsules * H' * W', capsule_dim]
        """
        # Conv: [batch, num_capsules * capsule_dim, H', W']
        output = self.conv(x)
        batch_size = output.size(0)
        h, w = output.size(2), output.size(3)
        
        # Reshape to separate capsule types and capsule dimensions:
        # [batch, num_capsules, capsule_dim, H', W']
        output = output.view(batch_size, self.num_capsules, self.capsule_dim, h, w)
        
        # Permute so capsule_dim is last: [batch, num_capsules, H', W', capsule_dim]
        output = output.permute(0, 1, 3, 4, 2).contiguous()
        
        # Flatten to [batch, num_capsules * H' * W', capsule_dim]
        output = output.view(batch_size, -1, self.capsule_dim)
        
        # Apply squash activation
        return squash(output)


# ---------------------------------------------------------------------------
# Digit (Sign) Capsules Layer
# ---------------------------------------------------------------------------
class SignCapsules(nn.Module):
    """
    Higher-level capsules representing sign language gesture classes.
    
    Each capsule corresponds to one sign class. The length of the capsule
    output vector represents the probability that the sign is present.
    Uses dynamic routing to compute coupling coefficients.
    """
    
    def __init__(
        self,
        num_capsules: int = NUM_CLASSES,
        num_routes: int = 32 * 6 * 6,  # primary_caps (32) * spatial_dim (6*6) = 1152
        in_capsule_dim: int = 8,
        out_capsule_dim: int = 16,
        num_routing_iterations: int = 3,
    ):
        super(SignCapsules, self).__init__()
        self.num_capsules = num_capsules
        self.num_routes = num_routes
        self.in_capsule_dim = in_capsule_dim
        self.out_capsule_dim = out_capsule_dim
        self.num_routing_iterations = num_routing_iterations
        
        # Weight matrix W_ij for transforming lower-level capsules to predictions
        # Shape: [1, num_routes, num_capsules, out_capsule_dim, in_capsule_dim]
        self.W = nn.Parameter(
            torch.randn(1, num_routes, num_capsules, out_capsule_dim, in_capsule_dim) * 0.01
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with dynamic routing.
        
        Args:
            x: Primary capsule outputs [batch, num_routes, in_capsule_dim]
            
        Returns:
            Sign capsule outputs [batch, num_capsules, out_capsule_dim]
        """
        batch_size = x.size(0)
        
        # Expand x for matrix multiplication
        # x: [batch, num_routes, 1, in_capsule_dim, 1]
        x = x.unsqueeze(2).unsqueeze(-1)
        x = x.expand(-1, -1, self.num_capsules, -1, -1)
        
        # Expand W for batch
        # W: [batch, num_routes, num_capsules, out_capsule_dim, in_capsule_dim]
        W = self.W.expand(batch_size, -1, -1, -1, -1)
        
        # Compute prediction vectors u_hat = W @ x
        # u_hat: [batch, num_routes, num_capsules, out_capsule_dim, 1] -> squeeze to [batch, num_routes, num_capsules, out_capsule_dim]
        u_hat = torch.matmul(W, x).squeeze(-1)
        
        # Apply dynamic routing
        v = dynamic_routing(u_hat, self.num_routing_iterations)
        
        return v


# ---------------------------------------------------------------------------
# Full Capsule Network
# ---------------------------------------------------------------------------
class CapsuleNetwork(nn.Module):
    """
    Complete Capsule Network for sign language recognition.
    
    Architecture:
        Input (1×64×64) → Conv Layer → ReLU
        → Primary Capsules (32 capsule types, 8D each)
        → Sign Capsules (NUM_CLASSES capsules, 16D each) with Dynamic Routing
        → Output: class probability = length of each capsule vector
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = NUM_CLASSES,
        primary_capsule_dim: int = 8,
        sign_capsule_dim: int = 16,
        num_primary_capsules: int = 32,
        routing_iterations: int = 3,
    ):
        super(CapsuleNetwork, self).__init__()
        self.num_classes = num_classes
        
        # ---- Layer 1: Convolutional Feature Extraction ----
        # Conv2d: 1×64×64 → 256×20×20 (kernel=9, stride=3, padding=1)
        # floor((64 + 2*1 - 9) / 3) + 1 = 20
        self.conv1 = nn.Conv2d(in_channels, 256, kernel_size=9, stride=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        
        # ---- Layer 2: Primary Capsules ----
        # 256×20×20 → (32*6*6) capsules, each 8D
        # With kernel_size=9, stride=2: spatial dim = floor((20-9)/2) + 1 = 6
        self.primary_capsules = PrimaryCapsules(
            in_channels=256,
            num_capsules=num_primary_capsules,
            capsule_dim=primary_capsule_dim,
            kernel_size=9,
            stride=2,
        )
        
        # Total number of primary capsules = 32 * 6 * 6 = 1152
        num_primary_total = num_primary_capsules * 6 * 6
        
        # ---- Layer 3: Sign Capsules (Digit Capsules) ----
        self.sign_capsules = SignCapsules(
            num_capsules=num_classes,
            num_routes=num_primary_total,
            in_capsule_dim=primary_capsule_dim,
            out_capsule_dim=sign_capsule_dim,
            num_routing_iterations=routing_iterations,
        )
        
        # ---- Optional: Reconstruction Decoder ----
        self.decoder = nn.Sequential(
            nn.Linear(sign_capsule_dim * num_classes, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 64 * 64),
            nn.Sigmoid(),
        )
    
    def forward(self, x: torch.Tensor, y: torch.Tensor = None):
        """
        Forward pass through the entire capsule network.
        
        Args:
            x: Input images [batch, 1, 64, 64]
            y: One-hot encoded labels [batch, num_classes] (used during training for reconstruction)
            
        Returns:
            classes: Capsule lengths (class probabilities) [batch, num_classes]
            reconstructions: Reconstructed images [batch, 64*64] (only during training)
        """
        # Conv layer
        conv_out = self.relu(self.conv1(x))
        
        # Primary capsules
        primary_out = self.primary_capsules(conv_out)
        
        # Sign capsules with dynamic routing
        sign_out = self.sign_capsules(primary_out)
        
        # Compute class probabilities as the length of each capsule vector
        # sign_out: [batch, num_classes, 16]
        classes = torch.sqrt((sign_out ** 2).sum(dim=-1) + 1e-8)
        
        # Reconstruction (training only)
        if y is not None:
            # Mask out all capsules except the target class
            masked = sign_out * y.unsqueeze(-1)
            reconstructions = self.decoder(masked.view(x.size(0), -1))
        else:
            # During inference, use the predicted class
            _, max_idx = classes.max(dim=1)
            y_pred = F.one_hot(max_idx, self.num_classes).float()
            masked = sign_out * y_pred.unsqueeze(-1)
            reconstructions = self.decoder(masked.view(x.size(0), -1))
        
        return classes, reconstructions


# ---------------------------------------------------------------------------
# Margin Loss (as defined in Sabour et al., 2017)
# ---------------------------------------------------------------------------
class MarginLoss(nn.Module):
    """
    Margin loss for capsule networks.
    
    L_k = T_k * max(0, m+ - ||v_k||)^2 + lambda * (1 - T_k) * max(0, ||v_k|| - m-)^2
    
    where:
        T_k = 1 if class k is present
        m+ = 0.9 (upper margin)
        m- = 0.1 (lower margin)
        lambda = 0.5 (down-weighting factor for absent classes)
    """
    
    def __init__(self, m_plus: float = 0.9, m_minus: float = 0.1, lambda_val: float = 0.5):
        super(MarginLoss, self).__init__()
        self.m_plus = m_plus
        self.m_minus = m_minus
        self.lambda_val = lambda_val
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute margin loss.
        
        Args:
            predictions: Capsule lengths [batch, num_classes]
            targets: One-hot encoded targets [batch, num_classes]
            
        Returns:
            Scalar loss value
        """
        # Present class loss
        left = F.relu(self.m_plus - predictions) ** 2
        # Absent class loss
        right = F.relu(predictions - self.m_minus) ** 2
        
        # Combined margin loss
        loss = targets * left + self.lambda_val * (1.0 - targets) * right
        
        return loss.sum(dim=-1).mean()


class CapsuleLoss(nn.Module):
    """
    Combined loss: Margin Loss + Reconstruction Loss.
    
    Total loss = Margin Loss + alpha * Reconstruction Loss
    where alpha is a small scaling factor (default: 0.0005)
    """
    
    def __init__(self, alpha: float = 0.0005):
        super(CapsuleLoss, self).__init__()
        self.margin_loss = MarginLoss()
        self.reconstruction_loss = nn.MSELoss()
        self.alpha = alpha
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        reconstructions: torch.Tensor,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute total capsule loss.
        
        Args:
            predictions: Capsule lengths [batch, num_classes]
            targets: One-hot encoded labels [batch, num_classes]
            reconstructions: Reconstructed images [batch, 64*64]
            images: Original images [batch, 1, 64, 64]
            
        Returns:
            Total loss scalar
        """
        m_loss = self.margin_loss(predictions, targets)
        r_loss = self.reconstruction_loss(reconstructions, images.view(images.size(0), -1))
        return m_loss + self.alpha * r_loss
