"""
Dynamic Routing Between Capsules
Implementation based on Sabour et al., 2017 — "Dynamic Routing Between Capsules"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def squash(tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Squash activation function for capsule networks.
    
    Applies non-linear squashing so that short vectors get shrunk to almost zero
    and long vectors get shrunk to a length slightly below 1.
    
    v_j = (||s_j||^2 / (1 + ||s_j||^2)) * (s_j / ||s_j||)
    
    Args:
        tensor: Input tensor to squash
        dim: Dimension along which to compute the norm
        
    Returns:
        Squashed tensor with same shape as input
    """
    squared_norm = (tensor ** 2).sum(dim=dim, keepdim=True)
    scale = squared_norm / (1 + squared_norm)
    unit_vector = tensor / (torch.sqrt(squared_norm) + 1e-8)
    return scale * unit_vector


def dynamic_routing(u_hat: torch.Tensor, num_iterations: int = 3) -> torch.Tensor:
    """
    Dynamic routing algorithm between capsule layers.
    
    Implements Algorithm 1 from Sabour et al., 2017.
    
    Args:
        u_hat: Prediction vectors from lower-level capsules.
               Shape: [batch_size, num_lower_capsules, num_higher_capsules, higher_capsule_dim]
        num_iterations: Number of routing iterations (default: 3)
        
    Returns:
        Output capsule activations. Shape: [batch_size, num_higher_capsules, higher_capsule_dim]
    """
    batch_size = u_hat.size(0)
    num_lower = u_hat.size(1)
    num_higher = u_hat.size(2)
    
    # Initialize routing logits b_ij to zero
    # Shape: [batch_size, num_lower_capsules, num_higher_capsules]
    b_ij = torch.zeros(batch_size, num_lower, num_higher, device=u_hat.device)
    
    for iteration in range(num_iterations):
        # Compute coupling coefficients c_ij via softmax over higher capsules
        # Shape: [batch_size, num_lower_capsules, num_higher_capsules]
        c_ij = F.softmax(b_ij, dim=2)
        
        # Compute weighted sum s_j = sum_i(c_ij * u_hat_j|i)
        # c_ij: [batch, num_lower, num_higher] -> [batch, num_lower, num_higher, 1]
        # u_hat: [batch, num_lower, num_higher, higher_dim]
        # s_j:   [batch, num_higher, higher_dim]
        s_j = (c_ij.unsqueeze(-1) * u_hat).sum(dim=1)
        
        # Apply squash activation
        v_j = squash(s_j, dim=-1)
        
        # Update routing logits (except on last iteration)
        if iteration < num_iterations - 1:
            # a_ij = v_j . u_hat_j|i (agreement)
            # v_j: [batch, num_higher, higher_dim] -> [batch, 1, num_higher, higher_dim]
            # u_hat: [batch, num_lower, num_higher, higher_dim]
            agreement = (u_hat * v_j.unsqueeze(1)).sum(dim=-1)
            b_ij = b_ij + agreement
    
    return v_j


class DynamicRoutingLayer(nn.Module):
    """
    Dynamic Routing layer as a reusable PyTorch module.
    
    This module encapsulates the dynamic routing algorithm and can be used
    as a layer within a Capsule Network architecture.
    """
    
    def __init__(self, num_iterations: int = 3):
        """
        Args:
            num_iterations: Number of routing iterations
        """
        super(DynamicRoutingLayer, self).__init__()
        self.num_iterations = num_iterations
    
    def forward(self, u_hat: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through dynamic routing.
        
        Args:
            u_hat: Prediction vectors [batch, num_lower, num_higher, higher_dim]
            
        Returns:
            Capsule output activations [batch, num_higher, higher_dim]
        """
        return dynamic_routing(u_hat, self.num_iterations)
