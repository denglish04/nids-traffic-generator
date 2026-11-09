"""
models.py — GNN models for network intrusion detection.

All models use CANONICAL_DIM from netgenfeature_schema as their default
input dimension, ensuring consistent sizing across datasets.
"""

import os
import sys

# netgenfeature_schema.py lives one level up (nids/)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
from netgenfeature_schema import CANONICAL_DIM


# ─────────────────────────────────────────────────────────────────────────────
# BUILDING BLOCKS
# ─────────────────────────────────────────────────────────────────────────────

class SAGEConv(nn.Module):
    """
    GraphSAGE convolution (mean aggregator).
    out = ReLU( W · [x_self || mean(x_neighbours)] )
    """
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(2 * in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        # Mean-aggregate neighbours into each destination node
        agg = torch.zeros_like(x)
        agg.index_add_(0, dst, x[src])
        deg = torch.bincount(dst, minlength=x.size(0)).float().clamp(min=1).unsqueeze(1)
        agg = agg / deg
        return F.relu(self.linear(torch.cat([x, agg], dim=1)))


# ─────────────────────────────────────────────────────────────────────────────
# EDGE CLASSIFIER  (used in train_edge.py / evaluate.py)
# ─────────────────────────────────────────────────────────────────────────────

class EdgeClassifierGNN(nn.Module):
    """
    Classifies edges (flows) as benign or attack.

    Architecture:
      1. Two SAGEConv layers to build node embeddings from the graph
         (nodes are MAC addresses for the netgen dataset).
      2. Edge MLP: [h_src || h_dst || edge_feats] → class logits.

    Args:
        node_in  : node feature dimension (default: CANONICAL_DIM)
        edge_in  : edge feature dimension (default: CANONICAL_DIM)
        hidden   : hidden layer size
        out      : number of output classes (2 for binary)
    """
    def __init__(
        self,
        node_in: int = CANONICAL_DIM,
        edge_in: int = CANONICAL_DIM,
        hidden:  int = 64,
        out:     int = 2,
    ):
        super().__init__()
        self.conv1    = SAGEConv(node_in, hidden)
        self.conv2    = SAGEConv(hidden,  hidden)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden * 2 + edge_in, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, out),
        )

    def encode(self, node_x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Compute node embeddings. Call once per epoch / inference pass."""
        h = self.conv1(node_x, edge_index)
        h = self.conv2(h, edge_index)
        return h

    def classify(
        self,
        h:               torch.Tensor,
        batch_src:       torch.Tensor,
        batch_dst:       torch.Tensor,
        batch_edge_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Classify a batch of edges using precomputed node embeddings."""
        edge_repr = torch.cat([h[batch_src], h[batch_dst], batch_edge_feats], dim=1)
        return self.edge_mlp(edge_repr)

    def forward(
        self,
        node_x:          torch.Tensor,
        edge_index:      torch.Tensor,
        batch_src:       torch.Tensor,
        batch_dst:       torch.Tensor,
        batch_edge_feats: torch.Tensor,
    ) -> torch.Tensor:
        h = self.encode(node_x, edge_index)
        return self.classify(h, batch_src, batch_dst, batch_edge_feats)


# ─────────────────────────────────────────────────────────────────────────────
# NODE CLASSIFIER  (used in train_node.py)
# ─────────────────────────────────────────────────────────────────────────────

class NodeClassifierGNN(nn.Module):
    """
    Classifies nodes (MAC addresses) as benign or malicious.

    Args:
        node_in : node feature dimension (default: CANONICAL_DIM)
        hidden  : hidden layer size
        out     : number of output classes
    """
    def __init__(
        self,
        node_in: int = CANONICAL_DIM,
        hidden:  int = 64,
        out:     int = 2,
    ):
        super().__init__()
        self.conv1      = SAGEConv(node_in, hidden)
        self.conv2      = SAGEConv(hidden,  hidden)
        self.classifier = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, out),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = self.conv2(h, edge_index)
        return self.classifier(h)


# ─────────────────────────────────────────────────────────────────────────────
# BIPARTITE EDGE CLASSIFIER  (used in train_bipartite.py)
# ─────────────────────────────────────────────────────────────────────────────

class BipartiteEdgeClassifierGNN(nn.Module):
    """
    Edge classifier for bipartite (src-MAC / dst-MAC) graphs.
    Identical architecture to EdgeClassifierGNN but named separately
    so checkpoints remain unambiguous.
    """
    def __init__(
        self,
        node_in: int = CANONICAL_DIM,
        edge_in: int = CANONICAL_DIM,
        hidden:  int = 64,
        out:     int = 2,
    ):
        super().__init__()
        self.conv1    = SAGEConv(node_in, hidden)
        self.conv2    = SAGEConv(hidden,  hidden)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden * 2 + edge_in, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, out),
        )

    def encode(self, node_x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(node_x, edge_index)
        h = self.conv2(h, edge_index)
        return h

    def classify(
        self,
        h:               torch.Tensor,
        batch_src:       torch.Tensor,
        batch_dst:       torch.Tensor,
        batch_edge_feats: torch.Tensor,
    ) -> torch.Tensor:
        edge_repr = torch.cat([h[batch_src], h[batch_dst], batch_edge_feats], dim=1)
        return self.edge_mlp(edge_repr)
