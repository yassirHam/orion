"""PyTorch Geometric GNN architectures + feature-only MLP baseline.

Every model exposes ``encode(x, edge_index) -> Tensor[N, emb_dim]`` so node
embeddings can be reused directly by ``GNNRetriever`` (Month 3) and future
multimodal fusion modules (mirroring ``orion.timeseries.models``).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, RGCNConv, SAGEConv


class _BaseGraphModel(nn.Module):
    def __init__(self, emb_dim: int, num_classes: int) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.classifier = nn.Linear(emb_dim, num_classes)
        # Bilinear/MLP link scorer on Hadamard + concat features
        self.link_head = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, 1),
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor | None = None) -> torch.Tensor:
        z = self.encode(x, edge_index, edge_type=edge_type)
        return self.classifier(z)

    def predict_links(self, z: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        src = z[edge_label_index[0]]
        dst = z[edge_label_index[1]]
        feats = torch.cat([src * dst, torch.abs(src - dst)], dim=-1)
        return self.link_head(feats).squeeze(-1)


class MLPBaseline(_BaseGraphModel):
    """Feature-only baseline (ignores graph edges) to measure true message-passing gain."""

    def __init__(self, in_dim: int, hidden_dim: int, emb_dim: int, num_classes: int, dropout: float = 0.2) -> None:
        super().__init__(emb_dim, num_classes)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.ReLU(),
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(x)


class GCNModel(_BaseGraphModel):
    """2-layer Graph Convolutional Network with residual skip projection."""

    def __init__(self, in_dim: int, hidden_dim: int, emb_dim: int, num_classes: int, dropout: float = 0.2) -> None:
        super().__init__(emb_dim, num_classes)
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = GCNConv(hidden_dim, emb_dim)
        self.skip = nn.Linear(in_dim, emb_dim)
        self.norm2 = nn.LayerNorm(emb_dim)
        self.dropout = dropout

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = F.relu(self.norm1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index) + 0.5 * self.skip(x)
        return F.relu(self.norm2(h))


class GraphSAGEModel(_BaseGraphModel):
    """2-layer inductive GraphSAGE with residual skip projection."""

    def __init__(self, in_dim: int, hidden_dim: int, emb_dim: int, num_classes: int, dropout: float = 0.2) -> None:
        super().__init__(emb_dim, num_classes)
        self.conv1 = SAGEConv(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, emb_dim)
        self.skip = nn.Linear(in_dim, emb_dim)
        self.norm2 = nn.LayerNorm(emb_dim)
        self.dropout = dropout

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = F.relu(self.norm1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index) + 0.5 * self.skip(x)
        return F.relu(self.norm2(h))


class RGCNModel(_BaseGraphModel):
    """2-layer Relational GCN (Schlichtkrull et al., ESWC 2018) with residual skip."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        emb_dim: int,
        num_classes: int,
        num_relations: int = 9,
        num_bases: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__(emb_dim, num_classes)
        self.conv1 = RGCNConv(in_dim, hidden_dim, num_relations=num_relations, num_bases=num_bases)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = RGCNConv(hidden_dim, emb_dim, num_relations=num_relations, num_bases=num_bases)
        self.skip = nn.Linear(in_dim, emb_dim)
        self.norm2 = nn.LayerNorm(emb_dim)
        self.dropout = dropout

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor | None = None) -> torch.Tensor:
        if edge_type is None:
            edge_type = torch.zeros(edge_index.size(1), dtype=torch.long, device=edge_index.device)
        h = self.conv1(x, edge_index, edge_type)
        h = F.relu(self.norm1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index, edge_type) + 0.5 * self.skip(x)
        return F.relu(self.norm2(h))


class GATModel(_BaseGraphModel):
    """2-layer multi-head Graph Attention Network with residual skip projection."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        emb_dim: int,
        num_classes: int,
        heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__(emb_dim, num_classes)
        per_head = max(8, hidden_dim // heads)
        self.conv1 = GATConv(in_dim, per_head, heads=heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(per_head * heads)
        self.conv2 = GATConv(per_head * heads, emb_dim, heads=1, concat=False, dropout=dropout)
        self.skip = nn.Linear(in_dim, emb_dim)
        self.norm2 = nn.LayerNorm(emb_dim)
        self.dropout = dropout

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = F.elu(self.norm1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index) + 0.5 * self.skip(x)
        return F.elu(self.norm2(h))

    @torch.no_grad()
    def explain_attention(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        target_node_idx: int,
        top_k: int = 5,
    ) -> list[tuple[int, int, float]]:
        """Return top-k incoming edges to ``target_node_idx`` ranked by layer-1 GAT attention."""
        self.eval()
        _, (att_ei, alpha) = self.conv1(x, edge_index, return_attention_weights=True)
        mean_alpha = alpha.mean(dim=-1).cpu().numpy()
        src_arr = att_ei[0].cpu().numpy()
        dst_arr = att_ei[1].cpu().numpy()
        hits = [
            (int(s), int(d), float(w))
            for s, d, w in zip(src_arr, dst_arr, mean_alpha)
            if int(d) == target_node_idx and int(s) != target_node_idx
        ]
        hits.sort(key=lambda item: -item[2])
        return hits[:top_k]


def build_gnn_model(
    arch: str,
    in_dim: int,
    num_classes: int,
    hidden_dim: int = 64,
    emb_dim: int = 64,
    dropout: float = 0.2,
    num_relations: int = 9,
) -> _BaseGraphModel:
    arch_l = arch.lower()
    if arch_l == "mlp":
        return MLPBaseline(in_dim, hidden_dim, emb_dim, num_classes, dropout=dropout)
    if arch_l == "gcn":
        return GCNModel(in_dim, hidden_dim, emb_dim, num_classes, dropout=dropout)
    if arch_l == "graphsage":
        return GraphSAGEModel(in_dim, hidden_dim, emb_dim, num_classes, dropout=dropout)
    if arch_l == "rgcn":
        return RGCNModel(in_dim, hidden_dim, emb_dim, num_classes, num_relations=num_relations, dropout=dropout)
    if arch_l == "gat":
        return GATModel(in_dim, hidden_dim, emb_dim, num_classes, dropout=dropout)
    raise ValueError(f"Unknown GNN architecture '{arch}'. Choose mlp, gcn, graphsage, rgcn, or gat.")
