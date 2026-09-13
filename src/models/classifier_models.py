"""
Classifier Models for ACE-GNN Phase 2 Study

Includes:
1. GCNModel: 2-layer Graph Convolutional Network (~10.7k params)
2. GraphSAGEModel: 2-layer GraphSAGE Network (~21.4k params)
3. GATModel: 2-layer Graph Attention Network (~10.9k params)
4. MLPModel: 2-layer Multi-Layer Perceptron (~10.7k params, node features only)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv


class GCNModel(nn.Module):
    def __init__(self, input_dim=165, hidden_dim=64, output_dim=2):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class GraphSAGEModel(nn.Module):
    def __init__(self, input_dim=165, hidden_dim=64, output_dim=2):
        super().__init__()
        self.conv1 = SAGEConv(input_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, output_dim)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class GATModel(nn.Module):
    def __init__(self, input_dim=165, hidden_dim=16, heads=4, output_dim=2):
        super().__init__()
        # Layer 1: 4 heads x 16 dim = 64 out dim
        self.conv1 = GATConv(input_dim, hidden_dim, heads=heads, concat=True)
        # Layer 2: 1 head x 2 output dim
        self.conv2 = GATConv(hidden_dim * heads, output_dim, heads=1, concat=False)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class MLPModel(nn.Module):
    def __init__(self, input_dim=165, hidden_dim=64, output_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, edge_index=None):
        x = self.fc1(x)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.fc2(x)
        return x
