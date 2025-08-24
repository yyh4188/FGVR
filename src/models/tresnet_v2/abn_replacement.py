import torch
import torch.nn as nn
import torch.nn.functional as F

class ABN(nn.Module):
    """Activated Batch Normalization replacement for InPlaceABN"""
    
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, 
                 track_running_stats=True, activation="leaky_relu", activation_param=0.01):
        super(ABN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        self.activation = activation
        self.activation_param = activation_param
        
        # BatchNorm2d component
        self.bn = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum, 
                                affine=affine, track_running_stats=track_running_stats)
    
    def forward(self, x):
        # Apply batch normalization
        x = self.bn(x)
        
        # Apply activation function
        if self.activation == "relu":
            return F.relu(x, inplace=True)
        elif self.activation == "leaky_relu":
            return F.leaky_relu(x, negative_slope=self.activation_param, inplace=True)
        elif self.activation == "elu":
            return F.elu(x, alpha=self.activation_param, inplace=True)
        elif self.activation == "identity":
            return x
        else:
            raise RuntimeError(f"Unknown activation function {self.activation}")
    
    def __repr__(self):
        rep = f"ABN({self.num_features}, eps={self.eps}, momentum={self.momentum}, " \
              f"affine={self.affine}, activation={self.activation}"
        if self.activation in ["leaky_relu", "elu"]:
            rep += f"[{self.activation_param}]"
        rep += ")"
        return rep