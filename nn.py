import torch
import torch.nn as nn
class Mynetwork(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self,x):
        return x
    
    layer=nn.Linear(2,3)
    print(layer.weight)
    print(layer.bias)
    print(layer.weight.shape)