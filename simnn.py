import torch
import torch.nn as nn

class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1=nn.Linear(2,3)
        self.reLu=nn.ReLU()
        self.layer2=nn.Linear(3,1)
        
    def forward(self,x):
        x=self.layer1(x)
        x=self.reLu(x)
        x=self.layer2(x)
        return x
model =Network()
input =torch.tensor([2.0,3.0])
output=model(input)

print("output: ",output)
print("Layer 1 weights:")
print(model.layer1.weight)

print("Layer 2 weights:")
print(model.layer2.weight)