import torch
a=torch.tensor(5)
b=torch.tensor([1,2,3])
c=torch.tensor([
    [1,2,3],[4,5,6]
])

print(b.ndim)
print(c.ndim)

print(c.shape)
print(b.shape)