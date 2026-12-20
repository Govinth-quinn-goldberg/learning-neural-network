import torch 
x=torch.tensor([
    [1,2],[3,4]
])
w=torch.tensor([
    [5,6],[7,8]
])

result=x@w
print(result)