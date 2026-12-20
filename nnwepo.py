
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import copy

# 1. Create neural network
class MyNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.layer1 = nn.Linear(2, 3)
        self.tanh = nn.Tanh()
        self.layer2 = nn.Linear(3, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.tanh(x)
        x = self.layer2(x)
        return x


# 2. Create model
model = MyNetwork()

# 3. Training data
X = torch.tensor([
    [1.0, 2.0],
    [2.0, 3.0],
    [3.0, 4.0],
    [4.0, 5.0]
])

target = torch.tensor([
    [3.0],
    [5.0],
    [7.0],
    [9.0]
])

# 4. Loss and optimizer
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.005)

# 5. Training loop
epochs = 3000

for epoch in range(epochs):

    # Forward propagation
    prediction = model(X)

    # Calculate loss
    loss = criterion(prediction, target)

    # Backpropagation
    optimizer.zero_grad()
    loss.backward()

    # Update weights
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

for name, param in model.named_parameters():

    print("Parameter:", name)
    print("Shape:", param.shape)
    print("Values:", param.detach())
    print("-------------------")
# Inspect trained weights

print("Layer 1 weights:")
print(model.layer1.weight)

print("Layer 1 bias:")
print(model.layer1.bias)

print("Layer 2 weights:")
print(model.layer2.weight)

print("Layer 2 bias:")
print(model.layer2.bias)

weights = model.layer1.weight.detach().numpy()

print(weights)
# 6. Test prediction
with torch.no_grad():
    test = torch.tensor([[5.0, 6.0]])
    result = model(test)

    print("Prediction:", result.item())


weights = model.layer1.weight.detach().numpy()

plt.imshow(weights, cmap="coolwarm")
plt.colorbar()
plt.title("Layer 1 Weight Matrix")
plt.xlabel("Input Features")
plt.ylabel("Neurons")

plt.show()
# Save original model parameters
original_weights = copy.deepcopy(model.state_dict())

# Evaluate original model
with torch.no_grad():
    predictions = model(X)
    baseline_loss = criterion(predictions, target)

print("Baseline loss:", baseline_loss.item())
print("Predictions:", predictions)