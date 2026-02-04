import polars as po 
import numpy as np 
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
x=np.array([
    [0,0],
    [0,1],
    [1,0],
    [1,1],
])

y=np.array([
    [0],
    [1],
    [1],
    [0],
])

model = MLPClassifier(
    hidden_layer_sizes=(2,),
    activation='relu',
    max_iter=20000
)

model.fit(x, y)
print(model.predict(x))
np.random.seed(42)

W1 = np.random.randn(2, 2)
b1 = np.zeros((1, 2))

W2 = np.random.randn(2, 1)
b2 = np.zeros((1, 1))

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(z):
    return z * (1 - z)

lr = 0.5
epochs = 20000
for epoch in range(epochs):

    # Forward pass
    z1 = np.dot(x, W1) + b1
    a1 = sigmoid(z1)

    z2 = np.dot(a1, W2) + b2
    y_hat = sigmoid(z2)

    # Loss (MSE)
    loss = np.mean((y - y_hat) ** 2)

    # Backprop
    d_yhat = y_hat - y
    d_z2 = d_yhat * sigmoid_derivative(y_hat)

    d_W2 = np.dot(a1.T, d_z2)
    d_b2 = np.sum(d_z2, axis=0, keepdims=True)

    d_a1 = np.dot(d_z2, W2.T)
    d_z1 = d_a1 * sigmoid_derivative(a1)

    d_W1 = np.dot(x.T, d_z1)
    d_b1 = np.sum(d_z1, axis=0, keepdims=True)

    # Update weights
    W2 -= lr * d_W2
    b2 -= lr * d_b2
    W1 -= lr * d_W1
    b1 -= lr * d_b1

    if epoch % 1000 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.4f}")
print("Predictions:")
print(np.round(y_hat))
# Visualize hidden layer activations
xx, yy = np.meshgrid(
    np.linspace(-0.2, 1.2, 300),
    np.linspace(-0.2, 1.2, 300)
)

grid = np.c_[xx.ravel(), yy.ravel()]

# Forward pass up to hidden layer
z1 = np.dot(grid, W1) + b1
a1 = sigmoid(z1)

plt.figure()
plt.contourf(xx, yy, a1[:, 0].reshape(xx.shape))
plt.scatter(x[:,0], x[:,1])
plt.title("Hidden Neuron 1 Activation")
plt.xlabel("x1")
plt.ylabel("x2")
plt.savefig("hidden1.png")
plt.show()

plt.figure()
plt.contourf(xx, yy, a1[:, 1].reshape(xx.shape))
plt.scatter(x[:,0], x[:,1])
plt.title("Hidden Neuron 2 Activation")
plt.xlabel("x1")
plt.ylabel("x2")
plt.savefig("hidden.png")
plt.show()

# Output surface
z2 = np.dot(a1, W2) + b2
y_hat_grid = sigmoid(z2)

plt.figure()
plt.contourf(xx, yy, y_hat_grid.reshape(xx.shape))
plt.scatter(x[:,0], x[:,1])
plt.title("Final Output Probability")
plt.xlabel("x1")
plt.ylabel("x2")
plt.savefig("output.png")
plt.show()

from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(xx, yy, y_hat_grid.reshape(xx.shape))
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_zlabel("Output")
plt.savefig("surface.png")
plt.show()
