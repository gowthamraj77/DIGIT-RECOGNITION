import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

data = pd.read_csv("train.csv").to_numpy()

# Shuffle before split
np.random.seed(42)
np.random.shuffle(data)

m, n = data.shape
train = data[: int(0.8 * m), :]
test = data[int(0.8 * m) :, :]

xval_train = train[:, 1:].T / 255.0
yval_train = train[:, 0].astype(int)

xval_test = test[:, 1:].T / 255.0
yval_test = test[:, 0].astype(int)

def Relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def softmax(x):
    x = x - np.max(x, axis=0, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=0, keepdims=True)

def one_hot(y):
    one_hot_y = np.zeros((10, y.size))
    one_hot_y[y, np.arange(y.size)] = 1
    return one_hot_y

# Bigger hidden layer + He init
HIDDEN = 128

def initialize():
    w1 = np.random.randn(HIDDEN, 784) * np.sqrt(2 / 784)
    w2 = np.random.randn(10, HIDDEN) * np.sqrt(2 / HIDDEN)
    b1 = np.zeros((HIDDEN, 1))
    b2 = np.zeros((10, 1))
    return w1, w2, b1, b2

def forward(w1, w2, b1, b2, x):
    z1 = w1 @ x + b1
    a1 = Relu(z1)
    z2 = w2 @ a1 + b2
    a2 = softmax(z2)
    return z1, a1, z2, a2

def backward(w1, w2, b1, b2, z1, a1, z2, a2, x, y):
    m = x.shape[1]
    y_one_hot = one_hot(y)

    dz2 = a2 - y_one_hot
    dw2 = (1 / m) * (dz2 @ a1.T)
    db2 = (1 / m) * np.sum(dz2, axis=1, keepdims=True)

    dz1 = (w2.T @ dz2) * relu_derivative(z1)
    dw1 = (1 / m) * (dz1 @ x.T)
    db1 = (1 / m) * np.sum(dz1, axis=1, keepdims=True)

    return dw1, dw2, db1, db2

def update(w1, w2, b1, b2, dw1, dw2, db1, db2, learning_rate):
    w1 -= learning_rate * dw1
    w2 -= learning_rate * dw2
    b1 -= learning_rate * db1
    b2 -= learning_rate * db2
    return w1, w2, b1, b2

def accuracy(a2, y):
    return np.mean(np.argmax(a2, axis=0) == y)

def gradient_descent(x, y, learning_rate=0.05, epochs=30, batch_size=128):
    w1, w2, b1, b2 = initialize()
    m = x.shape[1]

    for epoch in range(epochs):
        perm = np.random.permutation(m)
        x_shuffled = x[:, perm]
        y_shuffled = y[perm]

        for start in range(0, m, batch_size):
            end = start + batch_size
            xb = x_shuffled[:, start:end]
            yb = y_shuffled[start:end]

            z1, a1, z2, a2 = forward(w1, w2, b1, b2, xb)
            dw1, dw2, db1, db2 = backward(w1, w2, b1, b2, z1, a1, z2, a2, xb, yb)
            w1, w2, b1, b2 = update(w1, w2, b1, b2, dw1, dw2, db1, db2, learning_rate)

        _, _, _, a2_train = forward(w1, w2, b1, b2, x)
        print(f"Epoch {epoch+1}/{epochs} - train acc: {accuracy(a2_train, y):.4f}")

    return w1, w2, b1, b2

w1, w2, b1, b2 = gradient_descent(xval_train, yval_train)
_, _, _, a2_test = forward(w1, w2, b1, b2, xval_test)
print("Test accuracy:", np.mean(np.argmax(a2_test, axis=0) == yval_test))
while(1):
    idx = int(input("Enter val-index : "))
    _, _, _, a2_single = forward(w1, w2, b1, b2, xval_test[:, idx:idx+1])
    print("Predicted:", np.argmax(a2_single, axis=0)[0])
    print("Actual:", yval_test[idx])
    plt.imshow(xval_test[:, idx].reshape(28, 28), cmap="gray")
    plt.show()
np.savez("weights.npz", w1=w1, w2=w2, b1=b1, b2=b2)