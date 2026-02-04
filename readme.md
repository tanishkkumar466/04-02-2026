
# XOR Problem – Neural Network from Scratch & scikit-learn

## 📌 Overview

This project demonstrates how the **XOR (Exclusive OR) problem** can be solved using a **neural network**, both:

1. Using `scikit-learn`’s `MLPClassifier`
2. By implementing a **neural network from scratch** using NumPy

The XOR problem is a classic example used to explain **why linear models fail** and **why hidden layers with non-linear activation functions are necessary**.

---

## 🧠 What is the XOR Problem?

The XOR truth table:

| x1 | x2 | XOR |
| -- | -- | --- |
| 0  | 0  | 0   |
| 0  | 1  | 1   |
| 1  | 0  | 1   |
| 1  | 1  | 0   |

Key property:

* XOR is **not linearly separable**
* Logistic Regression / Perceptron ❌
* Neural Network with hidden layer ✅

This makes XOR a perfect learning problem for understanding neural networks.

---

## 🗂️ Project Structure

```
.
├── xor_sklearn.py        # XOR using MLPClassifier
├── xor_from_scratch.py  # XOR neural network using NumPy
├── visualization.py     # Decision boundary & activation plots
└── README.md
```

---

## ⚙️ Technologies Used

* Python
* NumPy
* Matplotlib
* scikit-learn

---

## 🚀 XOR Using scikit-learn

We use a simple neural network with:

* 1 hidden layer
* 2 neurons
* ReLU activation

```python
from sklearn.neural_network import MLPClassifier

model = MLPClassifier(
    hidden_layer_sizes=(2,),
    activation='relu',
    max_iter=5000
)

model.fit(X, y)
model.predict(X)
```

This shows how easily modern ML libraries can solve non-linear problems.

---

## 🛠️ XOR Neural Network from Scratch

To deeply understand how neural networks work, this project also implements:

* Forward propagation
* Sigmoid activation
* Mean Squared Error loss
* Backpropagation
* Gradient descent updates

This implementation clearly shows:

* How hidden layers transform input space
* How non-linearity enables XOR separation

---

## 📊 Visualization

The project includes visualizations for:

* **Decision boundary** of the trained network
* **Hidden layer neuron activations**
* **Final output probability surface**
* (Optional) **3D surface plot**

These plots make it clear how:

* Each hidden neuron learns a different partition
* The output layer combines them to solve XOR

---

## 🎯 Key Learnings

* Linear models cannot solve XOR
* Hidden layers enable non-linear decision boundaries
* Activation functions are critical
* XOR explains the motivation behind deep learning

---

## 💡 Why This Matters

Although XOR is a toy problem, the concept scales to real-world tasks:

* Feature interactions
* Non-linear patterns
* Regime detection in financial markets

Understanding XOR builds strong intuition for machine learning and deep learning.

---

## 📌 How to Run

```bash
pip install numpy matplotlib scikit-learn
python xor_from_scratch.py
```

---

## 🧑‍💻 Author

**Tanishk Kumar Shandilya**
