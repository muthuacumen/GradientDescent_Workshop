# Gradient Descent Workshop: Foundations of Neural Networks

---

## Students

| Name | Student ID |
|------|-----------|
| Prajesh Bhatt | 9046277 |
| KevinKumar Patel | 8998612 |
| Muthuraj Jayakumar | 9084570 |

---

## Overview

This workshop introduces **Gradient Descent** — the core optimization algorithm that powers neural network training. Students explore how models learn by iteratively adjusting their internal parameters to minimize a loss function.

The workshop builds understanding in three layers:

1. **Mathematical intuition** — what gradient descent is and why it works
2. **Guided PyTorch implementation** — hands-on coding with every step visible
3. **Independent challenges** — re-implementing the same algorithm in TensorFlow and Keras

---

## What This Workshop Covers

### The Big Idea

A neural network learns by adjusting its internal numbers (weights and biases) until its predictions are as close as possible to the real answers. Gradient descent is the algorithm that does this automatically — like a blindfolded hiker feeling the slope of the ground and always stepping downhill.

| Term | Plain-English Meaning |
|------|-----------------------|
| **Parameter / Weight** | A number inside the model that gets adjusted during training |
| **Loss function** | A scoreboard — measures how wrong the predictions are. Lower is better. |
| **Gradient** | The slope of the loss. Points in the direction that makes the loss go UP. |
| **Gradient descent** | Walk in the opposite direction of the gradient to make the loss go DOWN. |
| **Learning rate** | Controls step size. Too big = overshoot. Too small = too slow. |
| **Epoch** | One full pass through the training data. |
| **Backpropagation** | The chain rule applied in reverse — sends gradient info backwards through every layer. |
| **Autograd / GradientTape** | Framework tools that compute all gradients automatically. |
| **Optimizer** | The part of code that applies the gradient update to every parameter. |

### Concepts Covered in the Notebook

| Section | Topic |
|---------|-------|
| 1 | The optimization problem — what we are trying to minimize |
| 2 | Single-parameter warm-up: `L(w) = (w - 3)²` traced step by step |
| 3 | Multi-parameter gradient descent — the gradient vector |
| 4 | Single neuron: forward pass, MSE loss, hand-computed gradients |
| 5 | Multi-layer networks and backpropagation |
| 6 | Three variants: Batch GD, Stochastic GD, Mini-batch GD |
| 7 | Learning rate effects — visualized with Matplotlib |
| 8 | PyTorch autograd — tensors with `requires_grad`, `loss.backward()` |
| 9 | PyTorch linear regression — full manual training loop |
| 10 | PyTorch `nn.Module` and `torch.optim.SGD` |
| 11 | PyTorch multi-layer MLP with Tanh activation |
| 12 | Inspecting gradients in PyTorch |
| 13 | TensorFlow `GradientTape` — Challenge B |
| 14 | Keras `model.fit()` — Challenge C1 |
| 15 | Keras custom training loop — Challenge C2 |
| 16 | Reflection and framework comparison |

### The Five-Step Training Loop (same in every framework)

```
1. Forward pass   →  run inputs through the model to get predictions
2. Compute loss   →  measure how wrong the predictions are (MSE)
3. Backward pass  →  compute gradients with respect to every parameter
4. Update weights →  nudge each parameter in the direction that reduces loss
5. Reset gradients → clear gradient values before the next iteration
```

---

## Challenges Completed

### Challenge A — PyTorch Manual Gradient Descent ✅

**Notebook cell:** 26

Students implemented the full gradient descent loop from scratch using raw PyTorch tensors and `autograd`. No `nn.Module`, no optimizer — every step written explicitly.

```python
# Completed TODOs:
y_hat = x @ w                          # TODO 1: forward pass
loss  = ((y_hat - y) ** 2).mean()      # TODO 2: MSE loss
loss.backward()                        # TODO 3: backpropagate
with torch.no_grad():
    w -= learning_rate * w.grad        # TODO 4: update parameter
w.grad.zero_()                         # TODO 5: reset gradient
```

**Result:** Model converges to the correct weight after 200 epochs.

---

### Challenge B — TensorFlow with `GradientTape` ✅

**Notebook cell:** 28 | **Target:** `y = 2x + 1` | **Epochs:** 300

Students translated the PyTorch training loop into TensorFlow. Key difference: gradient tracking is explicitly scoped inside `tf.GradientTape()` instead of always-on.

```python
# Completed TODOs:
with tf.GradientTape() as tape:
    y_hat = tf.matmul(x, W) + b               # TODO 1: forward pass
    loss  = tf.reduce_mean(tf.square(y_hat - y))  # TODO 2: MSE loss

dW, db = tape.gradient(loss, [W, b])           # TODO 3: compute gradients
W.assign_sub(learning_rate * dW)               # TODO 4a: update W
b.assign_sub(learning_rate * db)               # TODO 4b: update b
```

**Result:** W converges to ≈ 2.0, b converges to ≈ 1.0.

---

### Challenge C1 — Keras High-Level API ✅

**Notebook cell:** 31 | **Target:** `y = 2x + 1` | **Epochs:** 200

Students used Keras `model.fit()` to train a single Dense layer. The entire training loop — forward pass, loss, backprop, weight update — is handled automatically.

```python
# Completed TODOs:
model.compile(
    optimizer=keras.optimizers.SGD(learning_rate=0.01),   # TODO 1
    loss="mse"
)
history = model.fit(x, y, epochs=200, verbose=0)          # TODO 2
```

**Result:** Minimal code, same correct result. Demonstrates the highest-abstraction approach.

---

### Challenge C2 — Keras Custom Training Loop ✅

**Notebook cell:** 33 | **Model:** Dense(8, ReLU) → Dense(1) | **Epochs:** 200

Students combined Keras model-building with a manual `GradientTape` loop — the middle ground between C1 (fully automatic) and Challenge B (fully manual).

```python
# Completed TODOs:
with tf.GradientTape() as tape:
    preds = model(x, training=True)                # TODO 1: forward pass
    loss  = loss_fn(y, preds)                      # TODO 2: compute loss

grads = tape.gradient(loss, model.trainable_weights)           # TODO 3
optimizer.apply_gradients(zip(grads, model.trainable_weights)) # TODO 4
```

**Result:** Multi-layer model trained transparently; gradient flow visible at every step.

---

### Reflection Challenge ✅

**Notebook cell:** 34 | **15 questions across 4 categories**

| Category | Questions | Topics |
|----------|-----------|--------|
| A — Conceptual | 1–5 | Gradient direction, subtraction, learning rate, iteration, backprop |
| B — Practical | 6–9 | Vanishing gradients, divergence, mini-batches, `zero_grad()` |
| C — Framework comparison | 10–13 | PyTorch vs TensorFlow vs Keras APIs |
| D — Synthesis | 14–15 | Plain-English analogy + formal Taylor-expansion derivation |

---

### Challenge Summary

| Challenge | Framework | TODOs | Status |
|-----------|-----------|-------|--------|
| A — Manual gradient descent | PyTorch | 5 | ✅ Complete |
| B — GradientTape loop | TensorFlow | 6 | ✅ Complete |
| C1 — High-level API | Keras | 2 | ✅ Complete |
| C2 — Custom training loop | Keras | 4 | ✅ Complete |
| Reflection | — | 15 questions | ✅ Complete |

---

## How to Replicate This Project (Miniconda)

### Step 1 — Install Miniconda

Download and install Miniconda from the official site:
[https://docs.conda.io/en/latest/miniconda.html](https://docs.conda.io/en/latest/miniconda.html)

Choose the installer that matches your operating system (Windows / macOS / Linux).

---

### Step 2 — Clone the Repository

```bash
git clone https://github.com/muthuacumen/GradientDescent_Workshop.git
cd GradientDescent_Workshop
```

---

### Step 3 — Create a Conda Environment

```bash
conda create -n gd_workshop python=3.11 -y
conda activate gd_workshop
```

> All packages will be installed into this isolated environment — your system Python is untouched.

---

### Step 4 — Install PyTorch

Choose the command that matches your hardware:

**CPU only (simplest — works on any machine):**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

**NVIDIA GPU — CUDA 12.1:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**NVIDIA GPU — CUDA 11.8:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

To check your CUDA version first, run:
```bash
nvidia-smi
```

---

### Step 5 — Install Remaining Dependencies

```bash
pip install -r requirements.txt
```

---

### Step 6 — Install TensorFlow and Keras (for Challenges B, C1, C2)

```bash
pip install tensorflow
```

> TensorFlow includes Keras. If you are on an Apple Silicon Mac, use `tensorflow-macos` instead.

---

### Step 7 — Verify the Installation

```bash
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"
```

---

### Step 8 — Launch Jupyter and Open the Notebook

```bash
jupyter notebook
```

In the browser, open `GradientDescent_Workshop.ipynb`.

Run cells from top to bottom. The PyTorch cells (sections 8–14) run immediately. Cells for Challenges B, C1, and C2 require TensorFlow to be installed (Step 6).

---

### Replication at a Glance

```
conda create -n gd_workshop python=3.11 -y
conda activate gd_workshop
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install tensorflow
jupyter notebook
```

---

## Learning Objectives

By the end of this workshop, students are able to:

1. Explain gradient descent as an optimization algorithm and interpret gradients as directions of steepest ascent/descent
2. Relate loss functions to model performance and compute gradients conceptually for simple models
3. Implement a complete PyTorch training loop using `autograd`, `nn.Module`, and `torch.optim`
4. Apply gradient descent in TensorFlow using `GradientTape` and in Keras using both `model.fit()` and a custom loop
5. Compare abstraction levels across PyTorch, TensorFlow, and Keras and articulate the trade-offs

---

## Optional Extensions

- Replace MSE with binary cross-entropy and adapt the dataset to a classification task
- Experiment with different optimizers: SGD vs Adam vs RMSProp
- Visualize the loss landscape in 2D (surface plot of loss vs two parameters)
- Add mini-batch training to Challenge B using `tf.data.Dataset`
- Apply gradient clipping to handle exploding gradients

---

## References

- PyTorch Documentation: https://docs.pytorch.org
- TensorFlow Documentation: https://www.tensorflow.org
- Keras Documentation: https://keras.io
- CS231n (Stanford): http://cs231n.stanford.edu
- Goodfellow, I., Bengio, Y., Courville, A. — *Deep Learning* (MIT Press)
- Miniconda: https://docs.conda.io/en/latest/miniconda.html
