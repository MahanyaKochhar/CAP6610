# CAP6610 Assignment - Neural Network Classification

This project implements and analyzes a two-layer neural network from scratch (NumPy only).

## Work Done

1. Data generation
- Created 2D points X and binary labels y in {-1, +1} using geometric constraints.

2. Ideal (fixed) classifier
- Implemented a hand-crafted threshold network with fixed parameters that encode the target rule.

3. Trainable classifier
- Implemented a two-layer network with differentiable activation, MSE loss, and full-batch backprop updates.

4. Train-test evaluation
- Split data into train/test using `train_test_split`.
- Tracked train/test loss and train/test accuracy over epochs.

5. Visualization and interpretation
- Rendered data distribution, ideal-model predictions, learning curves, and decision boundary on test space.

## Visualizations

### 1) Original Data (True Classes)
![Prepared Data](plots/prepared_data.png)

### 2) Ideal Network Predictions on X
![Optimal Network Predictions](plots/optimal_predictions.png)

### 3) Training vs Test Loss
![Loss vs Epoch](plots/loss_vs_epoch.png)

### 4) Training vs Test Accuracy
![Accuracy vs Epoch](plots/accuracy_vs_epoch.png)

### 5) Decision Boundary on Test Region
![Decision Boundary Test](plots/decision_boundary_test.png)

## Accuracy Report at Printed Epochs

The notebook prints accuracy every 1000 epochs (with `num_epochs=20000`, `generate_every=100`, `log_every=1000`).

| Epoch | Train Accuracy | Test Accuracy |
|---:|---:|---:|
| 0 | 0.5300 | 0.5900 |
| 1000 | 0.8087 | 0.7750 |
| 2000 | 0.8875 | 0.8700 |
| 3000 | 0.9062 | 0.9000 |
| 4000 | 0.9350 | 0.9100 |
| 5000 | 0.9387 | 0.9150 |
| 6000 | 0.9387 | 0.9150 |
| 7000 | 0.9375 | 0.9150 |
| 8000 | 0.9363 | 0.9150 |
| 9000 | 0.9375 | 0.9150 |
| 10000 | 0.9400 | 0.9150 |
| 11000 | 0.9400 | 0.9150 |
| 12000 | 0.9413 | 0.9150 |
| 13000 | 0.9413 | 0.9150 |
| 14000 | 0.9413 | 0.9150 |
| 15000 | 0.9413 | 0.9150 |
| 16000 | 0.9413 | 0.9150 |
| 17000 | 0.9413 | 0.9150 |
| 18000 | 0.9425 | 0.9150 |
| 19000 | 0.9425 | 0.9150 |

## Math Details

### Activation Function

Used activation:

```text
a(z) = 2 / (1 + exp(-z)) - 1
```

Equivalent form:

```text
a(z) = tanh(z/2)
```

Derivative used in backprop:

```text
da/dz = (1 - a^2)/2 = ((1 + a)(1 - a))/2
```

### Loss Function

For batch size N, output y_hat, and label y:

```text
E = (1/(2N)) * sum_{i=1..N} (y_i - y_hat_i)^2
```

Output-layer gradient seed:

```text
dE/dA^(L) = (A^(L) - Y) / N
```

### Ideal Network Parameters (Fixed)

The ideal threshold network uses:

```text
W1 = [[-1, -1],
	[ 1, -1],
	[ 0,  1]]
b1 = [2, 1, 0]

W2 = [[1, 1, 1]]
b2 = [-2.5]
```

and hard-threshold activations sign(z).

### Trainable Network Initialization

Initial trainable parameters are random and not equal to ideal values:

- W1 ~ Uniform(0,1) with shape (3,2)
- b1 = 0
- W2 ~ Uniform(0,1) with shape (1,3)
- b2 = 0
- Learning rate eta = 0.1

### Backprop Equations (Batch Form)

For layer l:

```text
Z^(l) = A^(l-1) (W^(l))^T + b^(l)
A^(l) = a(Z^(l))
```

Backward pass:

```text
dZ^(l) = dA^(l) * (1 - (A^(l))^2)/2
dW^(l) = (dZ^(l))^T A^(l-1)
db^(l) = sum_over_batch(dZ^(l))
dA^(l-1) = dZ^(l) W^(l)
```

Parameter update:

```text
W^(l) <- W^(l) - eta * dW^(l)
b^(l) <- b^(l) - eta * db^(l)
```

