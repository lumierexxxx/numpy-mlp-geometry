# NumPy MLP — Geometric Analysis of Learned Representations

A 2-layer MLP implemented from scratch in NumPy, trained on the two-interleaved-spirals dataset. The notebook traces how gradient descent transforms a non-linearly-separable input space into a linearly separable representation.

**Architecture:** `input(2) → hidden(16, ReLU) → output(2, Softmax)`  
**Dataset:** 600 points, 2 classes, procedurally generated  
**Dependencies:** `numpy`, `matplotlib` only

## What's inside

| Section | Content |
|---------|---------|
| 1–2 | Imports, spiral dataset generation |
| 3–4 | MLP class: forward pass + manual backprop derivation |
| 5 | SGD training loop (2000 epochs, seed=42) |
| 6 | Decision boundary at epochs 0 / 50 / 500 / 2000 |
| 7 | W1 column vectors before vs. after training (quiver plot) |
| 8 | Dead neuron fraction vs. loss plateau (dual Y-axis) |
| 9 | Hidden activation space: PCA of 16-dim → 2D |

## Key observations

- **Section 6:** Early boundary is axis-aligned (linear); stalls at epoch 500 due to dead neurons; recovers into a spiral-adapted boundary by epoch 2000.
- **Section 7:** W1 columns start as random directions, rotate toward the spiral's separating geometry.
- **Section 8:** Dead neuron spike and loss plateau are temporally aligned — ReLU saturation creates flat regions in the loss surface, not just slow learning.
- **Section 9:** Pre-training activations mix the two classes; post-training activations separate them cleanly. The network learned a linearly separable representation.

## Run

```bash
pip install numpy matplotlib jupyter
jupyter notebook mlp_spiral.ipynb
```
