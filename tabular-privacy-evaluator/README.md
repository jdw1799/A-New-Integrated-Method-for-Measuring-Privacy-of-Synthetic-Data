# Tabular Privacy Evaluator (with GSA2)

A specialized tool for evaluating privacy protection levels and information leakage risks in tabular and synthetic datasets using diffusion-based gradient analysis. 

This repository provides an evaluation framework based on the **Gaussian-Multinomial Diffusion** architecture, equipped with custom gradient norm extraction features (**GSA2**) to analyze membership inference vulnerability across individual diffusion timesteps.

---

## 🚀 Key Features

- **Hybrid Tabular Diffusion**: Supports joint modeling of continuous (Gaussian) and categorical (Multinomial) data fields.
- **GSA2 Gradient Analytics**: Iterates through specified diffusion timesteps to extract layer-wise $L_2$ gradient norms for privacy risk auditing.
- **VLB & Sample Dynamics**: Evaluates variational lower-bound terms and generates high-fidelity tabular samples under customizable beta schedules.

## 📁 Repository Structure

- `src/`: Core implementation of the framework.
- `examples/`: Sample scripts demonstrating how to execute privacy measurements.

## 🛠️ Quick Start

```python
import torch
import numpy as np
from src.evaluators import GaussianMultinomialDiffusion

# 1. Initialize your custom denoise network (dummy for demonstration)
class DummyDenoise(torch.nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.linear = torch.nn.Linear(num_features, num_features)
    def forward(self, x, t, **kwargs):
        return self.linear(x)

num_classes = np.array([3, 2]) # Categorical cardinalities
num_numerical = 4             # Number of numerical features
denoise_fn = DummyDenoise(num_features=num_numerical + sum(num_classes))

# 2. Setup Evaluator
model = GaussianMultinomialDiffusion(
    num_classes=num_classes,
    num_numerical_features=num_numerical,
    denoise_fn=denoise_fn,
    num_timesteps=1000,
    scheduler="cosine"
)

# 3. Compute GSA2 Feature Norms for a data sample
x_sample = torch.randn(1, num_numerical + len(num_classes))
target_timesteps = [50, 150, 250, 500]

avg_norms = model.compute_gsa2_features(x_sample, timesteps=target_timesteps)
print("Extracted GSA2 Features Shape:", avg_norms.shape)