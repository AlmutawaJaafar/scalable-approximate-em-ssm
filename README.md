# Scalable Approximate EM for State Space Models

This repository contains a reference implementation of a **scalable inexact EM algorithm**
for high-dimensional linear Gaussian state-space models.

## Key Features
- Approximate E-step using **banded covariance** Kalman filtering and smoothing
- M-step solved via **matrix-free Krylov (CG) methods**
- Scales to state dimensions in the thousands and beyond
- Validation based on **observable quantities** (prediction RMSE, test log-likelihood)

## File Structure
- `approx_em_ssm.py` — complete implementation and experiments

## Requirements
- Python ≥ 3.9
- NumPy
- SciPy

Install dependencies via:
```bash
pip install numpy scipy
