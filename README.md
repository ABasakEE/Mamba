# S4 Trial: Implementing Structured State Space Models

This notebook provides a step-by-step implementation of the S4 architecture using **JAX** and **Flax**. S4 is a powerful sequence modeling approach designed to capture long-range dependencies—up to 16,000+ steps—efficiently.

## Overview

The notebook is divided into sections following the progression from basic State Space Models (SSMs) to the optimized S4 layer used in modern deep learning:

1.  **State Space Fundamentals**: Defining the continuous SSM equations ($x' = Ax + Bu$ and $y = Cx + Du$) and their discretization using the Bilinear method.
2.  **Dual Representations**: Implementing both the **Recurrent (RNN)** view for efficient inference and the **Convolutional (CNN)** view for fast, parallel training.
3.  **Long-Range Dependencies**: Integrating the **HiPPO matrix** for memory initialization, which allows the model to remember history much more effectively than random initialization.
4.  **Deep Learning Integration**: Building a complete, stackable S4 layer within the Flax `linen` framework, including residuals, normalization, and dropout.



## Key Implementation Details

* **Discretization**: Uses Tustin's method to convert continuous-time matrices into discrete-time transitions ($\overline{A}, \overline{B}$).
* **Parallel Training**: Uses FFT-based non-circular convolution to apply the SSM filter across an entire sequence at once.
* **HiPPO Initialization**: Generates the HiPPO matrix to project input history onto a Legendre polynomial basis.
* **Dual-View Layer**: The `SSMLayer` class dynamically switches between CNN mode (for training) and RNN mode (for generation) using a `decode` flag.

## Prerequisites

To run this notebook, you will need the following libraries:

* `jax` and `jaxlib` (Standard JAX ecosystem)
* `flax` (Neural network library for JAX)
* `numpy` / `jax.numpy`
* `matplotlib` and `seaborn` (For visualizations)
* `torch` and `torchvision` (For data loading via `data.py`)

## Usage

1.  **Environment Setup**: Ensure your JAX environment is configured. The notebook includes a cell to verify your JAX version and available devices (CPU/GPU).
2.  **Toy Examples**: Run the "Mass-Spring-Damper" mechanics example to see a physical SSM in action before moving to neural networks.
3.  **Verification**: Execute the `test_cnn_is_rnn` cell to confirm that the parallel and sequential implementations of the model produce the same numerical output.
4.  **Scaling Up**: Use the `BatchStackedModel` to create a multi-layered deep S4 network suitable for complex tasks like sequential MNIST classification or generation.



---
*Note: This implementation is based on [The Annotated S4](https://arxiv.org/abs/2111.00396) by Albert Gu, Karan Goel, and Christopher Ré, with annotations by Sasha Rush and Sidd Karamcheti.*