# Executed neural tensor operations

The named operations in [kernels.py](../pkg/bouncemarket/learning/kernels.py) execute on the tensors' existing CPU, Metal or CUDA
device. [PathClassifier.forward](../pkg/bouncemarket/learning/network.py) calls them directly. Ordinary inference and the instrumented
latency path share the same sigmoid operation. These are eager PyTorch tensor programs; PyTorch owns the backend GPU kernels.

## Current default forward pass

The position-only default has widths `2 -> 32 -> 16 -> 8 -> 2 -> 1`, float32 parameters and tanh hidden activations.
For a batch of `N` observations, all parameters remain resident throughout inference:

| Named operation     | Exact tensor expression               | Default input and output shapes               | Repetitions |
| ------------------- | ------------------------------------- | --------------------------------------------- | ----------: |
| `affine_activation` | `tanh(inputs @ weight + bias)`        | `N x 2 -> N x 32 -> N x 16 -> N x 8 -> N x 2` |           4 |
| `binary_logits`     | `(inputs @ weight + bias).squeeze(1)` | `N x 2 -> N`                                  |           1 |
| `right_probability` | `sigmoid(logits)`                     | `N -> N`                                      |           1 |

This defines five matrix multiplications, five bias additions, four tanh operations and one sigmoid. It does not imply 15 GPU kernel
launches: backend dispatch and fusion can change that count. `squeeze` changes the tensor view. The runtime constructs one normalized
x/y input row, transfers it when the device requires placement, then retrieves one completed probability. It does not transfer the
weights for each frame. Fitting uses these same forward definitions plus PyTorch autograd, binary cross entropy with logits and Adam.

The optional local-field research model calls `gaussian_fields` for its first layer:
`squared = sum((inputs[:, :, None] - centers[None, :, :]) ** 2, dim=1)`,
`inverse_variance = exp(-2 * clamp(log_widths, log(0.005), log(2)))`, then
`exp(-0.5 * squared * inverse_variance)`. Later layers use the same affine operations. It is a separate retained model.

The [temporal study model](../pkg/bouncemarket/studies/stochastic/temporal.py) defines its own forward pass in
`TemporalClassifier.forward`: left padding, two kernel-three `conv1d`/tanh stages, valid-frame masked mean pooling and an affine
logit head. The optional [contact model](../pkg/bouncemarket/learning/contact.py) owns its speed normalization, ReLU layers,
material selection and clamped restitution output. These research paths retain their own input/output contracts and do not
participate in the current default's frame prediction.

## Backend ownership and measurement

PyTorch's [MPS backend](https://docs.pytorch.org/docs/2.15/notes/mps.html) maps tensor computations onto Metal Performance Shaders
and MPSGraph. Its [MPS environment contract](https://docs.pytorch.org/docs/2.15/mps_environment_variables.html) documents
`PYTORCH_MPS_PREFER_METAL` for selecting Metal rather than MPSGraph matrix multiplication and a separate fast-math control.
This project does not set either option or supply custom Metal/CUDA shader source. Exact compiled shader names are backend and
runtime details, not stable names supplied by the Python functions above.

The [latency implementation](../pkg/bouncemarket/learning/profiling.py) records completed input placement, forward/sigmoid and output
placement as separate phases. GPU events retain stream intervals; host wall intervals include submission and completion costs.
They do not identify individual shader occupancy or GPU utilization. See [timing boundaries](latency-studies.md#timing-boundaries).
The saved report records the actual PyTorch version, device, source digests, model bytes and probability-parity checks.

Unit regressions compare the named operations with the previous arithmetic and check that all parameter gradients remain finite.
The CPU/Metal latency run checks the frozen model's probabilities across backends under its declared tolerance. No custom-kernel
speedup or measured CUDA performance follows from those checks.
