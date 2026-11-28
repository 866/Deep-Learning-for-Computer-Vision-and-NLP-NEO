# MSE Loss Landscape and Gradient Descent

`index.html` is a single-page, self-contained visualizer of how mean squared error (MSE) depends on a model's two
parameters `w` and `b` — and of how gradient descent moves through that landscape. Open it in a browser; there is no
build step and no server (`file://` works).

What you do as a user:

- **Choose a model**: linear (`ŷ = w·x + b`), sigmoid or ReLU. The data is generated from hidden parameters
  `w*`, `b*` with `N` points and Gaussian noise, so the exact-fit minimum is usually not at `w*`, `b*`.
- **Move the parameters** with the `w` and `b` sliders, by clicking anywhere on the 3D surface or on the contour map,
  and watch everything update at once: the 3D surface with a marker at your current point, the data plot with the
  current fit and its residuals, the contour map, and the readouts of `MSE`, `∂L/∂w`, `∂L/∂b`, `|∇L|` and the
  proposed `−η∇L` step.
- **Read the gradient** off the orange arrow, either as a fixed-length direction indicator or as the actual step
  `η·|∇L|`, and flip it between downhill (`−∇L`) and uphill (`+∇L`) to see what the sign does.
- **Run gradient descent** with `Step` / `Run` (adjusting the learning rate `η` on a log slider), and follow the
  trail across the surface, the contour map and the loss-history plot. Changing `w`, `b` or the data clears the trail
  so each run starts fresh.
- **Play with the problem itself**: number of points, noise level (measured in units of the signal's own spread, from
  an exact fit at 0σ to the signal buried in noise at 30σ), and `seed` / `New data` to resample.
- **Look closer** with a log-scale surface (`log₁₀(1 + MSE)`) that flattens the spikes, and toggle the residuals,
  the true `(w*, b*)` marker and the true signal curve.

All the plots and numbers are computed live in the browser from the same loss function shown in the panel.

Requires an internet connection on first load: Plotly and KaTeX come from public CDNs.

## Technical details

**Model.** A single neuron with two parameters: `zᵢ = w·xᵢ + b`, `ŷᵢ = f(zᵢ)`, where the activation `f` is one of

| model | `f(z)` | `f′(z)` | default `η` |
| --- | --- | --- | --- |
| Linear | `z` | `1` | 0.05 |
| Sigmoid | `σ(z) = 1/(1+e⁻ᶻ)` (computed with the stable branch `eᶻ/(1+eᶻ)` for `z < 0`) | `σ(z)(1−σ(z))` | 2.0 |
| ReLU | `max(0, z)` | `1[z > 0]` (0 at `z = 0`) | 0.05 |

**Data.** `xᵢ` uniform on `[−3, 3]`, `N ∈ [5, 200]` points. Targets are `yᵢ = f(w*·xᵢ + b*) + k·σ_signal·εᵢ` with
`εᵢ ~ 𝒩(0, 1)`, hidden `w* ∈ (−4, 4)`, `b* ∈ (−3, 3)` (resampled until `|w*| ≥ 0.8`; for ReLU `b*` is pushed so
at least 35% of the range is active), and `σ_signal` the standard deviation of the noiseless signal `f(w*x + b*)` over
the sample. So `k` is the noise level in units of the signal's own spread (`k ∈ [0, 30]`), and `0σ` means an exact fit
is reachable (`min L = 0`) while `w*, b*` remain the expected-value optimum, not necessarily the MSE optimum.

**Loss.** Mean squared error, without the `½`:

`L(w, b) = (1/N) Σᵢ (f(w·xᵢ + b) − yᵢ)²`

**Gradients.** Computed analytically per point with residual `rᵢ = f(zᵢ) − yᵢ` and `dᵢ = f′(zᵢ)`:

`∂L/∂w = (2/N) Σᵢ rᵢ·dᵢ·xᵢ`, `∂L/∂b = (2/N) Σᵢ rᵢ·dᵢ`

**Optimizer.** Full-batch (vanilla) gradient descent — no momentum, no adaptive step, no mini-batches, no stochastic
sampling — with the parameters clipped to the plot box after every update:

`w ← clip(w − η·∂L/∂w, −20, 20)`, `b ← clip(b − η·∂L/∂b, −20, 20)`

`η` is set from a log slider, `η = 10^s` with `s ∈ [−3, 1]` (i.e. 0.001 … 10), and is re-initialised to the model's
default when the model changes. `Step` performs one update; `Run` performs one update per animation frame and stops
when the step length `‖Δ(w, b)‖ < 10⁻⁶` or after 5000 steps. The last 3000 trail points are kept, and the loss history
keeps every step (step 0 = the starting point).

**Surface and views.** The landscape is evaluated on a 161 × 161 grid over `w, b ∈ [−20, 20]` (25 921 loss
evaluations per rebuild); the altitude shown is `L` or, with the log toggle, `log₁₀(1 + L)`. The 3D arrow is drawn
along the normalized `±∇L` direction, either at a fixed length of 5 parameter units or at the actual step `η·‖∇L‖`
(floored at 0.05 and clipped to the box), and is also traced along the surface so the loss change along that direction
is visible. Extra readouts: `mean σ′(z)` for the sigmoid (vanishing-gradient diagnostic) and the fraction of active
units `1[z > 0]` for ReLU.

**Stack.** One HTML file, no build step, no state persisted anywhere: Plotly.js 2.35 (surface, contour, scatter,
scattergl) and KaTeX 0.16 for the loss formula, both from CDN. Gradients and the forward pass are hand-written
JavaScript in the same file.
