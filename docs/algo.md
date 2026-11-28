# Core objective and weight update for the four models

Notation: for one region and one half-hour h, y_i = asinh(rrp_i) on day i, x_i = feature vector,
X = design matrix (n × p), β = coefficients. ARX, LEAR and quantile ARX fit one model per interval h.

---

## 1. ARX: ordinary least squares (`models/arx.py` + your `models/ols.py`)

**Objective: squared error**

$$
\hat\beta = \arg\min_{\beta}\; \sum_{i=1}^{n}\big(y_i - x_i^\top\beta\big)^2 = \|y - X\beta\|_2^2
$$

Features: price lags (1, 2, 3, 7 days), demand lags (1, 7), temperature, weekend, suspension dummy, intercept.

**Update: none, the solution is closed form.** Setting the gradient −2Xᵀ(y − Xβ) to 0
gives the normal equations:

$$
X^\top X\,\hat\beta = X^\top y \quad\Longrightarrow\quad \hat\beta = (X^\top X)^{-1}X^\top y
$$

- Computed with a linear solve (not an explicit inverse) in a single step.
- **Inference:** σ̂² = RSS / (n − p), Var(β̂) = σ̂²(XᵀX)⁻¹. These are the SEs your OLS test checks against statsmodels.
- Unique only if X has full column rank, which is why dow dummies need `drop_first`.

---

## 2. LEAR: LASSO-estimated ARX (`models/lear.py`)

**Objective: squared error + L1 penalty**

$$
\hat\beta_\lambda = \arg\min_{\beta}\; \frac{1}{2n}\|y - X\beta\|_2^2 + \lambda\|\beta\|_1
$$

- ~100 candidate features: all 48 of yesterday's prices plus the ARX features plus a holiday flag.
- Standardised first (`StandardScaler`), because the L1 penalty depends on scale. Intercept not penalised.
- The L1 corner at 0 sets many β_j to **exactly 0**, so the model selects its own lags.

**Update: cyclic coordinate descent (sklearn `Lasso`)**

Loop over j = 1..p, updating one coefficient while holding the others fixed:

$$
\rho_j = \frac{1}{n}\sum_{i} x_{ij}\Big(y_i - \sum_{k\ne j} x_{ik}\beta_k\Big),
\qquad
\beta_j \leftarrow \frac{S(\rho_j,\lambda)}{\frac1n\sum_i x_{ij}^2},
\qquad
S(z,\lambda) = \mathrm{sign}(z)\,\max(|z|-\lambda,\,0)
$$

- S is **soft-thresholding**: if the partial correlation |ρ_j| ≤ λ, then β_j = 0.
  After standardisation the denominator is 1.
- Repeat sweeps until the largest change in β (equivalently the duality gap) is below `tol`.

**Choosing λ (`LassoCV`):**
1. Grid of 100 values from λ_max = max_j |x_jᵀy| / n (where every β = 0) down to 10⁻³ λ_max,
   with warm starts along the path.
2. `TimeSeriesSplit(5)`: each fold trains on the past and validates on the next block.
3. Pick the λ with the lowest mean validation MSE, then refit on all training rows.

---

## 3. Quantile ARX (`models/quantile.py`)

One model per (h, τ), with τ ∈ {0.05, 0.25, 0.5, 0.75, 0.95}, using the ARX features.

**Objective: pinball (check) loss**

$$
\hat\beta_\tau = \arg\min_{\beta}\; \frac{1}{n}\sum_{i=1}^{n} \rho_\tau\big(y_i - x_i^\top\beta\big) + \alpha\|\beta\|_1,
\qquad
\rho_\tau(u) = u\,\big(\tau - \mathbf{1}\{u<0\}\big),\quad \alpha = 0
$$

- Under-prediction costs τ per unit and over-prediction costs (1 − τ).
  For τ = 0.95 the ratio is 19:1, which pushes the fit up to the 95th percentile.
- τ = 0.5 gives median (LAD) regression, which is used as the point forecast `y_hat`.

**Update: none, the problem is solved exactly as a linear program (HiGHS).**

$$
\min_{\beta,\,u^+,\,u^-}\; \tau\,\mathbf{1}^\top u^+ + (1-\tau)\,\mathbf{1}^\top u^-
\quad\text{s.t.}\quad y - X\beta = u^+ - u^-,\;\; u^+, u^- \ge 0
$$

- The optimum is a vertex: the fit passes exactly through p observations.
- **After fitting:** sort each row's 5 quantiles (rearrangement, to fix crossing), then apply sinh.
  The back-transform is exact because asinh is monotone, unlike for the mean.

---

## 4. Spike logit (`models/logistic.py`)

Outcome s_i = 1{rrp_i > 300}, p_i = σ(x_iᵀβ) = 1 / (1 + e^{−x_iᵀβ}).

### (a) Inferential: `fit_logistic_newton`, used for `driver_pvalues.csv`

**Objective: maximise the log-likelihood, no penalty**

$$
\ell(\beta) = \sum_{i=1}^{n}\Big[s_i\,x_i^\top\beta - \log\big(1 + e^{x_i^\top\beta}\big)\Big]
$$

**Update: Newton–Raphson (= IRLS)**

$$
g = X^\top(s - p), \qquad W = \mathrm{diag}\big(p_i(1-p_i)\big), \qquad
\beta^{(k+1)} = \beta^{(k)} + (X^\top W X)^{-1}X^\top(s - p)
$$

- Start at β = 0 and stop when max|Δβ| < 1e-8. Converges quadratically, usually in 6–10 iterations.
- IRLS view: each step is weighted least squares on the working response z = Xβ + W⁻¹(s − p).
- **Inference:** Var(β̂) ≈ (XᵀŴX)⁻¹ (in the export: cluster-robust by day), z = β̂ / SE,
  p = 2(1 − Φ(|z|)).

### (b) Predictive: `SpikeLogit`, used in the backtest for `p_spike`

**Objective: L2-penalised negative log-likelihood (sklearn convention)**

$$
\min_{\beta}\; \tfrac12\|\beta\|_2^2 + C\sum_{i=1}^{n} w_i\Big[-s_i\log p_i - (1-s_i)\log(1-p_i)\Big],
\qquad C = 1,\; w_i = 1
$$

**Update: L-BFGS (quasi-Newton)**

$$
\nabla = \beta - C\,X^\top\big(w\circ(s - p)\big), \qquad
\beta^{(k+1)} = \beta^{(k)} - \eta_k B_k^{-1}\nabla
$$

- B_k⁻¹ approximates the inverse Hessian from the last ~10 pairs of (Δβ, Δ∇).
  η_k comes from a line search.
- The penalty keeps β finite under separation, but it invalidates the usual p-values,
  which is why (a) is used for inference.

---

## Summary

| Model | Loss | Penalty | Solver / update | Output |
|---|---|---|---|---|
| ARX | Squared error | none | Closed form: β = (XᵀX)⁻¹Xᵀy | Mean of y |
| LEAR | Squared error / 2n | λ‖β‖₁, λ by time-series CV | Coordinate descent + soft-thresholding | Sparse mean of y |
| Quantile ARX | Pinball ρ_τ | none (α = 0) | Exact LP (HiGHS) | τ-quantiles of y |
| Logit (a) | Neg. log-likelihood | none | Newton / IRLS: β += (XᵀWX)⁻¹Xᵀ(s − p) | β̂, p-values |
| Logit (b) | Neg. log-likelihood | ½‖β‖² / C | L-BFGS | P(spike) |

Least squares targets E[y | x], so the ARX and LEAR forecasts need sinh(·) to get back to AUD/MWh,
and that back-transform is biased toward the median (Jensen's inequality).
The pinball loss targets the conditional quantile, which converts back exactly.