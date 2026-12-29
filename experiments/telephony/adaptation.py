"""Matched clean and augmented fine-tuning of the frozen MMS-300M encoder's head."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def fit_head(features: dict, targets: np.ndarray, initial: np.ndarray, *,
             augment: bool) -> np.ndarray:
    """Fit a real-minus-fake linear margin, returning 1024 weights and a bias.

    Supply *training only*, with embedding rows aligned by original utterance
    ID to the same binary targets (1 real, 0 fake). Each class gets half of
    the loss. Each ID within its class gets equal weight, split evenly between
    clean and band8 when augmented. Penalize drift from the pretrained margin
    with 0.5 * ||theta - initial||^2, including the bias. Unit regularization
    is fixed in advance to constrain adaptation and avoid tuning on test data.
    """
    if not isinstance(augment, (bool, np.bool_)):
        raise ValueError("augment must be a boolean")
    y = np.asarray(targets)
    if y.ndim != 1 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("training targets must be a vector containing both 0 and 1")
    initial = np.asarray(initial, dtype=float)
    if initial.shape != (1025,) or not np.isfinite(initial).all():
        raise ValueError("expected 1024 finite margin weights followed by a finite bias")
    views = []
    for name in (("clean", "band8") if augment else ("clean",)):
        if name not in features:
            raise ValueError(f"missing training features for {name}")
        x = np.asarray(features[name], dtype=float)
        if x.shape != (len(y), 1024) or not np.isfinite(x).all():
            raise ValueError(f"{name}: expected one finite 1024-D embedding per training ID")
        views.append(x)

    y = y.astype(int)
    weights = 0.5 / (len(views) * np.bincount(y)[y])
    sign = 1.0 - 2.0 * y

    def objective(theta):
        grad = theta - initial
        loss = 0.5 * (grad @ grad)
        for x in views:
            z = sign * (x @ theta[:-1] + theta[-1])
            loss += weights @ np.logaddexp(0.0, z)
            residual = weights * sign * expit(z)
            grad[:-1] += x.T @ residual
            grad[-1] += residual.sum()
        return loss, grad

    result = minimize(objective, initial, method="L-BFGS-B", jac=True,
                      options={"maxiter": 300, "gtol": 1e-7, "ftol": 1e-12})
    if not result.success or not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise RuntimeError(f"head optimization failed: {result.message}")
    return result.x
