"""JAX/Flax models: MLP for regression and LR for parity testing."""

import logging
from pathlib import Path
from typing import Any, Callable, Dict, Sequence, Tuple

import chex
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pickle
from flax.training import train_state

from pm25.config import JAXConfig


class FlaxMLP(nn.Module):
    """Multi-layer perceptron in Flax."""

    hidden_sizes: Sequence[int]
    output_size: int = 1
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        """Forward pass.

        Args:
            x: Input array (batch, features).
            training: Whether in training mode.

        Returns:
            Output array (batch, output_size).
        """
        for hidden_size in self.hidden_sizes:
            x = nn.Dense(hidden_size)(x)
            x = nn.relu(x)
            x = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(x)

        x = nn.Dense(self.output_size)(x)
        return x


class FlaxLogisticRegression(nn.Module):
    """Logistic regression in Flax for parity testing."""

    n_features: int

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """Forward pass.

        Args:
            x: Input array (batch, features).

        Returns:
            Logits (batch, 2).
        """
        x = nn.Dense(2)(x)
        return x


def create_train_state(
    model: nn.Module,
    rng: jax.random.PRNGKey,
    input_shape: Tuple[int, ...],
    learning_rate: float,
) -> train_state.TrainState:
    """Create initial training state.

    Args:
        model: Flax model.
        rng: Random key.
        input_shape: Shape of input (batch, features).
        learning_rate: Learning rate.

    Returns:
        Training state.
    """
    dummy_input = jnp.ones(input_shape)
    params = model.init(rng, dummy_input)

    tx = optax.adam(learning_rate)
    return train_state.TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=tx,
    )


@jax.jit
def train_step_regression(
    state: train_state.TrainState,
    batch_X: jnp.ndarray,
    batch_y: jnp.ndarray,
) -> Tuple[train_state.TrainState, float]:
    """Single training step for regression.

    Args:
        state: Training state.
        batch_X: Input batch.
        batch_y: Target batch.

    Returns:
        Updated state and loss.
    """

    def loss_fn(params):
        preds = state.apply_fn(params, batch_X, training=True)
        loss = jnp.mean((preds.squeeze() - batch_y) ** 2)
        return loss

    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss


@jax.jit
def eval_step_regression(
    state: train_state.TrainState,
    batch_X: jnp.ndarray,
    batch_y: jnp.ndarray,
) -> float:
    """Evaluation step for regression.

    Args:
        state: Training state.
        batch_X: Input batch.
        batch_y: Target batch.

    Returns:
        Loss value.
    """
    preds = state.apply_fn(state.params, batch_X, training=False)
    loss = jnp.mean((preds.squeeze() - batch_y) ** 2)
    return loss


def train_jax_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    cfg: JAXConfig,
) -> Tuple[train_state.TrainState, Dict[str, list]]:
    """Train JAX MLP for regression.

    Args:
        X_train: Training features.
        y_train: Training targets.
        X_valid: Validation features.
        y_valid: Validation targets.
        cfg: JAX configuration.

    Returns:
        Tuple of (trained_state, history).
    """
    logging.info("Training JAX/Flax MLP...")

    # Convert to JAX arrays
    X_train_jax = jnp.array(X_train)
    y_train_jax = jnp.array(y_train)
    X_valid_jax = jnp.array(X_valid)
    y_valid_jax = jnp.array(y_valid)

    # Create model
    model = FlaxMLP(hidden_sizes=cfg.hidden, output_size=1, dropout_rate=0.1)

    # Initialize
    rng = jax.random.PRNGKey(cfg.seed)
    state = create_train_state(
        model, rng, (1, X_train.shape[1]), cfg.lr
    )

    # Training loop
    history = {"train_loss": [], "valid_loss": []}
    batch_size = 256

    n_train = len(X_train)

    for epoch in range(cfg.epochs):
        # Shuffle training data
        rng, shuffle_rng = jax.random.split(rng)
        perm = jax.random.permutation(shuffle_rng, n_train)

        # Mini-batch training
        epoch_losses = []
        for i in range(0, n_train, batch_size):
            batch_idx = perm[i : i + batch_size]
            batch_X = X_train_jax[batch_idx]
            batch_y = y_train_jax[batch_idx]

            state, loss = train_step_regression(state, batch_X, batch_y)
            epoch_losses.append(float(loss))

        train_loss = np.mean(epoch_losses)

        # Validation
        valid_loss = float(eval_step_regression(state, X_valid_jax, y_valid_jax))

        history["train_loss"].append(train_loss)
        history["valid_loss"].append(valid_loss)

        if (epoch + 1) % 5 == 0:
            logging.info(
                f"Epoch {epoch+1}/{cfg.epochs}: "
                f"train_loss={train_loss:.4f}, valid_loss={valid_loss:.4f}"
            )

    logging.info("JAX MLP training complete!")
    return state, history


def predict_jax(
    state: train_state.TrainState,
    X: np.ndarray
) -> np.ndarray:
    """Predict with JAX model.

    Args:
        state: Trained state.
        X: Input features.

    Returns:
        Predictions.
    """
    X_jax = jnp.array(X)
    preds = state.apply_fn(state.params, X_jax, training=False)
    return np.array(preds).squeeze()


@jax.jit
def train_step_classification(
    state: train_state.TrainState,
    batch_X: jnp.ndarray,
    batch_y: jnp.ndarray,
) -> Tuple[train_state.TrainState, float]:
    """Single training step for classification.

    Args:
        state: Training state.
        batch_X: Input batch.
        batch_y: Target batch (integer labels).

    Returns:
        Updated state and loss.
    """

    def loss_fn(params):
        logits = state.apply_fn(params, batch_X)
        loss = optax.softmax_cross_entropy_with_integer_labels(
            logits, batch_y
        ).mean()
        return loss

    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss


def train_jax_logistic_regression(
    X_train: np.ndarray,
    z_train: np.ndarray,
    X_valid: np.ndarray,
    z_valid: np.ndarray,
    cfg: JAXConfig,
) -> Tuple[train_state.TrainState, Dict[str, list]]:
    """Train JAX Logistic Regression for parity testing with sklearn.

    Args:
        X_train: Training features.
        z_train: Training binary labels.
        X_valid: Validation features.
        z_valid: Validation labels.
        cfg: JAX configuration.

    Returns:
        Tuple of (trained_state, history).
    """
    logging.info("Training JAX Logistic Regression...")

    # Convert to JAX arrays
    X_train_jax = jnp.array(X_train)
    z_train_jax = jnp.array(z_train, dtype=jnp.int32)
    X_valid_jax = jnp.array(X_valid)
    z_valid_jax = jnp.array(z_valid, dtype=jnp.int32)

    # Create model
    model = FlaxLogisticRegression(n_features=X_train.shape[1])

    # Initialize
    rng = jax.random.PRNGKey(cfg.seed)
    state = create_train_state(
        model, rng, (1, X_train.shape[1]), cfg.lr
    )

    # Training loop
    history = {"train_loss": [], "valid_loss": []}
    batch_size = 256

    n_train = len(X_train)

    for epoch in range(cfg.epochs):
        # Shuffle
        rng, shuffle_rng = jax.random.split(rng)
        perm = jax.random.permutation(shuffle_rng, n_train)

        # Mini-batch training
        epoch_losses = []
        for i in range(0, n_train, batch_size):
            batch_idx = perm[i : i + batch_size]
            batch_X = X_train_jax[batch_idx]
            batch_z = z_train_jax[batch_idx]

            state, loss = train_step_classification(state, batch_X, batch_z)
            epoch_losses.append(float(loss))

        train_loss = np.mean(epoch_losses)
        history["train_loss"].append(train_loss)

        if (epoch + 1) % 5 == 0:
            logging.info(f"Epoch {epoch+1}/{cfg.epochs}: train_loss={train_loss:.4f}")

    logging.info("JAX LR training complete!")
    return state, history


def save_jax_model(state: train_state.TrainState, path: Path) -> None:
    """Save JAX model parameters.

    Args:
        state: Training state.
        path: Output path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(state.params, f)
    logging.info(f"Saved JAX model to {path}")


def load_jax_model(
    model: nn.Module,
    path: Path,
    input_shape: Tuple[int, ...],
    learning_rate: float = 1e-3,
) -> train_state.TrainState:
    """Load JAX model parameters.

    Args:
        model: Flax model architecture.
        path: Model checkpoint path.
        input_shape: Input shape for initialization.
        learning_rate: Learning rate.

    Returns:
        Training state with loaded parameters.
    """
    with open(path, "rb") as f:
        params = pickle.load(f)

    # Create state with loaded params
    tx = optax.adam(learning_rate)
    state = train_state.TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=tx,
    )

    logging.info(f"Loaded JAX model from {path}")
    return state

