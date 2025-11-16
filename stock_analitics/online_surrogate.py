"""online_surrogate.py

Online surrogate model for predicting reward(state, params) and updating online.

Features:
- Uses TensorFlow/Keras if available, otherwise falls back to sklearn's SGDRegressor.
- API: OnlineSurrogate(param_names, state_dim, backend='auto')
    - predict(state, params_pool) -> np.array of predicted rewards
    - select(state, params_pool, strategy='argmax', epsilon=0.05) -> index
    - update(state, params_vec, reward) -> trains model online
    - save(path), load(path)

The surrogate can be used in an online loop: for each decision step compute state,
select params, apply them, observe reward, call update(state, params_vec, reward).
"""
from __future__ import annotations
import json
from typing import List, Dict, Sequence, Optional
import numpy as np

try:
    import tensorflow as tf
    from tensorflow import keras
    TF_AVAILABLE = True
except Exception:
    tf = None
    TF_AVAILABLE = False

try:
    from sklearn.linear_model import SGDRegressor
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except Exception:
    SGDRegressor = None
    StandardScaler = None
    SKLEARN_AVAILABLE = False

import os
import joblib


def params_to_vector(param_dict: Dict, param_names: Sequence[str]) -> np.ndarray:
    vec = []
    for n in param_names:
        v = param_dict.get(n, 0.0)
        if isinstance(v, bool):
            vec.append(1.0 if v else 0.0)
        else:
            try:
                vec.append(float(v))
            except Exception:
                vec.append(float(abs(hash(str(v))) % 1000) / 1000.0)
    return np.asarray(vec, dtype=np.float32)


class OnlineSurrogate:
    def __init__(self, param_names: Sequence[str], state_dim: int, backend: str = 'auto', hidden: Sequence[int] = (64,32), lr: float = 1e-3, trainable: bool = True, replay: bool = True, replay_buffer_size: int = 1000, batch_size: int = 32, replay_epochs: int = 1, **kwargs):
        self.param_names = list(param_names)
        self.state_dim = int(state_dim)
        self.param_dim = len(self.param_names)
        self.input_dim = self.state_dim + self.param_dim

        if backend == 'auto':
            if TF_AVAILABLE:
                backend = 'tf'
            elif SKLEARN_AVAILABLE:
                backend = 'sklearn'
            else:
                raise RuntimeError('No backend available: install tensorflow or scikit-learn')

        self.backend = backend

        # consume legacy args (e.g., model_seed) if provided without failing
        self._legacy_kwargs = dict(kwargs)

        if self.backend == 'tf':
            self._build_tf(hidden, lr)
        else:
            self._build_sklearn()
        # Control whether the surrogate is allowed to train/update online
        self.trainable = bool(trainable)
        # Replay buffer settings for continual learning
        self.replay = bool(replay)
        self.replay_buffer_size = int(replay_buffer_size)
        self.batch_size = int(batch_size)
        self.replay_epochs = int(replay_epochs)
        self._replay_buffer = []  # list of tuples (x, y)

    def _build_tf(self, hidden, lr):
        inputs = keras.Input(shape=(self.input_dim,), name='x')
        x = inputs
        for h in hidden:
            x = keras.layers.Dense(int(h), activation='relu')(x)
        outputs = keras.layers.Dense(1, activation='linear')(x)
        self.model = keras.Model(inputs=inputs, outputs=outputs)
        self.model.compile(optimizer=keras.optimizers.Adam(lr), loss='mse')

    def _build_sklearn(self):
        # SGDRegressor supports partial_fit
        self.scaler = StandardScaler() if StandardScaler is not None else None
        self.model = SGDRegressor(max_iter=1, tol=None, learning_rate='constant', eta0=0.01)
        # we will lazily fit scaler/model on first update
        self._sk_initialized = False

    def _make_input(self, state: np.ndarray, params_vec: np.ndarray) -> np.ndarray:
        s = np.asarray(state, dtype=np.float32).reshape(-1)
        p = np.asarray(params_vec, dtype=np.float32).reshape(-1)
        if s.shape[0] != self.state_dim:
            raise ValueError(f'state dim {s.shape[0]} != expected {self.state_dim}')
        if p.shape[0] != self.param_dim:
            raise ValueError(f'param vec dim {p.shape[0]} != expected {self.param_dim}')
        return np.concatenate([s, p], axis=0).astype(np.float32)

    def predict(self, state: np.ndarray, params_pool: List[Dict]) -> np.ndarray:
        s = np.asarray(state, dtype=np.float32).reshape(self.state_dim)
        X = []
        for p in params_pool:
            vec = params_to_vector(p, self.param_names)
            X.append(self._make_input(s, vec))
        X = np.vstack(X)
        if self.backend == 'tf':
            return self.model.predict(X, verbose=0).reshape(-1)
        else:
            if not self._sk_initialized:
                # model not trained yet; return zeros
                return np.zeros((X.shape[0],), dtype=float)
            Xs = self.scaler.transform(X) if self.scaler is not None else X
            return self.model.predict(Xs)

    def select(self, state: np.ndarray, params_pool: List[Dict], strategy: str = 'argmax', epsilon: float = 0.05) -> int:
        preds = self.predict(state, params_pool)
        if strategy == 'epsilon_greedy' and np.random.rand() < float(epsilon):
            return int(np.random.randint(0, len(params_pool)))
        return int(np.argmax(preds))

    def update(self, state: np.ndarray, params_vec: np.ndarray, reward: float, epochs: int = 1):
        """Perform an online update using the provided (state, params, reward).

        Returns True if any training was performed, False otherwise. This helps
        callers (UI/tests) know whether the surrogate actually updated.
        """
        if not getattr(self, 'trainable', True):
            # Recalibration disabled by configuration
            return False

        x = self._make_input(state, params_vec).reshape(1, -1)
        y = np.asarray([reward], dtype=np.float32).reshape(-1)

        # Immediate online update
        if self.backend == 'tf':
            for _ in range(int(max(1, epochs))):
                self.model.train_on_batch(x, y.reshape(1, -1))
        else:
            # sklearn partial_fit expects 2D X and 1D y
            if not self._sk_initialized:
                if self.scaler is not None:
                    self.scaler.partial_fit(x)
                    Xs = self.scaler.transform(x)
                else:
                    Xs = x
                self.model.partial_fit(Xs, y)
                self._sk_initialized = True
            else:
                Xs = self.scaler.transform(x) if self.scaler is not None else x
                self.model.partial_fit(Xs, y)

        trained_any = False
        # Store in replay buffer for periodic replay training
        if getattr(self, 'replay', False):
            try:
                self._replay_buffer.append((x.reshape(-1).copy(), float(y[0])))
                # keep buffer size bounded
                if len(self._replay_buffer) > int(self.replay_buffer_size):
                    # drop oldest
                    self._replay_buffer.pop(0)
            except Exception:
                pass

            # If enough samples, sample a minibatch and train
            try:
                if len(self._replay_buffer) >= max(1, int(self.batch_size)):
                    import random
                    batch = random.sample(self._replay_buffer, int(self.batch_size))
                    Xb = np.vstack([b[0] for b in batch]).astype(np.float32)
                    yb = np.asarray([b[1] for b in batch], dtype=np.float32)
                    # perform replay training on minibatch
                    if self.backend == 'tf':
                        for _ in range(max(1, int(self.replay_epochs))):
                            self.model.train_on_batch(Xb, yb.reshape(-1, 1))
                        trained_any = True
                    else:
                        if not self._sk_initialized:
                            if self.scaler is not None:
                                self.scaler.partial_fit(Xb)
                                Xs_b = self.scaler.transform(Xb)
                            else:
                                Xs_b = Xb
                            self.model.partial_fit(Xs_b, yb)
                            self._sk_initialized = True
                            trained_any = True
                        else:
                            Xs_b = self.scaler.transform(Xb) if self.scaler is not None else Xb
                            for _ in range(max(1, int(self.replay_epochs))):
                                self.model.partial_fit(Xs_b, yb)
                            trained_any = True
            except Exception:
                # keep online loop robust
                pass
        # If we ran an immediate update above (online update) mark trained_any
        # Note: for TF backend we always performed train_on_batch; for sklearn we
        # mark trained when partial_fit was called. We conservatively set trained
        # to True if either path executed.
        # For the immediate online update above, set trained_any accordingly
        try:
            # immediate TF path: if backend=='tf' we did train_on_batch
            if self.backend == 'tf':
                trained_any = True
            else:
                # sklearn immediate update sets _sk_initialized or calls partial_fit
                trained_any = trained_any or getattr(self, '_sk_initialized', False)
        except Exception:
            pass

        return bool(trained_any)
    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        meta = {'param_names': self.param_names, 'state_dim': self.state_dim, 'backend': self.backend, 'trainable': getattr(self, 'trainable', True), 'replay': getattr(self, 'replay', False), 'replay_buffer_size': getattr(self, 'replay_buffer_size', 0), 'batch_size': getattr(self, 'batch_size', 0)}
        with open(path + '.meta.json', 'w', encoding='utf-8') as fh:
            json.dump(meta, fh)
        if self.backend == 'tf':
            self.model.save(path + '.keras')
        else:
            joblib.dump({'model': self.model, 'scaler': self.scaler, '_sk_initialized': getattr(self, '_sk_initialized', False)}, path + '.pkl')

    @classmethod
    def load(cls, path: str):
        with open(path + '.meta.json', 'r', encoding='utf-8') as fh:
            meta = json.load(fh)
        obj = cls(param_names=meta['param_names'], state_dim=meta['state_dim'], backend=meta.get('backend', 'auto'), trainable=meta.get('trainable', True), replay=meta.get('replay', True), replay_buffer_size=meta.get('replay_buffer_size', 1000), batch_size=meta.get('batch_size', 32))
        if obj.backend == 'tf':
            obj.model = keras.models.load_model(path + '.keras')
        else:
            data = joblib.load(path + '.pkl')
            obj.model = data.get('model')
            obj.scaler = data.get('scaler')
            obj._sk_initialized = data.get('_sk_initialized', False)
        return obj


if __name__ == '__main__':
    print('OnlineSurrogate module. Use OnlineSurrogate(param_names, state_dim) in your loop.')
