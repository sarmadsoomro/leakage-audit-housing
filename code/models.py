"""ANN architectures and multi-seed training routines (TensorFlow/Keras).

Convergence rule used throughout: a seed counts as converged when its best
validation loss is below the dataset's threshold ``vl_limit`` (set in
``data.py``). Reads nothing; writes nothing (training logs go to stdout).
"""

import numpy as np
import tensorflow as tf
import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.initializers import HeNormal
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from .config import SEED, SEEDS


def ann_standard(dim):
    """Build the ANN used for Melbourne and King County (MAE loss).

    Dense 256-128-64-16-1 with batch normalisation and dropout, He-normal
    initialisation, Adam (learning rate 1e-3).

    Parameters
    ----------
    dim : int
        Number of input features.

    Returns
    -------
    keras.Model
        Compiled model.
    """
    m = Sequential([
        Dense(256, input_shape=(dim,),
              kernel_initializer=HeNormal()),
        BatchNormalization(),
        tf.keras.layers.Activation("relu"),
        Dropout(0.2),
        Dense(128, kernel_initializer=HeNormal()),
        BatchNormalization(),
        tf.keras.layers.Activation("relu"),
        Dropout(0.2),
        Dense(64, activation="relu",
              kernel_initializer=HeNormal()),
        Dense(16, activation="relu"),
        Dense(1)
    ])
    m.compile(optimizer=Adam(1e-3),
              loss="mean_absolute_error",
              metrics=["mean_absolute_error"])
    return m


def ann_small(dim):
    """Build the smaller ANN used for Ames (MSE loss).

    Dense 64-32-16-1 with batch normalisation and dropout, Adam (1e-3).

    Parameters
    ----------
    dim : int
        Number of input features.

    Returns
    -------
    keras.Model
        Compiled model.
    """
    m = Sequential([
        Dense(64, input_shape=(dim,),
              kernel_initializer=HeNormal()),
        BatchNormalization(),
        tf.keras.layers.Activation("relu"),
        Dropout(0.2),
        Dense(32, activation="relu",
              kernel_initializer=HeNormal()),
        Dropout(0.1),
        Dense(16, activation="relu"),
        Dense(1)
    ])
    m.compile(optimizer=Adam(1e-3),
              loss="mse", metrics=["mae"])
    return m


def ann_cv_fold(Xf, yf, Xv, yv, build_fn, vl_lim, seeds=(200, 333, 1)):
    """Held-out R^2 of a 3-seed ANN on one cross-validation fold.

    Early stopping (patience 15, at most 150 epochs) and the convergence
    filter use a 10% validation split carved from the training fold, never
    the held-out fold being scored.

    Parameters
    ----------
    Xf, yf : array_like
        Training features and targets of the fold.
    Xv, yv : array_like
        Held-out features and targets of the fold.
    build_fn : callable
        ``build_fn(dim)`` returning a compiled Keras model.
    vl_lim : float
        Convergence threshold on the best validation loss.
    seeds : tuple of int, optional
        Training seeds (default (200, 333, 1)).

    Returns
    -------
    float
        Mean held-out R^2 over the converged seeds; the last seed's R^2 if
        none converge.
    """
    Xa, Xs, ya, ys = train_test_split(Xf, yf, test_size=0.10, random_state=SEED)
    r2s = []
    for fs in seeds:
        keras.utils.set_random_seed(fs)
        m = build_fn(Xf.shape[1])
        h = m.fit(Xa, ya, validation_data=(Xs, ys), epochs=150, batch_size=32,
                  callbacks=[EarlyStopping(monitor="val_loss", patience=15,
                                           restore_best_weights=True)],
                  verbose=0)
        r2 = r2_score(yv, m.predict(Xv, verbose=0).flatten())
        if min(h.history["val_loss"]) < vl_lim:
            r2s.append(r2)
    return float(np.mean(r2s)) if r2s else r2


def train_ann(Xtr, ytr, Xva, yva, Xte, yte,
              build_fn, name, vl_limit,
              epochs=400, bs=32, patience=25):
    """Train the ANN with the 15 seeds in ``config.SEEDS`` and keep converged seeds.

    Early stopping restores the best weights; the learning rate halves on a
    validation-loss plateau.

    Parameters
    ----------
    Xtr, ytr, Xva, yva, Xte, yte : array_like
        Training, validation and test features and targets.
    build_fn : callable
        ``build_fn(dim)`` returning a compiled Keras model.
    name : str
        Label for the log.
    vl_limit : float
        Convergence threshold on the best validation loss.
    epochs, bs, patience : int, optional
        Maximum epochs, batch size and early-stopping patience.

    Returns
    -------
    r2_ensemble : float
        Test R^2 of the mean prediction of converged seeds (0.0 if none).
    r2_mean, r2_std : float
        Mean and population SD of the converged seeds' test R^2.
    ensemble_pred : numpy.ndarray
        Mean test prediction of converged seeds (zeros if none).
    n_good : int
        Number of converged seeds.
    """
    good_r2s   = []
    good_preds = []
    print("  ANN {} | 15 seeds | threshold:{}".format(
        name, vl_limit))
    for seed in SEEDS:
        keras.utils.set_random_seed(seed)
        m = build_fn(Xtr.shape[1])
        h = m.fit(
            Xtr, ytr,
            validation_data=(Xva, yva),
            epochs=epochs, batch_size=bs,
            callbacks=[
                EarlyStopping(
                    monitor="val_loss",
                    patience=patience,
                    restore_best_weights=True,
                    verbose=0),
                ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=max(8, patience//3),
                    min_lr=1e-7, verbose=0)
            ], verbose=0)
        vl   = min(h.history["val_loss"])
        pred = m.predict(Xte, verbose=0).flatten()
        r2   = r2_score(yte, pred)
        tag  = "KEEP" if vl < vl_limit else "SKIP"
        print("  {:>5}  R2:{:>7}  vl:{:>7}  {}".format(
            seed, round(r2,4), round(vl,4), tag))
        if vl < vl_limit:
            good_r2s.append(r2)
            good_preds.append(pred)
    n_good = len(good_r2s)
    if n_good >= 3:
        ens  = np.mean(good_preds, axis=0)
        r2e  = round(r2_score(yte, ens), 4)
        mu   = round(float(np.mean(good_r2s)), 4)
        sig  = round(float(np.std(good_r2s)),  4)
    elif n_good > 0:
        ens  = np.mean(good_preds, axis=0)
        r2e  = round(r2_score(yte, ens), 4)
        mu   = round(float(np.mean(good_r2s)), 4)
        sig  = round(float(np.std(good_r2s)),  4)
        print("  WARNING: only {} seeds converged".format(
            n_good))
    else:
        print("  FAILED: no seeds converged")
        ens = np.zeros_like(yte)
        r2e = 0.0; mu = 0.0; sig = 0.0
    print("  Good:{}/15  Mean:{} Std:{} Ens:{}".format(
        n_good, mu, sig, r2e))
    return r2e, mu, sig, ens, n_good


def train_ann_with_stability(Xtr, ytr, Xva, yva, Xte, yte,
                              build_fn, name, vl_limit,
                              epochs=400, bs=32, patience=25,
                              condition="leakage-free"):
    """As ``train_ann``, also returning per-seed diagnostics and predictions.

    The per-seed predictions let callers recompute the converged-seed ensemble
    at other thresholds without retraining.

    Parameters
    ----------
    Xtr, ytr, Xva, yva, Xte, yte, build_fn, name, vl_limit, epochs, bs, patience
        As ``train_ann``.
    condition : str, optional
        Label stored in each seed row (default ``"leakage-free"``).

    Returns
    -------
    r2_ensemble, r2_mean, r2_std, ensemble_pred, n_good
        As ``train_ann``.
    seed_rows : list of dict
        One row per seed: ``dataset``, ``seed``, ``best_val_loss``,
        ``test_r2``, ``converged``, ``condition``.
    preds_by_seed : dict
        Test predictions keyed by seed.
    """
    good_r2s = []
    good_preds = []
    seed_rows = []
    preds_by_seed = {}
    print("  ANN {} | 15 seeds | threshold:{}".format(
        name, vl_limit))
    for seed in SEEDS:
        keras.utils.set_random_seed(seed)
        m = build_fn(Xtr.shape[1])
        h = m.fit(
            Xtr, ytr,
            validation_data=(Xva, yva),
            epochs=epochs, batch_size=bs,
            callbacks=[
                EarlyStopping(
                    monitor="val_loss",
                    patience=patience,
                    restore_best_weights=True,
                    verbose=0),
                ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=max(8, patience//3),
                    min_lr=1e-7, verbose=0)
            ], verbose=0)
        vl = min(h.history["val_loss"])
        pred = m.predict(Xte, verbose=0).flatten()
        r2 = r2_score(yte, pred)
        converged = vl < vl_limit
        seed_rows.append({
            "dataset": name,
            "seed": seed,
            "best_val_loss": float(vl),
            "test_r2": float(r2),
            "converged": bool(converged),
            "condition": condition,
        })
        preds_by_seed[seed] = pred
        tag = "KEEP" if converged else "SKIP"
        print("  {:>5}  R2:{:>7}  vl:{:>7}  {}".format(
            seed, round(r2, 4), round(vl, 4), tag))
        if converged:
            good_r2s.append(r2)
            good_preds.append(pred)
    n_good = len(good_r2s)
    if n_good > 0:
        ens = np.mean(good_preds, axis=0)
        r2e = round(r2_score(yte, ens), 4)
        mu = round(float(np.mean(good_r2s)), 4)
        sig = round(float(np.std(good_r2s)), 4)
        if n_good < 3:
            print("  WARNING: only {} seeds converged".format(n_good))
    else:
        print("  FAILED: no seeds converged")
        ens = np.zeros_like(yte)
        r2e = 0.0
        mu = 0.0
        sig = 0.0
    print("  Good:{}/15  Mean:{} Std:{} Ens:{}".format(
        n_good, mu, sig, r2e))
    return r2e, mu, sig, ens, n_good, seed_rows, preds_by_seed


def train_ann_all_seeds(Xtr, ytr, Xva, yva,
                         Xte, yte, build_fn,
                         name, vl_limit,
                         epochs=400, bs=32,
                         patience=25):
    """Train the ANN with all 15 seeds and summarise all seeds and converged seeds.

    Parameters
    ----------
    Xtr, ytr, Xva, yva, Xte, yte, build_fn, name, vl_limit, epochs, bs, patience
        As ``train_ann``.

    Returns
    -------
    dict
        ``mean_all``, ``median_all``, ``std_all``, ``ens_all`` over all seeds;
        ``mean_conv``, ``median_conv``, ``std_conv``, ``ens_conv`` over
        converged seeds; ``n_conv``, ``conv_rate`` (percent), and the
        per-seed lists ``all_r2s`` and ``all_vl``.
    """
    all_r2s      = []
    all_vl       = []
    converged_r2 = []
    preds_all    = []
    preds_conv   = []

    print("  ANN {} | ALL 15 seeds".format(name))

    for seed in SEEDS:
        keras.utils.set_random_seed(seed)
        m = build_fn(Xtr.shape[1])
        h = m.fit(
            Xtr, ytr,
            validation_data=(Xva, yva),
            epochs=epochs, batch_size=bs,
            callbacks=[
                EarlyStopping(
                    monitor="val_loss",
                    patience=patience,
                    restore_best_weights=True,
                    verbose=0),
                ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=max(8,patience//3),
                    min_lr=1e-7, verbose=0)
            ], verbose=0)

        vl   = min(h.history["val_loss"])
        pred = m.predict(Xte, verbose=0).flatten()
        r2   = r2_score(yte, pred)

        all_r2s.append(r2)
        all_vl.append(vl)
        preds_all.append(pred)

        if vl < vl_limit:
            converged_r2.append(r2)
            preds_conv.append(pred)

        tag = "CONV" if vl < vl_limit else "fail"
        print("  {:>5}  R2:{:>7}  "
              "vl:{:>7}  {}".format(
            seed, round(r2,4),
            round(vl,4), tag))

    # ALL seeds statistics
    mean_all   = round(float(np.mean(all_r2s)),4)
    median_all = round(float(np.median(all_r2s)),4)
    std_all    = round(float(np.std(all_r2s)),4)
    ens_all    = np.mean(preds_all, axis=0)
    r2_ens_all = round(r2_score(yte, ens_all),4)

    # Converged seeds statistics
    n_conv = len(converged_r2)
    if n_conv > 0:
        mean_conv   = round(float(
            np.mean(converged_r2)),4)
        median_conv = round(float(
            np.median(converged_r2)),4)
        std_conv    = round(float(
            np.std(converged_r2)),4)
        ens_conv    = np.mean(preds_conv, axis=0)
        r2_ens_conv = round(
            r2_score(yte, ens_conv),4)
    else:
        mean_conv = median_conv = std_conv = 0.0
        r2_ens_conv = 0.0

    conv_rate = round(n_conv/len(SEEDS)*100, 1)

    print("\n  ALL 15 SEEDS:")
    print("  Mean:   {} Median: {} "
          "Std: {}".format(
        mean_all, median_all, std_all))
    print("  Ensemble (all):", r2_ens_all)
    print("\n  CONVERGED ({}/15 = {}%):".format(
        n_conv, conv_rate))
    print("  Mean:   {} Median: {} "
          "Std: {}".format(
        mean_conv, median_conv, std_conv))
    print("  Ensemble (converged):", r2_ens_conv)

    return {
        "mean_all":    mean_all,
        "median_all":  median_all,
        "std_all":     std_all,
        "ens_all":     r2_ens_all,
        "mean_conv":   mean_conv,
        "median_conv": median_conv,
        "std_conv":    std_conv,
        "ens_conv":    r2_ens_conv,
        "n_conv":      n_conv,
        "conv_rate":   conv_rate,
        "all_r2s":     all_r2s,
        "all_vl":      all_vl,
    }
