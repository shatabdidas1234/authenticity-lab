"""Authenticity Lab: local end-to-end training, evaluation, and export script.

Mirrors and extends Authenticity_Lab_Training.ipynb for local execution:
  Stage A: Small CNN from scratch (baseline)
  Stage B: EfficientNetB0 (ImageNet) frozen + fine-tuned real-vs-fake classifier
  Stage C: MobileNetV2-encoder Autoencoder trained on real faces only
  Stage D: DCGAN trained on 64x64 real faces to supply unseen GAN fakes
  Stage E: Logistic-regression fusion (CNN logit + AE errors), unseen-generator
           evaluation ([unseen DCGAN], [CIFAKE]), GAN-augmented training check,
           robustness evaluation, Grad-CAM / AE visualisations, and export to models/
"""

import argparse
import glob
import json
import os
import random
import time
import zipfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FACES = os.path.join(BASE_DIR, "data", "faces")
DATA_CIFAKE = os.path.join(BASE_DIR, "data", "cifake")
WORK = os.path.join(BASE_DIR, "models")
PLOTS = os.path.join(WORK, "plots")
SAMPLES = os.path.join(BASE_DIR, "samples")
os.makedirs(WORK, exist_ok=True)
os.makedirs(PLOTS, exist_ok=True)
os.makedirs(SAMPLES, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

IMG = 128
N_TRAIN = 10000
N_VAL = 2000
N_TEST = 2000
BATCH = 64
EPOCHS_GAN = 40
GZ = 100
RESULTS = {}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_split_root(base):
    for dirpath, dirnames, _ in os.walk(base):
        if {"train", "valid", "test"}.issubset(set(dirnames)):
            return dirpath
    raise FileNotFoundError(f"train/valid/test folders not found under {base}")


def find_cifake_root(base):
    for dirpath, dirnames, _ in os.walk(base):
        if {"train", "test"}.issubset(set(dirnames)):
            return dirpath
    raise FileNotFoundError(f"train/test folders not found under {base}")


def list_images(root, split, cls):
    exts = (".jpg", ".jpeg", ".png")
    folder = os.path.join(root, split, cls)
    return sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(exts)
    )


def sample_paths(paths, n):
    rng = random.Random(SEED)
    p = paths[:]
    rng.shuffle(p)
    return p[:n]


def load_images(paths):
    def _load(p):
        img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        img = tf.image.resize(img, (IMG, IMG), method="bilinear", antialias=True)
        return tf.cast(tf.round(img), tf.uint8)

    ds = (
        tf.data.Dataset.from_tensor_slices(paths)
        .map(_load, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(256)
    )
    return np.concatenate([b.numpy() for b in ds], axis=0)


def build_split(root, split, n):
    real = sample_paths(list_images(root, split, "real"), n)
    fake = sample_paths(list_images(root, split, "fake"), n)
    X = np.concatenate([load_images(real), load_images(fake)])
    y = np.concatenate([np.zeros(len(real)), np.ones(len(fake))]).astype("float32")
    perm = np.random.default_rng(SEED).permutation(len(X))
    return X[perm], y[perm]


def make_ds(X, y, shuffle=False, augment=False):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(len(X), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH)

    def prep(x, y):
        x = tf.cast(x, tf.float32)
        if augment:
            x = tf.image.random_flip_left_right(x)
        return x, y

    return ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def predict_batches(fn, X, bs=256):
    out = [np.asarray(fn(X[i : i + bs].astype("float32"))) for i in range(0, len(X), bs)]
    return np.concatenate(out)


def compute_metrics(y, score, thr=0.0, name=None):
    pred = (score > thr).astype(int)
    m = dict(
        acc=float(accuracy_score(y, pred)),
        precision=float(precision_score(y, pred, zero_division=0)),
        recall=float(recall_score(y, pred)),
        f1=float(f1_score(y, pred)),
        auc=float(roc_auc_score(y, score)),
    )
    if name:
        RESULTS[name] = m
    return m


def save_history_plot(hists, title, filename):
    h = {}
    for x in hists:
        for k, v in x.history.items():
            h.setdefault(k, []).extend(v)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(h["loss"], label="train")
    ax[0].plot(h["val_loss"], label="val")
    ax[0].set_title(f"{title} loss")
    ax[0].legend()
    if "acc" in h:
        ax[1].plot(h["acc"], label="train")
        ax[1].plot(h["val_acc"], label="val")
        ax[1].set_title(f"{title} accuracy")
        ax[1].legend()
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS, filename), dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Resume from saved clf.keras and ae.keras")
    args = parser.parse_args()

    log(f"TensorFlow {tf.__version__} | GPUs: {tf.config.list_physical_devices('GPU')} | resume={args.resume}")

    # ------------------------------------------------------------------ Data
    t0 = time.time()
    faces_root = find_split_root(DATA_FACES)
    log(f"Faces dataset root: {faces_root}")
    Xtr, ytr = build_split(faces_root, "train", N_TRAIN)
    Xva, yva = build_split(faces_root, "valid", N_VAL)
    Xte, yte = build_split(faces_root, "test", N_TEST)
    log(f"Loaded splits: Xtr={Xtr.shape}, Xva={Xva.shape}, Xte={Xte.shape} in {time.time()-t0:.1f}s")

    # Save a few test images to samples/ for interactive UI testing
    for idx_i, label_name in [(0, "sample_real_face_1"), (1, "sample_real_face_2")]:
        real_idx = np.where(yte == 0)[0][idx_i]
        Image.fromarray(Xte[real_idx]).save(os.path.join(SAMPLES, f"{label_name}.png"))
    for idx_i, label_name in [(0, "sample_fake_stylegan_1"), (1, "sample_fake_stylegan_2")]:
        fake_idx = np.where(yte == 1)[0][idx_i]
        Image.fromarray(Xte[fake_idx]).save(os.path.join(SAMPLES, f"{label_name}.png"))

    train_ds = make_ds(Xtr, ytr, shuffle=True, augment=True)
    val_ds = make_ds(Xva, yva)
    BIN_ACC = lambda: tf.keras.metrics.BinaryAccuracy(threshold=0.0, name="acc")
    BCE_LOGITS = tf.keras.losses.BinaryCrossentropy(from_logits=True)

    clf_path = os.path.join(WORK, "clf.keras")
    ae_path = os.path.join(WORK, "ae.keras")
    stage_ab_path = os.path.join(WORK, "stage_ab_results.json")

    if args.resume and os.path.exists(clf_path) and os.path.exists(ae_path):
        log("=== Resuming from saved clf.keras and ae.keras ===")
        if os.path.exists(stage_ab_path):
            with open(stage_ab_path, "r", encoding="utf-8") as f:
                RESULTS.update(json.load(f))
        clf = tf.keras.models.load_model(clf_path, compile=False)
        base = next(l for l in clf.layers if isinstance(l, tf.keras.Model) and "efficientnet" in l.name.lower())
        head = clf.get_layer("head")
        s = predict_batches(lambda b: clf(b, training=False)[:, 0], Xte)
        log(f"Loaded EfficientNetB0 (fine-tuned): {compute_metrics(yte, s, name='EfficientNetB0 (fine-tuned)')}")
        ae = tf.keras.models.load_model(ae_path, compile=False)
    else:
        # ---------------------------------------------------------- Stage A: Small CNN
        log("=== Stage A: Small CNN from scratch ===")
        scratch = tf.keras.Sequential(
            [
                tf.keras.layers.Input((IMG, IMG, 3)),
                tf.keras.layers.Rescaling(1 / 255.0),
                tf.keras.layers.Conv2D(32, 5, padding="same", activation="relu"),
                tf.keras.layers.MaxPool2D(2),
                tf.keras.layers.Conv2D(64, 5, padding="same", activation="relu"),
                tf.keras.layers.MaxPool2D(2),
                tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
                tf.keras.layers.MaxPool2D(2),
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(
                    256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4)
                ),
                tf.keras.layers.Dropout(0.5),
                tf.keras.layers.Dense(1),
            ],
            name="small_cnn",
        )
        scratch.compile(tf.keras.optimizers.Adam(1e-3), BCE_LOGITS, metrics=[BIN_ACC()])
        h_scratch = scratch.fit(
            train_ds,
            validation_data=val_ds,
            epochs=8,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
            verbose=2,
        )
        save_history_plot([h_scratch], "Small CNN", "small_cnn_history.png")
        s = predict_batches(lambda b: scratch(b, training=False)[:, 0], Xte)
        log(f"Small CNN (scratch): {compute_metrics(yte, s, name='Small CNN (scratch)')}")

        # ----------------------------------------------------- Stage B: EfficientNetB0
        log("=== Stage B: EfficientNetB0 (frozen base + fine-tuned) ===")
        base = tf.keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", input_shape=(IMG, IMG, 3)
        )
        base.trainable = False
        head = tf.keras.Sequential(
            [
                tf.keras.layers.GlobalAveragePooling2D(),
                tf.keras.layers.Dropout(0.3),
                tf.keras.layers.Dense(1, kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
            ],
            name="head",
        )
        inp = tf.keras.Input((IMG, IMG, 3))
        out = head(base(inp, training=False))
        clf = tf.keras.Model(inp, out, name="clf")

        clf.compile(tf.keras.optimizers.Adam(1e-3), BCE_LOGITS, metrics=[BIN_ACC()])
        h1 = clf.fit(train_ds, validation_data=val_ds, epochs=5, verbose=2)
        s = predict_batches(lambda b: clf(b, training=False)[:, 0], Xte)
        log(f"EfficientNetB0 (frozen base): {compute_metrics(yte, s, name='EfficientNetB0 (frozen base)')}")

        with open(stage_ab_path, "w", encoding="utf-8") as f:
            json.dump(RESULTS, f, indent=2)

        base.trainable = True
        for l in base.layers[:-30]:
            l.trainable = False
        for l in base.layers:
            if isinstance(l, tf.keras.layers.BatchNormalization):
                l.trainable = False

        clf.compile(tf.keras.optimizers.Adam(1e-5), BCE_LOGITS, metrics=[BIN_ACC()])
        h2 = clf.fit(
            train_ds,
            validation_data=val_ds,
            epochs=8,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
                tf.keras.callbacks.ModelCheckpoint(
                    os.path.join(WORK, "clf_best.keras"), save_best_only=True
                ),
            ],
            verbose=2,
        )
        save_history_plot([h1, h2], "EfficientNetB0", "efficientnet_history.png")
        s = predict_batches(lambda b: clf(b, training=False)[:, 0], Xte)
        log(f"EfficientNetB0 (fine-tuned): {compute_metrics(yte, s, name='EfficientNetB0 (fine-tuned)')}")
        log(f"Confusion matrix:\n{confusion_matrix(yte, (s > 0).astype(int))}")
        clf.save(clf_path)

        # ------------------------------------------------------- Stage C: Autoencoder
        log("=== Stage C: MobileNetV2 Autoencoder (real faces only) ===")
        mnet = tf.keras.applications.MobileNetV2(
            input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet"
        )
        enc = tf.keras.Model(
            mnet.input, mnet.get_layer("block_13_expand_relu").output, name="encoder"
        )
        ae_inp = tf.keras.Input((IMG, IMG, 3))
        x = tf.keras.layers.Rescaling(2 / 255.0, offset=-1.0)(ae_inp)
        x = enc(x)
        z = tf.keras.layers.Conv2D(32, 1, activation="relu", name="bottleneck")(x)
        y = z
        for f in (128, 64, 32, 16):
            y = tf.keras.layers.Conv2DTranspose(
                f, 3, strides=2, padding="same", activation="relu"
            )(y)
        recon = tf.keras.layers.Conv2D(3, 3, padding="same", activation="sigmoid")(y)
        ae = tf.keras.Model(ae_inp, recon, name="ae")

        def make_ae_ds(X, shuffle=False):
            ds = tf.data.Dataset.from_tensor_slices(X)
            if shuffle:
                ds = ds.shuffle(len(X), seed=SEED, reshuffle_each_iteration=True)
            ds = ds.batch(BATCH).map(
                lambda img_b: (tf.cast(img_b, tf.float32), tf.cast(img_b, tf.float32) / 255.0),
                num_parallel_calls=tf.data.AUTOTUNE,
            )
            return ds.prefetch(tf.data.AUTOTUNE)

        ae_train = make_ae_ds(Xtr[ytr == 0], shuffle=True)
        ae_val = make_ae_ds(Xva[yva == 0])

        enc.trainable = False
        ae.compile(tf.keras.optimizers.Adam(1e-3), "mae")
        ha1 = ae.fit(
            ae_train,
            validation_data=ae_val,
            epochs=10,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
            verbose=2,
        )

        enc.trainable = True
        for l in enc.layers[:-40]:
            l.trainable = False
        for l in enc.layers:
            if isinstance(l, tf.keras.layers.BatchNormalization):
                l.trainable = False

        ae.compile(tf.keras.optimizers.Adam(3e-5), "mae")
        ha2 = ae.fit(
            ae_train,
            validation_data=ae_val,
            epochs=8,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
            verbose=2,
        )
        save_history_plot([ha1, ha2], "Autoencoder", "autoencoder_history.png")
        ae.save(ae_path)

    def ae_features(X, bs=256):
        feats = []
        for i in range(0, len(X), bs):
            xb = X[i : i + bs].astype("float32")
            err = np.abs(xb / 255.0 - ae(xb, training=False).numpy()).mean(-1)
            flat = err.reshape(len(err), -1)
            feats.append(np.stack([flat.mean(1), np.percentile(flat, 95, axis=1)], axis=1))
        return np.concatenate(feats)

    f_te = ae_features(Xte)
    log(
        f"AE mean recon error -> real: {f_te[yte == 0, 0].mean():.4f}, "
        f"fake: {f_te[yte == 1, 0].mean():.4f}, "
        f"AUC(mean_err): {roc_auc_score(yte, f_te[:, 0]):.3f}"
    )

    # ------------------------------------------------------------ Stage D: DCGAN
    log("=== Stage D: DCGAN on 64x64 real faces ===")
    real64 = tf.image.resize(Xtr[ytr == 0].astype("float32"), (64, 64), antialias=True).numpy()
    real64 = (real64 / 127.5 - 1.0).astype("float32")

    L = tf.keras.layers
    G = tf.keras.Sequential(
        [
            L.Input((GZ,)),
            L.Dense(4 * 4 * 512, use_bias=False),
            L.BatchNormalization(),
            L.LeakyReLU(0.2),
            L.Reshape((4, 4, 512)),
            L.Conv2DTranspose(256, 4, strides=2, padding="same", use_bias=False),
            L.BatchNormalization(),
            L.LeakyReLU(0.2),
            L.Conv2DTranspose(128, 4, strides=2, padding="same", use_bias=False),
            L.BatchNormalization(),
            L.LeakyReLU(0.2),
            L.Conv2DTranspose(64, 4, strides=2, padding="same", use_bias=False),
            L.BatchNormalization(),
            L.LeakyReLU(0.2),
            L.Conv2DTranspose(3, 4, strides=2, padding="same", activation="tanh"),
        ],
        name="generator",
    )
    D = tf.keras.Sequential(
        [
            L.Input((64, 64, 3)),
            L.Conv2D(64, 4, strides=2, padding="same"),
            L.LeakyReLU(0.2),
            L.Dropout(0.3),
            L.Conv2D(128, 4, strides=2, padding="same"),
            L.BatchNormalization(),
            L.LeakyReLU(0.2),
            L.Dropout(0.3),
            L.Conv2D(256, 4, strides=2, padding="same"),
            L.BatchNormalization(),
            L.LeakyReLU(0.2),
            L.Conv2D(512, 4, strides=2, padding="same"),
            L.BatchNormalization(),
            L.LeakyReLU(0.2),
            L.Flatten(),
            L.Dropout(0.3),
            L.Dense(1),
        ],
        name="discriminator",
    )

    g_opt = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
    d_opt = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)

    @tf.function
    def train_step(real):
        z = tf.random.normal([tf.shape(real)[0], GZ])
        with tf.GradientTape() as gt, tf.GradientTape() as dt:
            fake = G(z, training=True)
            d_real = D(real, training=True)
            d_fake = D(fake, training=True)
            d_loss = BCE_LOGITS(tf.ones_like(d_real) * 0.9, d_real) + BCE_LOGITS(
                tf.zeros_like(d_fake), d_fake
            )
            g_loss = BCE_LOGITS(tf.ones_like(d_fake), d_fake)
        d_opt.apply_gradients(zip(dt.gradient(d_loss, D.trainable_variables), D.trainable_variables))
        g_opt.apply_gradients(zip(gt.gradient(g_loss, G.trainable_variables), G.trainable_variables))
        return d_loss, g_loss

    ds_gan = (
        tf.data.Dataset.from_tensor_slices(real64)
        .shuffle(10000, seed=SEED)
        .batch(BATCH, drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE)
    )
    fixed_z = tf.random.normal([16, GZ], seed=SEED)
    gan_hist = {"d": [], "g": []}

    def show_grid(epoch):
        imgs = (G(fixed_z, training=False).numpy() + 1) / 2
        fig, ax = plt.subplots(2, 8, figsize=(12, 3.4))
        for a, im in zip(ax.ravel(), imgs):
            a.imshow(np.clip(im, 0, 1))
            a.axis("off")
        fig.suptitle(f"DCGAN samples after epoch {epoch}")
        fig.savefig(os.path.join(PLOTS, f"gan_epoch_{epoch:03d}.png"), dpi=100)
        plt.close(fig)

    for epoch in range(1, EPOCHS_GAN + 1):
        dl, gl = [], []
        for batch in ds_gan:
            d_loss, g_loss = train_step(batch)
            dl.append(float(d_loss))
            gl.append(float(g_loss))
        gan_hist["d"].append(float(np.mean(dl)))
        gan_hist["g"].append(float(np.mean(gl)))
        if epoch == 1 or epoch % 5 == 0:
            log(f"DCGAN epoch {epoch:02d}/{EPOCHS_GAN}  d_loss={gan_hist['d'][-1]:.3f}  g_loss={gan_hist['g'][-1]:.3f}")
        if epoch == 1 or epoch % 10 == 0:
            show_grid(epoch)
            G.save(os.path.join(WORK, "generator.keras"))

    G.save(os.path.join(WORK, "generator.keras"))
    fig = plt.figure(figsize=(6, 3.2))
    plt.plot(gan_hist["d"], label="discriminator")
    plt.plot(gan_hist["g"], label="generator")
    plt.title("DCGAN training losses")
    plt.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS, "gan_losses.png"), dpi=110)
    plt.close(fig)

    def generate_fakes(n, quality=90):
        out = []
        for i in range(0, n, 250):
            z = tf.random.normal([min(250, n - i), GZ])
            g = (G(z, training=False) + 1) / 2
            g = tf.image.resize(g, (256, 256), method="bilinear")
            g = tf.cast(tf.round(tf.clip_by_value(g, 0, 1) * 255), tf.uint8)
            for im in g:
                jpg = tf.io.decode_jpeg(tf.io.encode_jpeg(im, quality=quality))
                im2 = tf.image.resize(jpg, (IMG, IMG), method="bilinear", antialias=True)
                out.append(tf.cast(tf.round(im2), tf.uint8).numpy())
        return np.stack(out)

    X_gan = generate_fakes(N_TEST)
    np.save(os.path.join(WORK, "dcgan_fakes.npy"), X_gan)
    Image.fromarray(X_gan[0]).save(os.path.join(SAMPLES, "sample_fake_dcgan_1.png"))
    Image.fromarray(X_gan[1]).save(os.path.join(SAMPLES, "sample_fake_dcgan_2.png"))

    # ------------------------------------------------------------ Stage E: Fusion
    log("=== Stage E: Fusion + Generalisation + Robustness ===")

    def feats_all(X):
        logit = predict_batches(lambda b: clf(b, training=False)[:, 0], X)
        return np.column_stack([logit, ae_features(X)])

    Fva, Fte = feats_all(Xva), feats_all(Xte)
    COLS = {
        "CNN only (calibrated)": [0],
        "Autoencoder only": [1, 2],
        "Fusion (CNN + AE)": [0, 1, 2],
    }
    mods = {}
    for name, cols in COLS.items():
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        m.fit(Fva[:, cols], yva)
        mods[name] = m
        log(f"{name}: {compute_metrics(yte, m.decision_function(Fte[:, cols]), name=name)}")

    weights = dict(
        zip(
            ["cnn_logit", "ae_mean_err", "ae_p95_err"],
            mods["Fusion (CNN + AE)"][-1].coef_[0].round(3).tolist(),
        )
    )
    log(f"Fusion weights (standardised features): {weights}")

    # Generalisation test 1: unseen DCGAN
    real_te = Xte[yte == 0]
    X_un = np.concatenate([real_te, X_gan])
    y_un = np.concatenate([np.zeros(len(real_te)), np.ones(len(X_gan))]).astype("float32")
    F_un = feats_all(X_un)
    log(
        f"[unseen DCGAN] EfficientNetB0 (fine-tuned): "
        f"{compute_metrics(y_un, F_un[:, 0], name='[unseen DCGAN] EfficientNetB0 (fine-tuned)')}"
    )
    for name, cols in COLS.items():
        log(
            f"[unseen DCGAN] {name}: "
            f"{compute_metrics(y_un, mods[name].decision_function(F_un[:, cols]), name=f'[unseen DCGAN] {name}')}"
        )

    # Generalisation test 2: CIFAKE
    cifake_root = find_cifake_root(DATA_CIFAKE)
    rp = sorted(glob.glob(os.path.join(cifake_root, "test", "REAL", "*")))[:N_TEST]
    fp = sorted(glob.glob(os.path.join(cifake_root, "test", "FAKE", "*")))[:N_TEST]
    X_ck = np.concatenate([load_images(rp), load_images(fp)])
    y_ck = np.concatenate([np.zeros(len(rp)), np.ones(len(fp))]).astype("float32")
    F_ck = feats_all(X_ck)
    log(
        f"[CIFAKE] EfficientNetB0 (fine-tuned): "
        f"{compute_metrics(y_ck, F_ck[:, 0], name='[CIFAKE] EfficientNetB0 (fine-tuned)')}"
    )
    for name, cols in COLS.items():
        log(
            f"[CIFAKE] {name}: "
            f"{compute_metrics(y_ck, mods[name].decision_function(F_ck[:, cols]), name=f'[CIFAKE] {name}')}"
        )

    # Save 2 CIFAKE samples too
    Image.fromarray(X_ck[0]).save(os.path.join(SAMPLES, "sample_cifake_real.png"))
    Image.fromarray(X_ck[len(rp)]).save(os.path.join(SAMPLES, "sample_cifake_fake.png"))

    # Save main models first so bonus experiment loads a clean copy
    clf.save(os.path.join(WORK, "clf.keras"))
    ae.save(os.path.join(WORK, "ae.keras"))
    joblib.dump(mods["Fusion (CNN + AE)"], os.path.join(WORK, "fusion.joblib"))

    # Bonus experiment: Supply DCGAN fakes in training, test on unseen CIFAKE
    log("=== Bonus Experiment: Fine-tuning with extra DCGAN fakes, testing on unseen CIFAKE ===")
    X_gan_extra = generate_fakes(2000)
    Xtr_aug = np.concatenate([Xtr, X_gan_extra])
    ytr_aug = np.concatenate([ytr, np.ones(len(X_gan_extra), dtype="float32")])
    aug_ds = make_ds(Xtr_aug, ytr_aug, shuffle=True, augment=True)
    clf_aug = tf.keras.models.load_model(os.path.join(WORK, "clf.keras"), compile=False)
    base_aug = next(l for l in clf_aug.layers if isinstance(l, tf.keras.Model) and "efficientnet" in l.name.lower())
    base_aug.trainable = True
    for l in base_aug.layers[:-30]:
        l.trainable = False
    for l in base_aug.layers:
        if isinstance(l, tf.keras.layers.BatchNormalization):
            l.trainable = False
    clf_aug.compile(tf.keras.optimizers.Adam(1e-5), BCE_LOGITS, metrics=[BIN_ACC()])
    clf_aug.fit(aug_ds, validation_data=val_ds, epochs=3, verbose=2)
    s_aug_te = predict_batches(lambda b: clf_aug(b, training=False)[:, 0], Xte)
    s_aug_ck = predict_batches(lambda b: clf_aug(b, training=False)[:, 0], X_ck)
    log(f"[+DCGAN train] StyleGAN test CNN: {compute_metrics(yte, s_aug_te, name='[+DCGAN train] StyleGAN test')}")
    log(f"[+DCGAN train -> unseen CIFAKE] CNN: {compute_metrics(y_ck, s_aug_ck, name='[+DCGAN train -> unseen CIFAKE]')}")
    clf_aug.save(os.path.join(WORK, "clf_dcgan_aug.keras"))

    # --------------------------------------------------------------- Robustness
    def perturb(X, kind, p):
        if kind == "jpeg":
            return np.stack([tf.image.adjust_jpeg_quality(x, p).numpy() for x in X])
        if kind == "noise":
            n = np.random.default_rng(0).normal(0, p, X.shape)
            return np.clip(X.astype("float32") + n, 0, 255).round().astype("uint8")
        if kind == "resize":
            small = tf.image.resize(X, (p, p), antialias=True)
            back = tf.image.resize(small, (IMG, IMG))
            return tf.cast(tf.round(tf.clip_by_value(back, 0, 255)), tf.uint8).numpy()

    TESTS = [
        ("clean", None, None),
        ("jpeg", "jpeg", 90),
        ("jpeg", "jpeg", 70),
        ("jpeg", "jpeg", 50),
        ("noise", "noise", 5),
        ("noise", "noise", 10),
        ("resize", "resize", 64),
    ]
    rows = []
    for label, kind, p in TESTS:
        Xp = Xte if kind is None else perturb(Xte, kind, p)
        F = feats_all(Xp)
        row = {"test": label if p is None else f"{label} {p}"}
        for name in ["CNN only (calibrated)", "Fusion (CNN + AE)"]:
            sc = mods[name].decision_function(F[:, COLS[name]])
            row[name + " acc"] = accuracy_score(yte, (sc > 0).astype(int))
            row[name + " auc"] = roc_auc_score(yte, sc)
        rows.append(row)
    rob = pd.DataFrame(rows).set_index("test").round(3)
    rob.to_csv(os.path.join(WORK, "robustness.csv"))
    log(f"Robustness table:\n{rob}")

    ax = rob[["CNN only (calibrated) acc", "Fusion (CNN + AE) acc"]].plot.bar(
        figsize=(9, 3.6), rot=30, ylim=(0.4, 1.0)
    )
    ax.set_ylabel("accuracy")
    ax.set_title("Accuracy under common image changes")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "robustness.png"), dpi=110)
    plt.close()

    # ----------------------------------------------------------- Explainability
    feat_model = tf.keras.Model(base.input, [base.get_layer("top_conv").output, base.output])

    def gradcam(x_in):
        with tf.GradientTape() as tape:
            conv, feats = feat_model(x_in, training=False)
            tape.watch(conv)
            score = head(feats, training=False)[:, 0]
        g = tape.gradient(score, conv)
        w = tf.reduce_mean(g, axis=(1, 2))
        cam = tf.nn.relu(tf.reduce_sum(conv * w[:, None, None, :], axis=-1))[0]
        cam = cam / (tf.reduce_max(cam) + 1e-8)
        return tf.image.resize(cam[..., None], (IMG, IMG)).numpy()[..., 0]

    def overlay(img, heat, alpha=0.45):
        color = (plt.get_cmap("jet")(np.clip(heat, 0, 1))[..., :3] * 255).astype("uint8")
        return (img * (1 - alpha) + color * alpha).astype("uint8")

    idx = list(np.where(yte == 0)[0][:3]) + list(np.where(yte == 1)[0][:3])
    fig, ax = plt.subplots(3, 6, figsize=(15, 7.6))
    for c, i in enumerate(idx):
        x_in = Xte[i : i + 1].astype("float32")
        err = np.abs(x_in[0] / 255.0 - ae(x_in, training=False).numpy()[0]).mean(-1)
        p = mods["Fusion (CNN + AE)"].predict_proba(feats_all(Xte[i : i + 1])[:, [0, 1, 2]])[0, 1]
        ax[0, c].imshow(Xte[i])
        ax[0, c].set_title(f"{'real' if yte[i] == 0 else 'fake'}  |  P(fake)={p:.2f}")
        ax[1, c].imshow(overlay(Xte[i], gradcam(x_in)))
        ax[2, c].imshow(overlay(Xte[i], np.clip(err / (np.percentile(err, 99) + 1e-8), 0, 1)))
        for r in range(3):
            ax[r, c].axis("off")
    ax[1, 0].text(-0.05, 0.5, "Grad-CAM", transform=ax[1, 0].transAxes, rotation=90, va="center", ha="right")
    ax[2, 0].text(-0.05, 0.5, "AE error", transform=ax[2, 0].transAxes, rotation=90, va="center", ha="right")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS, "explainability_examples.png"), dpi=110)
    plt.close(fig)

    # ------------------------------------------------------------------- Export
    clf.save(os.path.join(WORK, "clf.keras"))
    ae.save(os.path.join(WORK, "ae.keras"))
    joblib.dump(mods["Fusion (CNN + AE)"], os.path.join(WORK, "fusion.joblib"))

    real_err = Fva[yva == 0, 1]
    config = {
        "img_size": IMG,
        "tf_version": tf.__version__,
        "feature_order": ["cnn_logit", "ae_mean_err", "ae_p95_err"],
        "ae_real_mean": float(real_err.mean()),
        "ae_real_std": float(real_err.std()),
        "threshold_low": 0.35,
        "threshold_high": 0.65,
        "fusion_weights": weights,
    }
    with open(os.path.join(WORK, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    results = pd.DataFrame(RESULTS).T.round(4)
    results.to_csv(os.path.join(WORK, "results.csv"))
    log(f"Final results table:\n{results}")

    zip_path = os.path.join(WORK, "models.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in ["clf.keras", "ae.keras", "fusion.joblib", "config.json", "results.csv", "robustness.csv"]:
            zf.write(os.path.join(WORK, fname), arcname=fname)
    log(f"Exported all artifacts to {WORK} and {zip_path}")


if __name__ == "__main__":
    main()
