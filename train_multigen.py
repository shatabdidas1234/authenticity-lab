"""Authenticity Lab: Multi-generator training script.

Trains EfficientNetB0 + MobileNetV2 Autoencoder + Fusion across diverse real
and AI-generated datasets (140k Faces/StyleGAN, GRAVEX-200K, AiArt/RealArt,
and CIFAKE), while keeping DCGAN as an unseen-generator evaluation set.
"""

import glob
import json
import os
import random
import time
import zipfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

import joblib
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
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FACES = os.path.join(BASE_DIR, "data", "faces")
DATA_CIFAKE = os.path.join(BASE_DIR, "data", "cifake")
DATA_AIART = os.path.join(BASE_DIR, "data", "ai_art")
DATA_GRAVEX = os.path.join(BASE_DIR, "data", "gravex")
WORK = os.path.join(BASE_DIR, "models")
SAMPLES = os.path.join(BASE_DIR, "samples")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

IMG = 128
BATCH = 64
RESULTS = {}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_split_root(base):
    for dirpath, dirnames, _ in os.walk(base):
        if {"train", "valid", "test"}.issubset(set(dirnames)):
            return dirpath
    raise FileNotFoundError(f"train/valid/test not found under {base}")


def find_cifake_root(base):
    for dirpath, dirnames, _ in os.walk(base):
        if {"train", "test"}.issubset(set(dirnames)):
            return dirpath
    raise FileNotFoundError(f"train/test not found under {base}")


def safe_load_pil(paths):
    """Safely load mixed-format images (RGB/RGBA/P/WebP) with PIL -> 128x128 uint8."""
    imgs = []
    for p in paths:
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                im = im.resize((IMG, IMG), Image.Resampling.BILINEAR)
                imgs.append(np.asarray(im, dtype=np.uint8))
        except Exception:
            continue
    if not imgs:
        return np.empty((0, IMG, IMG, 3), dtype=np.uint8)
    return np.stack(imgs)


def load_images_tf(paths):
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


def sample_list(items, n, seed=SEED):
    rng = random.Random(seed)
    copy = items[:]
    rng.shuffle(copy)
    return copy[:n]


def load_faces_splits():
    root = find_split_root(DATA_FACES)
    exts = (".jpg", ".jpeg", ".png")

    def get_cls(split, cls, n):
        folder = os.path.join(root, split, cls)
        paths = sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(exts))
        return load_images_tf(sample_list(paths, n))

    splits = {}
    for split, n in [("train", 6000), ("valid", 1000), ("test", 1500)]:
        r = get_cls(split, "real", n)
        f = get_cls(split, "fake", n)
        X = np.concatenate([r, f])
        y = np.concatenate([np.zeros(len(r)), np.ones(len(f))]).astype("float32")
        splits[split] = (X, y)
    return splits


def load_gravex_splits():
    base = os.path.join(DATA_GRAVEX, "my_real_vs_ai_dataset", "my_real_vs_ai_dataset")
    ai_dir = os.path.join(base, "ai_images")
    real_dir = os.path.join(base, "real")

    def get_split(csv_name, n):
        df = pd.read_csv(os.path.join(DATA_GRAVEX, csv_name))
        # Verified: label==1 corresponds to real/ and label==0 corresponds to ai_images/
        real_files = [
            os.path.join(real_dir, fn)
            for fn in df[df["label"] == 1]["filename"].tolist()
            if os.path.exists(os.path.join(real_dir, fn))
        ]
        ai_files = [
            os.path.join(ai_dir, fn)
            for fn in df[df["label"] == 0]["filename"].tolist()
            if os.path.exists(os.path.join(ai_dir, fn))
        ]
        r = safe_load_pil(sample_list(real_files, n))
        f = safe_load_pil(sample_list(ai_files, n))
        X = np.concatenate([r, f])
        y = np.concatenate([np.zeros(len(r)), np.ones(len(f))]).astype("float32")
        return X, y

    return {
        "train": get_split("train_labels.csv", 8000),
        "valid": get_split("val_labels.csv", 1500),
        "test": get_split("test_labels.csv", 1500),
    }


def load_aiart_splits():
    ai_dir = os.path.join(DATA_AIART, "AiArtData", "AiArtData")
    real_dir = os.path.join(DATA_AIART, "RealArt", "RealArt")
    exts = (".jpg", ".jpeg", ".png", ".webp")
    ai_paths = sorted(os.path.join(ai_dir, f) for f in os.listdir(ai_dir) if f.lower().endswith(exts))
    real_paths = sorted(os.path.join(real_dir, f) for f in os.listdir(real_dir) if f.lower().endswith(exts))

    rng = random.Random(SEED)
    rng.shuffle(ai_paths)
    rng.shuffle(real_paths)

    def split_paths(paths):
        n = len(paths)
        n_tr = int(0.76 * n)
        n_va = int(0.12 * n)
        return paths[:n_tr], paths[n_tr : n_tr + n_va], paths[n_tr + n_va :]

    ai_tr, ai_va, ai_te = split_paths(ai_paths)
    re_tr, re_va, re_te = split_paths(real_paths)

    def build(rp, fp, repeat=1):
        r = safe_load_pil(rp)
        f = safe_load_pil(fp)
        if repeat > 1:
            r = np.tile(r, (repeat, 1, 1, 1))
            f = np.tile(f, (repeat, 1, 1, 1))
        X = np.concatenate([r, f])
        y = np.concatenate([np.zeros(len(r)), np.ones(len(f))]).astype("float32")
        return X, y

    return {
        "train": build(re_tr, ai_tr, repeat=4),
        "valid": build(re_va, ai_va),
        "test": build(re_te, ai_te),
    }


def load_cifake_splits():
    root = find_cifake_root(DATA_CIFAKE)

    def get_split(split, n):
        rp = sample_list(sorted(glob.glob(os.path.join(root, split, "REAL", "*"))), n)
        fp = sample_list(sorted(glob.glob(os.path.join(root, split, "FAKE", "*"))), n)
        r = load_images_tf(rp)
        f = load_images_tf(fp)
        X = np.concatenate([r, f])
        y = np.concatenate([np.zeros(len(r)), np.ones(len(f))]).astype("float32")
        return X, y

    X_tr, y_tr = get_split("train", 2500)
    # Use half of cifake train tail as val or split test evenly
    X_t, y_t = get_split("test", 1500)
    perm = np.random.default_rng(SEED).permutation(len(X_t))
    X_t, y_t = X_t[perm], y_t[perm]
    mid = 1000
    return {
        "train": (X_tr, y_tr),
        "valid": (X_t[:mid], y_t[:mid]),
        "test": (X_t[mid:], y_t[mid:]),
    }


def make_ds(X, y, shuffle=False, augment=False):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(len(X), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH)

    def prep(x, y):
        x = tf.cast(x, tf.float32)
        if augment:
            x = tf.image.random_flip_left_right(x)
            x = tf.image.random_brightness(x, max_delta=14.0)
            x = tf.image.random_contrast(x, lower=0.88, upper=1.12)
            x = tf.clip_by_value(x, 0.0, 255.0)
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


def main():
    t0 = time.time()
    log("=== Loading multi-generator datasets ===")
    faces = load_faces_splits()
    log(f"Loaded faces: tr={len(faces['train'][0])}, va={len(faces['valid'][0])}, te={len(faces['test'][0])}")
    gravex = load_gravex_splits()
    log(f"Loaded GRAVEX: tr={len(gravex['train'][0])}, va={len(gravex['valid'][0])}, te={len(gravex['test'][0])}")
    aiart = load_aiart_splits()
    log(f"Loaded AiArt/RealArt: tr={len(aiart['train'][0])}, va={len(aiart['valid'][0])}, te={len(aiart['test'][0])}")
    cifake = load_cifake_splits()
    log(f"Loaded CIFAKE: tr={len(cifake['train'][0])}, va={len(cifake['valid'][0])}, te={len(cifake['test'][0])}")

    def combine(split_name):
        Xs = [faces[split_name][0], gravex[split_name][0], aiart[split_name][0], cifake[split_name][0]]
        ys = [faces[split_name][1], gravex[split_name][1], aiart[split_name][1], cifake[split_name][1]]
        X = np.concatenate(Xs)
        y = np.concatenate(ys)
        perm = np.random.default_rng(SEED).permutation(len(X))
        return X[perm], y[perm]

    Xtr, ytr = combine("train")
    Xva, yva = combine("valid")
    Xte, yte = combine("test")
    log(f"Combined splits in {time.time()-t0:.1f}s: Xtr={Xtr.shape} (fake={ytr.mean():.2%}), Xva={Xva.shape}, Xte={Xte.shape}")

    train_ds = make_ds(Xtr, ytr, shuffle=True, augment=True)
    val_ds = make_ds(Xva, yva)
    BIN_ACC = lambda: tf.keras.metrics.BinaryAccuracy(threshold=0.0, name="acc")
    BCE_LOGITS = tf.keras.losses.BinaryCrossentropy(from_logits=True)

    # ------------------------------------------------- Classifier: EfficientNetB0
    log("=== Training Multi-Generator EfficientNetB0 Classifier ===")
    base = tf.keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=(IMG, IMG, 3)
    )
    base.trainable = False
    head = tf.keras.Sequential(
        [
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(128, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Dense(1, kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
        ],
        name="head",
    )
    inp = tf.keras.Input((IMG, IMG, 3))
    out = head(base(inp, training=False))
    clf = tf.keras.Model(inp, out, name="clf")

    clf.compile(tf.keras.optimizers.Adam(1e-3), BCE_LOGITS, metrics=[BIN_ACC()])
    clf.fit(train_ds, validation_data=val_ds, epochs=3, verbose=2)

    base.trainable = True
    for l in base.layers[:-120]:
        l.trainable = False
    for l in base.layers:
        if isinstance(l, tf.keras.layers.BatchNormalization):
            l.trainable = False

    clf.compile(tf.keras.optimizers.Adam(4e-5), BCE_LOGITS, metrics=[BIN_ACC()])
    clf.fit(
        train_ds,
        validation_data=val_ds,
        epochs=9,
        callbacks=[
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.4, patience=2, min_lr=1e-6, verbose=1),
            tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
        ],
        verbose=2,
    )
    clf.save(os.path.join(WORK, "clf.keras"))

    # --------------------------------------------- Autoencoder fine-tune on diverse real
    log("=== Fine-tuning Autoencoder on diverse real photos ===")
    ae = tf.keras.models.load_model(os.path.join(WORK, "ae.keras"), compile=False)
    real_tr = Xtr[ytr == 0]
    real_va = Xva[yva == 0]

    def make_ae_ds(X, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices(X)
        if shuffle:
            ds = ds.shuffle(len(X), seed=SEED, reshuffle_each_iteration=True)
        return (
            ds.batch(BATCH)
            .map(lambda b: (tf.cast(b, tf.float32), tf.cast(b, tf.float32) / 255.0), num_parallel_calls=tf.data.AUTOTUNE)
            .prefetch(tf.data.AUTOTUNE)
        )

    ae.compile(tf.keras.optimizers.Adam(2e-5), "mae")
    ae.fit(
        make_ae_ds(real_tr, shuffle=True),
        validation_data=make_ae_ds(real_va),
        epochs=4,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)],
        verbose=2,
    )
    ae.save(os.path.join(WORK, "ae.keras"))

    def ae_features(X, bs=256):
        feats = []
        for i in range(0, len(X), bs):
            xb = X[i : i + bs].astype("float32")
            err = np.abs(xb / 255.0 - ae(xb, training=False).numpy()).mean(-1)
            flat = err.reshape(len(err), -1)
            feats.append(np.stack([flat.mean(1), np.percentile(flat, 95, axis=1)], axis=1))
        return np.concatenate(feats)

    def feats_all(X):
        logit = predict_batches(lambda b: clf(b, training=False)[:, 0], X)
        return np.column_stack([logit, ae_features(X)])

    # ------------------------------------------------------------ Fusion & Evaluation
    log("=== Fitting Fusion & Evaluating across all domains ===")
    Fva = feats_all(Xva)
    Fte = feats_all(Xte)

    fusion_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    fusion_lr.fit(Fva, yva)
    auc_lr = roc_auc_score(yva, fusion_lr.predict_proba(Fva)[:, 1])

    fusion_mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=500, random_state=SEED, early_stopping=True),
    )
    fusion_mlp.fit(Fva, yva)
    auc_mlp = roc_auc_score(yva, fusion_mlp.predict_proba(Fva)[:, 1])

    fusion = fusion_mlp if auc_mlp > auc_lr else fusion_lr
    log(f"Validation AUC: LogisticRegression={auc_lr:.4f}, MLP={auc_mlp:.4f} -> selected {'MLP' if fusion is fusion_mlp else 'LogisticRegression'}")
    joblib.dump(fusion, os.path.join(WORK, "fusion.joblib"))

    # Per-domain evaluations
    for label, (Xd, yd) in [
        ("Combined Multi-Generator Test", (Xte, yte)),
        ("Faces (StyleGAN)", faces["test"]),
        ("GRAVEX (Modern AI Visuals)", gravex["test"]),
        ("AiArt vs RealArt", aiart["test"]),
        ("CIFAKE (Stable Diffusion)", cifake["test"]),
    ]:
        Fd = feats_all(Xd)
        log(f"[{label}] CNN: {compute_metrics(yd, Fd[:, 0], name=f'{label} - CNN')}")
        p_f = fusion.predict_proba(Fd)[:, 1]
        log(f"[{label}] Fusion: {compute_metrics(yd, p_f, thr=0.5, name=f'{label} - Fusion')}")

    # Unseen DCGAN test
    dcgan_path = os.path.join(WORK, "dcgan_fakes.npy")
    if os.path.exists(dcgan_path):
        X_gan = np.load(dcgan_path)
        real_faces = faces["test"][0][faces["test"][1] == 0]
        X_un = np.concatenate([real_faces, X_gan[: len(real_faces)]])
        y_un = np.concatenate([np.zeros(len(real_faces)), np.ones(len(real_faces))]).astype("float32")
        F_un = feats_all(X_un)
        log(f"[unseen DCGAN] CNN: {compute_metrics(y_un, F_un[:, 0], name='[unseen DCGAN] CNN')}")
        log(f"[unseen DCGAN] Fusion: {compute_metrics(y_un, fusion.predict_proba(F_un)[:, 1], thr=0.5, name='[unseen DCGAN] Fusion')}")

    # Update config.json
    real_err = Fva[yva == 0, 1]
    config = {
        "img_size": IMG,
        "tf_version": tf.__version__,
        "feature_order": ["cnn_logit", "ae_mean_err", "ae_p95_err"],
        "ae_real_mean": float(real_err.mean()),
        "ae_real_std": float(real_err.std()),
        "threshold_low": 0.35,
        "threshold_high": 0.65,
    }
    with open(os.path.join(WORK, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    results = pd.DataFrame(RESULTS).T.round(4)
    results.to_csv(os.path.join(WORK, "results.csv"))
    log(f"Updated results:\n{results}")

    # Test directly on samples + user's uploaded stylized AI image if present
    user_img = r"C:\Users\Lenovo\.gemini\antigravity\brain\205c9cfb-1a16-4822-ad6a-d108489a1d7b\.user_uploaded\media_1797325833996_4dc9e150.jpg"
    test_imgs = [os.path.join(SAMPLES, f) for f in sorted(os.listdir(SAMPLES)) if f.endswith(".png")]
    if os.path.exists(user_img):
        test_imgs.append(user_img)
    for tp in test_imgs:
        im = Image.open(tp).convert("RGB")
        arr = tf.cast(tf.round(tf.image.resize(np.array(im), (IMG, IMG), method="bilinear", antialias=True)), tf.uint8).numpy()
        Ft = feats_all(arr[None])
        p = float(fusion.predict_proba(Ft)[0, 1])
        p_cnn = float(1.0 / (1.0 + np.exp(-Ft[0, 0])))
        log(f"Sample check {os.path.basename(tp)}: p_cnn={p_cnn:.3f}, p_fused={p:.3f}")


if __name__ == "__main__":
    main()
