# Project Proposal Pipeline - Milestone 1: Atomic K-Means Quantization + Logistic Regression
# Trains, cross-validates, saves, loads, tests, and predicts 26 atomic math symbols.

import argparse
import pickle
import time

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from load_dataset_simple import (
    ATOMIC_CLASSES,
    _normalize_glyph,
    load_atomic_dataset,
)


# Crops an image tightly around ink pixels brighter than threshold
# Params: img is a 2D float32 array in [0, 1], threshold is ink cutoff, margin is border pixels
# Returns: cropped 2D float32 numpy array
def crop_tight(img, threshold=0.14, margin=2):
    # Find all ink pixel positions
    ys, xs = np.where(img > threshold)
    if len(ys) == 0:
        return img.copy()

    # Expand bounding box by margin while staying inside image bounds
    y0 = max(0, int(ys.min()) - margin)
    y1 = min(img.shape[0], int(ys.max()) + 1 + margin)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(img.shape[1], int(xs.max()) + 1 + margin)
    return img[y0:y1, x0:x1].copy()


# Resizes an image keeping aspect ratio and centers it inside a square canvas
# Params: img is a 2D float32 array, size is square side length, pad_fraction is border ratio
# Returns: (size, size) float32 array in [0, 1]
def pad_to_square(img, size=64, pad_fraction=0.08):
    # Return a blank square if the image is empty
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((size, size), dtype=np.float32)

    # Scale the longest side to fit inside the padded inner box
    inner = max(2, int(round(size * (1.0 - 2.0 * pad_fraction))))
    scale = inner / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img.astype(np.float32), (new_w, new_h), interpolation=interp)

    # Paste resized image into the center of a black square
    canvas = np.zeros((size, size), dtype=np.float32)
    y0 = (size - new_h) // 2
    x0 = (size - new_w) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return np.clip(canvas, 0.0, 1.0)


# Loads an image file as a float32 grayscale array with ink=1.0 and background=0.0
# Params: filepath is the path to an image file on disk
# Returns: 2D float32 numpy array in [0, 1]
def load_image(filepath):
    # Read image in grayscale and scale pixels to [0, 1]
    raw = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise FileNotFoundError("Could not read image: " + filepath)
    img = raw.astype(np.float32) / 255.0

    # Invert white-paper images so ink is bright and normalize peak brightness to 1.0
    if float(np.median(img)) > 0.5:
        img = 1.0 - img
    max_val = float(img.max())
    if max_val > 1e-6:
        img = img / max_val
    return np.clip(img, 0.0, 1.0)


# Normalizes a leaf crop to 32x32 using the same stroke harmonization as training
# Params: img is a 2D float32 leaf crop
# Returns: (sq32, (raw_w, raw_h)) where sq32 is (32, 32) float32 and raw_w/raw_h are ints
def harmonize_leaf(img):
    # Crop tightly and measure original width and height
    cr = crop_tight(img, threshold=0.14, margin=1)
    raw_h = max(1, int(cr.shape[0]))
    raw_w = max(1, int(cr.shape[1]))

    # Flag tiny nearly-square dots so skeletonization does not erase them
    aspect = max(raw_w / raw_h, raw_h / raw_w)
    is_dot = (max(raw_w, raw_h) <= 11) and (aspect < 1.85)

    # Apply the dataset's stroke harmonization
    res = _normalize_glyph(cr, is_dot=is_dot)
    if res is None:
        return pad_to_square(cr, size=32, pad_fraction=0.12), (raw_w, raw_h)
    sq, out_w, out_h = res
    return sq, (max(1, out_w), max(1, out_h))


# Breaks a square image into overlapping normalized patches for K-Means quantization
# Params: sq is a square 2D float32 image, patch_size is patch side length, stride is step size
# Returns: (patches, center_ys, center_xs) arrays for all extracted patches
def extract_patches(sq, patch_size, stride):
    # Slide a square window across the image and record each patch and its normalized center
    img_size = sq.shape[0]
    patch_list = []
    cy_list = []
    cx_list = []
    for y in range(0, img_size - patch_size + 1, stride):
        for x in range(0, img_size - patch_size + 1, stride):
            patch_list.append(sq[y:y + patch_size, x:x + patch_size].ravel())
            cy_list.append((y + 0.5 * patch_size) / img_size)
            cx_list.append((x + 0.5 * patch_size) / img_size)

    # Contrast-normalize each patch so K-Means clusters stroke shapes instead of brightness
    patches = np.array(patch_list, dtype=np.float32)
    means = patches.mean(axis=1, keepdims=True)
    stds = np.sqrt(patches.var(axis=1, keepdims=True) + 0.01)
    patches = (patches - means) / stds
    return patches, np.array(cy_list, dtype=np.float32), np.array(cx_list, dtype=np.float32)


# Learns a K-Means codebook of common stroke patches from training images
# Params: images is a list/array of 2D images, img_size/patch_size/stride define patches,
#         n_clusters is K, blur_sigma is blur amount, is_atomic skips re-cropping
# Returns: 2D float32 numpy array of shape (n_clusters, patch_size * patch_size)
def fit_kmeans_codebook(images, img_size, patch_size, stride, n_clusters, blur_sigma, is_atomic):
    # Sample up to 2400 training images and collect non-empty stroke patches
    rng = np.random.default_rng(42)
    chosen_idxs = rng.choice(len(images), size=min(len(images), 2400), replace=False)
    collected = []

    for idx in chosen_idxs:
        img = images[int(idx)]
        if is_atomic:
            sq = img.astype(np.float32)
        else:
            sq = pad_to_square(crop_tight(img, threshold=0.12, margin=2), size=img_size, pad_fraction=0.08)

        # Smooth slightly with OpenCV Gaussian blur
        if blur_sigma > 0.0:
            sq = cv2.GaussianBlur(sq, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
            if float(sq.max()) > 1e-6:
                sq = sq / float(sq.max())

        # Keep patches with real ink strokes
        patches, _, _ = extract_patches(sq, patch_size, stride)
        non_empty = patches[np.linalg.norm(patches, axis=1) > 0.25]
        if len(non_empty) > 0:
            collected.append(non_empty)

    # Cap total patches and fit MiniBatchKMeans to learn the codebook centroids
    all_patches = np.vstack(collected)
    if len(all_patches) > 60000:
        all_patches = all_patches[rng.choice(len(all_patches), size=60000, replace=False)]

    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=1024, n_init=3, max_iter=100)
    km.fit(all_patches)
    return km.cluster_centers_.astype(np.float32)


# Quantizes one square image into a fixed-length vector using learned K-Means centroids
# Params: sq is a square 2D float32 image, centroids is (K, D) array, patch_size/stride match codebook
# Returns: 1D float32 numpy array of length 5 * K (1x1 global + 2x2 spatial grid)
def quantize_with_kmeans(sq, centroids, patch_size, stride):
    # Extract patches and compute Euclidean distances to all K-Means centroids
    patches, cys, cxs = extract_patches(sq, patch_size, stride)
    n_clusters = centroids.shape[0]
    p_sq = np.sum(patches * patches, axis=1, keepdims=True)
    c_sq = np.sum(centroids * centroids, axis=1, keepdims=True).T
    dists = np.sqrt(np.maximum(0.0, p_sq + c_sq - 2.0 * np.dot(patches, centroids.T)) + 1e-8)

    # Soft triangle quantization: activate clusters closer than the patch's mean distance
    activations = np.maximum(0.0, dists.mean(axis=1, keepdims=True) - dists)

    # Pool quantized activations globally (1x1) and across 4 quadrants (2x2)
    pooled_blocks = []
    for grid_size in (1, 2):
        cell_sums = np.zeros((grid_size * grid_size, n_clusters), dtype=np.float32)
        cell_counts = np.zeros((grid_size * grid_size, 1), dtype=np.float32)
        for i in range(len(patches)):
            gy = min(grid_size - 1, int(cys[i] * grid_size))
            gx = min(grid_size - 1, int(cxs[i] * grid_size))
            cell_id = gy * grid_size + gx
            cell_sums[cell_id] += activations[i]
            cell_counts[cell_id] += 1.0

        # Average and L2-normalize each spatial cell
        cell_avg = cell_sums / np.maximum(cell_counts, 1.0)
        cell_avg = cell_avg / (np.linalg.norm(cell_avg, axis=1, keepdims=True) + 1e-6)
        pooled_blocks.append(cell_avg.ravel())
    return np.concatenate(pooled_blocks).astype(np.float32)


# Extracts K-Means quantized + normalized pixel features for one atomic symbol
# Params: sq is a harmonized (32, 32) float32 image, raw_wh is (raw_w, raw_h), centroids is K-Means codebook
# Returns: 1D float32 feature vector for Logistic Regression
def extract_atomic_features(sq, raw_wh, centroids):
    # Smooth the 32x32 glyph slightly and quantize its patches with K-Means
    smooth = cv2.GaussianBlur(sq.astype(np.float32), (0, 0), sigmaX=0.5, sigmaY=0.5)
    if float(smooth.max()) > 1e-6:
        smooth = smooth / float(smooth.max())
    kmeans_feats = quantize_with_kmeans(smooth, centroids, patch_size=8, stride=4)

    # Downsample normalized pixels to 16x16 and compute 16-bin X/Y ink projections
    pix16 = cv2.resize(smooth, (16, 16), interpolation=cv2.INTER_AREA).ravel()
    proj_x = cv2.resize(smooth.mean(axis=0, keepdims=True), (16, 1), interpolation=cv2.INTER_AREA).ravel()
    proj_y = cv2.resize(smooth.mean(axis=1, keepdims=True), (1, 16), interpolation=cv2.INTER_AREA).ravel()

    # Record original symbol proportions and ink density
    cw = max(1, int(raw_wh[0]))
    ch = max(1, int(raw_wh[1]))
    aspect_feats = np.array([
        np.log((cw + 1e-3) / (ch + 1e-3)), cw / (cw + ch), ch / (cw + ch),
        float(sq.mean()), float((sq > 0.25).mean()),
    ], dtype=np.float32)
    return np.concatenate([kmeans_feats, pix16.astype(np.float32), proj_x.astype(np.float32), proj_y.astype(np.float32), aspect_feats])



# Predicts the top-k atomic symbols and probabilities using Logistic Regression
# Params: model is the proposal model dict, img is a 2D float32 leaf crop, k is how many guesses to keep
# Returns: list of (symbol_string, probability_float) tuples ordered from highest to lowest
def predict_atomic_top_k(model, img, k=5):
    # Harmonize leaf crop, extract K-Means + pixel features, and run Logistic Regression
    sq, raw_wh = harmonize_leaf(img)
    feat = extract_atomic_features(sq, raw_wh, model["atomic_centroids"])
    probs = model["atomic_clf"].predict_proba(feat.reshape(1, -1))[0]

    # Collect top-k (symbol, probability) pairs
    results = []
    for col in np.argsort(probs)[::-1][:k]:
        cls_idx = int(model["atomic_clf"].classes_[int(col)])
        results.append((model["atomic_classes"][cls_idx], float(probs[int(col)])))
    return results


# Predicts the single best 26-class atomic symbol and confidence for one leaf crop
# Params: model is the proposal model dict, img is a 2D float32 crop
# Returns: (symbol_string, confidence_float)
def predict_atomic(model, img):
    # Return the top-1 guess from atomic Logistic Regression
    top1 = predict_atomic_top_k(model, img, k=1)[0]
    return top1[0], top1[1]



# Trains the Atomic K-Means codebook and Logistic Regression classifier with 5-fold CV
# Params: atomic_per_class is training glyphs per symbol
# Returns: model dictionary ready to save, test, or predict
def train_model(atomic_per_class=800):
    t_start = time.time()

    # Load atomic dataset from load_dataset_simple.py
    print("Loading atomic dataset from load_dataset_simple.py ...", flush=True)
    atomic_ds = load_atomic_dataset(atomic_per_class)

    # Fit atomic K-Means codebook (K=96) and extract K-Means + pixel features
    print("Fitting Atomic K-Means codebook (K=96) and extracting features ...", flush=True)
    atomic_centroids = fit_kmeans_codebook(atomic_ds["X_train"], 32, 8, 4, 96, 0.5, is_atomic=True)
    X_atom_list = []
    for i in range(len(atomic_ds["X_train"])):
        X_atom_list.append(extract_atomic_features(atomic_ds["X_train"][i], atomic_ds["raw_wh_train"][i], atomic_centroids))
    X_atom_train = np.vstack(X_atom_list)
    y_atom_train = atomic_ds["y_train"]

    # Run 5-fold cross-validation on atomic training data as specified in the proposal
    print("Running 5-fold CV for Atomic Logistic Regression ...", flush=True)
    t0 = time.time()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    for tr_idx, va_idx in skf.split(X_atom_train, y_atom_train):
        fold_clf = Pipeline([("scaler", StandardScaler()), ("logreg", LogisticRegression(C=0.25, max_iter=300, solver="lbfgs"))])
        fold_clf.fit(X_atom_train[tr_idx], y_atom_train[tr_idx])
        cv_scores.append(float((fold_clf.predict(X_atom_train[va_idx]) == y_atom_train[va_idx]).mean()))
    cv_mean = float(np.mean(cv_scores))
    print(f"  Atomic 5-fold CV Acc: {cv_mean * 100:.2f}% +/- {float(np.std(cv_scores)) * 100:.2f}% ({time.time() - t0:.1f}s)", flush=True)

    # Fit final Atomic Logistic Regression on the full atomic training set
    print("Training Atomic Logistic Regression on", len(y_atom_train), "samples ...", flush=True)
    t0 = time.time()
    atomic_clf = Pipeline([("scaler", StandardScaler()), ("logreg", LogisticRegression(C=0.25, max_iter=500, solver="lbfgs"))])
    atomic_clf.fit(X_atom_train, y_atom_train)
    print(f"  Atomic Logistic Regression trained in {time.time() - t0:.1f}s", flush=True)
    print(f"Total training time: {time.time() - t_start:.1f}s", flush=True)

    return {
        "atomic_clf": atomic_clf,
        "atomic_centroids": atomic_centroids,
        "atomic_classes": list(ATOMIC_CLASSES),
        "atomic_cv_acc": cv_mean,
    }


# Saves a trained proposal model dictionary to disk using pickle
# Params: model is the proposal model dict, filepath is the destination .pkl path
# Returns: None
def save_model(model, filepath="proposal_model.pkl"):
    with open(filepath, "wb") as f:
        pickle.dump(model, f)
    print("Saved Proposal model to", filepath, flush=True)


# Loads a saved proposal model dictionary from disk using pickle
# Params: filepath is the path to a saved .pkl model file
# Returns: loaded model dictionary
def load_model(filepath="proposal_model.pkl"):
    with open(filepath, "rb") as f:
        model = pickle.load(f)
    print("Loaded Proposal model from", filepath, flush=True)
    return model



# Evaluates the Atomic Logistic Regression model on the held-out atomic test split
# Params: model is the proposal model dict, atomic_per_class matches the dataset split
# Returns: dictionary containing atomic_acc
def test_model(model, atomic_per_class=800):
    atomic_ds = load_atomic_dataset(atomic_per_class)

    X_atom_test = []
    for i in range(len(atomic_ds["X_test"])):
        X_atom_test.append(extract_atomic_features(atomic_ds["X_test"][i], atomic_ds["raw_wh_test"][i], model["atomic_centroids"]))
    atomic_acc = float((model["atomic_clf"].predict(np.vstack(X_atom_test)) == atomic_ds["y_test"]).mean())

    print("\n=== Proposal Atomic Evaluation Results ===")
    print(f"Atomic Held-Out Acc     : {atomic_acc * 100:.2f}% ({len(atomic_ds['y_test'])} symbols)")
    return {"atomic_acc": atomic_acc}


# Parses CLI arguments to train, save, load, test, or predict atomic symbols
def main():
    parser = argparse.ArgumentParser(description="Proposal Atomic Math Symbol Classifier")
    parser.add_argument("--train", action="store_true", help="Train a new atomic proposal model")
    parser.add_argument("--save", type=str, default="proposal_model.pkl", help="Where to save a trained model")
    parser.add_argument("--load", type=str, default="", help="Load an existing model from disk")
    parser.add_argument("--test", action="store_true", help="Evaluate the model on held-out atomic symbols")
    parser.add_argument("--predict", type=str, default="", help="Predict atomic symbol for one image file")
    parser.add_argument("--atomic-per-class", type=int, default=800, help="Atomic training images per class")
    args = parser.parse_args()

    if args.train:
        model = train_model(args.atomic_per_class)
        save_model(model, args.save)
    elif args.load:
        model = load_model(args.load)
    else:
        parser.print_help()
        return

    if args.test:
        test_model(model, args.atomic_per_class)
    if args.predict:
        sym, conf = predict_atomic(model, load_image(args.predict))
        print(f"Predicted symbol: {sym} (conf={conf:.3f})")


if __name__ == "__main__":
    main()
