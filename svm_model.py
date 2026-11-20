# P5b SVM Pipeline - Milestone 2: Atomic HOG-SVM + Structural Clip+PCA RBF-SVM
# Trains and validates both 26-class atomic and 6-class structural layout SVMs.

import argparse
import pickle
import time

import cv2
import numpy as np
from skimage.feature import hog, match_template
from skimage.filters import gaussian
from skimage.measure import label, regionprops
from skimage.morphology import opening, skeletonize
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from load_dataset_simple import (
    ATOMIC_CLASSES,
    STRUCT_CLASSES,
    _normalize_glyph,
    load_atomic_dataset,
    load_struct_dataset,
)


# Clips standardized z-scores to [-4, 4] so outlier border pixels do not break the RBF kernel
# Params: x is a 2D numpy array of standardized features
# Returns: clipped numpy array of the same shape
def clip_z_scores(x):
    return np.clip(x, -4.0, 4.0)

class _P5bUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "__main__" and name == "clip_z_scores":
            return clip_z_scores
        return super().find_class(module, name)

# Crops an image tightly around pixels brighter than threshold
# Params: img is a 2D float32 array in [0, 1], threshold is ink cutoff, margin is border pixels
# Returns: cropped 2D float32 numpy array
def crop_tight(img, threshold=0.14, margin=2):
    # Find all ink pixel coordinates
    ys, xs = np.where(img > threshold)
    if len(ys) == 0:
        return img.copy()

    # Expand the bounding box slightly by margin without going out of bounds
    y0 = max(0, int(ys.min()) - margin)
    y1 = min(img.shape[0], int(ys.max()) + 1 + margin)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(img.shape[1], int(xs.max()) + 1 + margin)
    return img[y0:y1, x0:x1].copy()


# Resizes an image keeping aspect ratio and centers it inside a square canvas
# Params: img is a 2D float32 array, size is square side length, pad_fraction is border ratio
# Returns: (size, size) float32 array in [0, 1]
def pad_to_square(img, size=64, pad_fraction=0.08):
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((size, size), dtype=np.float32)

    # Scale so the longest side fits inside the padded inner area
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
    # Read image in grayscale
    raw = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise FileNotFoundError("Could not read image: " + filepath)

    # Convert to [0, 1] float32
    img = raw.astype(np.float32) / 255.0

    # If background is bright (white paper), invert so ink is bright
    if float(np.median(img)) > 0.5:
        img = 1.0 - img

    # Normalize peak ink brightness to 1.0
    max_val = float(img.max())
    if max_val > 1e-6:
        img = img / max_val
    return np.clip(img, 0.0, 1.0)


# Normalizes a leaf crop to 32x32 with the same stroke harmonization used in training
# Params: img is a 2D float32 leaf crop
# Returns: (sq32, (raw_w, raw_h)) where sq32 is (32, 32) float32 and raw_w/raw_h are ints
def harmonize_leaf(img):
    # Crop tightly around the symbol and measure original size
    cr = crop_tight(img, threshold=0.14, margin=1)
    raw_h = max(1, int(cr.shape[0]))
    raw_w = max(1, int(cr.shape[1]))

    # Treat tiny nearly-square blobs as dots so skeletonization does not erase them
    aspect = max(raw_w / raw_h, raw_h / raw_w)
    is_dot = (max(raw_w, raw_h) <= 11) and (aspect < 1.85)

    # Apply the dataset's stroke harmonization
    res = _normalize_glyph(cr, is_dot=is_dot)
    if res is None:
        return pad_to_square(cr, size=32, pad_fraction=0.12), (raw_w, raw_h)
    sq, out_w, out_h = res
    return sq, (max(1, out_w), max(1, out_h))


# Extracts the 428-dim HOG + geometry + topology feature vector for one atomic symbol
# Params: sq is a harmonized (32, 32) float32 image, raw_wh is (raw_width, raw_height)
# Returns: 1D float32 numpy array of length 428
def extract_atomic_features(sq, raw_wh):
    cw = max(1, int(raw_wh[0]))
    ch = max(1, int(raw_wh[1]))

    # Compute fine (8x8) and coarse (16x16) HOG descriptors
    hog_fine = hog(sq, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                   block_norm="L2-Hys", feature_vector=True)
    hog_coarse = hog(sq, orientations=8, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                     block_norm="L2-Hys", feature_vector=True)

    # Compute aspect ratio and ink density features
    aspect_feats = np.array([
        np.log((cw + 1e-3) / (ch + 1e-3)),
        cw / (cw + ch),
        ch / (cw + ch),
        float(sq.mean()),
        float((sq > 0.25).mean()),
    ], dtype=np.float32)

    # Compute coarse 4x4 grid and 16-bin horizontal and vertical projections
    grid4 = cv2.resize(sq, (4, 4), interpolation=cv2.INTER_AREA).ravel()
    proj_x = cv2.resize(sq.mean(axis=0, keepdims=True), (16, 1), interpolation=cv2.INTER_AREA).ravel()
    proj_y = cv2.resize(sq.mean(axis=1, keepdims=True), (1, 16), interpolation=cv2.INTER_AREA).ravel()

    # Compute region shape statistics and Hu moments on the foreground mask
    binary = sq > 0.25
    lbl = label(binary, connectivity=2)
    n_comp = int(lbl.max())
    if n_comp > 0:
        prop = regionprops(binary.astype(np.int32))[0]
        extent = float(prop.extent)
        solidity = float(prop.solidity)
        ecc = float(prop.eccentricity)
        euler = float(np.clip(prop.euler_number, -5, 5)) / 5.0
        orient_sin = float(np.sin(2.0 * prop.orientation))
        orient_cos = float(np.cos(2.0 * prop.orientation))
        hu = prop.moments_hu
        hu_log = np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
        hu_log = np.clip(hu_log / 10.0, -2.0, 2.0).astype(np.float32)
    else:
        extent = solidity = ecc = euler = orient_sin = orient_cos = 0.0
        hu_log = np.zeros(7, dtype=np.float32)

    # Compute skeleton length, endpoints, junctions, and left-right / up-down symmetry
    if np.any(binary):
        skel = skeletonize(binary).astype(np.float32)
        skel_len = float(skel.sum()) / (32.0 * 32.0)
        nbr_kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.float32)
        nbrs = cv2.filter2D(skel, -1, nbr_kernel, borderType=cv2.BORDER_CONSTANT) * skel
        n_endpoints = float((nbrs == 1).sum()) / 10.0
        n_junctions = float((nbrs >= 3).sum()) / 10.0
        sym_lr = float(np.mean(np.abs(sq - np.fliplr(sq))))
        sym_ud = float(np.mean(np.abs(sq - np.flipud(sq))))
    else:
        skel_len = n_endpoints = n_junctions = sym_lr = sym_ud = 0.0

    topo = np.array([
        min(n_comp, 6) / 6.0, extent, solidity, ecc, euler,
        orient_sin, orient_cos, skel_len, n_endpoints, n_junctions, sym_lr, sym_ud,
    ], dtype=np.float32)

    # Concatenate all blocks into one 428-dim float32 vector
    return np.concatenate([
        hog_fine.astype(np.float32),
        hog_coarse.astype(np.float32),
        aspect_feats,
        grid4.astype(np.float32),
        proj_x.astype(np.float32),
        proj_y.astype(np.float32),
        topo,
        hu_log,
    ])


# Computes 10 horizontal-bar features (template matching + morphological opening)
# Params: cr is a tightly cropped 2D float32 equation image
# Returns: 1D float32 numpy array of length 10
def detect_horizontal_bar_features(cr):
    h, w = cr.shape[:2]
    binary = (cr > 0.25).astype(np.uint8)

    # Run horizontal bar template matching on a 64x64 view
    sq64 = pad_to_square(cr, size=64, pad_fraction=0.08)
    tmpl = np.zeros((7, 28), dtype=np.float32)
    tmpl[2:5, 2:26] = 1.0
    resp = match_template(sq64, tmpl, pad_input=True)
    max_resp = float(resp.max())
    mid_resp = float(resp[14:50, :].max())
    top_resp = float(resp[:18, :].max())
    bot_resp = float(resp[46:, :].max())

    # Search for the strongest horizontal bar using morphological opening at 3 widths
    best_bar = None
    best_score = -1.0
    total_ink = max(1.0, float(binary.sum()))

    for frac_len in (0.30, 0.45, 0.62):
        klen = max(7, int(round(w * frac_len)))
        if klen >= w:
            klen = max(5, w - 2)
        if klen < 5:
            continue

        opened = opening(binary > 0, np.ones((1, klen), dtype=np.uint8))
        lbl = label(opened, connectivity=2)
        for p in regionprops(lbl):
            y0, x0, y1, x1 = p.bbox
            bw = x1 - x0
            bh = max(1, y1 - y0)
            width_ratio = bw / max(1, w)
            aspect = bw / bh
            if width_ratio < 0.28 or aspect < 3.0:
                continue

            # Measure ink above and below the bar's horizontal span
            pad_x = max(2, int(0.05 * bw))
            sx0 = max(0, x0 - pad_x)
            sx1 = min(w, x1 + pad_x)
            ink_above = float(binary[:max(0, y0 - 1), sx0:sx1].sum()) / total_ink
            ink_below = float(binary[min(h, y1 + 1):, sx0:sx1].sum()) / total_ink
            y_center = 0.5 * (y0 + y1) / max(1, h)

            score = width_ratio + 2.0 * min(ink_above, ink_below)
            if score > best_score:
                best_score = score
                best_bar = (width_ratio, y_center, ink_above, ink_below, min(aspect, 40.0) / 40.0)

    # Pack bar cues into a fixed 10-dim vector
    if best_bar is None:
        return np.array([max_resp, mid_resp, top_resp, bot_resp, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    width_ratio, y_center, ink_above, ink_below, aspect_norm = best_bar
    both_sides = 1.0 if (ink_above > 0.04 and ink_below > 0.04) else 0.0
    return np.array([
        max_resp, mid_resp, top_resp, bot_resp,
        width_ratio, y_center, ink_above, ink_below, aspect_norm, both_sides,
    ], dtype=np.float32)


# Counts contiguous ink runs along a 1D binary projection array
# Params: proj is a 1D array of ink densities
# Returns: list of (start_idx, end_idx) tuples for each non-empty ink run
def find_ink_runs(proj):
    runs = []
    in_run = False
    start = 0
    for i in range(len(proj)):
        has_ink = proj[i] > 0.0
        if has_ink and not in_run:
            start = i
            in_run = True
        elif not has_ink and in_run:
            runs.append((start, i))
            in_run = False
    if in_run:
        runs.append((start, len(proj)))
    return runs


# Extracts the 418-dim noise-invariant structural feature vector for one equation region
# Params: img is a 2D float32 equation image
# Returns: 1D float32 numpy array of length 418
def extract_struct_features(img):
    # Crop tightly and build a 64x64 blurred silhouette so fine characters become blobs
    cr = crop_tight(img, threshold=0.12, margin=2)
    h = max(1, cr.shape[0])
    w = max(1, cr.shape[1])
    sq64 = pad_to_square(cr, size=64, pad_fraction=0.08)
    blurred = gaussian(sq64, sigma=2.2)
    if blurred.max() > 1e-6:
        blurred = blurred / blurred.max()

    # Compute blurred HOG (288 dims) and 8x8 density map (64 dims)
    hog_blur = hog(blurred, orientations=8, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                   block_norm="L2-Hys", feature_vector=True)
    grid8 = cv2.resize(blurred, (8, 8), interpolation=cv2.INTER_AREA).ravel()

    # Compute horizontal bar features (10 dims) and 16-bin X/Y projections (32 dims)
    bar_feats = detect_horizontal_bar_features(cr)
    binary = (cr > 0.22).astype(np.uint8)
    x_proj = binary.mean(axis=0)
    y_proj = binary.mean(axis=1)
    proj_x16 = cv2.resize(x_proj[None, :].astype(np.float32), (16, 1), interpolation=cv2.INTER_AREA).ravel()
    proj_y16 = cv2.resize(y_proj[:, None].astype(np.float32), (1, 16), interpolation=cv2.INTER_AREA).ravel()

    # Count whitespace-separated X and Y runs and connected components
    x_runs = find_ink_runs(x_proj)
    y_runs = find_ink_runs(y_proj)
    lbl = label(binary > 0, connectivity=2)
    props = []
    for p in regionprops(lbl):
        if p.area >= 4:
            props.append(p)
    n_cc = len(props)

    # Score whether a large outer radical roof encloses smaller components underneath
    sqrt_enclosure = 0.0
    sqrt_top_span = 0.0
    sqrt_enclosed = 0.0
    if n_cc >= 2:
        for p in props:
            y0, x0, y1, x1 = p.bbox
            pw = x1 - x0
            ph = y1 - y0
            if pw > 0.65 * w and ph > 0.65 * h:
                comp_mask = (lbl == p.label)
                top_strip = comp_mask[y0:min(y1, y0 + max(3, int(0.28 * ph))), x0:x1]
                top_cov = float(top_strip.any(axis=0).mean()) if top_strip.size > 0 else 0.0
                inside = 0
                for q in props:
                    if q.label == p.label:
                        continue
                    qy0, qx0, qy1, qx1 = q.bbox
                    qcy = 0.5 * (qy0 + qy1)
                    qcx = 0.5 * (qx0 + qx1)
                    if x0 + 0.15 * pw <= qcx <= x1 and y0 + 0.12 * ph <= qcy <= y1 + 0.1 * ph:
                        inside += 1
                if inside > 0:
                    sqrt_top_span = max(sqrt_top_span, top_cov)
                    sqrt_enclosed = max(sqrt_enclosed, min(inside, 6) / 6.0)
                    sqrt_enclosure = max(sqrt_enclosure, top_cov)

    # Measure vertical shift and size ratio between leftmost run (base) and right runs (script/tail)
    shift_cy = 0.0
    right_bot_vs_mid = 0.0
    right_top_vs_mid = 0.0
    right_above_top = 0.0
    right_below_bot = 0.0
    height_ratio = 1.0
    max_right_h_ratio = 1.0
    max_right_cy_shift = 0.0
    min_right_cy_shift = 0.0

    if len(x_runs) >= 2:
        lx0, lx1 = x_runs[0]
        rx0, rx1 = x_runs[1][0], x_runs[-1][1]
        lys = np.where(binary[:, lx0:lx1] > 0)[0]
        rys = np.where(binary[:, rx0:rx1] > 0)[0]
        if len(lys) > 0 and len(rys) > 0:
            ly0, ly1 = float(lys.min()), float(lys.max())
            ry0, ry1 = float(rys.min()), float(rys.max())
            lh = max(1.0, ly1 - ly0)
            rh = max(1.0, ry1 - ry0)
            lcy = 0.5 * (ly0 + ly1)
            rcy = 0.5 * (ry0 + ry1)

            shift_cy = (rcy - lcy) / float(h)
            height_ratio = rh / lh
            right_bot_vs_mid = (ry1 - lcy) / lh
            right_top_vs_mid = (ry0 - lcy) / lh
            right_above_top = (ly0 - ry0) / float(h)
            right_below_bot = (ry1 - ly1) / float(h)

            run_cys = []
            run_hs = []
            for rx_a, rx_b in x_runs[1:]:
                r_ys = np.where(binary[:, rx_a:rx_b] > 0)[0]
                if len(r_ys) > 0:
                    run_cys.append(0.5 * (float(r_ys.min()) + float(r_ys.max())))
                    run_hs.append(max(1.0, float(r_ys.max() - r_ys.min())))
            if len(run_cys) > 0:
                max_right_cy_shift = (max(run_cys) - lcy) / float(h)
                min_right_cy_shift = (min(run_cys) - lcy) / float(h)
                max_right_h_ratio = max(run_hs) / lh

    # Measure ink share in each of the four image quadrants
    mid_y = h // 2
    mid_x = w // 2
    tot_ink = float(binary.sum()) + 1e-6
    q_ul = float(binary[:mid_y, :mid_x].sum()) / tot_ink
    q_ur = float(binary[:mid_y, mid_x:].sum()) / tot_ink
    q_ll = float(binary[mid_y:, :mid_x].sum()) / tot_ink
    q_lr = float(binary[mid_y:, mid_x:].sum()) / tot_ink

    # Pack the 24 layout geometry features
    geom_feats = np.array([
        np.log((w + 1e-3) / (h + 1e-3)),
        w / (w + h),
        min(n_cc, 12) / 12.0,
        min(len(x_runs), 10) / 10.0,
        min(len(y_runs), 6) / 6.0,
        1.0 if len(x_runs) == 1 else 0.0,
        1.0 if len(y_runs) >= 3 else 0.0,
        sqrt_enclosure,
        sqrt_top_span,
        sqrt_enclosed,
        shift_cy,
        np.clip(height_ratio, 0.0, 3.0) / 3.0,
        np.clip(right_bot_vs_mid, -2.0, 2.0) / 2.0,
        np.clip(right_top_vs_mid, -2.0, 2.0) / 2.0,
        right_above_top,
        right_below_bot,
        max_right_cy_shift,
        min_right_cy_shift,
        np.clip(max_right_h_ratio, 0.0, 3.0) / 3.0,
        q_ul,
        q_ur,
        q_ll,
        q_lr,
        q_ur - q_lr,
    ], dtype=np.float32)

    # Concatenate all blocks into one 418-dim float32 vector
    return np.concatenate([
        hog_blur.astype(np.float32),
        grid8.astype(np.float32),
        bar_feats,
        proj_x16,
        proj_y16,
        geom_feats,
    ])



# Predicts the 26-class atomic symbol and confidence for one leaf crop
# Params: model is the P5b model dict, img is a 2D float32 crop
# Returns: (symbol_string, confidence_float)
def predict_atomic(model, img):
    sq, raw_wh = harmonize_leaf(img)
    feat = extract_atomic_features(sq, raw_wh)
    probs = model["atomic_svm"].predict_proba(feat.reshape(1, -1))[0]
    best_col = int(np.argmax(probs))
    cls_idx = int(model["atomic_svm"].classes_[best_col])
    return model["atomic_classes"][cls_idx], float(probs[best_col])


# Predicts the 6-class structural probabilities for one equation region
# Params: model is the P5b model dict, img is a 2D float32 region
# Returns: (best_struct_name, probabilities_array)
def predict_struct(model, img):
    feat = extract_struct_features(img)
    probs = model["struct_svm"].predict_proba(feat.reshape(1, -1))[0]
    best_idx = int(np.argmax(probs))
    return model["struct_classes"][best_idx], probs



# Trains both the 26-class Atomic HOG-SVM and 6-class Structural Clip+PCA SVM on load_dataset_simple
# Params: atomic_per_class is training glyphs per symbol, struct_per_class is training crops per layout
# Returns: model dictionary ready to save, test, or predict
def train_model(atomic_per_class=800, struct_per_class=400):
    t_start = time.time()

    # Load both datasets from load_dataset_simple.py
    print("Loading datasets from load_dataset_simple.py ...", flush=True)
    atomic_ds = load_atomic_dataset(atomic_per_class)
    struct_ds = load_struct_dataset(struct_per_class)

    # Extract 428-dim atomic features for every training glyph
    print("Extracting atomic HOG+Geom features ...", flush=True)
    X_atom_list = []
    for i in range(len(atomic_ds["X_train"])):
        feat = extract_atomic_features(atomic_ds["X_train"][i], atomic_ds["raw_wh_train"][i])
        X_atom_list.append(feat)
    X_atom_train = np.vstack(X_atom_list)
    y_atom_train = atomic_ds["y_train"]

    # Train Atomic RBF-SVM (StandardScaler -> RBF-SVM)
    print("Training Atomic HOG+Geom RBF-SVM on", len(y_atom_train), "samples ...", flush=True)
    t0 = time.time()
    atomic_svm = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(C=8.0, kernel="rbf", gamma="scale", probability=True, random_state=42)),
    ])
    atomic_svm.fit(X_atom_train, y_atom_train)
    print(f"  Atomic SVM trained in {time.time() - t0:.1f}s", flush=True)

    # Extract 418-dim structural features for every training equation/crop
    print("Extracting structural features ...", flush=True)
    X_struct_list = []
    for img in struct_ds["X_train"]:
        X_struct_list.append(extract_struct_features(img))
    X_struct_train = np.vstack(X_struct_list)
    y_struct_train = struct_ds["y_train"]

    # Train Structural RBF-SVM with Clip [-4, 4] and PCA (95% variance)
    print("Training Structural Clip+PCA RBF-SVM on", len(y_struct_train), "samples ...", flush=True)
    t0 = time.time()
    struct_svm = Pipeline([
        ("scaler", StandardScaler()),
        ("clip", FunctionTransformer(clip_z_scores, validate=False)),
        ("pca", PCA(n_components=0.95, random_state=42)),
        ("svc", SVC(C=8.0, kernel="rbf", gamma="scale", probability=True, random_state=42)),
    ])
    struct_svm.fit(X_struct_train, y_struct_train)
    print(f"  Structural SVM trained in {time.time() - t0:.1f}s", flush=True)

    print(f"Total training time: {time.time() - t_start:.1f}s", flush=True)
    return {
        "atomic_svm": atomic_svm,
        "struct_svm": struct_svm,
        "atomic_classes": list(ATOMIC_CLASSES),
        "struct_classes": list(STRUCT_CLASSES),
    }


# Saves a trained P5b model dictionary to disk using pickle
# Params: model is the P5b model dict, filepath is the destination .pkl path
# Returns: None
def save_model(model, filepath="p5b_model.pkl"):
    with open(filepath, "wb") as f:
        pickle.dump(model, f)
    print("Saved P5b model to", filepath, flush=True)


# Loads a saved P5b model dictionary from disk using pickle
# Params: filepath is the path to a saved .pkl model file
# Returns: loaded model dictionary
def load_model(filepath="p5b_model.pkl"):
    with open(filepath, "rb") as f:
        #model = pickle.load(f)
        model = _P5bUnpickler(f).load()
    print("Loaded P5b model from", filepath, flush=True)
    return model



# Evaluates both the Atomic HOG-SVM and Structural Clip+PCA SVM on held-out test sets
# Params: model is the P5b model dict, atomic_per_class/struct_per_class match the dataset splits
# Returns: dictionary containing atomic_acc and struct_acc
def test_model(model, atomic_per_class=800, struct_per_class=400):
    atomic_ds = load_atomic_dataset(atomic_per_class)
    struct_ds = load_struct_dataset(struct_per_class)

    # 1. Evaluate Atomic SVM on held-out real symbols
    X_atom_test = []
    for i in range(len(atomic_ds["X_test"])):
        X_atom_test.append(extract_atomic_features(atomic_ds["X_test"][i], atomic_ds["raw_wh_test"][i]))
    atom_preds = model["atomic_svm"].predict(np.vstack(X_atom_test))
    atomic_acc = float((atom_preds == atomic_ds["y_test"]).mean())

    # 2. Evaluate Structural SVM on held-out 6-class layout crops
    X_struct_test = []
    for img in struct_ds["X_test"]:
        X_struct_test.append(extract_struct_features(img))
    struct_preds = model["struct_svm"].predict(np.vstack(X_struct_test))
    struct_acc = float((struct_preds == struct_ds["y_test"]).mean())

    print("\n=== P5b Atomic + Structural Evaluation Results ===")
    print(f"Atomic Held-Out Acc     : {atomic_acc * 100:.2f}% ({len(atomic_ds['y_test'])} symbols)")
    print(f"Structural Held-Out Acc : {struct_acc * 100:.2f}% ({len(struct_ds['y_test'])} layouts)")
    return {"atomic_acc": atomic_acc, "struct_acc": struct_acc}


# Parses CLI arguments to train, save, load, test, or classify structural layouts
def main():
    parser = argparse.ArgumentParser(description="P5b Atomic + Structural SVM Pipeline")
    parser.add_argument("--train", action="store_true", help="Train a new P5b model")
    parser.add_argument("--save", type=str, default="p5b_model.pkl", help="Where to save a trained model")
    parser.add_argument("--load", type=str, default="", help="Load an existing model from disk")
    parser.add_argument("--test", action="store_true", help="Evaluate atomic and structural SVMs")
    parser.add_argument("--predict", type=str, default="", help="Predict structural layout for one image file")
    parser.add_argument("--atomic-per-class", type=int, default=800, help="Atomic training images per class")
    parser.add_argument("--struct-per-class", type=int, default=400, help="Structural training images per class")
    args = parser.parse_args()

    if args.train:
        model = train_model(args.atomic_per_class, args.struct_per_class)
        save_model(model, args.save)
    elif args.load:
        model = load_model(args.load)
    else:
        parser.print_help()
        return

    if args.test:
        test_model(model, args.atomic_per_class, args.struct_per_class)
    if args.predict:
        st, probs = predict_struct(model, load_image(args.predict))
        print(f"Predicted structure: {st} (conf={float(probs.max()):.3f})")


if __name__ == "__main__":
    main()
