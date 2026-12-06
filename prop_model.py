# Standalone Project Proposal Pipeline (K-Means Quantization + Recursive Logistic Regression + Rule-Based Engine)
# Drop-in interchangeable with p5b_pipeline.py for training, saving, loading, testing, and predicting.

import argparse
import pickle
import time

import cv2
import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from load_dataset_simple import (
    ATOMIC_CLASSES,
    STRUCT_CLASSES,
    _normalize_glyph,
    load_atomic_dataset,
    load_struct_dataset,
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


# Finds contiguous non-empty ink intervals along a 1D projection array
# Params: proj is a 1D numpy array of ink densities
# Returns: list of (start_idx, end_idx) tuples
def find_ink_runs(proj):
    # Walk across the projection and record where ink starts and stops
    runs = []
    in_run = False
    start = 0
    for i in range(len(proj)):
        if proj[i] > 0.0 and not in_run:
            start = i
            in_run = True
        elif proj[i] <= 0.0 and in_run:
            runs.append((start, i))
            in_run = False
    if in_run:
        runs.append((start, len(proj)))
    return runs


# Finds connected ink blobs using OpenCV connectedComponentsWithStats
# Params: img is a 2D float32 image, thresh is ink cutoff, min_area is minimum pixel area
# Returns: (binary_mask, label_map, list_of_component_dicts)
def get_components(img, thresh=0.20, min_area=4):
    # Threshold ink and label 8-connected components with OpenCV
    binary = (img > thresh).astype(np.uint8)
    n_labels, label_map, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    # Store bounding box, center, and area for each component above min_area
    comps = []
    for lbl_id in range(1, n_labels):
        area = int(stats[lbl_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x0 = int(stats[lbl_id, cv2.CC_STAT_LEFT])
        y0 = int(stats[lbl_id, cv2.CC_STAT_TOP])
        w = max(1, int(stats[lbl_id, cv2.CC_STAT_WIDTH]))
        h = max(1, int(stats[lbl_id, cv2.CC_STAT_HEIGHT]))
        comps.append({
            "label": lbl_id, "x0": x0, "y0": y0, "x1": x0 + w, "y1": y0 + h,
            "w": w, "h": h, "cx": float(centroids[lbl_id, 0]), "cy": float(centroids[lbl_id, 1]), "area": area,
        })
    return binary, label_map, comps


# Extracts OpenCV projection, bar, radical, and script layout cues for structural classification
# Params: cr is a tightly cropped 2D float32 equation region
# Returns: 1D float32 numpy array of layout features
def extract_opencv_layout_features(cr):
    h, w = max(1, cr.shape[0]), max(1, cr.shape[1])
    binary, label_map, comps = get_components(cr, thresh=0.22, min_area=4)
    total_ink = float(binary.sum()) + 1e-6

    # Compute 16-bin X/Y ink projections and count whitespace-separated runs
    x_proj = binary.mean(axis=0).astype(np.float32)
    y_proj = binary.mean(axis=1).astype(np.float32)
    proj_x16 = cv2.resize(x_proj[None, :], (16, 1), interpolation=cv2.INTER_AREA).ravel()
    proj_y16 = cv2.resize(y_proj[:, None], (1, 16), interpolation=cv2.INTER_AREA).ravel()
    x_runs = find_ink_runs(x_proj)
    y_runs = find_ink_runs(y_proj)

    # Detect horizontal fraction bars using OpenCV morphological opening
    best_bar = [0.0, 0.5, 0.0, 0.0, 0.0]
    best_score = -1.0
    for frac_len in (0.32, 0.52):
        klen = min(max(5, int(round(w * frac_len))), max(3, w - 2))
        if klen < 3:
            continue
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1)))
        n_open, _, o_stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        for i in range(1, n_open):
            x0, y0 = int(o_stats[i, cv2.CC_STAT_LEFT]), int(o_stats[i, cv2.CC_STAT_TOP])
            bw, bh = int(o_stats[i, cv2.CC_STAT_WIDTH]), max(1, int(o_stats[i, cv2.CC_STAT_HEIGHT]))
            w_ratio, aspect = bw / w, bw / bh
            if w_ratio < 0.28 or aspect < 2.8:
                continue
            sx0, sx1 = max(0, x0 - 2), min(w, x0 + bw + 2)
            ink_above = float(binary[:max(0, y0 - 1), sx0:sx1].sum()) / total_ink
            ink_below = float(binary[min(h, y0 + bh + 1):, sx0:sx1].sum()) / total_ink
            score = w_ratio + 2.0 * min(ink_above, ink_below)
            if score > best_score:
                best_score = score
                best_bar = [w_ratio, (y0 + 0.5 * bh) / h, ink_above, ink_below, min(aspect, 40.0) / 40.0]
    both_sides = 1.0 if (best_bar[2] > 0.04 and best_bar[3] > 0.04) else 0.0

    # Score whether a large outer blob forms a square-root roof enclosing smaller blobs
    sqrt_enclosure, sqrt_inside = 0.0, 0.0
    for c in comps:
        if len(comps) >= 2 and c["w"] > 0.60 * w and c["h"] > 0.58 * h:
            top_strip = (label_map == c["label"])[c["y0"]:min(h, c["y0"] + max(3, int(0.30 * c["h"]))), c["x0"]:c["x1"]]
            top_cov = float(top_strip.any(axis=0).mean()) if top_strip.size > 0 else 0.0
            inside = 0
            for q in comps:
                if q["label"] != c["label"]:
                    if (c["x0"] + 0.14 * c["w"] <= q["cx"] <= c["x1"] + 0.10 * c["w"]) and (c["y0"] + 0.10 * c["h"] <= q["cy"] <= c["y1"] + 0.15 * c["h"]):
                        inside += 1
            if inside > 0:
                sqrt_enclosure = max(sqrt_enclosure, top_cov)
                sqrt_inside = max(sqrt_inside, min(inside, 6) / 6.0)

    # Measure vertical shift and size ratio between leftmost run (base) and right runs (script/tail)
    shift_cy, height_ratio, right_bot_vs_mid, right_top_vs_mid, right_above_top, right_below_bot = 0.0, 1.0, 0.0, 0.0, 0.0, 0.0
    if len(x_runs) >= 2:
        lys = np.where(binary[:, x_runs[0][0]:x_runs[0][1]] > 0)[0]
        rys = np.where(binary[:, x_runs[1][0]:x_runs[-1][1]] > 0)[0]
        if len(lys) > 0 and len(rys) > 0:
            ly0, ly1, ry0, ry1 = float(lys.min()), float(lys.max()), float(rys.min()), float(rys.max())
            lh, rh = max(1.0, ly1 - ly0), max(1.0, ry1 - ry0)
            lcy, rcy = 0.5 * (ly0 + ly1), 0.5 * (ry0 + ry1)
            shift_cy = (rcy - lcy) / float(h)
            height_ratio = rh / lh
            right_bot_vs_mid = (ry1 - lcy) / lh
            right_top_vs_mid = (ry0 - lcy) / lh
            right_above_top = (ly0 - ry0) / float(h)
            right_below_bot = (ry1 - ly1) / float(h)

    # Compute ink share in each of the four image quadrants
    my, mx = h // 2, w // 2
    q_ul = float(binary[:my, :mx].sum()) / total_ink
    q_ur = float(binary[:my, mx:].sum()) / total_ink
    q_ll = float(binary[my:, :mx].sum()) / total_ink
    q_lr = float(binary[my:, mx:].sum()) / total_ink

    # Pack all scalar OpenCV layout cues into one vector
    scalars = np.array([
        np.log((w + 1e-3) / (h + 1e-3)), w / (w + h),
        min(len(comps), 12) / 12.0, min(len(x_runs), 10) / 10.0, min(len(y_runs), 6) / 6.0,
        1.0 if len(x_runs) == 1 else 0.0, 1.0 if len(y_runs) >= 3 else 0.0,
        best_bar[0], best_bar[1], best_bar[2], best_bar[3], best_bar[4], both_sides,
        sqrt_enclosure, sqrt_inside, shift_cy, np.clip(height_ratio, 0.0, 3.0) / 3.0,
        np.clip(right_bot_vs_mid, -2.0, 2.0) / 2.0, np.clip(right_top_vs_mid, -2.0, 2.0) / 2.0,
        right_above_top, right_below_bot, q_ul, q_ur, q_ll, q_lr, q_ur - q_lr,
    ], dtype=np.float32)
    return np.concatenate([proj_x16, proj_y16, scalars])


# Extracts K-Means silhouette + pixel + OpenCV layout features for structural Logistic Regression
# Params: img is a 2D float32 equation region, centroids is structural K-Means codebook
# Returns: 1D float32 feature vector
def extract_struct_features(img, centroids):
    # Crop tightly and blur a 48x48 silhouette so individual characters melt into layout blobs
    cr = crop_tight(img, threshold=0.12, margin=2)
    blurred = cv2.GaussianBlur(pad_to_square(cr, size=48, pad_fraction=0.08), (0, 0), sigmaX=1.5, sigmaY=1.5)
    if float(blurred.max()) > 1e-6:
        blurred = blurred / float(blurred.max())

    # Combine K-Means quantized silhouette, 16x16 blurred pixels, and OpenCV layout cues
    kmeans_feats = quantize_with_kmeans(blurred, centroids, patch_size=12, stride=6)
    pix16 = cv2.resize(blurred, (16, 16), interpolation=cv2.INTER_AREA).ravel()
    layout_feats = extract_opencv_layout_features(cr)
    return np.concatenate([kmeans_feats, pix16.astype(np.float32), layout_feats])


# Extracts a tight image crop containing only pixels where mask is True
# Params: img is a 2D float32 image, mask is a 2D boolean array, margin is border pixels
# Returns: 2D float32 cropped image
def mask_crop(img, mask, margin=2):
    # Find bounding box of True pixels in mask and copy only masked ink
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return np.zeros((4, 4), dtype=np.float32)
    y0, y1 = max(0, int(ys.min()) - margin), min(img.shape[0], int(ys.max()) + 1 + margin)
    x0, x1 = max(0, int(xs.min()) - margin), min(img.shape[1], int(xs.max()) + 1 + margin)
    out = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    sub_mask = mask[y0:y1, x0:x1]
    out[sub_mask] = img[y0:y1, x0:x1][sub_mask]
    return out


# Sort key helper returning (x0, y0) so components sort left-to-right
# Params: comp is a component dictionary from get_components
# Returns: (x0, y0) tuple
def component_sort_key(comp):
    return (comp["x0"], comp["y0"])


# Groups connected components whose horizontal x-intervals overlap into vertical columns
# Params: cr is a tightly cropped 2D float32 image
# Returns: list of group dicts containing labels, mask, crop, bbox coords, width, height, cx, cy
def group_x_components(cr):
    # Find all OpenCV connected components and sort them left-to-right
    _, label_map, comps = get_components(cr)
    if len(comps) == 0:
        return []
    comps_sorted = sorted(comps, key=component_sort_key)

    # Merge components whose horizontal [x0, x1] intervals overlap
    groups = []
    for c in comps_sorted:
        if len(groups) == 0:
            groups.append({"labels": [c["label"]], "y0": c["y0"], "x0": c["x0"], "y1": c["y1"], "x1": c["x1"]})
            continue
        prev = groups[-1]
        overlap = min(prev["x1"], c["x1"]) - max(prev["x0"], c["x0"])
        min_w = max(1, min(prev["x1"] - prev["x0"], c["w"]))
        is_contained = (c["x0"] >= prev["x0"] and c["x1"] <= prev["x1"])
        if overlap > 0 and (overlap >= 0.15 * min_w or is_contained):
            prev["labels"].append(c["label"])
            prev["y0"], prev["x0"] = min(prev["y0"], c["y0"]), min(prev["x0"], c["x0"])
            prev["y1"], prev["x1"] = max(prev["y1"], c["y1"]), max(prev["x1"], c["x1"])
        else:
            groups.append({"labels": [c["label"]], "y0": c["y0"], "x0": c["x0"], "y1": c["y1"], "x1": c["x1"]})

    # Attach mask, crop, dimensions, and center coordinates to every group
    for g in groups:
        mask = np.isin(label_map, g["labels"])
        g["mask"] = mask
        g["crop"] = mask_crop(cr, mask, margin=2)
        g["h"], g["w"] = max(1, g["y1"] - g["y0"]), max(1, g["x1"] - g["x0"])
        g["cx"], g["cy"] = 0.5 * (g["x0"] + g["x1"]), 0.5 * (g["y0"] + g["y1"])
    return groups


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


# Predicts the 6-class structural layout probabilities for one equation region
# Params: model is the proposal model dict, img is a 2D float32 region
# Returns: (best_struct_name, probabilities_array)
def predict_struct(model, img):
    # Extract K-Means silhouette + OpenCV layout features and run structural Logistic Regression
    feat = extract_struct_features(img, model["struct_centroids"])
    probs = model["struct_clf"].predict_proba(feat.reshape(1, -1))[0]
    return model["struct_classes"][int(np.argmax(probs))], probs


# Checks whether a horizontal bar with one blob above and below looks like a division sign
# Params: bar is the bar component dict, above and below are lists of component dicts, h is image height
# Returns: True if the geometry matches a compact \div symbol, else False
def looks_like_div_symbol(bar, above, below, h):
    if len(above) != 1 or len(below) != 1:
        return False
    a, b, bw = above[0], below[0], max(1, bar["w"])
    return (
        a["w"] < 0.42 * bw and b["w"] < 0.42 * bw
        and a["h"] < 0.30 * h and b["h"] < 0.30 * h
        and max(a["w"] / a["h"], a["h"] / a["w"]) < 2.6
        and max(b["w"] / b["h"], b["h"] / b["w"]) < 2.6
    )


# Splits a fraction into (numerator_crop, denominator_crop) using 3-cluster vertical K-Means
# Params: img is a 2D float32 region, model is the proposal model dict (used to protect \div)
# Returns: (num_crop, den_crop) tuple, or None if no valid fraction bar is found
def kmeans_split_fraction(img, model):
    # Find OpenCV connected components inside the region
    cr = crop_tight(img, threshold=0.14, margin=2)
    h, w = cr.shape[:2]
    binary, label_map, comps = get_components(cr)
    if len(comps) < 3:
        return None

    # Find the widest centered horizontal bar that has ink above and below it
    best_bar = None
    best_score = -1.0
    for c in comps:
        bw, bh, cy = c["w"], c["h"], c["cy"]
        if bw < 0.42 * w or (bw / bh) < 2.8 or cy < 0.14 * h or cy > 0.86 * h:
            continue
        x_cov = float((label_map == c["label"])[c["y0"]:c["y1"], c["x0"]:c["x1"]].any(axis=0).mean())
        if x_cov < 0.80:
            continue

        # Sort remaining blobs into above, below, or outside the bar span
        above, below = [], []
        inside_area, outside_area = 0, 0
        pad_x = max(4, int(0.12 * bw))
        for q in comps:
            if q["label"] == c["label"]:
                continue
            if c["x0"] - pad_x <= q["cx"] <= c["x1"] + pad_x:
                inside_area += q["area"]
                if q["cy"] < cy:
                    above.append(q)
                else:
                    below.append(q)
            else:
                outside_area += q["area"]

        if len(above) == 0 or len(below) == 0 or outside_area > 0.25 * max(1, inside_area):
            continue

        # Do not split a \div symbol into a fake fraction
        if looks_like_div_symbol(c, above, below, h):
            pred_sym, conf = predict_atomic(model, cr)
            if pred_sym == "\\div" and conf > 0.30:
                continue

        score = (bw / max(1, w)) * 2.0 + 0.5 * (1.0 - abs(cy / h - 0.5))
        if score > best_score:
            best_score = score
            best_bar = (c, above, below)

    # Use 3-cluster K-Means to partition the fraction into [numerator, bar, denominator]
    if best_bar is not None:
        bar_c, above, below = best_bar
        in_comps = above + [bar_c] + below
        feats = []
        for q in in_comps:
            side_flag = 0.0 if q["label"] == bar_c["label"] else (-1.5 if q["cy"] < bar_c["cy"] else 1.5)
            feats.append([q["cy"] / float(h), side_flag])

        above_y = float(np.mean([q["cy"] for q in above])) / float(h)
        below_y = float(np.mean([q["cy"] for q in below])) / float(h)
        init_centers = np.array([[above_y, -1.5], [bar_c["cy"] / float(h), 0.0], [below_y, 1.5]], dtype=np.float32)

        km = KMeans(n_clusters=3, init=init_centers, n_init=1, random_state=42)
        cids = km.fit_predict(np.array(feats, dtype=np.float32))
        order = np.argsort(km.cluster_centers_[:, 0])
        top_cluster, bot_cluster = int(order[0]), int(order[2])

        # Mask out top (numerator) and bottom (denominator) clusters
        num_labels = [in_comps[i]["label"] for i in range(len(in_comps)) if int(cids[i]) == top_cluster]
        den_labels = [in_comps[i]["label"] for i in range(len(in_comps)) if int(cids[i]) == bot_cluster]
        if len(num_labels) > 0 and len(den_labels) > 0:
            num_crop = mask_crop(cr, np.isin(label_map, num_labels), margin=3)
            den_crop = mask_crop(cr, np.isin(label_map, den_labels), margin=3)
            if num_crop.max() >= 0.15 and den_crop.max() >= 0.15:
                return num_crop, den_crop

    # Fallback: OpenCV horizontal opening if a stroke touches the fraction bar
    if len(comps) <= 4 and w <= 1.6 * h:
        pred_sym, conf = predict_atomic(model, cr)
        if pred_sym == "\\div" and conf > 0.25:
            return None

    klen = max(9, int(round(w * 0.45)))
    if klen < w:
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1)))
        n_open, _, o_stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        best_o, best_ow = -1, 0
        for oi in range(1, n_open):
            if int(o_stats[oi, cv2.CC_STAT_WIDTH]) > best_ow:
                best_ow = int(o_stats[oi, cv2.CC_STAT_WIDTH])
                best_o = oi
        if best_o != -1:
            oy0 = int(o_stats[best_o, cv2.CC_STAT_TOP])
            oy1 = oy0 + int(o_stats[best_o, cv2.CC_STAT_HEIGHT])
            ocy = 0.5 * (oy0 + oy1)
            if best_ow >= 0.50 * w and 0.18 * h < ocy < 0.82 * h:
                num_crop = crop_tight(cr[:max(1, oy0 - 1), :], threshold=0.14, margin=2)
                den_crop = crop_tight(cr[min(h - 1, oy1 + 1):, :], threshold=0.14, margin=2)
                if (num_crop > 0.2).sum() >= 10 and (den_crop > 0.2).sum() >= 10:
                    return num_crop, den_crop
    return None


# Detects an outer square-root radical and returns the cropped expression inside it
# Params: img is a 2D float32 region
# Returns: cropped 2D float32 radicand image, or None if no valid radical is found
def kmeans_split_sqrt(img):
    # Find OpenCV connected components
    cr = crop_tight(img, threshold=0.14, margin=2)
    h, w = cr.shape[:2]
    _, label_map, comps = get_components(cr)
    if len(comps) < 2:
        return None

    # Check each large blob for a radical roof on top, hook on the bottom-left, and open bottom-right
    best_inside = None
    best_score = -1.0
    for c in comps:
        pw, ph = c["w"], c["h"]
        if pw < 0.55 * w or ph < 0.52 * h:
            continue
        x0, y0, x1, y1 = c["x0"], c["y0"], c["x1"], c["y1"]
        comp_mask = (label_map == c["label"])

        right_top = comp_mask[y0:min(y1, y0 + max(3, int(round(0.32 * ph)))), x0 + int(0.25 * pw):x1]
        if right_top.size == 0 or float(right_top.any(axis=0).mean()) < 0.65:
            continue
        if not np.any(comp_mask[y0 + int(0.55 * ph):y1, x0:x0 + max(3, int(0.45 * pw))]):
            continue
        right_bot = comp_mask[y0 + int(0.45 * ph):y1, x0 + int(0.42 * pw):x1]
        if right_bot.size == 0 or float(right_bot.mean()) > 0.08:
            continue

        # Collect all smaller components enclosed underneath the radical roof
        inside_labels, inside_area, other_area = [], 0, 0
        for q in comps:
            if q["label"] == c["label"]:
                continue
            other_area += q["area"]
            if (x0 + 0.12 * pw <= q["cx"] <= x1 + 0.12 * pw) and (y0 + 0.08 * ph <= q["cy"] <= y1 + 0.25 * ph):
                inside_labels.append(q["label"])
                inside_area += q["area"]

        if len(inside_labels) > 0 and inside_area >= 0.70 * max(1, other_area):
            score = float(right_top.any(axis=0).mean()) * (pw / w) * (ph / h)
            if score > best_score:
                best_score = score
                best_inside = inside_labels

    if best_inside is None:
        return None

    # Subtract the radical stroke by keeping only the enclosed inner blobs
    body_crop = mask_crop(cr, np.isin(label_map, best_inside), margin=3)
    return body_crop if body_crop.max() >= 0.15 else None


# Splits an EXPONENT or SUBSCRIPT region into (base_crop, script_crop) using 2-cluster K-Means
# Params: img is a 2D float32 region, expected_kind is "EXPONENT" or "SUBSCRIPT"
# Returns: (base_crop, script_crop) tuple, or None if it cannot be split
def kmeans_split_script(img, expected_kind):
    # Group overlapping vertical strokes into horizontal columns
    cr = crop_tight(img, threshold=0.14, margin=2)
    h, w = max(1, cr.shape[0]), max(1, cr.shape[1])
    groups = group_x_components(cr)
    if len(groups) < 2:
        return None

    # Run 2-cluster K-Means on (vertical position, height, x position) to separate base vs script
    max_h = max(g["h"] for g in groups)
    feats = np.array([[g["cy"] / h, g["h"] / max_h, 0.35 * (g["cx"] / w)] for g in groups], dtype=np.float32)
    km = KMeans(n_clusters=2, n_init=5, random_state=42)
    cids = km.fit_predict(feats)
    c0_y, c1_y = float(km.cluster_centers_[0, 0]), float(km.cluster_centers_[1, 0])
    script_cid = (0 if c0_y < c1_y else 1) if expected_kind == "EXPONENT" else (0 if c0_y > c1_y else 1)

    # Walk backward from the rightmost group to find where the trailing script starts
    split_idx = None
    for idx in range(len(groups) - 1, 0, -1):
        if int(cids[idx]) == script_cid:
            split_idx = idx
        else:
            break

    # Fallback: split at the highest (EXPONENT) or lowest (SUBSCRIPT) group to the right of base
    if split_idx is None:
        cys = [g["cy"] for g in groups]
        split_idx = (int(np.argmin(cys[1:])) if expected_kind == "EXPONENT" else int(np.argmax(cys[1:]))) + 1

    # Merge masks on each side of split_idx into base_crop and script_crop
    base_mask = np.zeros_like(groups[0]["mask"])
    script_mask = np.zeros_like(groups[0]["mask"])
    for g in groups[:split_idx]:
        base_mask = base_mask | g["mask"]
    for g in groups[split_idx:]:
        script_mask = script_mask | g["mask"]

    base_crop = mask_crop(cr, base_mask, margin=2)
    script_crop = mask_crop(cr, script_mask, margin=2)
    if base_crop.max() < 0.15 or script_crop.max() < 0.15:
        return None
    return base_crop, script_crop


# Checks whether an x-group looks like a flat horizontal operator such as '-' or '='
# Params: g is an x-group dict, median_h is the median height across all x-groups
# Returns: True if flat operator, else False
def is_flat_operator(g, median_h):
    return (g["h"] < 0.42 * median_h) and (g["w"] / max(1, g["h"]) > 1.35)


# Checks whether the next x-group sits in the superscript or subscript position of a base group
# Params: base and cand are x-group dicts, median_h is median group height
# Returns: "EXPONENT", "SUBSCRIPT", or None
def check_script_relation(base, cand, median_h):
    if is_flat_operator(base, median_h) or is_flat_operator(cand, median_h):
        return None
    bh = max(1.0, float(base["h"]))
    if (cand["x0"] - base["x1"]) > 1.35 * max(bh, median_h) or cand["h"] > 0.96 * bh:
        return None
    if cand["cy"] < base["y0"] + 0.34 * bh and cand["y1"] < base["y1"] - 0.32 * bh and cand["y0"] < base["y0"] + 0.16 * bh:
        return "EXPONENT"
    if cand["cy"] > base["y0"] + 0.64 * bh and cand["y0"] > base["y0"] + 0.30 * bh and cand["y1"] > base["y1"] + 0.10 * bh:
        return "SUBSCRIPT"
    return None


# Checks whether a following x-group continues an exponent or subscript chain (like '+1' in x^{n+1})
# Params: base, prev_script, and nxt are x-group dicts; kind is "EXPONENT" or "SUBSCRIPT"
# Returns: True if nxt stays in the same script band, else False
def continues_script(base, prev_script, nxt, kind):
    bh, sh = max(1.0, float(base["h"])), max(1.0, float(prev_script["h"]))
    if nxt["h"] > 0.85 * bh or (nxt["x0"] - prev_script["x1"]) > 1.8 * max(sh, 0.6 * bh):
        return False
    if abs(nxt["cy"] - prev_script["cy"]) > 0.55 * max(sh, 0.35 * bh):
        return False
    if kind == "EXPONENT":
        return (nxt["cy"] < base["y0"] + 0.34 * bh) and (nxt["y1"] < base["y1"] - 0.34 * bh)
    return (nxt["cy"] > base["y0"] + 0.64 * bh) and (nxt["y0"] > base["y0"] + 0.32 * bh)


# Splits a horizontal sequence into ordered chunks using 1D horizontal K-Means clustering
# Params: img is a 2D float32 sequence region, model is the proposal model dict
# Returns: list of 2D float32 chunk crops ordered left-to-right
def kmeans_split_sequence(img, model):
    # Group vertically overlapping strokes first so fractions, '=', and '\sqrt' stay intact
    cr = crop_tight(img, threshold=0.14, margin=2)
    groups = group_x_components(cr)
    if len(groups) <= 1:
        return [cr]

    # Run 1D horizontal K-Means over group x-centers to partition and order chunks left-to-right
    xs = np.array([[g["cx"]] for g in groups], dtype=np.float32)
    km = KMeans(n_clusters=len(groups), init=xs, n_init=1, random_state=42)
    cids = km.fit_predict(xs)
    ordered_groups = []
    for cid in np.argsort(km.cluster_centers_[:, 0]):
        for i in range(len(groups)):
            if int(cids[i]) == int(cid):
                ordered_groups.append(groups[i])

    # Walk left-to-right and keep any base + exponent/subscript chain bundled in one chunk
    median_h = float(np.median([g["h"] for g in ordered_groups]))
    non_base_ops = {"+", "-", "=", "\\ast", "\\div", "("}
    non_script_ops = {"+", "-", "=", "\\ast", "\\div", "(", ")"}
    chunks = []
    i = 0

    while i < len(ordered_groups):
        g = ordered_groups[i]
        rel = None
        if not is_flat_operator(g, median_h) and i + 1 < len(ordered_groups):
            rel = check_script_relation(g, ordered_groups[i + 1], median_h)

        # Verify with atomic Logistic Regression that operators and inline 'y' are not falsely attached
        if rel is not None and len(g["labels"]) <= 3:
            sym_g, conf_g = predict_atomic(model, g["crop"])
            if sym_g in non_base_ops and conf_g > 0.45:
                rel = None
        if rel is not None and len(ordered_groups[i + 1]["labels"]) <= 3:
            nxt = ordered_groups[i + 1]
            sym_n, conf_n = predict_atomic(model, nxt["crop"])
            if sym_n in non_script_ops and conf_n > 0.35:
                rel = None
            elif rel == "SUBSCRIPT" and sym_n == "y" and conf_n > 0.35 and nxt["y0"] < g["y0"] + 0.58 * g["h"]:
                rel = None

        # Bundle base + script tokens into one crop, or emit the single chunk
        if rel is not None:
            comb_mask = g["mask"] | ordered_groups[i + 1]["mask"]
            prev_sc = ordered_groups[i + 1]
            j = i + 2
            while j < len(ordered_groups) and continues_script(g, prev_sc, ordered_groups[j], rel):
                comb_mask = comb_mask | ordered_groups[j]["mask"]
                prev_sc = ordered_groups[j]
                j += 1
            chunks.append(mask_crop(cr, comb_mask, margin=2))
            i = j
        else:
            chunks.append(g["crop"])
            i += 1
    return chunks


# Builds a recursive parse tree using structural Logistic Regression and K-Means splitters
# Params: model is the proposal model dict, img is a 2D float32 crop, depth is current recursion depth
# Returns: node dictionary with kind, symbol, top_k, and children
def build_parse_tree(model, img, depth=0):
    # Stop cleanly on empty crops or excessive recursion depth
    cr = crop_tight(img, threshold=0.14, margin=2)
    if cr.max() < 0.15 or depth > 8:
        return {"kind": "EMPTY", "symbol": "", "top_k": [], "children": []}

    # Base case: a single connected blob goes directly to atomic Logistic Regression
    _, _, comps = get_components(cr)
    if len(comps) <= 1:
        top_k = predict_atomic_top_k(model, cr, k=5)
        return {"kind": "ATOMIC", "symbol": top_k[0][0], "top_k": top_k, "children": []}

    # Guard rule: >= 4 blobs or >= 2 horizontal columns cannot be a single atomic symbol
    forbid_atomic = (len(comps) >= 4) or (len(group_x_components(cr)) >= 2)

    # Ask structural Logistic Regression for ranked layout probabilities and try each split in order
    _, probs = predict_struct(model, cr)
    for idx in np.argsort(probs)[::-1]:
        stype = model["struct_classes"][int(idx)]

        if stype == "ATOMIC":
            if forbid_atomic:
                continue
            top_k = predict_atomic_top_k(model, cr, k=5)
            return {"kind": "ATOMIC", "symbol": top_k[0][0], "top_k": top_k, "children": []}

        elif stype == "FRACTION":
            frac = kmeans_split_fraction(cr, model)
            if frac is not None:
                num_node = build_parse_tree(model, frac[0], depth + 1)
                den_node = build_parse_tree(model, frac[1], depth + 1)
                return {"kind": "FRACTION", "symbol": "", "top_k": [], "children": [num_node, den_node]}

        elif stype == "SQRT":
            inside_crop = kmeans_split_sqrt(cr)
            if inside_crop is not None:
                inside_node = build_parse_tree(model, inside_crop, depth + 1)
                return {"kind": "SQRT", "symbol": "", "top_k": [], "children": [inside_node]}

        elif stype == "EXPONENT" or stype == "SUBSCRIPT":
            script_split = kmeans_split_script(cr, stype)
            if script_split is not None:
                base_node = build_parse_tree(model, script_split[0], depth + 1)
                script_node = build_parse_tree(model, script_split[1], depth + 1)
                return {"kind": stype, "symbol": "", "top_k": [], "children": [base_node, script_node]}

        elif stype == "SEQUENCE":
            chunks = kmeans_split_sequence(cr, model)
            if len(chunks) > 1:
                children = []
                for ch_crop in chunks:
                    children.append(build_parse_tree(model, ch_crop, depth + 1))
                return {"kind": "SEQUENCE", "symbol": "", "top_k": [], "children": children}

    # Final fallback if no structural split matched
    top_k = predict_atomic_top_k(model, cr, k=5)
    return {"kind": "ATOMIC", "symbol": top_k[0][0], "top_k": top_k, "children": []}


# Looks up a symbol's probability inside an ATOMIC node's top-k guesses
# Params: node is a parse tree node dict, target_sym is the symbol string to look up
# Returns: probability float (0.0 if not in top_k)
def get_candidate_prob(node, target_sym):
    for sym, prob in node["top_k"]:
        if sym == target_sym:
            return prob
    return 0.0


# Applies rule-based contextual math inference rules bottom-up across the parse tree
# Params: node is a parse tree node dict, parent_kind is the parent node's layout kind
# Returns: None (updates node symbols in place)
def apply_inference_rules(node, parent_kind="ROOT"):
    # Apply rules to child nodes first (bottom-up forward chaining)
    for child in node["children"]:
        apply_inference_rules(child, parent_kind=node["kind"])

    digits_and_vars = set("0123456789abcenxyz")
    invalid_unary_ops = {"=", "\\div", "\\ast", "\\cdot"}

    # Rule 1: A standalone exponent or subscript cannot be a binary operator
    if node["kind"] == "ATOMIC" and parent_kind in ("EXPONENT", "SUBSCRIPT") and node["symbol"] in invalid_unary_ops:
        for sym, prob in node["top_k"]:
            if sym in digits_and_vars and prob >= 0.02:
                node["symbol"] = sym
                break

    # Sequence-level rules
    if node["kind"] == "SEQUENCE" and len(node["children"]) > 0:
        children = node["children"]

        # Rule 2: A sequence cannot start with a binary operator like '=', '\div', '\ast', or '\cdot'
        first = children[0]
        if first["kind"] == "ATOMIC" and first["symbol"] in invalid_unary_ops:
            for sym, prob in first["top_k"]:
                if (sym in digits_and_vars or sym == "(") and prob >= 0.02:
                    first["symbol"] = sym
                    break

        # Rule 3: Balance unmatched parentheses using Logistic Regression's top-k probabilities
        open_idxs = [i for i in range(len(children)) if children[i]["kind"] == "ATOMIC" and children[i]["symbol"] == "("]
        close_idxs = [i for i in range(len(children)) if children[i]["kind"] == "ATOMIC" and children[i]["symbol"] == ")"]

        if len(open_idxs) > len(close_idxs):
            best_node, best_p = None, 0.02
            for i in range(open_idxs[-1] + 2, len(children)):
                c = children[i]
                if c["kind"] == "ATOMIC" and c["symbol"] in ("1", "7", "c", "b", "y", "("):
                    if get_candidate_prob(c, ")") > best_p:
                        best_p = get_candidate_prob(c, ")")
                        best_node = c
            if best_node is not None:
                best_node["symbol"] = ")"
        elif len(close_idxs) > len(open_idxs):
            best_node, best_p = None, 0.02
            for i in range(0, max(0, close_idxs[0] - 1)):
                c = children[i]
                if c["kind"] == "ATOMIC" and c["symbol"] in ("1", "c", ")"):
                    if get_candidate_prob(c, "(") > best_p:
                        best_p = get_candidate_prob(c, "(")
                        best_node = c
            if best_node is not None:
                best_node["symbol"] = "("


# Applies explicit LaTeX formatting rules to convert a parse tree into a LaTeX string
# Params: node is a parse tree node dict
# Returns: formatted LaTeX string
def format_latex_rules(node):
    kind = node["kind"]

    # Base formatting rules for empty and atomic nodes
    if kind == "EMPTY":
        return ""
    if kind == "ATOMIC":
        return node["symbol"]

    # Structural formatting rules for fractions, roots, scripts, and sequences
    if kind == "FRACTION" and len(node["children"]) == 2:
        return "\\frac{" + format_latex_rules(node["children"][0]) + "}{" + format_latex_rules(node["children"][1]) + "}"
    if kind == "SQRT" and len(node["children"]) == 1:
        return "\\sqrt{" + format_latex_rules(node["children"][0]) + "}"
    if kind == "EXPONENT" and len(node["children"]) == 2:
        base = format_latex_rules(node["children"][0])
        exp = format_latex_rules(node["children"][1])
        return base + "^{" + exp + "}" if exp != "" else base
    if kind == "SUBSCRIPT" and len(node["children"]) == 2:
        base = format_latex_rules(node["children"][0])
        sub = format_latex_rules(node["children"][1])
        return base + "_{" + sub + "}" if sub != "" else base

    # SEQUENCE formatting rule: join formatted children left-to-right
    parts = []
    for child in node["children"]:
        parts.append(format_latex_rules(child))
    return "".join(parts)


# Recursively parses an equation crop into LaTeX using the proposal pipeline
# Params: model is the proposal model dict, img is a 2D float32 image, depth is current recursion depth
# Returns: predicted LaTeX string
def parse_equation(model, img, depth=0):
    # Build recursive parse tree, run contextual inference rules, and format into LaTeX
    tree = build_parse_tree(model, img, depth=depth)
    apply_inference_rules(tree, parent_kind="ROOT")
    return format_latex_rules(tree)


# Predicts the LaTeX string for either a file path or an already-loaded 2D numpy image
# Params: model is the proposal model dict, image_or_path is a filepath string or 2D numpy array
# Returns: predicted LaTeX string
def predict_equation(model, image_or_path):
    if isinstance(image_or_path, str):
        img = load_image(image_or_path)
    else:
        img = image_or_path.astype(np.float32)
    return parse_equation(model, img, depth=0)


# Trains K-Means quantizers and both Logistic Regression classifiers on load_dataset_simple
# Params: atomic_per_class is training glyphs per symbol, struct_per_class is training crops per layout
# Returns: model dictionary ready to save, test, or predict
def train_model(atomic_per_class=800, struct_per_class=400):
    t_start = time.time()

    # Load both datasets from load_dataset_simple.py
    print("Loading datasets from load_dataset_simple.py ...", flush=True)
    atomic_ds = load_atomic_dataset(atomic_per_class)
    struct_ds = load_struct_dataset(struct_per_class)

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

    # Fit structural K-Means codebook (K=64), extract features, and train Structural Logistic Regression
    print("Fitting Structural K-Means codebook (K=64) and training Logistic Regression ...", flush=True)
    t0 = time.time()
    struct_centroids = fit_kmeans_codebook(struct_ds["X_train"], 48, 12, 6, 64, 1.5, is_atomic=False)
    X_struct_list = []
    for img in struct_ds["X_train"]:
        X_struct_list.append(extract_struct_features(img, struct_centroids))
    X_struct_train = np.vstack(X_struct_list)
    y_struct_train = struct_ds["y_train"]

    struct_clf = Pipeline([("scaler", StandardScaler()), ("logreg", LogisticRegression(C=0.2, max_iter=500, solver="lbfgs"))])
    struct_clf.fit(X_struct_train, y_struct_train)
    print(f"  Structural Logistic Regression trained in {time.time() - t0:.1f}s", flush=True)
    print(f"Total training time: {time.time() - t_start:.1f}s", flush=True)

    return {
        "atomic_clf": atomic_clf,
        "struct_clf": struct_clf,
        "atomic_centroids": atomic_centroids,
        "struct_centroids": struct_centroids,
        "atomic_classes": list(ATOMIC_CLASSES),
        "struct_classes": list(STRUCT_CLASSES),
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


# Splits a LaTeX string into canonical tokens so '*' matches '\ast'
# Params: latex is a LaTeX string
# Returns: list of token strings
def tokenize_latex(latex):
    # Walk character by character, grouping backslash commands into single tokens
    tokens = []
    i = 0
    while i < len(latex):
        c = latex[i]
        if c.isspace():
            i += 1
        elif c == "\\":
            j = i + 1
            while j < len(latex) and latex[j].isalpha():
                j += 1
            tokens.append(latex[i:j])
            i = j
        elif c == "*":
            tokens.append("\\ast")
            i += 1
        else:
            tokens.append(c)
            i += 1
    return tokens


# Computes Levenshtein edit distance between two token lists
# Params: seq_a and seq_b are lists of token strings
# Returns: integer minimum edit distance
def edit_distance(seq_a, seq_b):
    m, n = len(seq_a), len(seq_b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n]


# Evaluates a proposal model on held-out atomic glyphs, structural layouts, and full equations
# Params: model is the proposal model dict, atomic_per_class/struct_per_class match dataset splits
# Returns: dictionary containing atomic_acc, struct_acc, exact_match, and ter
def test_model(model, atomic_per_class=800, struct_per_class=400):
    # Load held-out test splits from load_dataset_simple.py
    atomic_ds = load_atomic_dataset(atomic_per_class)
    struct_ds = load_struct_dataset(struct_per_class)

    # 1. Evaluate Atomic Logistic Regression on held-out real symbols
    X_atom_test = []
    for i in range(len(atomic_ds["X_test"])):
        X_atom_test.append(extract_atomic_features(atomic_ds["X_test"][i], atomic_ds["raw_wh_test"][i], model["atomic_centroids"]))
    atomic_acc = float((model["atomic_clf"].predict(np.vstack(X_atom_test)) == atomic_ds["y_test"]).mean())

    # 2. Evaluate Structural Logistic Regression on held-out 6-class layouts
    X_struct_test = []
    for img in struct_ds["X_test"]:
        X_struct_test.append(extract_struct_features(img, model["struct_centroids"]))
    struct_acc = float((model["struct_clf"].predict(np.vstack(X_struct_test)) == struct_ds["y_test"]).mean())

    # 3. Evaluate full recursive proposal pipeline on held-out non-ATOMIC equations (len <= 35)
    t0 = time.time()
    n_eq, n_exact, total_edits, total_tokens = 0, 0, 0, 0
    by_struct = {}

    for i in range(len(struct_ds["X_test"])):
        meta = struct_ds["meta_test"][i]
        st = meta["structure"]
        if st == "ATOMIC" or len(meta["latex"]) > 35:
            continue

        pred_toks = tokenize_latex(predict_equation(model, struct_ds["X_test"][i]))
        true_toks = tokenize_latex(meta["latex"])
        is_exact = ("".join(pred_toks) == "".join(true_toks))

        n_eq += 1
        total_edits += edit_distance(pred_toks, true_toks)
        total_tokens += max(1, len(true_toks))
        if is_exact:
            n_exact += 1
        if st not in by_struct:
            by_struct[st] = [0, 0]
        by_struct[st][0] += 1
        if is_exact:
            by_struct[st][1] += 1

    elapsed = time.time() - t0
    exact_match = n_exact / max(1, n_eq)
    ter = total_edits / max(1, total_tokens)
    ms_per_eq = (elapsed / max(1, n_eq)) * 1000.0

    # Print summary table matching p5b_pipeline.py
    print("\n=== Proposal Pipeline Evaluation Results ===")
    print(f"Atomic Held-Out Acc     : {atomic_acc * 100:.2f}% ({len(atomic_ds['y_test'])} symbols)")
    print(f"Structural Held-Out Acc : {struct_acc * 100:.2f}% ({len(struct_ds['y_test'])} layouts)")
    print(f"Full Equation ExactMatch: {exact_match * 100:.1f}% ({n_exact}/{n_eq} equations)")
    print(f"Full Equation TER       : {ter * 100:.1f}% ({ms_per_eq:.1f} ms/eq)")
    for st in sorted(by_struct.keys()):
        cnt, hits = by_struct[st]
        print(f"  {st:10s}: {hits / max(1, cnt) * 100:5.1f}% EM ({hits}/{cnt})")

    return {"atomic_acc": atomic_acc, "struct_acc": struct_acc, "exact_match": exact_match, "ter": ter}


# Parses CLI arguments to train, save, load, test, or predict with the proposal pipeline
# Params: none (reads sys.argv)
# Returns: None
def main():
    parser = argparse.ArgumentParser(description="Standalone Proposal Handwritten Math to LaTeX Pipeline")
    parser.add_argument("--train", action="store_true", help="Train a new proposal model")
    parser.add_argument("--save", type=str, default="proposal_model.pkl", help="Where to save a trained model")
    parser.add_argument("--load", type=str, default="", help="Load an existing model from disk")
    parser.add_argument("--test", action="store_true", help="Evaluate the model on held-out test sets")
    parser.add_argument("--predict", type=str, default="", help="Predict LaTeX for one image file")
    parser.add_argument("--atomic-per-class", type=int, default=800, help="Atomic training images per class")
    parser.add_argument("--struct-per-class", type=int, default=400, help="Structural training images per class")
    args = parser.parse_args()

    # Either train a new model or load an existing one from disk
    if args.train:
        model = train_model(args.atomic_per_class, args.struct_per_class)
        save_model(model, args.save)
    elif args.load:
        model = load_model(args.load)
    else:
        parser.print_help()
        return

    # Run evaluation or single-image prediction if requested
    if args.test:
        test_model(model, args.atomic_per_class, args.struct_per_class)
    if args.predict:
        print("Predicted LaTeX:", predict_equation(model, args.predict))


if __name__ == "__main__":
    main()
