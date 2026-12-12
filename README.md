# RecursiveHandwrittenToLaTeX

Authors: Eric Chu, Janani Ramadass  
Course: COMP 3106 (Group 45) - Handwritten Math to LaTeX Using AI

## Overview

RecursiveHandwrittenToLaTeX is an AI system that converts images of handwritten math expressions into LaTeX code. It recognizes individual symbols and 2D spatial layouts (fractions, exponents, subscripts, square roots, and sequences) and transcribes both simple and nested expressions without solving them.

Rather than using a deep neural network, the system parses expressions recursively like a syntax tree. An image is classified as either a single atomic symbol or a composite layout that is split into sub-images and classified again until only atomic symbols remain, then reassembled into LaTeX.

Example recursive breakdown of `(x / (2 + y)) / (e^x - 2)`:
- `(x / (2 + y)) / (e^x - 2)` -> `FRACTION` -> split into numerator and denominator
- `x / (2 + y)` -> `FRACTION` -> numerator `x` (`ATOMIC`), denominator `2 + y` (`SEQUENCE` -> `2`, `+`, `y`)
- `e^x - 2` -> `SEQUENCE` -> `e^x` (`EXPONENT` -> base `e`, script `x`), `-`, `2`

Supported classes:
- 26 Atomic classes: digits `0-9`, variables `a b c e n x y z`, operators `+`, `-`, `\ast`, `\cdot`, `\div`, `=`, and parentheses `(`, `)`
- 6 Structural layout classes: `ATOMIC`, `SEQUENCE`, `FRACTION`, `EXPONENT`, `SUBSCRIPT`, `SQRT`

## AI Methods and Pipelines

Both pipelines share the same recursive divide-and-conquer structure, a physical guard (blocking `ATOMIC` when a crop has 4+ blobs or 2+ horizontal columns), and a `\div` check so division signs are not split as fractions.

1. Proposal Pipeline (`prop_model.py`, saved as `prop_model.pkl`, ~193 KB)
- K-Means quantization: learns MiniBatchKMeans stroke-patch (`K=96` on 8x8 atomic patches, `K=64` on 12x12 blurred layout patches) with soft triangle activation and 1x1 + 2x2 spatial pyramid pooling, combined with downsampled pixels and OpenCV layout features.
- Recursive Logistic Regression: multinomial Logistic Regression (`lbfgs`) for 26-class atomic symbols (773 features, validated with 5-fold stratified cross-validation) and 6-class structural layouts (634 features).
- K-Means-assisted splitters: 3-cluster vertical K-Means for fractions, 2-cluster K-Means for exponents/subscripts, 1D horizontal K-Means for sequences, plus radical roof detection.
- Rule-based inference engine: builds an explicit parse tree storing top-5 atomic candidates per leaf, runs bottom-up grammar rules (fixing invalid binary operators in scripts or sequence starts and balancing unmatched parentheses), and formats the tree into LaTeX.

2. SVM Pipeline (`svm_model.py`, saved as `svm_model.pkl`, ~39.8 MB)
- Atomic classifier: 428 handcrafted features (fine 8x8 and coarse 16x16 HOG, aspect ratios, 4x4 grid, 16-bin X/Y projections, connected-component topology, Euler hole count, skeleton length/endpoints/junctions, symmetry, and Hu moments) fed into `StandardScaler -> RBF-SVC (C=8.0)`.
- Structural classifier: 418 features on a blurred 64x64 silhouette (blurred HOG, 8x8 density map, horizontal bar template matching and morphological opening, projections, radical enclosure, script shifts, and quadrant ink shares) fed into `StandardScaler -> Clip[-4, 4] -> PCA(95% variance) -> RBF-SVC (C=8.0)`.
- Geometric/morphological splitters using `scikit-image` connected components, emitting LaTeX directly during recursion.

## Repository Files

- `HandwrittenToLatexApp.py`: Tkinter desktop GUI using Pillow and Matplotlib. Lets you load an image, optionally drag-select a crop box, run either model, preview typeset LaTeX in memory with zoom controls, and edit or copy the LaTeX text.
- `load_dataset_simple.py`: Dataset loader with `load_atomic_dataset()` and `load_struct_dataset()`. Downloads, filters, parses/rasterizes InkML strokes, harmonizes stroke thickness across sources, applies training-only affine augmentation, and caches processed data under `data/`.
- `prop_model.py`: Training, 5-fold CV, evaluation, and recursive inference code for the Proposal pipeline (K-Means + Logistic Regression + Rule-Based Engine).
- `prop_model.pkl`: Pre-trained Proposal model (~193 KB).
- `svm_model.py`: Training, evaluation, and recursive inference code for the HOG + Topology + Clip/PCA + RBF-SVM pipeline.
- `svm_model.pkl`: Pre-trained SVM model (~39.8 MB).
- `requirements.txt`: Python 3.12 dependency list (`numpy`, `opencv-python`, `scikit-image`, `scikit-learn`, `Pillow`, `matplotlib`, `torch`, `torchvision`).

## Datasets and Preprocessing

`load_dataset_simple.py` combines five public datasets with leakage-free train/test splits:
- MNIST and EMNIST ByClass (digits and letters `a, b, c, e, n, x, y, z`, with `.T` transpose to fix EMNIST orientation)
- HASYv2 (math symbols and operators, with writer-disjoint 80/20 splits for named users)
- CROHME+ and MathWriting 2024 (InkML stroke XML files filtered to the supported vocabulary and rendered to antialiased grayscale images)

All atomic glyphs are normalized via `_normalize_glyph` (tight crop, 32x32 center pad, skeletonization, 3x3 elliptical dilation, and light Gaussian blur, with dot preservation for `\cdot`) so stroke thickness is consistent across datasets and user drawings.

## Setup and Installation

Requires Python 3.12+ and Tkinter (for the desktop GUI).

Windows (PowerShell or Command Prompt):
```powershell
# Optional: create and activate a virtual environment
py -3.12 -m venv venv
.\venv\Scripts\activate

# Install dependencies
py -3.12 -m pip install -r requirements.txt
```
On Windows, Tkinter is included with the official python.org installer (make sure "tcl/tk and IDLE" is checked during installation). If `py` is not recognized, use `python` instead of `py -3.12`.

macOS / Linux:
```bash
# Optional: create and activate a virtual environment
python3.12 -m venv venv
source venv/bin/activate

# Install dependencies
python3.12 -m pip install -r requirements.txt
```
If Tkinter is missing on macOS or Linux:
- macOS (Homebrew): `brew install python-tk@3.12`
- Debian / Ubuntu: `sudo apt install python3.12-tk`

Note: `torch` and `torchvision` are only needed if you retrain models from scratch (to download MNIST/EMNIST). Running the GUI or `--predict` with the included `.pkl` files does not require downloading datasets.

## How to Use

### 1. Run the Desktop GUI

Run from the repo root so the app finds `svm_model.pkl` and `prop_model.pkl`:

Windows:
```powershell
py -3.12 HandwrittenToLatexApp.py
```

macOS / Linux:
```bash
python3.12 HandwrittenToLatexApp.py
```

Using the GUI:
1. Click `Choose Image...` (or click the empty canvas) to open a PNG/JPG image.
2. Optionally drag a box on the image to crop a single equation. Hold `Shift` or check `Lock 1:1 square` for a square crop, or click `Clear Selection` to use the full image.
3. Click `Convert ->` to grayscale, invert white-paper backgrounds, normalize peak ink, and run the model.
4. Check the live rendered preview (`A-` / `A+` changes font size) and edit or copy the LaTeX from the editor box.

Switching models in the GUI:  
Both models are loaded in `main()` of `HandwrittenToLatexApp.py` (lines 603-607). `svm_model` is active by default; swap the commented line in `predict_on_model` to use `prop_model`:
```python
def predict_on_model(image):
    #return svm_model.predict_equation(model1, np.asarray(image))
    return prop_model.predict_equation(model2, np.asarray(image))
```

### 2. Run from the Command Line

Both `svm_model.py` and `prop_model.py` accept the same flags (use `py -3.12` on Windows or `python3.12` on macOS/Linux):

```bash
# Predict LaTeX on a single image
python3.12 svm_model.py  --load svm_model.pkl  --predict path/to/equation.png
python3.12 prop_model.py --load prop_model.pkl --predict path/to/equation.png

# Evaluate a saved model on held-out test sets
python3.12 svm_model.py  --load svm_model.pkl  --test
python3.12 prop_model.py --load prop_model.pkl --test

# Train and save a new model (auto-downloads and caches datasets in data/)
python3.12 svm_model.py  --train --save svm_model.pkl
python3.12 prop_model.py --train --save prop_model.pkl

# Optional: set per-class sample counts (defaults: 800 atomic, 400 struct)
python3.12 prop_model.py --train --save prop_model.pkl --atomic-per-class 800 --struct-per-class 400 --test
```

### 3. Use the Dataset Loader in Python

```python
from load_dataset_simple import load_atomic_dataset, load_struct_dataset

atomic = load_atomic_dataset(images_per_class=800)  # 26-class 32x32 harmonized glyphs
struct = load_struct_dataset(images_per_class=400)  # 6-class variable-size equation images
```

## Validation and Evaluation Metrics

Validation follows the project proposal using 5-fold stratified cross-validation on atomic training data (`prop_model.py`) and strict hold-out evaluation on unseen symbols and multi-symbol equations (`len(latex) <= 35`).

Running `--test` reports:
- Atomic Held-Out Accuracy: accuracy across unseen single symbols (26 classes)
- Structural Held-Out Accuracy: accuracy across unseen top-level equation layouts (6 classes)
- Full-Equation Exact Match (EM): percentage of equations whose predicted LaTeX token sequence matches ground truth exactly
- Token Error Rate (TER): token-level Levenshtein edit distance (insertions, deletions, substitutions) divided by total ground-truth tokens, plus per-structure Exact Match breakdowns and ms/equation latency

## Project Milestones

- Week 1 (Nov. 09 - Nov. 15): Process training data; train and validate model to identify math atomics (e.g., `x`, `y`, `12`, `+`, `-`).
- Week 2 (Nov. 16 - Nov. 22): Train and validate model to identify basic complex structures (e.g., `1/3`, `x^2`).
- Week 3 (Nov. 23 - Nov. 29): Create the recursive model to identify nested complex structures.
- Week 4 (Nov. 30 - Dec. 06): Train and validate model to identify the components that make up an equation.
- Week 5 (Dec. 07 - Dec. 11): Evaluation, project demonstration, implementation, and report.
