# ==============================================================================
# URDU HANDWRITING ALPHABET RECOGNITION - TRAINING PIPELINE
# Auto-converted from Alphabet_Recognize.ipynb
# Supports VS Code Interactive mode via '# %%' cell boundaries
# ==============================================================================

# %% [Cell 2]
# ── Standard & third-party imports ───────────────────────────────────────────
import os, cv2, json, pickle, random, warnings
import numpy as np
from pathlib import Path
from collections import Counter
import albumentations as A
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf

warnings.filterwarnings('ignore')

# ── HARD REQUIREMENT: Fix all random seeds for reproducibility ────────────────
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)
random.seed(RANDOM_STATE)

# ── Configuration ─────────────────────────────────────────────────────────────
IMG_SIZE     = 64        # All images resized to 64x64
TARGET_TRAIN = 1500       # Augment training set to ~750 images
DATASET_DIR  = 'Dataset' # Root folder — each subfolder = one class label
OUTPUT_DIR   = 'data'    # Output folder for .npy files
TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15      # TEST = 1 - 0.70 - 0.15 = 0.15
VALID_EXTS   = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}

os.makedirs(OUTPUT_DIR, exist_ok=True)
print('Imports OK | Seeds fixed | Output dir ready')


# %% [Cell 4]
# DATASET NOTE: Only 191 images across 37 classes (~5/class).
# This is extremely small; augmentation is essential to avoid overfitting.

def load_images_from_folder(dataset_dir):
    """
    Load all images from subfolders where each subfolder name = class label.
    Returns raw BGR images (OpenCV format) and their string labels.
    """
    dataset_path = Path(dataset_dir)
    class_dirs = sorted([d for d in dataset_path.iterdir() if d.is_dir()])
    if not class_dirs:
        raise ValueError('No class subfolders found in Dataset/')

    images, labels = [], []
    print(f'[LOAD] {len(class_dirs)} classes found')
    print('-' * 45)
    for cd in class_dirs:
        paths = [p for p in cd.iterdir() if p.suffix.lower() in VALID_EXTS]
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                print(f'  [WARN] Skipping: {p.name}')
                continue
            images.append(img)
            labels.append(cd.name)
        print(f'  {cd.name:>14s}  ->  {len(paths)} images')
    print('-' * 45)
    print(f'[LOAD] Total: {len(images)} images loaded')
    return images, labels

images, labels = load_images_from_folder(DATASET_DIR)


# %% [Cell 6]
def print_distribution(labels, title):
    """Print class distribution as a simple bar chart."""
    counts = Counter(labels)
    total  = sum(counts.values())
    print(f'\n=== {title} (total: {total}) ===')
    for cls in sorted(counts):
        print(f'  {cls:>14s}  {counts[cls]:>3d}  {"#" * counts[cls]}')
    print('=' * 40)


def split_dataset(images, labels, train_ratio=0.70, val_ratio=0.15, rs=42):
    """
    Stratified split BEFORE augmentation.
    CRITICAL: Augmented copies of train images must NEVER leak into val/test.
    Stratification ensures each class is proportionally represented in all splits.
    """
    n_classes = len(set(labels))
    n_total = len(images)
    
    # Ensure we have at least 1 sample per class in test and val (stratify requirement)
    test_ratio = 1.0 - train_ratio - val_ratio
    n_test = max(n_classes, int(n_total * test_ratio))
    n_val = max(n_classes, int(n_total * val_ratio))

    # Step 1: Carve out test set
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        images, labels, test_size=n_test, stratify=labels, random_state=rs)

    # Step 2: Split remainder into train and val
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=n_val, stratify=y_tmp, random_state=rs)

    print(f'[SPLIT] Train: {len(X_train)} ({len(X_train)/n_total*100:.1f}%) | '
          f'Val: {len(X_val)} ({len(X_val)/n_total*100:.1f}%) | '
          f'Test: {len(X_test)} ({len(X_test)/n_total*100:.1f}%)')
    return X_train, X_val, X_test, y_train, y_val, y_test


# Show original distribution before splitting
print_distribution(labels, 'ORIGINAL Dataset')

X_train_o, X_val, X_test, y_train_o, y_val, y_test = split_dataset(
    images, labels, TRAIN_RATIO, VAL_RATIO, RANDOM_STATE)

print_distribution(y_train_o, 'TRAIN — Before Augmentation')


# %% [Cell 8]
def build_and_save_label_encoder(all_labels, output_dir):
    """
    Fit LabelEncoder on all string labels and save as:
      - label_encoder.pkl : sklearn object (for Tasks 2-7 predict pipelines)
      - classes.json      : human-readable class->index map (for inference UIs)
    Sorting ensures DETERMINISTIC, CONSISTENT mapping across all tasks.
    """
    le = LabelEncoder()
    le.fit(sorted(set(all_labels)))  # sorted -> deterministic class ordering

    with open(os.path.join(output_dir, 'label_encoder.pkl'), 'wb') as f:
        pickle.dump(le, f)

    class_map = {cls: int(i) for i, cls in enumerate(le.classes_)}
    with open(os.path.join(output_dir, 'classes.json'), 'w', encoding='utf-8') as f:
        json.dump(class_map, f, ensure_ascii=False, indent=2)

    print(f'[ENCODE] {len(le.classes_)} classes saved to label_encoder.pkl + classes.json')
    print(f'  Classes: {list(le.classes_)}')
    return le


le = build_and_save_label_encoder(labels, OUTPUT_DIR)

# Encode val/test labels now (train labels encoded after augmentation)
y_val_enc  = le.transform(y_val)
y_test_enc = le.transform(y_test)


# %% [Cell 10]
def build_augmentation_pipeline():
    """
    Albumentations augmentation pipeline. Applied to TRAINING SET ONLY.
    Val and test sets receive NO augmentation — original images only.

    Transforms chosen:
      Rotate +-15deg       : natural handwriting angle variation
      ShiftScaleRotate     : position (+/-10%) and zoom (0.1-0.2) invariance
      Affine shear         : mimics slanted/cursive handwriting style
      RandomBrightnessContrast : compensates for varying mobile-camera lighting
      GaussNoise           : simulates sensor noise in mobile-camera images
      HorizontalFlip       : INTENTIONALLY EXCLUDED — flipping Urdu letters
                             changes their identity (letters are asymmetric)
    """
    return A.Compose([
        A.Rotate(limit=15, p=0.8),
        A.ShiftScaleRotate(shift_limit=0.10, scale_limit=(-0.2, 0.2),
                           rotate_limit=0, p=0.7),
        A.Affine(shear=(-10, 10), p=0.6),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
        A.GaussNoise(var_limit=(5.0, 25.0), p=0.5),
        # NO HorizontalFlip — Urdu letter shapes are NOT horizontally symmetric
    ])


def augment_training_set(X_train, y_train, target_total=750, rs=42):
    """
    Augment training set until total reaches ~target_total images.
    Each class gets an equal share: target_total // n_classes images.
    Original images are always kept; augmented copies fill the remainder.
    """
    np.random.seed(rs)
    random.seed(rs)
    transform  = build_augmentation_pipeline()
    class_imgs = {}
    for img, lbl in zip(X_train, y_train):
        class_imgs.setdefault(lbl, []).append(img)

    n_classes      = len(class_imgs)
    per_cls_target = target_total // n_classes
    print(f'[AUGMENT] {len(X_train)} original -> ~{target_total} total '
          f'({per_cls_target}/class x {n_classes} classes)')

    X_aug, y_aug = [], []
    for lbl, imgs in sorted(class_imgs.items()):
        X_aug.extend(imgs)
        y_aug.extend([lbl] * len(imgs))
        needed = max(0, per_cls_target - len(imgs))
        for _ in range(needed):
            src = random.choice(imgs)
            X_aug.append(transform(image=src)['image'])
            y_aug.append(lbl)

    print(f'[AUGMENT] Done — {len(X_aug)} total training images')
    return X_aug, y_aug


X_train, y_train = augment_training_set(X_train_o, y_train_o, TARGET_TRAIN, RANDOM_STATE)
print_distribution(y_train, 'TRAIN — After Augmentation')

# Encode augmented training labels
y_train_enc = le.transform(y_train)


# %% [Cell 12]
def preprocess_svm(images, img_size=64):
    """
    SVM Preprocessing Pipeline — outputs flat float32 feature vectors.

    Step 1 | Grayscale conversion
      WHY: Letter shape (not color) distinguishes Urdu alphabets.
           Grayscale reduces input from 3 channels to 1, cutting feature dim by 3x.

    Step 2 | Gaussian blur (5x5, sigma=1)
      WHY: Suppresses high-frequency sensor noise BEFORE thresholding.
           Without this, noise creates spurious binary regions after Otsu.

    Step 3 | Otsu thresholding (BINARY_INV)
      WHY: Automatically finds the optimal ink/paper threshold — no manual tuning.
           INV makes ink=255 (foreground white) and background=0.

    Step 4 | Morphological dilation (3x3, 1 iter)
      WHY: Connects broken ink strokes common in mobile-camera handwriting photos.

    Step 5 | Morphological erosion (3x3, 1 iter)
      WHY: Removes small noise dots introduced by dilation. Dilation+Erosion = Closing.

    Step 6 | Resize to 64x64
      WHY: SVM requires a fixed-length feature vector. INTER_AREA reduces aliasing.

    Step 7 | Flatten + Normalize to [0,1]
      WHY: SVM operates on 1D vectors. Normalization prevents large pixel values
           from dominating the kernel computation.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    X = []
    for img in images:
        # Step 1: Grayscale
        gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
        # Step 2: Gaussian blur — denoise before thresholding
        blurred = cv2.GaussianBlur(gray, (5, 5), sigmaX=1)
        # Step 3: Otsu threshold — automatic binarization, ink=255
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Step 4: Dilation — connect broken strokes
        dilated  = cv2.dilate(binary, kernel, iterations=1)
        # Step 5: Erosion — remove noise blobs (net result = morphological closing)
        cleaned  = cv2.erode(dilated, kernel, iterations=1)
        # Step 6: Resize to fixed 64x64
        resized  = cv2.resize(cleaned, (img_size, img_size), interpolation=cv2.INTER_AREA)
        # Step 7: Flatten and normalize to [0,1]
        X.append(resized.astype(np.float32).flatten() / 255.0)
    return np.array(X, dtype=np.float32)


print('[SVM] Preprocessing...')
X_train_svm = preprocess_svm(X_train, IMG_SIZE)
X_val_svm   = preprocess_svm(X_val,   IMG_SIZE)
X_test_svm  = preprocess_svm(X_test,  IMG_SIZE)
print(f'  Train: {X_train_svm.shape} | Val: {X_val_svm.shape} | Test: {X_test_svm.shape}')


# %% [Cell 14]
def preprocess_cnn(images, img_size=64):
    """
    CNN Preprocessing Pipeline — outputs (H, W, 3) float32 image tensors.

    Step 1 | Resize to 64x64
      WHY: Fixed spatial resolution required by Conv2D input layers.
           INTER_AREA used for downscaling (less aliasing than INTER_LINEAR).

    Step 2 | BGR -> RGB conversion
      WHY: OpenCV loads images in BGR order; Keras/TensorFlow expects RGB.
           Skipping this would cause channel-order mismatch during training.

    Step 3 | Light Gaussian denoising (3x3 kernel, sigma=0.8)
      WHY: Reduces mobile-camera sensor noise while preserving edge sharpness.
           Small kernel/sigma is intentional — CNNs can learn residual noise
           features, so over-smoothing would destroy discriminative information.

    Step 4 | Normalize to [0, 1]
      WHY: Keeps pixel values in a gradient-friendly range during backprop.
           Prevents vanishing/exploding gradients from large raw pixel values.

    NOTE: NO binarization — CNNs benefit from full grayscale/color gradient
    information for feature learning (unlike SVMs which need binary features).
    """
    X = []
    for img in images:
        # Step 1: Resize to fixed 64x64
        resized  = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
        # Step 2: BGR -> RGB (OpenCV default is BGR; TF/Keras expects RGB)
        rgb      = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB) if resized.ndim == 3 \
                   else cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        # Step 3: Light Gaussian denoising — preserve edges, reduce sensor noise
        denoised = cv2.GaussianBlur(rgb, (3, 3), sigmaX=0.8)
        # Step 4: Normalize to [0,1] — stable gradient flow during training
        X.append(denoised.astype(np.float32) / 255.0)
    return np.array(X, dtype=np.float32)


print('[CNN] Preprocessing...')
X_train_cnn = preprocess_cnn(X_train, IMG_SIZE)
X_val_cnn   = preprocess_cnn(X_val,   IMG_SIZE)
X_test_cnn  = preprocess_cnn(X_test,  IMG_SIZE)
print(f'  Train: {X_train_cnn.shape} | Val: {X_val_cnn.shape} | Test: {X_test_cnn.shape}')


# %% [Cell 16]
def save_arrays(out_dir, **kwargs):
    """Save numpy arrays as .npy files and print their shapes."""
    print(f'[SAVE] Writing .npy files to "{out_dir}"')
    for name, arr in kwargs.items():
        path = os.path.join(out_dir, f'{name}.npy')
        np.save(path, arr)
        print(f'  {name}.npy  shape={arr.shape}  dtype={arr.dtype}')


save_arrays(
    OUTPUT_DIR,
    # SVM arrays (flat vectors)
    X_train_svm = X_train_svm,
    X_val_svm   = X_val_svm,
    X_test_svm  = X_test_svm,
    # CNN arrays (image tensors)
    X_train_cnn = X_train_cnn,
    X_val_cnn   = X_val_cnn,
    X_test_cnn  = X_test_cnn,
    # Labels (shared by both pipelines)
    y_train     = y_train_enc,
    y_val       = y_val_enc,
    y_test      = y_test_enc,
)

print(f"""
{'='*55}
  Task 1 Complete — Summary
{'='*55}
  Classes         : {len(le.classes_)}
  Original images : {len(images)}
  Train (aug)     : {len(X_train)}
  Val  (original) : {len(X_val)}
  Test (original) : {len(X_test)}
  SVM feature dim : {X_train_svm.shape[1]}
  CNN input shape : {X_train_cnn.shape[1:]}
  Output dir      : {os.path.abspath(OUTPUT_DIR)}
{'='*55}
All .npy files and label mappings saved. Ready for Tasks 2-7.
""")


# %% [Cell 19]
# ── HOG & Raw Pixel Feature Extraction Module ───────────────────────────────
from skimage.feature import hog

# Load arrays saved in Task 1
X_train_svm = np.load(os.path.join(OUTPUT_DIR, 'X_train_svm.npy'))
X_val_svm   = np.load(os.path.join(OUTPUT_DIR, 'X_val_svm.npy'))
X_test_svm  = np.load(os.path.join(OUTPUT_DIR, 'X_test_svm.npy'))
y_train     = np.load(os.path.join(OUTPUT_DIR, 'y_train.npy'))
y_val       = np.load(os.path.join(OUTPUT_DIR, 'y_val.npy'))
y_test      = np.load(os.path.join(OUTPUT_DIR, 'y_test.npy'))

def extract_hog_features(X_flat, img_size=64):
    """
    Extracts HOG feature vectors from flattened 1D image arrays.
    Reshapes internally to 2D image coordinates to compute gradient histograms.
    
    Design decisions:
      - orientations=9: captures directional angular strokes accurately
      - pixels_per_cell=(8,8): captures local stroke patterns without losing fine dot details
      - cells_per_block=(2,2): local block normalization reduces lighting variations
    """
    hog_features = []
    for row in X_flat:
        img_2d = row.reshape(img_size, img_size)
        feat = hog(
            img_2d,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm='L2-Hys',
            visualize=False
        )
        hog_features.append(feat)
    return np.array(hog_features, dtype=np.float32)

print('[HOG] Extracting training, validation, and test HOG features...')
X_train_hog = extract_hog_features(X_train_svm)
X_val_hog   = extract_hog_features(X_val_svm)
X_test_hog  = extract_hog_features(X_test_svm)

# Raw pixel representation is already flattened and normalized from Task 1
X_train_raw = X_train_svm
X_val_raw   = X_val_svm
X_test_raw  = X_test_svm

print(f'HOG feature dimensionality: {X_train_hog.shape[1]} details per image')
print(f'Raw pixel feature dimensionality: {X_train_raw.shape[1]} pixels per image')


# %% [Cell 21]
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

# ── Hard Requirement: Fixed Random Seed 42 ──────────────────────────────────
svm_base = SVC(kernel='rbf', random_state=RANDOM_STATE)

# Define tuning grid parameter space
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1]
}

print('[TUNING] Running 5-fold GridSearchCV on HOG-SVM...')
grid_search = GridSearchCV(
    estimator=svm_base,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)
grid_search.fit(X_train_hog, y_train)

best_params = grid_search.best_params_
print(f'\n[TUNING] Grid Search Complete!')
print(f'  Best Hyperparameters found: {best_params}')
print(f'  Best Cross-Validation Score: {grid_search.best_score_:.4f}')


# %% [Cell 23]
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ── 1. Train Best HOG SVM ───────────────────────────────────────────────────
best_hog_svm = SVC(
    kernel='rbf',
    C=best_params['C'],
    gamma=best_params['gamma'],
    random_state=RANDOM_STATE
)
best_hog_svm.fit(X_train_hog, y_train)

# ── 2. Train Raw Pixel SVM (Baseline) ───────────────────────────────────────
raw_pixel_svm = SVC(kernel='rbf', C=10.0, gamma='scale', random_state=RANDOM_STATE)
raw_pixel_svm.fit(X_train_raw, y_train)

# ── 3. Evaluation on Held-Out Test Set ──────────────────────────────────────
y_pred_hog = best_hog_svm.predict(X_test_hog)
y_pred_raw = raw_pixel_svm.predict(X_test_raw)

acc_hog = accuracy_score(y_test, y_pred_hog)
acc_raw = accuracy_score(y_test, y_pred_raw)

print('=' * 65)
print(f'TEST SET EVALUATION RESULTS:')
print(f'  - Tuned HOG-SVM Test Accuracy : {acc_hog * 100:.2f}%')
print(f'  - Raw Pixel-SVM Test Accuracy : {acc_raw * 100:.2f}%')
print('=' * 65)

print('\nDetailed HOG-SVM Classification Report:')
print(classification_report(y_test, y_pred_hog, target_names=le.classes_))

# ── 4. Confusion Matrix Heatmap ─────────────────────────────────────────────
plt.figure(figsize=(14, 12))
cm = confusion_matrix(y_test, y_pred_hog)
sns.heatmap(
    cm, 
    annot=True, 
    fmt='d', 
    cmap='Blues', 
    xticklabels=le.classes_, 
    yticklabels=le.classes_
)
plt.title('Tuned HOG-SVM Confusion Matrix on Test Set')
plt.ylabel('True Class')
plt.xlabel('Predicted Class')
plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, 'svm_confusion_matrix.png')
plt.savefig(cm_path, dpi=300)
plt.show()
print(f'[VIS] Confusion matrix saved -> {cm_path}')

# ── 5. Serialize Best Model ─────────────────────────────────────────────────
model_path = os.path.join(OUTPUT_DIR, 'best_svm_model.pkl')
joblib.dump(best_hog_svm, model_path)
print(f'[SAVE] Serialized HOG-SVM model -> {model_path}')


# %% [Cell 25]
# ── OPTION B: PCA FEATURE COMPRESSION + SVM ─────────────────────────────────
from sklearn.decomposition import PCA

print('\n[PCA] Initializing PCA with 50 components...')
pca = PCA(n_components=50, random_state=RANDOM_STATE)

# Fit and transform training HOG features, transform val/test HOG features
X_train_hog_pca = pca.fit_transform(X_train_hog)
X_val_hog_pca   = pca.transform(X_val_hog)
X_test_hog_pca  = pca.transform(X_test_hog)

print(f'  Train PCA shape : {X_train_hog_pca.shape}')
print(f'  Val PCA shape   : {X_val_hog_pca.shape}')
print(f'  Test PCA shape  : {X_test_hog_pca.shape}')

# Save the PCA transformer so we can apply the identical mapping at inference time
pca_path = os.path.join(OUTPUT_DIR, 'pca_transformer.pkl')
joblib.dump(pca, pca_path)
print(f'[SAVE] Serialized PCA transformer -> {pca_path}')

# Run 5-fold grid search to find optimal hyperparameters for PCA-SVM
pca_svm_base = SVC(kernel='rbf', random_state=RANDOM_STATE)
param_grid_pca = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1]
}

print('[TUNING] Running 5-fold GridSearchCV on PCA-SVM...')
grid_search_pca = GridSearchCV(
    estimator=pca_svm_base,
    param_grid=param_grid_pca,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)
grid_search_pca.fit(X_train_hog_pca, y_train)

best_params_pca = grid_search_pca.best_params_
print(f'\n[TUNING] Grid Search on PCA-SVM Complete!')
print(f'  Best Hyperparameters found: {best_params_pca}')
print(f'  Best Cross-Validation Score: {grid_search_pca.best_score_:.4f}')

# Train the best PCA-SVM model on the entire training set
best_pca_svm = SVC(
    kernel='rbf',
    C=best_params_pca['C'],
    gamma=best_params_pca['gamma'],
    random_state=RANDOM_STATE
)
best_pca_svm.fit(X_train_hog_pca, y_train)

# Save the best PCA-SVM model
pca_svm_path = os.path.join(OUTPUT_DIR, 'best_pca_svm_model.pkl')
joblib.dump(best_pca_svm, pca_svm_path)
print(f'[SAVE] Serialized PCA-SVM model -> {pca_svm_path}')

# Quick evaluation on the held-out test set
y_pred_pca_svm = best_pca_svm.predict(X_test_hog_pca)
acc_pca_svm = accuracy_score(y_test, y_pred_pca_svm)
print(f'[EVAL] PCA-SVM Test Accuracy: {acc_pca_svm * 100:.2f}%\n')


# %% [Cell 29]
# Load arrays saved in Task 1
X_train_cnn = np.load(os.path.join(OUTPUT_DIR, 'X_train_cnn.npy'))
X_val_cnn   = np.load(os.path.join(OUTPUT_DIR, 'X_val_cnn.npy'))
X_test_cnn  = np.load(os.path.join(OUTPUT_DIR, 'X_test_cnn.npy'))

num_classes = len(le.classes_)
print(f'[LOAD] Loaded CNN image tensors:')
print(f'  Train shapes : {X_train_cnn.shape} | Labels: {y_train.shape}')
print(f'  Val shapes   : {X_val_cnn.shape} | Labels: {y_val.shape}')
print(f'  Test shapes  : {X_test_cnn.shape} | Labels: {y_test.shape}')
print(f'  Total target classes: {num_classes}')


# %% [Cell 31]
from tensorflow.keras import Sequential, layers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

def build_custom_cnn(input_shape=(64, 64, 3), num_classes=37):
    """
    Constructs a robust custom CNN model with architectural safety blocks.
    
    Design rationale:
      - Conv2D + BatchNorm: speeds up training convergence and stabilizes learning gradients
      - MaxPool2D: reduces spatial representation dimensions while maintaining translation invariance
      - Dropout(0.4): provides robust regularization given the small size of the original dataset
      - Softmax Dense Output: maps structural final feature vectors to categorical probability distributions
    """
    model = Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        
        # Block 2
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        
        # Block 3
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        
        # Global Pooling and Regularization Dense layers
        layers.Flatten(),
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

custom_cnn = build_custom_cnn(num_classes=num_classes)
custom_cnn.summary()


# %% [Cell 33]
# Setup robust training callbacks to prevent overfitting
callbacks_custom = [
    EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=4,
        min_lr=1e-6,
        verbose=1
    )
]

print('[TRAIN] Training Custom CNN model...')
history_custom = custom_cnn.fit(
    X_train_cnn, y_train,
    validation_data=(X_val_cnn, y_val),
    epochs=50,
    batch_size=32,
    callbacks=callbacks_custom,
    verbose=1
)

# Save model
custom_cnn_path = os.path.join(OUTPUT_DIR, 'custom_cnn.h5')
custom_cnn.save(custom_cnn_path)
print(f'[SAVE] Custom CNN model saved to -> {custom_cnn_path}')


# %% [Cell 35]
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model

def build_mobilenetv2_model(input_shape=(64, 64, 3), num_classes=37):
    """
    Constructs the MobileNetV2 model leveraging pre-trained ImageNet weights.
    Initially freezes the base and appends a customized classifier head.
    """
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False  # Freeze ImageNet base layer parameter updates
    
    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(0.4)(x)
    output = layers.Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=output)
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return base_model, model

base_model, mobilenet_model = build_mobilenetv2_model(num_classes=num_classes)

# ── Stage 1: Train Head only (10 Epochs) ────────────────────────────────────
print('[TL-STAGE 1] Training MobileNetV2 custom head...')
history_tl_head = mobilenet_model.fit(
    X_train_cnn, y_train,
    validation_data=(X_val_cnn, y_val),
    epochs=10,
    batch_size=32,
    verbose=1
)

# ── Stage 2: Fine-Tuning top 30 layers at very low learning rate ─────────────
print('\n[TL-STAGE 2] Unfreezing top 30 layers and starting fine-tuning...')
base_model.trainable = True
# Freeze all layers except the top 30
for layer in base_model.layers[:-30]:
    layer.trainable = False

mobilenet_model.compile(
    optimizer=Adam(learning_rate=1e-5),  # very slow LR to avoid wiping base features
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

callbacks_mobilenet = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-7, verbose=1)
]

history_tl_fine = mobilenet_model.fit(
    X_train_cnn, y_train,
    validation_data=(X_val_cnn, y_val),
    epochs=35,
    batch_size=32,
    callbacks=callbacks_mobilenet,
    verbose=1
)

# Save model
mobilenet_path = os.path.join(OUTPUT_DIR, 'mobilenetv2.h5')
mobilenet_model.save(mobilenet_path)
print(f'[SAVE] Fine-tuned MobileNetV2 model saved to -> {mobilenet_path}')


# %% [Cell 37]
def plot_training_history(history, title, save_filename):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax1.set_title(f'{title} - Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Loss
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_title(f'{title} - Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, save_filename)
    plt.savefig(save_path, dpi=300)
    plt.show()
    print(f'[VIS] Learning curves saved -> {save_path}')

# 1. Plot Custom CNN History
plot_training_history(history_custom, 'Custom CNN', 'custom_cnn_curves.png')

# 2. Plot MobileNetV2 Fine-tuning Stage History
plot_training_history(history_tl_fine, 'MobileNetV2 Fine-Tuning', 'mobilenetv2_curves.png')


# %% [Cell 39]
from sklearn.metrics import classification_report, accuracy_score

def evaluate_nn_model(model, X_test, y_test, model_name):
    preds = model.predict(X_test)
    pred_classes = np.argmax(preds, axis=1)
    
    acc = accuracy_score(y_test, pred_classes)
    print('=' * 65)
    print(f'Test Results for {model_name}:')
    print(f'  Accuracy : {acc * 100:.2f}%')
    print('=' * 65)
    print(classification_report(y_test, pred_classes, target_names=le.classes_))
    return pred_classes

# Evaluate custom CNN
_ = evaluate_nn_model(custom_cnn, X_test_cnn, y_test, 'Custom CNN')

# Evaluate MobileNetV2
_ = evaluate_nn_model(mobilenet_model, X_test_cnn, y_test, 'MobileNetV2 Fine-Tuned')


# %% [Cell 41]
# ── OPTION A: FEW-SHOT LEARNING (SIAMESE NETWORKS) ──────────────────────────
import tensorflow.keras.backend as K
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input

# Define our custom L1 distance layer for clean serialization
@tf.keras.utils.register_keras_serializable(package="Custom")
class L1Dist(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    def call(self, inputs):
        return tf.math.abs(inputs[0] - inputs[1])

def make_pairs(X, y):
    """
    Generates balanced positive and negative pairs from images and labels.
    For each image, we find one positive pair (same class) and one negative pair (different class).
    """
    num_classes = len(np.unique(y))
    class_indices = [np.where(y == i)[0] for i in range(num_classes)]
    
    pair_images1 = []
    pair_images2 = []
    pair_labels = []
    
    # Use a local random instance initialized with seed to be 100% reproducible
    rng = np.random.default_rng(RANDOM_STATE)
    
    for idx in range(len(X)):
        current_image = X[idx]
        label = y[idx]
        
        # Positive pair (same class)
        pos_idx = rng.choice(class_indices[label])
        while pos_idx == idx and len(class_indices[label]) > 1:
            pos_idx = rng.choice(class_indices[label])
            
        pair_images1.append(current_image)
        pair_images2.append(X[pos_idx])
        pair_labels.append(1.0)
        
        # Negative pair (different class)
        neg_label = rng.choice([i for i in range(num_classes) if i != label])
        neg_idx = rng.choice(class_indices[neg_label])
        
        pair_images1.append(current_image)
        pair_images2.append(X[neg_idx])
        pair_labels.append(0.0)
        
    return [np.array(pair_images1, dtype=np.float32), np.array(pair_images2, dtype=np.float32)], np.array(pair_labels, dtype=np.float32)

def build_embedding_network(input_shape=(64, 64, 3)):
    """
    Shared feature extractor (Embedding network).
    Outputs a 128D feature embedding vector.
    """
    base = Sequential([
        layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        
        layers.Flatten(),
        layers.Dense(128, activation=None)
    ], name="embedding_network")
    return base

def build_siamese_network(input_shape=(64, 64, 3)):
    """
    Siamese similarity network using the shared embedding base.
    """
    input_a = Input(shape=input_shape, name="input_a")
    input_b = Input(shape=input_shape, name="input_b")
    
    embedding_net = build_embedding_network(input_shape)
    
    feat_a = embedding_net(input_a)
    feat_b = embedding_net(input_b)
    
    # Compute L1 distance between embeddings
    l1_distance = L1Dist(name="l1_distance")([feat_a, feat_b])
    
    # Similarity prediction
    output = layers.Dense(1, activation='sigmoid', name="similarity_output")(l1_distance)
    
    model = Model(inputs=[input_a, input_b], outputs=output, name="siamese_network")
    return model

print('[SIAMESE] Generating pairs for train and validation...')
pair_train_x, pair_train_y = make_pairs(X_train_cnn, y_train)
pair_val_x, pair_val_y     = make_pairs(X_val_cnn, y_val)

print(f'  Train pairs shape : {pair_train_x[0].shape} (pairs: {len(pair_train_y)})')
print(f'  Val pairs shape   : {pair_val_x[0].shape} (pairs: {len(pair_val_y)})')

# Initialize and compile Siamese model
siamese_model = build_siamese_network((64, 64, 3))
siamese_model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
siamese_model.summary()

# Training callbacks
callbacks_siamese = [
    EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
]

print('[TRAIN] Training Siamese Network...')
history_siamese = siamese_model.fit(
    pair_train_x, pair_train_y,
    validation_data=(pair_val_x, pair_val_y),
    epochs=20,
    batch_size=32,
    callbacks=callbacks_siamese,
    verbose=1
)

# Save Siamese model
siamese_model_path = os.path.join(OUTPUT_DIR, 'siamese_model.h5')
siamese_model.save(siamese_model_path)
print(f'[SAVE] Serialized Siamese model to -> {siamese_model_path}')

# Construct the 1-shot support set
print('[SIAMESE] Constructing 1-shot support set...')
support_images_raw = []
support_labels = []

# Iterating in sorted order of string classes
for class_name in le.classes_:
    for idx, lbl in enumerate(y_train_o):
        if lbl == class_name:
            support_images_raw.append(X_train_o[idx])
            support_labels.append(class_name)
            break

support_images_cnn = preprocess_cnn(support_images_raw, IMG_SIZE)
support_labels_enc = le.transform(support_labels)

print(f'  Support set constructed with {len(support_images_cnn)} classes.\n')


# %% [Cell 44]
import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Fix seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def generate_gradcam_heatmap(model, img_array, class_idx, last_conv_layer_name=None):
    """
    Computes the Grad-CAM heatmap for a given input image and class index.
    
    How it works (Robust Step-by-Step Layer Forwarding):
      1. Locate the last convolutional layer dynamically if not explicitly specified.
      2. Walk the input tensor sequentially through each layer of the model under a GradientTape.
      3. Capture and watch the intermediate tensor activation at the target convolutional layer.
      4. Compute the gradients of the target class activation with respect to this captured feature map.
      5. Apply global average pooling over the gradients to compute spatial channel weights.
      6. Linearly blend the feature channels, pass through ReLU, and normalize to range [0, 1].
    """
    # If no conv layer name is provided, locate the last Conv2D layer automatically
    if last_conv_layer_name is None:
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer_name = layer.name
                break
    
    # Convert input to float32 tensor
    img_tensor = tf.convert_to_tensor(np.expand_dims(img_array, axis=0), dtype=tf.float32)
    
    with tf.GradientTape() as tape:
        x = img_tensor
        conv_output = None
        # Walk through layers sequentially. This is 100% robust to Sequential model compilation states.
        for layer in model.layers:
            x = layer(x, training=False)
            if layer.name == last_conv_layer_name:
                conv_output = x
                # Make sure tape explicitly watches this layer activation
                tape.watch(conv_output)
        
        # Predicted target logit score
        loss = x[:, class_idx]
        
    # Compute gradients of the loss with respect to output feature map
    grads = tape.gradient(loss, conv_output)
    
    # Pool the gradients globally (spatial average per feature map channel)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Multiply each channel in the feature map by its pooled gradient importance weight
    conv_outputs = conv_output[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # Apply ReLU to retain only positive contributions, and normalize to [0, 1]
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if max_val > 0.0:
        heatmap = heatmap / max_val
        
    return heatmap.numpy()

print('[GRAD-CAM] Robust sequential Grad-CAM function initialized and ready.')


# %% [Cell 46]
# Load model saved in Task 3
custom_cnn = tf.keras.models.load_model(os.path.join(OUTPUT_DIR, 'custom_cnn.h5'))

# Predict on all test samples to select examples
y_probs = custom_cnn.predict(X_test_cnn)
y_preds = np.argmax(y_probs, axis=1)

# Find a mix of 5 examples from 5 different classes (incorporating both correct and incorrect predictions)
selected_indices = []
selected_classes = set()

# Find correct predictions first
for idx in range(len(y_test)):
    true_label = y_test[idx]
    pred_label = y_preds[idx]
    if true_label == pred_label and true_label not in selected_classes:
        selected_indices.append((idx, True))
        selected_classes.add(true_label)
    if len(selected_indices) >= 4:
        break

# Attempt to find at least one misclassified example from an unseen class to show honest evaluation
for idx in range(len(y_test)):
    true_label = y_test[idx]
    pred_label = y_preds[idx]
    if true_label != pred_label and true_label not in selected_classes:
        selected_indices.append((idx, False))
        selected_classes.add(true_label)
        break

# fallback if no incorrect predictions were found or selected classes is still small
if len(selected_indices) < 5:
    for idx in range(len(y_test)):
        true_label = y_test[idx]
        if true_label not in selected_classes:
            selected_indices.append((idx, y_test[idx] == y_preds[idx]))
            selected_classes.add(true_label)
        if len(selected_indices) >= 5:
            break

print(f'[GRAD-CAM] Selected indices for visualization: {[idx for idx, _ in selected_indices]}')

# ── Generate Grid Figure ────────────────────────────────────────────────────
fig, axes = plt.subplots(len(selected_indices), 2, figsize=(10, 3 * len(selected_indices)))

for i, (idx, is_correct) in enumerate(selected_indices):
    img = X_test_cnn[idx]
    true_cls_idx = y_test[idx]
    pred_cls_idx = y_preds[idx]
    
    true_name = le.classes_[true_cls_idx]
    pred_name = le.classes_[pred_cls_idx]
    
    # Generate raw heatmap
    heatmap = generate_gradcam_heatmap(custom_cnn, img, pred_cls_idx)
    
    # Resize and map to jet colormap
    heatmap_resized = cv2.resize(heatmap, (64, 64))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    
    # Blend heatmap color with raw image
    # original image is float32 [0, 1]; convert to uint8 [0, 255] for blending
    original_uint8 = np.uint8(255 * img)
    blended = cv2.addWeighted(original_uint8, 0.6, heatmap_color, 0.4, 0)
    
    # Plot original image
    axes[i, 0].imshow(img)
    axes[i, 0].set_title(f'Original (Class: {true_name})')
    axes[i, 0].axis('off')
    
    # Plot Grad-CAM overlay
    axes[i, 1].imshow(blended)
    status = "CORRECT" if is_correct else "MISCLASSIFIED"
    axes[i, 1].set_title(f'Pred: {pred_name} ({status})')
    axes[i, 1].axis('off')

plt.tight_layout()
gradcam_save_path = os.path.join(OUTPUT_DIR, 'gradcam_results.png')
plt.savefig(gradcam_save_path, dpi=300)
plt.show()
print(f'[GRAD-CAM] Visualization grid saved -> {gradcam_save_path}')


# %% [Cell 48 — Task 8: Frozen Pre-trained CNN + SVM Hybrid Approach]
# ==============================================================================
# TASK 8 — FROZEN PRE-TRAINED CNN + SVM  (The Hybrid Approach)
#
# Architecture:
#   Input image (64x64x3)
#     → MobileNetV2 base  (ALL layers FROZEN, ImageNet weights — no updates)
#     → GlobalAveragePooling2D  → 1280-D embedding vector
#     → StandardScaler          → unit-variance normalization
#     → SVM (RBF kernel)        → class prediction
#
# Why this maximises accuracy on tiny datasets:
#   • The frozen CNN already "sees" edges, curves, textures — no re-learning.
#   • SVM is mathematically resistant to overfitting (max-margin hyperplane).
#   • No gradient updates → no risk of catastrophic forgetting.
#   • 1280-D GAP vector encodes rich shape information for 38 Urdu classes.
# ==============================================================================

import os, time, joblib
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers
from tensorflow.keras.models import Model
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

# ── Load CNN-preprocessed image arrays (saved in Task 1) ─────────────────────
X_train_cnn = np.load(os.path.join(OUTPUT_DIR, 'X_train_cnn.npy'))
X_val_cnn   = np.load(os.path.join(OUTPUT_DIR, 'X_val_cnn.npy'))
X_test_cnn  = np.load(os.path.join(OUTPUT_DIR, 'X_test_cnn.npy'))
y_train     = np.load(os.path.join(OUTPUT_DIR, 'y_train.npy'))
y_val       = np.load(os.path.join(OUTPUT_DIR, 'y_val.npy'))
y_test      = np.load(os.path.join(OUTPUT_DIR, 'y_test.npy'))


def build_frozen_embedding_model(input_shape=(64, 64, 3)):  # backbone: EfficientNetB0
    """
    Constructs a completely frozen EfficientNetB0 feature extractor.

    Key design decisions:
      - include_top=False  : removes the original 1000-class ImageNet head
      - base.trainable=False: ZERO weight updates — pure deterministic extractor
      - GlobalAveragePooling2D: spatially averages feature maps → 1280-D vector
      - No Dense/Dropout head : SVM handles the final classification decision
    """
    base = EfficientNetB0(input_shape=input_shape, include_top=False, weights='imagenet')
    base.trainable = False  # FREEZE ALL layers — no gradients flow through
    gap = layers.GlobalAveragePooling2D()(base.output)
    model = Model(inputs=base.input, outputs=gap, name='frozen_efficientnetb0_embedder')
    print(f'[HYBRID] EfficientNetB0 embedding model built — output dim: {gap.shape[-1]}D')
    print(f'[HYBRID] Total params: {model.count_params():,} (all frozen, no training)')
    return model


embedding_model = build_frozen_embedding_model(input_shape=(64, 64, 3))

# ── Extract deep embeddings (single forward pass, no weight updates) ──────────
print('[HYBRID] Extracting embeddings from frozen EfficientNetB0...')
X_train_emb = embedding_model.predict(X_train_cnn, batch_size=64, verbose=1)
X_val_emb   = embedding_model.predict(X_val_cnn,   batch_size=64, verbose=1)
X_test_emb  = embedding_model.predict(X_test_cnn,  batch_size=64, verbose=1)

print(f'[HYBRID] Embeddings extracted:')
print(f'  Train : {X_train_emb.shape}')
print(f'  Val   : {X_val_emb.shape}')
print(f'  Test  : {X_test_emb.shape}')

# ── StandardScaler normalisation ──────────────────────────────────────────────
# WHY: EfficientNetB0 GAP outputs have large magnitude variance across channels.
# StandardScaler centres each dimension to zero-mean / unit-variance, making
# the RBF kernel distance metric scale-invariant and more effective.
scaler = StandardScaler()
X_train_emb_s = scaler.fit_transform(X_train_emb)
X_val_emb_s   = scaler.transform(X_val_emb)
X_test_emb_s  = scaler.transform(X_test_emb)

scaler_path = os.path.join(OUTPUT_DIR, 'hybrid_cnn_svm_scaler.pkl')
joblib.dump(scaler, scaler_path)
print(f'[SAVE] Embedding scaler saved → {scaler_path}')


# %% [Cell 49 — Hybrid SVM: Grid Search, Evaluation & Comparison]
# ── Combine train + val for cross-validation ─────────────────────────────────
X_trainval_emb = np.vstack([X_train_emb_s, X_val_emb_s])
y_trainval     = np.concatenate([y_train, y_val])

hybrid_svm_base = SVC(kernel='rbf', random_state=RANDOM_STATE)
param_grid_hybrid = {
    'C':     [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.001, 0.01]
}

print('[HYBRID] Running 5-fold GridSearchCV on 1280-D CNN embeddings...')
grid_hybrid = GridSearchCV(
    estimator=hybrid_svm_base,
    param_grid=param_grid_hybrid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)
grid_hybrid.fit(X_trainval_emb, y_trainval)

best_params_hybrid = grid_hybrid.best_params_
print(f'\n[HYBRID] Best hyperparameters : {best_params_hybrid}')
print(f'[HYBRID] Best CV accuracy     : {grid_hybrid.best_score_*100:.2f}%')

# ── Train final SVM on train+val with best params ─────────────────────────────
best_hybrid_svm = SVC(
    kernel='rbf',
    C=best_params_hybrid['C'],
    gamma=best_params_hybrid['gamma'],
    random_state=RANDOM_STATE
)
best_hybrid_svm.fit(X_trainval_emb, y_trainval)

# ── Test set evaluation ───────────────────────────────────────────────────────
y_pred_hybrid = best_hybrid_svm.predict(X_test_emb_s)
acc_hybrid    = accuracy_score(y_test, y_pred_hybrid)
f1_hybrid_m   = f1_score(y_test, y_pred_hybrid, average='macro')
f1_hybrid_w   = f1_score(y_test, y_pred_hybrid, average='weighted')

print('=' * 65)
print('HYBRID (Frozen EfficientNetB0 + SVM) — Test Set Results')
print(f'  Accuracy    : {acc_hybrid*100:.2f}%')
print(f'  F1 Macro    : {f1_hybrid_m*100:.2f}%')
print(f'  F1 Weighted : {f1_hybrid_w*100:.2f}%')
print('=' * 65)
print(classification_report(y_test, y_pred_hybrid, target_names=le.classes_))

# ── Single-image inference latency ────────────────────────────────────────────
latencies_hybrid = []
for i in range(len(X_test_emb_s)):
    t0 = time.perf_counter()
    best_hybrid_svm.predict(X_test_emb_s[i:i+1])
    latencies_hybrid.append((time.perf_counter() - t0) * 1000.0)
avg_lat_hybrid = np.mean(latencies_hybrid)
print(f'[HYBRID] Avg SVM inference latency (post-embedding): {avg_lat_hybrid:.3f} ms/image')

# ── Save hybrid SVM model ─────────────────────────────────────────────────────
hybrid_model_path = os.path.join(OUTPUT_DIR, 'best_hybrid_cnn_svm.pkl')
joblib.dump(best_hybrid_svm, hybrid_model_path)
print(f'[SAVE] Hybrid SVM saved → {hybrid_model_path}')

# ── Confusion Matrix Heatmap ──────────────────────────────────────────────────
plt.figure(figsize=(14, 12))
cm_hybrid = confusion_matrix(y_test, y_pred_hybrid)
sns.heatmap(
    cm_hybrid, annot=True, fmt='d', cmap='Purples',
    xticklabels=le.classes_, yticklabels=le.classes_
)
plt.title('Frozen MobileNetV2 + SVM — Confusion Matrix (Test Set)', fontsize=14)
plt.ylabel('True Class')
plt.xlabel('Predicted Class')
plt.tight_layout()
hybrid_cm_path = os.path.join(OUTPUT_DIR, 'hybrid_cnn_svm_confusion_matrix.png')
plt.savefig(hybrid_cm_path, dpi=300)
plt.show()
print(f'[VIS] Confusion matrix saved → {hybrid_cm_path}')

# ── Update comparison table with Hybrid results ───────────────────────────────
results_csv_path = os.path.join(OUTPUT_DIR, 'model_comparison_results.csv')
if os.path.exists(results_csv_path):
    results_df = pd.read_csv(results_csv_path)
else:
    results_df = pd.DataFrame(columns=[
        'Model', 'Accuracy (%)', 'F1 Macro (%)', 'F1 Weighted (%)',
        'Inference Time/Img (ms)', 'Model Size on Disk (MB)'
    ])

hybrid_size = os.path.getsize(hybrid_model_path) / (1024 * 1024)
hybrid_row  = pd.DataFrame([{
    'Model':                     'Frozen MobileNetV2 + SVM',
    'Accuracy (%)':              round(acc_hybrid * 100, 2),
    'F1 Macro (%)':              round(f1_hybrid_m * 100, 2),
    'F1 Weighted (%)':           round(f1_hybrid_w * 100, 2),
    'Inference Time/Img (ms)':   round(avg_lat_hybrid, 4),
    'Model Size on Disk (MB)':   round(hybrid_size, 4)
}])

# Remove old hybrid row if re-running, then append fresh
results_df = results_df[results_df['Model'] != 'Frozen MobileNetV2 + SVM']
results_df = pd.concat([results_df, hybrid_row], ignore_index=True)
results_df.to_csv(results_csv_path, index=False)

print('\n[COMPARISON] Updated model comparison table:')
print(results_df.to_string(index=False))

# ── Accuracy bar chart across all models ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
palette = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2', '#937860']
bars = ax.barh(
    results_df['Model'], results_df['Accuracy (%)'],
    color=palette[:len(results_df)], edgecolor='white', height=0.55
)
for bar, val in zip(bars, results_df['Accuracy (%)']):
    ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2,
            f'{val:.1f}%', va='center', fontsize=10, fontweight='bold')
ax.set_xlabel('Test Accuracy (%)', fontsize=12)
ax.set_title('Model Accuracy Comparison — All Approaches', fontsize=13, fontweight='bold')
ax.set_xlim(0, 115)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
bar_path = os.path.join(OUTPUT_DIR, 'all_models_accuracy_bar.png')
plt.savefig(bar_path, dpi=300)
plt.show()
print(f'[VIS] Accuracy bar chart saved → {bar_path}')

print('\n[TASK 8 COMPLETE] Frozen MobileNetV2 + SVM hybrid pipeline finished.')


# %% [Cell 50 — FULL 6-MODEL COMPARATIVE EVALUATION]
# ============================================================
# Covers: HOG-SVM | PCA-SVM | Custom CNN | MobileNetV2
#         Siamese (1-shot) | Frozen EfficientNetB0 + SVM
# ============================================================
import os, time, joblib, pickle
import numpy as np
import tensorflow as tf
import pandas as pd
from skimage.feature import hog
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers
from tensorflow.keras.models import Model

np.random.seed(42)
tf.random.set_seed(42)

# ── Load shared test arrays ──────────────────────────────────────────────────
X_test_svm  = np.load(os.path.join(OUTPUT_DIR, 'X_test_svm.npy'))
X_test_cnn  = np.load(os.path.join(OUTPUT_DIR, 'X_test_cnn.npy'))
X_train_cnn = np.load(os.path.join(OUTPUT_DIR, 'X_train_cnn.npy'))
y_test      = np.load(os.path.join(OUTPUT_DIR, 'y_test.npy'))
y_train     = np.load(os.path.join(OUTPUT_DIR, 'y_train.npy'))

with open(os.path.join(OUTPUT_DIR, 'label_encoder.pkl'), 'rb') as f:
    le = pickle.load(f)
num_classes = len(le.classes_)

# ── Generic single-image latency + metrics helper ────────────────────────────
def evaluate_model(predict_fn, X_test, y_test):
    lats, preds = [], []
    for i in range(len(X_test)):
        t0 = time.perf_counter()
        p  = predict_fn(X_test[i:i+1])
        lats.append((time.perf_counter() - t0) * 1000)
        preds.append(p)
    preds = np.array(preds)
    return (
        accuracy_score(y_test, preds) * 100,
        f1_score(y_test, preds, average='macro',    zero_division=0) * 100,
        f1_score(y_test, preds, average='weighted', zero_division=0) * 100,
        np.mean(lats),
        preds
    )

results = []

# ── 1. HOG-SVM ───────────────────────────────────────────────────────────────
print('[1/6] HOG-SVM ...')
hog_svm = joblib.load(os.path.join(OUTPUT_DIR, 'best_svm_model.pkl'))
ppc = (8, 8) if hog_svm.n_features_in_ == 1764 else (4, 4)
X_test_hog = np.array([
    hog(r.reshape(64,64), orientations=9, pixels_per_cell=ppc,
        cells_per_block=(2,2), block_norm='L2-Hys')
    for r in X_test_svm
])
acc,f1m,f1w,lat,preds_hog = evaluate_model(lambda x: hog_svm.predict(x)[0], X_test_hog, y_test)
results.append({'Model':'HOG-SVM','Accuracy (%)':acc,'F1 Macro (%)':f1m,
    'F1 Weighted (%)':f1w,'Avg Latency (ms)':lat,
    'Size (MB)':os.path.getsize(os.path.join(OUTPUT_DIR,'best_svm_model.pkl'))/(1024**2),
    'preds':preds_hog})

# ── 2. PCA-SVM ───────────────────────────────────────────────────────────────
print('[2/6] PCA-SVM ...')
pca     = joblib.load(os.path.join(OUTPUT_DIR, 'pca_transformer.pkl'))
pca_svm = joblib.load(os.path.join(OUTPUT_DIR, 'best_pca_svm_model.pkl'))
X_test_pca = pca.transform(X_test_hog)
acc,f1m,f1w,lat,preds_pca = evaluate_model(lambda x: pca_svm.predict(x)[0], X_test_pca, y_test)
results.append({'Model':'PCA-SVM','Accuracy (%)':acc,'F1 Macro (%)':f1m,
    'F1 Weighted (%)':f1w,'Avg Latency (ms)':lat,
    'Size (MB)':os.path.getsize(os.path.join(OUTPUT_DIR,'best_pca_svm_model.pkl'))/(1024**2),
    'preds':preds_pca})

# ── 3. Custom CNN ─────────────────────────────────────────────────────────────
print('[3/6] Custom CNN ...')
cnn = tf.keras.models.load_model(os.path.join(OUTPUT_DIR, 'custom_cnn.h5'))
def cnn_pred(x): return int(np.argmax(cnn(x, training=False).numpy(), axis=1)[0])
acc,f1m,f1w,lat,preds_cnn = evaluate_model(cnn_pred, X_test_cnn, y_test)
results.append({'Model':'Custom CNN','Accuracy (%)':acc,'F1 Macro (%)':f1m,
    'F1 Weighted (%)':f1w,'Avg Latency (ms)':lat,
    'Size (MB)':os.path.getsize(os.path.join(OUTPUT_DIR,'custom_cnn.h5'))/(1024**2),
    'preds':preds_cnn})

# ── 4. MobileNetV2 (Fine-tuned) ───────────────────────────────────────────────
print('[4/6] MobileNetV2 (Fine-tuned) ...')
mnv2 = tf.keras.models.load_model(os.path.join(OUTPUT_DIR, 'mobilenetv2.h5'))
def mnv2_pred(x): return int(np.argmax(mnv2(x, training=False).numpy(), axis=1)[0])
acc,f1m,f1w,lat,preds_mnv2 = evaluate_model(mnv2_pred, X_test_cnn, y_test)
results.append({'Model':'MobileNetV2 (Fine-tuned)','Accuracy (%)':acc,'F1 Macro (%)':f1m,
    'F1 Weighted (%)':f1w,'Avg Latency (ms)':lat,
    'Size (MB)':os.path.getsize(os.path.join(OUTPUT_DIR,'mobilenetv2.h5'))/(1024**2),
    'preds':preds_mnv2})

# ── 5. Siamese Network (1-shot nearest-neighbour) ────────────────────────────
print('[5/6] Siamese Network (1-shot NN) ...')
siam    = tf.keras.models.load_model(os.path.join(OUTPUT_DIR, 'siamese_model.h5'))
emb_net = siam.get_layer('embedding_network')

# Build 1-image-per-class support set
support_imgs, support_lbls = [], []
for cls_idx in range(num_classes):
    idx = np.where(y_train == cls_idx)[0]
    if len(idx) > 0:
        support_imgs.append(X_train_cnn[idx[0]])
        support_lbls.append(cls_idx)
support_imgs = np.array(support_imgs, dtype=np.float32)
support_lbls = np.array(support_lbls)

# Pre-compute embeddings (one pass each)
support_embs = emb_net.predict(support_imgs, batch_size=64, verbose=0)
test_embs    = emb_net.predict(X_test_cnn,   batch_size=64, verbose=0)

preds_siam, lats_siam = [], []
for i in range(len(test_embs)):
    t0 = time.perf_counter()
    dists = np.sum(np.abs(test_embs[i] - support_embs), axis=1)
    preds_siam.append(support_lbls[np.argmin(dists)])
    lats_siam.append((time.perf_counter() - t0) * 1000)
preds_siam = np.array(preds_siam)
acc  = accuracy_score(y_test, preds_siam) * 100
f1m  = f1_score(y_test, preds_siam, average='macro',    zero_division=0) * 100
f1w  = f1_score(y_test, preds_siam, average='weighted', zero_division=0) * 100
results.append({'Model':'Siamese (1-shot)','Accuracy (%)':acc,'F1 Macro (%)':f1m,
    'F1 Weighted (%)':f1w,'Avg Latency (ms)':np.mean(lats_siam),
    'Size (MB)':os.path.getsize(os.path.join(OUTPUT_DIR,'siamese_model.h5'))/(1024**2),
    'preds':preds_siam})

# ── 6. Frozen EfficientNetB0 + SVM (Hybrid) ──────────────────────────────────
print('[6/6] Frozen EfficientNetB0 + SVM ...')
hybrid_svm = joblib.load(os.path.join(OUTPUT_DIR, 'best_hybrid_cnn_svm.pkl'))
scaler     = joblib.load(os.path.join(OUTPUT_DIR, 'hybrid_cnn_svm_scaler.pkl'))
eff_base = EfficientNetB0(input_shape=(64,64,3), include_top=False, weights='imagenet')
eff_base.trainable = False
eff_gap  = layers.GlobalAveragePooling2D()(eff_base.output)
eff_emb  = Model(inputs=eff_base.input, outputs=eff_gap)
X_test_eff = scaler.transform(eff_emb.predict(X_test_cnn, batch_size=64, verbose=0))
acc,f1m,f1w,lat,preds_hyb = evaluate_model(lambda x: hybrid_svm.predict(x)[0], X_test_eff, y_test)
results.append({'Model':'EfficientNetB0 + SVM (Frozen)','Accuracy (%)':acc,'F1 Macro (%)':f1m,
    'F1 Weighted (%)':f1w,'Avg Latency (ms)':lat,
    'Size (MB)':os.path.getsize(os.path.join(OUTPUT_DIR,'best_hybrid_cnn_svm.pkl'))/(1024**2),
    'preds':preds_hyb})

# ── Build & save full comparison DataFrame ────────────────────────────────────
df = pd.DataFrame([{k:v for k,v in r.items() if k != 'preds'} for r in results]).round(3)
csv_path = os.path.join(OUTPUT_DIR, 'full_model_comparison.csv')
df.to_csv(csv_path, index=False)
print('\n' + '='*72)
print('FULL MODEL COMPARISON REPORT — ALL 6 MODELS')
print('='*72)
print(df.to_string(index=False))
print('='*72)
print(f'[SAVE] -> {csv_path}')

all_preds = {r['Model']: r['preds'] for r in results}


# %% [Cell 52 — Full Visualizations: Confusion Matrices + Bar Charts + Table]
import seaborn as sns
import matplotlib.pyplot as plt

# ── 1. Accuracy + Weighted F1 horizontal bar chart ───────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
palette = ['#4C72B0','#DD8452','#55A868','#C44E52','#8172B2','#937860']
models  = df['Model'].tolist()

for ax, col, title in [
    (axes[0], 'Accuracy (%)',    'Test Accuracy (%)'),
    (axes[1], 'F1 Weighted (%)', 'Weighted F1-Score (%)'),
]:
    bars = ax.barh(models, df[col], color=palette, edgecolor='white', height=0.55)
    for bar, val in zip(bars, df[col]):
        ax.text(bar.get_width()+0.5, bar.get_y()+bar.get_height()/2,
                f'{val:.1f}%', va='center', fontsize=9, fontweight='bold')
    ax.set_xlabel(title, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlim(0, 115)
    ax.grid(axis='x', alpha=0.3)

plt.suptitle('All 6 Models — Performance Comparison', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
bar_path = os.path.join(OUTPUT_DIR, 'all_models_accuracy_bar.png')
plt.savefig(bar_path, dpi=300, bbox_inches='tight')
plt.show()
print(f'[VIS] Bar chart -> {bar_path}')

# ── 2. Confusion Matrices (2 x 3 grid) ──────────────────────────────────────
model_names = list(all_preds.keys())
fig, axes = plt.subplots(2, 3, figsize=(24, 15))
axes = axes.flatten()
for i, name in enumerate(model_names):
    cm = confusion_matrix(y_test, all_preds[name])
    sns.heatmap(cm, ax=axes[i], cmap='Blues', cbar=False,
                xticklabels=False, yticklabels=False)
    axes[i].set_title(name, fontsize=12, fontweight='bold')
    axes[i].set_xlabel('Predicted')
    axes[i].set_ylabel('True')

plt.suptitle('Confusion Matrices — All 6 Models (Test Set)', fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
cm_grid_path = os.path.join(OUTPUT_DIR, 'all_models_confusion_matrices.png')
plt.savefig(cm_grid_path, dpi=300, bbox_inches='tight')
plt.show()
print(f'[VIS] Confusion matrix grid -> {cm_grid_path}')

# ── 3. Styled Summary Table Figure ───────────────────────────────────────────
disp_df = df[['Model','Accuracy (%)','F1 Macro (%)','F1 Weighted (%)','Avg Latency (ms)','Size (MB)']].round(2)
fig_t, ax_t = plt.subplots(figsize=(14, 4))
ax_t.axis('off')
tbl = ax_t.table(cellText=disp_df.values, colLabels=disp_df.columns,
                  loc='center', cellLoc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
tbl.scale(1.2, 2.0)
for j in range(len(disp_df.columns)):
    tbl[(0, j)].set_facecolor('#2c3e50')
    tbl[(0, j)].set_text_props(color='white', fontweight='bold')
best_row = int(disp_df['Accuracy (%)'].idxmax()) + 1
for j in range(len(disp_df.columns)):
    tbl[(best_row, j)].set_facecolor('#d5f5e3')
plt.title('Full Model Comparison Report — All 6 Models', fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
tbl_path = os.path.join(OUTPUT_DIR, 'full_model_comparison_table.png')
plt.savefig(tbl_path, dpi=300, bbox_inches='tight')
plt.show()
print(f'[VIS] Table figure -> {tbl_path}')

# ── 4. Per-model detailed classification reports ──────────────────────────────
print('\n' + '='*72)
print('DETAILED PER-MODEL CLASSIFICATION REPORTS')
print('='*72)
for name, preds in all_preds.items():
    print(f'\n--- {name} ---')
    print(classification_report(y_test, preds, target_names=le.classes_, zero_division=0))

# %% [Cell 56]
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import os

# Fix seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def merge_overlapping_boxes(boxes):
    """
    Groups and merges horizontally overlapping bounding boxes using a 
    Disjoint Set Union (Union-Find) graph algorithm. Extremely robust for 
    connecting diacritics/dots (nuqte) with base Urdu character bodies.
    """
    if not boxes: return []
    n = len(boxes)
    parent = list(range(n))
    
    def find(i):
        if parent[i] == i: return i
        parent[i] = find(parent[i])
        return parent[i]
        
    def union(i, j):
        root_i, root_j = find(i), find(j)
        if root_i != root_j: parent[root_j] = root_i
            
    for i in range(n):
        x1, y1, w1, h1 = boxes[i]
        for j in range(i + 1, n):
            x2, y2, w2, h2 = boxes[j]
            # Check horizontal overlap
            if not (x1 + w1 < x2 or x2 + w2 < x1):
                union(i, j)
                
    groups = {}
    for i in range(n):
        root = find(i)
        groups.setdefault(root, []).append(boxes[i])
        
    merged = []
    for group in groups.values():
        min_x = min(b[0] for b in group)
        max_x = max(b[0] + b[2] for b in group)
        min_y = min(b[1] for b in group)
        max_y = max(b[1] + b[3] for b in group)
        merged.append((min_x, min_y, max_x - min_x, max_y - min_y))
        
    return merged

def detect_and_classify_alphabets(image_path_or_arr, model, label_encoder, min_area=30):
    """
    Segments and recognizes multiple Urdu characters in an image.
    """
    # 1. Read input image
    if isinstance(image_path_or_arr, str):
        img = cv2.imread(image_path_or_arr)
        if img is None:
            print(f'[ERROR] Image not found at {image_path_or_arr}')
            return None
    else:
        img = image_path_or_arr.copy()
        
    original_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 2. Thresholding (Otsu binarization after Gaussian blur)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # In Urdu handwriting, paper is light (white) and ink is dark (black)
    # We invert binary output so character pixels are white (foreground) for connected components
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # 3. Detect components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh)
    
    raw_boxes = []
    for i in range(1, num_labels):  # Skip background (label 0)
        area = stats[i, cv2.CC_STAT_AREA]
        if area > min_area:
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            raw_boxes.append((x, y, w, h))
            
    if not raw_boxes:
        print('[WARN] No character segments detected.')
        return original_rgb, []
        
    # 4. Merge dots with main character bodies (Union-Find DSU)
    merged_boxes = merge_overlapping_boxes(raw_boxes)
    
    # 5. Sort from Right to Left (Urdu reading order)
    merged_boxes = sorted(merged_boxes, key=lambda b: b[0], reverse=True)
    
    annotated_img = original_rgb.copy()
    results = []
    
    # 6. Classification Loop
    for idx, (x, y, w, h) in enumerate(merged_boxes):
        # Pad crop bounding box to improve classification accuracy
        pad = 8
        y_min = max(0, y - pad)
        y_max = min(img.shape[0], y + h + pad)
        x_min = max(0, x - pad)
        x_max = min(img.shape[1], x + w + pad)
        
        char_crop = gray[y_min:y_max, x_min:x_max]
        if char_crop.size == 0:
            continue
            
        # Resize to match training inputs (64x64)
        char_resized = cv2.resize(char_crop, (64, 64))
        
        # Preprocess identically to Task 1 pipeline (soft Gaussian blur & BGR->RGB conversion)
        char_rgb = cv2.cvtColor(char_resized, cv2.COLOR_GRAY2RGB)
        denoised = cv2.GaussianBlur(char_rgb, (3, 3), sigmaX=0.8)
        char_rgb = denoised.astype(np.float32) / 255.0
        
        # Predict using MobileNetV2
        inp_tensor = np.expand_dims(char_rgb, axis=0)
        probs = model.predict(inp_tensor, verbose=0)[0]
        pred_class = np.argmax(probs)
        confidence = probs[pred_class]
        
        label = label_encoder.classes_[pred_class]
        results.append({
            'box': (x, y, w, h),
            'label': label,
            'confidence': confidence
        })
        
        # Draw bounding boxes and text label overlay
        cv2.rectangle(annotated_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        text = f'{label}: {confidence*100:.1f}%'
        # Draw drop-shadow label text on top
        cv2.putText(annotated_img, text, (x, max(15, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2)
        cv2.putText(annotated_img, text, (x, max(15, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
    return annotated_img, results


# %% [Cell 58]
# Load model once at startup
mobilenet_model = tf.keras.models.load_model(os.path.join(OUTPUT_DIR, 'mobilenetv2.h5'))

# 1. Synthesize a 3-character Urdu horizontal sentence from different test images
# We retrieve samples from different labels representing a sequence: 'alif', 'fay', 'seen'
classes_to_synth = ['alif', 'seen', 'fay']
synth_imgs = []

for target_cls in classes_to_synth:
    target_idx = np.where(le.classes_ == target_cls)[0][0]
    match_indices = np.where(y_test == target_idx)[0]
    # grab first available test image
    img_ref = X_test_cnn[match_indices[0]]
    # convert float [0,1] to uint8 [0,255] grayscale image
    img_gray = np.uint8(255 * img_ref[:, :, 0])
    synth_imgs.append(img_gray)

# Create canvas with white background and concatenate characters with horizontal gaps
canvas = np.ones((120, 320), dtype=np.uint8) * 255

# Draw the three alphabets sequentially
# Since Urdu is Right-to-Left, we place them RTL: alif (Right), seen (Middle), fay (Left)
canvas[28:92, 230:294] = synth_imgs[0]  # Alif on the right
canvas[28:92, 130:194] = synth_imgs[1]  # Seen in the middle
canvas[28:92, 30:94]   = synth_imgs[2]  # Fay on the left

# Convert to standard 3-channel BGR for OpenCV pipeline
test_line_img = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

# 2. Run Pipeline
annotated_line, detections = detect_and_classify_alphabets(test_line_img, mobilenet_model, le)

# 3. Display and Save Annotated Output
plt.figure(figsize=(12, 5))
plt.imshow(annotated_line)
plt.title('Multi-Alphabet Urdu Detection Result (Right to Left Reading Flow)')
plt.axis('off')

detection_save_path = os.path.join(OUTPUT_DIR, 'multicharacter_detection_results.png')
plt.savefig(detection_save_path, dpi=300)
plt.show()

print(f'[DETECTION] Bounding box annotations saved -> {detection_save_path}')
print('Detected Sequence:')
for idx, det in enumerate(detections):
    print(f'  Character {idx+1}: Label = {det["label"]} | Confidence = {det["confidence"]*100:.2f}%')