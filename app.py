# ==============================================================================
# REQUIREMENTS:
#   gradio>=4.0.0  tensorflow>=2.15.0  opencv-python-headless>=4.8.0
#   numpy>=1.24.0  scikit-learn>=1.2.0  joblib>=1.3.0  scikit-image>=0.21.0
# ==============================================================================

import os, json, time, pickle
import cv2
import numpy as np
import tensorflow as tf
import joblib
import gradio as gr
from skimage.feature import hog
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers
from tensorflow.keras.models import Model

np.random.seed(42)
tf.random.set_seed(42)

OUTPUT_DIR = 'data'

# ── Class labels ──────────────────────────────────────────────────────────────
classes_json = os.path.join(OUTPUT_DIR, 'classes.json')
if os.path.exists(classes_json):
    with open(classes_json, 'r', encoding='utf-8') as f:
        class_map = json.load(f)
    URDU_CLASSES = [c for c, _ in sorted(class_map.items(), key=lambda x: x[1])]
else:
    URDU_CLASSES = [
        'ain','alif','alif_madda','bari_yeh','bay','chay','choti_yeh','dal',
        'ddal','fay','gaaf','ghain','hamza','hay','heh','jeem','kaaf','khay',
        'laam','meem','noon','pay','qaaf','ray','rray','say','seen','sheen',
        'suad','tay','toay','ttay','wao','zal','zay','zhay','zoay','zuad'
    ]
NUM_CLASSES = len(URDU_CLASSES)
print(f'[STARTUP] {NUM_CLASSES} classes loaded.')

# ── Load all 6 models at startup ──────────────────────────────────────────────
print('[STARTUP] Loading models...')

# 1. HOG-SVM
hog_svm = joblib.load(os.path.join(OUTPUT_DIR, 'best_svm_model.pkl'))
HOG_PPC  = (8, 8) if hog_svm.n_features_in_ == 1764 else (4, 4)

# 2. PCA-SVM
pca_transformer = joblib.load(os.path.join(OUTPUT_DIR, 'pca_transformer.pkl'))
pca_svm         = joblib.load(os.path.join(OUTPUT_DIR, 'best_pca_svm_model.pkl'))

# 3. Custom CNN
custom_cnn = tf.keras.models.load_model(os.path.join(OUTPUT_DIR, 'custom_cnn.h5'))

# 4. MobileNetV2 (fine-tuned)
mobilenet_model = tf.keras.models.load_model(os.path.join(OUTPUT_DIR, 'mobilenetv2.h5'))

# 5. Siamese — must define custom L1Dist layer before loading
# (model was saved with @register_keras_serializable(package='Custom'))
@tf.keras.utils.register_keras_serializable(package='Custom')
class L1Dist(tf.keras.layers.Layer):
    """Element-wise absolute difference — used as the distance head in the Siamese network."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    def call(self, inputs):
        return tf.math.abs(inputs[0] - inputs[1])

siamese_full = tf.keras.models.load_model(
    os.path.join(OUTPUT_DIR, 'siamese_model.h5'),
    custom_objects={'L1Dist': L1Dist}
)
siamese_emb  = siamese_full.get_layer('embedding_network')

# Build support set: 1 image per class from training data
X_train_cnn = np.load(os.path.join(OUTPUT_DIR, 'X_train_cnn.npy'))
y_train     = np.load(os.path.join(OUTPUT_DIR, 'y_train.npy'))
support_imgs, support_lbls = [], []
for cls_idx in range(NUM_CLASSES):
    idx = np.where(y_train == cls_idx)[0]
    if len(idx) > 0:
        support_imgs.append(X_train_cnn[idx[0]])
        support_lbls.append(cls_idx)
support_imgs  = np.array(support_imgs, dtype=np.float32)
support_lbls  = np.array(support_lbls)
support_embs  = siamese_emb.predict(support_imgs, batch_size=64, verbose=0)
print(f'[STARTUP] Siamese support set: {len(support_lbls)} prototypes.')

# 6. EfficientNetB0 + SVM (frozen hybrid)
hybrid_svm    = joblib.load(os.path.join(OUTPUT_DIR, 'best_hybrid_cnn_svm.pkl'))
hybrid_scaler = joblib.load(os.path.join(OUTPUT_DIR, 'hybrid_cnn_svm_scaler.pkl'))
eff_base = EfficientNetB0(input_shape=(64, 64, 3), include_top=False, weights='imagenet')
eff_base.trainable = False
eff_gap  = layers.GlobalAveragePooling2D()(eff_base.output)
eff_emb  = Model(inputs=eff_base.input, outputs=eff_gap, name='eff_embedder')

print('[STARTUP] All 6 models ready.')

# ── Model metadata (for UI badges) ────────────────────────────────────────────
MODEL_META = {
    "HOG-SVM":                    {"type": "svm",     "icon": "📐"},
    "PCA-SVM":                    {"type": "pca_svm", "icon": "📉"},
    "Custom CNN":                 {"type": "cnn",     "icon": "🧠"},
    "MobileNetV2 (Fine-tuned)":   {"type": "cnn",     "icon": "🔄"},
    "Siamese Network (1-shot)":   {"type": "siamese", "icon": "👯"},
    "EfficientNetB0 + SVM":       {"type": "hybrid",  "icon": "⚡"},
}

# ── Preprocessing helpers ──────────────────────────────────────────────────────
def preprocess_cnn(img_rgb):
    resized  = cv2.resize(img_rgb, (64, 64), interpolation=cv2.INTER_AREA)
    denoised = cv2.GaussianBlur(resized, (3, 3), sigmaX=0.8)
    return denoised.astype(np.float32) / 255.0

def extract_hog(img_rgb, ppc=(4, 4)):
    gray    = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY) if img_rgb.ndim == 3 else img_rgb.copy()
    blurred = cv2.GaussianBlur(gray, (5, 5), sigmaX=1)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned = cv2.erode(cv2.dilate(binary, kernel, iterations=1), kernel, iterations=1)
    resized = cv2.resize(cleaned, (64, 64), interpolation=cv2.INTER_AREA)
    return resized, hog(resized, orientations=9, pixels_per_cell=ppc,
                        cells_per_block=(2, 2), block_norm='L2-Hys', visualize=False)

def hog_visualization(img_rgb, ppc=(4, 4)):
    gray    = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY) if img_rgb.ndim == 3 else img_rgb.copy()
    blurred = cv2.GaussianBlur(gray, (5, 5), sigmaX=1)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned = cv2.erode(cv2.dilate(binary, kernel, iterations=1), kernel, iterations=1)
    _, hog_img = hog(cleaned, orientations=9, pixels_per_cell=ppc,
                     cells_per_block=(2, 2), block_norm='L2-Hys', visualize=True)
    norm    = cv2.normalize(hog_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    resized = cv2.resize(norm, (img_rgb.shape[1], img_rgb.shape[0]))
    colored = cv2.cvtColor(cv2.applyColorMap(resized, cv2.COLORMAP_HOT), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img_rgb, 0.5, colored, 0.5, 0)

# ── Grad-CAM ──────────────────────────────────────────────────────────────────
def _last_conv(model):
    last = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Conv2D):
            last = layer
        elif hasattr(layer, 'layers'):
            sub = _last_conv(layer)
            if sub: last = sub
    return last

def gradcam(model, img_array, class_idx):
    conv_layer = _last_conv(model)
    if conv_layer is None:
        return None
    is_seq = isinstance(model, tf.keras.Sequential)
    if is_seq:
        inp = tf.keras.Input(shape=(64,64,3))
        x, conv_out = inp, None
        for layer in model.layers:
            x = layer(x)
            if layer is conv_layer: conv_out = x
        grad_model = tf.keras.Model(inputs=inp, outputs=[conv_out, x])
    else:
        grad_model = tf.keras.Model(inputs=model.inputs,
                                    outputs=[conv_layer.output, model.output])
    img_t = tf.convert_to_tensor(np.expand_dims(img_array, 0), dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_t, training=False)
        tape.watch(conv_out)
        loss = preds[:, class_idx]
    grads = tape.gradient(loss, conv_out)
    if grads is None: return None
    pooled = tf.reduce_mean(grads, axis=(0,1,2))
    heatmap = tf.squeeze(conv_out[0] @ pooled[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0.0)
    mx = tf.reduce_max(heatmap)
    heatmap = (heatmap / mx).numpy() if mx > 0 else heatmap.numpy()
    return heatmap

def overlay_gradcam(img_rgb, heatmap):
    h_resized = cv2.resize(heatmap, (img_rgb.shape[1], img_rgb.shape[0]))
    colored   = cv2.cvtColor(cv2.applyColorMap(np.uint8(255*h_resized),
                              cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img_rgb, 0.6, colored, 0.4, 0)

# ── Union-Find bounding box merge ─────────────────────────────────────────────
def merge_boxes(boxes):
    if not boxes: return []
    n = len(boxes)
    p = list(range(n))
    def find(i):
        if p[i]!=i: p[i]=find(p[i])
        return p[i]
    def union(i,j):
        ri,rj=find(i),find(j)
        if ri!=rj: p[rj]=ri
    for i in range(n):
        x1,y1,w1,h1=boxes[i]
        for j in range(i+1,n):
            x2,y2,w2,h2=boxes[j]
            if not(x1+w1<x2 or x2+w2<x1): union(i,j)
    groups={}
    for i in range(n): groups.setdefault(find(i),[]).append(boxes[i])
    return [(min(b[0] for b in g), min(b[1] for b in g),
             max(b[0]+b[2] for b in g)-min(b[0] for b in g),
             max(b[1]+b[3] for b in g)-min(b[1] for b in g))
            for g in groups.values()]

# ── Core predict function (returns label, confidence_str, top3_dict, viz_img) ─
def predict_single(img_rgb, model_name):
    mtype = MODEL_META[model_name]["type"]

    if mtype in ("svm", "pca_svm"):
        _, feat = extract_hog(img_rgb, ppc=HOG_PPC)
        if mtype == "pca_svm":
            feat = pca_transformer.transform([feat])[0]
            pred = pca_svm.predict([feat])[0]
        else:
            pred = hog_svm.predict([feat])[0]
        label = URDU_CLASSES[pred]
        top3  = {label: 1.0}
        conf  = "Margin-based (SVM)"
        viz   = hog_visualization(img_rgb, ppc=HOG_PPC)
        return label, conf, top3, viz

    if mtype == "cnn":
        model = custom_cnn if model_name == "Custom CNN" else mobilenet_model
        pp    = preprocess_cnn(img_rgb)
        probs = model.predict(np.expand_dims(pp, 0), verbose=0)[0]
        top3i = np.argsort(probs)[::-1][:3]
        top3  = {URDU_CLASSES[i]: float(probs[i]) for i in top3i}
        label = URDU_CLASSES[top3i[0]]
        conf  = f"{probs[top3i[0]]*100:.1f}%"
        hm    = gradcam(model, pp, top3i[0])
        viz   = overlay_gradcam(img_rgb, hm) if hm is not None else img_rgb
        return label, conf, top3, viz

    if mtype == "siamese":
        pp       = preprocess_cnn(img_rgb)
        test_emb = siamese_emb.predict(np.expand_dims(pp, 0), verbose=0)[0]
        dists    = np.sum(np.abs(test_emb - support_embs), axis=1)
        best_idx = np.argmin(dists)
        label    = URDU_CLASSES[support_lbls[best_idx]]
        sim      = 1.0 / (1.0 + dists[best_idx])
        # Top-3 by smallest distance
        top3i = np.argsort(dists)[:3]
        top3  = {URDU_CLASSES[support_lbls[i]]: float(1/(1+dists[i])) for i in top3i}
        conf  = f"Similarity {sim*100:.1f}%"
        viz   = img_rgb   # No Grad-CAM for siamese
        return label, conf, top3, viz

    if mtype == "hybrid":
        pp      = preprocess_cnn(img_rgb)
        emb     = eff_emb.predict(np.expand_dims(pp, 0), verbose=0)
        emb_s   = hybrid_scaler.transform(emb)
        pred    = hybrid_svm.predict(emb_s)[0]
        label   = URDU_CLASSES[pred]
        top3    = {label: 1.0}
        conf    = "Margin-based (SVM on CNN embedding)"
        viz     = img_rgb
        return label, conf, top3, viz

# ── Gradio handler ────────────────────────────────────────────────────────────
def process_recognition(img, mode, model_name):
    if img is None:
        return None, "⚠️ Please upload or capture an image first.", None

    # Exposure check
    gray_full = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mean_br   = np.mean(gray_full)
    warn = ""
    if mean_br < 45:
        warn = "⚠️ **Image too dark** — improve lighting or use flash.\n\n"
    elif mean_br > 225:
        warn = "⚠️ **Image overexposed** — avoid direct reflections.\n\n"

    icon  = MODEL_META[model_name]["icon"]
    mtype = MODEL_META[model_name]["type"]

    if mode == "Single Alphabet":
        label, conf, top3, viz = predict_single(img, model_name)
        is_prob = mtype in ("cnn", "siamese")
        report  = f"{warn}### {icon} Prediction — {model_name}\n"
        report += f"**Predicted:** `{label}`  \n**Confidence:** {conf}\n\n"
        if mtype == "siamese":
            report += "_Siamese uses 1-shot nearest-neighbour over a support set — "
            report += "similarity score shown instead of softmax probability._\n"
        elif mtype in ("svm", "pca_svm", "hybrid"):
            report += "_SVM models output a hard decision boundary — no softmax probability._\n"
        return viz, report, top3 if is_prob else None

    else:
        # Multi-alphabet segmentation
        gray  = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        blur  = cv2.GaussianBlur(gray, (5,5), 0)
        _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        n, _, stats, _ = cv2.connectedComponentsWithStats(th)

        raw_boxes = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] > 35:
                raw_boxes.append((stats[i,cv2.CC_STAT_LEFT], stats[i,cv2.CC_STAT_TOP],
                                  stats[i,cv2.CC_STAT_WIDTH], stats[i,cv2.CC_STAT_HEIGHT]))
        if not raw_boxes:
            return img, f"{warn}❌ No character segments found — write more clearly.", None

        merged  = sorted(merge_boxes(raw_boxes), key=lambda b: b[0], reverse=True)
        annot   = img.copy()
        report  = f"{warn}### {icon} Multi-Alphabet Report | {model_name}\n"

        for i, (x, y, w, h) in enumerate(merged):
            pad  = 6
            crop = img[max(0,y-pad):min(img.shape[0],y+h+pad),
                       max(0,x-pad):min(img.shape[1],x+w+pad)]
            if crop.size == 0: continue

            label, conf, _, _ = predict_single(crop, model_name)
            badge = f"#{i+1}: {label}"
            cv2.rectangle(annot, (x,y), (x+w,y+h), (46,204,113), 3)
            cv2.putText(annot, badge, (x, max(20,y-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
            cv2.putText(annot, badge, (x, max(20,y-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            report += f"- **Segment #{i+1}:** `{label}` — {conf}\n"

        return annot, report, None


# ── UI ────────────────────────────────────────────────────────────────────────
css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

body, .gradio-container {
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
    background: #0f1117 !important;
    color: #e2e8f0 !important;
}
.gradio-container { max-width: 1280px !important; margin: 0 auto !important; padding: 0 !important; }

.app-header {
    background: linear-gradient(135deg, #1a1f2e 0%, #0d1b2a 100%);
    border-bottom: 1px solid #1e293b;
    padding: 28px 40px 22px;
}
.app-header h1 { font-size: 1.65rem; font-weight: 700; color: #f1f5f9; letter-spacing: -0.02em; }
.app-header p  { font-size: 0.85rem; color: #475569; margin-top: 5px; }
.accent { color: #38bdf8; }

.panel-left  { background: #141821; border: 1px solid #1e293b; border-radius: 12px; padding: 22px; }
.panel-right { background: #111520; border: 1px solid #1e293b; border-radius: 12px; padding: 22px; }

.slabel {
    font-size: 0.68rem; font-weight: 600; letter-spacing: 0.09em;
    text-transform: uppercase; color: #475569;
    display: block; margin-bottom: 8px; margin-top: 16px;
}

#run-btn {
    background: linear-gradient(135deg, #0ea5e9, #2563eb) !important;
    border: none !important; border-radius: 8px !important;
    color: #fff !important; font-weight: 600 !important;
    font-size: 0.88rem !important; padding: 11px 0 !important;
    width: 100% !important; cursor: pointer !important;
    box-shadow: 0 4px 14px rgba(14,165,233,0.22) !important;
    transition: opacity 0.2s, transform 0.15s !important; margin-top: 10px !important;
}
#run-btn:hover  { opacity: 0.88 !important; transform: translateY(-1px) !important; }
#run-btn:active { transform: translateY(0) !important; }

.report-box { padding: 4px 2px; }
.report-box p, .report-box li { font-size: 0.875rem; line-height: 1.75; color: #94a3b8; }
.report-box strong { color: #38bdf8; }
.report-box code { background: #1e293b; border-radius: 4px; padding: 1px 6px; color: #a5f3fc; font-size: 0.82rem; }
.report-box h3 { color: #f1f5f9; font-size: 0.95rem; margin-bottom: 8px; }

.model-guide {
    background: #141821; border: 1px solid #1e293b;
    border-radius: 12px; padding: 22px 26px; margin-top: 18px;
}
.model-guide h3 { color: #e2e8f0; font-size: 0.9rem; font-weight: 600; margin-bottom: 14px; }
.model-guide table { width: 100%; border-collapse: collapse; font-size: 0.8rem; }
.model-guide th {
    color: #475569; font-weight: 600; text-transform: uppercase;
    font-size: 0.68rem; letter-spacing: 0.07em;
    padding: 7px 12px; border-bottom: 1px solid #1e293b; text-align: left;
}
.model-guide td { padding: 9px 12px; border-bottom: 1px solid #0f1117; color: #64748b; }
.model-guide tr:last-child td { border-bottom: none; }
.model-guide tr:hover td { background: #1a1f2e; color: #cbd5e1; }
.model-guide td:first-child { color: #cbd5e1; font-weight: 500; }

.tips-strip { display: flex; gap: 14px; margin-top: 14px; flex-wrap: wrap; }
.tip-card {
    flex: 1; min-width: 170px;
    background: #141821; border: 1px solid #1e293b;
    border-radius: 10px; padding: 14px 15px;
    font-size: 0.78rem; color: #475569; line-height: 1.55;
}
.tip-card strong { display: block; color: #64748b; font-weight: 600; margin-bottom: 3px; }

.app-footer {
    text-align: center; color: #1e293b; font-size: 0.72rem;
    padding: 18px 0 26px; border-top: 1px solid #1a1f2e; margin-top: 20px;
}

::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #0d1117; }
::-webkit-scrollbar-thumb { background: #1e293b; border-radius: 3px; }
"""

MODEL_CHOICES = list(MODEL_META.keys())

with gr.Blocks(theme=gr.themes.Base(), css=css, title="Urdu Alphabet Recognition") as demo:

    gr.HTML("""
    <div class="app-header">
        <h1>✒️ Urdu Alphabet Recognition <span class="accent">System</span></h1>
        <p>Six-model comparative analysis &nbsp;·&nbsp; Deep Learning &nbsp;·&nbsp; Classical ML &nbsp;·&nbsp; Hybrid &nbsp;·&nbsp; Few-Shot &nbsp;·&nbsp; Grad-CAM Explanations</p>
    </div>
    """)

    with gr.Row(equal_height=False):

        with gr.Column(scale=4, elem_classes="panel-left"):
            gr.HTML('<span class="slabel" style="margin-top:0">Input Image</span>')
            input_image = gr.Image(
                label="", sources=["upload", "webcam"],
                type="numpy", height=230,
            )
            gr.HTML('<span class="slabel">Model</span>')
            model_dropdown = gr.Dropdown(
                choices=MODEL_CHOICES, value="MobileNetV2 (Fine-tuned)",
                label="", container=False,
            )
            gr.HTML('<span class="slabel">Recognition Mode</span>')
            mode_dropdown = gr.Dropdown(
                choices=["Single Alphabet", "Multiple Isolated Alphabets (with gaps)"],
                value="Single Alphabet", label="", container=False,
            )
            btn = gr.Button("Run Recognition", variant="primary", elem_id="run-btn")

        with gr.Column(scale=6, elem_classes="panel-right"):
            gr.HTML('<span class="slabel" style="margin-top:0">Visual Explanation  <span style="color:#1e293b;font-weight:400;text-transform:none;letter-spacing:0">&nbsp;— Grad-CAM heatmap or HOG field</span></span>')
            output_image = gr.Image(label="", container=False, height=270)

            gr.HTML('<span class="slabel">Prediction Report</span>')
            output_text = gr.Markdown(
                value="Upload an image, choose a model, then press **Run Recognition**.",
                elem_classes="report-box",
            )

            gr.HTML('<span class="slabel">Confidence Distribution</span>')
            output_label = gr.Label(label="", num_top_classes=3, container=False)

    btn.click(
        fn=process_recognition,
        inputs=[input_image, mode_dropdown, model_dropdown],
        outputs=[output_image, output_text, output_label],
    )

    gr.HTML("""
    <div class="model-guide">
        <h3>Model Reference Guide</h3>
        <table>
            <thead><tr>
                <th>Model</th><th>Paradigm</th>
                <th>Visual Output</th><th>Best Suited For</th>
            </tr></thead>
            <tbody>
                <tr><td>HOG-SVM</td><td>Classical ML</td><td>HOG gradient field</td><td>Fast inference, minimal compute</td></tr>
                <tr><td>PCA-SVM</td><td>Dimensionality reduction + SVM</td><td>HOG gradient field</td><td>Noise-robust feature space</td></tr>
                <tr><td>Custom CNN</td><td>Deep Learning</td><td>Grad-CAM heatmap</td><td>End-to-end learned representations</td></tr>
                <tr><td>MobileNetV2 (Fine-tuned)</td><td>Transfer Learning</td><td>Grad-CAM heatmap</td><td>Highest accuracy on small datasets</td></tr>
                <tr><td>Siamese Network (1-shot)</td><td>Few-Shot Learning</td><td>Similarity score</td><td>Extreme data scarcity scenarios</td></tr>
                <tr><td>EfficientNetB0 + SVM</td><td>Hybrid (frozen CNN backbone)</td><td>Embedding distance</td><td>Best generalisation, SVM margin</td></tr>
            </tbody>
        </table>
    </div>

    <div class="tips-strip">
        <div class="tip-card"><strong>Lighting</strong>Use natural or desk-lamp light. Shadows cutting across strokes reduce accuracy significantly.</div>
        <div class="tip-card"><strong>Ink &amp; Paper</strong>Dark gel pen on plain white paper. Avoid lined or coloured paper backgrounds.</div>
        <div class="tip-card"><strong>Multi-Alphabet</strong>Leave a clear gap between each character. Connected cursive writing cannot be segmented.</div>
        <div class="tip-card"><strong>Grad-CAM</strong>Red regions on the heatmap indicate strokes that drove the CNN's decision most strongly.</div>
    </div>

    <div class="app-footer">Urdu Alphabet Recognition System &nbsp;·&nbsp; Machine Learning Project &nbsp;·&nbsp; 6 Models Benchmarked</div>
    """)

if __name__ == '__main__':
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)

