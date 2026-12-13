import os
import sys
import time
import glob
import json
import shutil
import random
import warnings
warnings.filterwarnings("ignore")

try:
    import pytorch_grad_cam  # noqa: F401
    GRADCAM_AVAILABLE = True
except Exception:
    GRADCAM_AVAILABLE = False
    print("grad-cam package not available; using the built-in PyTorch Grad-CAM fallback.")

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

# ==============================================================================
# 1. REPRODUCIBILITY & OUTPUT DIRECTORY SETUP
# ==============================================================================
SEED = 42
def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = "/kaggle/working/iccict_2k27_outputs" if os.path.exists("/kaggle/working") else "./iccict_2k27_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

print(f"Running on device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print("Model initialization: offline (weights=None); all architectures train from scratch.")

IMG_SIZE = 224
BATCH_SIZE = 64
EPOCHS = 12
LR = 3e-4
WEIGHT_DECAY = 1e-4
ALPHA = 0.10
NUM_WORKERS = 2 if os.name != "nt" else 0

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_FULL_NAMES = {
    "akiec": "Actinic Keratoses (akiec)",
    "bcc": "Basal Cell Carcinoma (bcc)",
    "bkl": "Benign Keratosis (bkl)",
    "df": "Dermatofibroma (df)",
    "mel": "Melanoma (mel)",
    "nv": "Melanocytic Nevi (nv)",
    "vasc": "Vascular Lesions (vasc)",
}
LABEL_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

# ==============================================================================
# 2. AUTOMATIC DATASET DISCOVERY (HAM10000)
# ==============================================================================
DATASET_DIR = "/kaggle/input/datasets/kmader/skin-cancer-mnist-ham10000"

def locate_ham10000():
    search_roots = [DATASET_DIR, "/kaggle/input", "."]
    meta_path = None
    img_map = {}

    for root in search_roots:
        if not os.path.exists(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                if fn == "HAM10000_metadata.csv" and meta_path is None:
                    meta_path = os.path.join(dirpath, fn)
                elif fn.lower().endswith(".jpg"):
                    img_id = os.path.splitext(fn)[0]
                    if img_id not in img_map:
                        img_map[img_id] = os.path.join(dirpath, fn)

    if meta_path is None or len(img_map) == 0:
        raise FileNotFoundError(
            "Could not find HAM10000_metadata.csv and .jpg files. "
            "Please attach 'skin-cancer-mnist-ham10000' via Add Input in Kaggle."
        )
    return meta_path, img_map

meta_path, img_map = locate_ham10000()
df = pd.read_csv(meta_path)
df["path"] = df["image_id"].map(img_map)
df = df.dropna(subset=["path"]).reset_index(drop=True)
df["target"] = df["dx"].map(LABEL_TO_IDX)

total_images = len(df)
unique_lesions = df["lesion_id"].nunique()
print(f"Loaded {total_images} images across {unique_lesions} unique lesion_ids.")

# ==============================================================================
# 3. LEAK-FREE GROUPED SPLIT vs. NAIVE IMAGE-LEVEL SPLIT
# ==============================================================================
sgkf_test = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
trainval_idx, test_idx = next(sgkf_test.split(df, df["target"], df["lesion_id"]))
df_trainval = df.iloc[trainval_idx].reset_index(drop=True)
df_test_clean = df.iloc[test_idx].reset_index(drop=True)

sgkf_cal = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
train_idx, cal_idx = next(sgkf_cal.split(df_trainval, df_trainval["target"], df_trainval["lesion_id"]))
df_train_clean = df_trainval.iloc[train_idx].reset_index(drop=True)
df_cal_clean = df_trainval.iloc[cal_idx].reset_index(drop=True)

overlap_train_test = len(set(df_train_clean["lesion_id"]) & set(df_test_clean["lesion_id"]))
overlap_cal_test = len(set(df_cal_clean["lesion_id"]) & set(df_test_clean["lesion_id"]))
assert overlap_train_test == 0 and overlap_cal_test == 0, "Lesion leakage detected!"

df_tv_naive, df_test_naive = train_test_split(
    df, test_size=len(df_test_clean) / len(df), stratify=df["target"], random_state=SEED
)
df_train_naive, df_cal_naive = train_test_split(
    df_tv_naive, test_size=len(df_cal_clean) / len(df_tv_naive), stratify=df_tv_naive["target"], random_state=SEED
)
df_train_naive = df_train_naive.reset_index(drop=True)
df_cal_naive = df_cal_naive.reset_index(drop=True)
df_test_naive = df_test_naive.reset_index(drop=True)

leaked_test_imgs = df_test_naive["lesion_id"].isin(set(df_train_naive["lesion_id"]) | set(df_cal_naive["lesion_id"])).sum()
leakage_pct = 100.0 * leaked_test_imgs / len(df_test_naive)
print(f"Naive Split Test-Set Lesion Leakage Rate: {leaked_test_imgs}/{len(df_test_naive)} ({leakage_pct:.2f}%)")
print(f"Clean Grouped Split Test-Set Lesion Leakage Rate: 0/{len(df_test_clean)} (0.00%)")

dist_rows = []
for cls in CLASS_NAMES:
    dist_rows.append({
        "Class": cls,
        "Full_Name": CLASS_FULL_NAMES[cls],
        "Total_Images": int((df["dx"] == cls).sum()),
        "Unique_Lesions": int(df[df["dx"] == cls]["lesion_id"].nunique()),
        "Clean_Train": int((df_train_clean["dx"] == cls).sum()),
        "Clean_Cal": int((df_cal_clean["dx"] == cls).sum()),
        "Clean_Test": int((df_test_clean["dx"] == cls).sum()),
    })
dist_df = pd.DataFrame(dist_rows)
dist_df.to_csv(os.path.join(OUT_DIR, "table1_dataset_distribution.csv"), index=False)

# ==============================================================================
# 4. PYTORCH DATASET & AUGMENTATION
# ==============================================================================
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=30),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

class HAMDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.paths = dataframe["path"].values
        self.targets = dataframe["target"].values
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(self.targets[idx])

def make_loaders(tr_df, cal_df, te_df):
    tr_loader = DataLoader(HAMDataset(tr_df, train_transform), batch_size=BATCH_SIZE, shuffle=True,
                           num_workers=NUM_WORKERS, pin_memory=True)
    cal_loader = DataLoader(HAMDataset(cal_df, eval_transform), batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)
    te_loader = DataLoader(HAMDataset(te_df, eval_transform), batch_size=BATCH_SIZE, shuffle=False,
                           num_workers=NUM_WORKERS, pin_memory=True)
    return tr_loader, cal_loader, te_loader

# ==============================================================================
# 5. LIGHTWEIGHT VISION BACKBONES
# ==============================================================================
def build_model(arch_name, num_classes=7):
    if arch_name == "MobileNetV3-Large":
        model = models.mobilenet_v3_large(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    elif arch_name == "EfficientNet-B0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif arch_name == "ConvNeXt-Tiny":
        model = models.convnext_tiny(weights=None)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch_name}")
    return model.to(DEVICE)

def get_model_stats(model):
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    tmp_path = os.path.join(OUT_DIR, "_tmp_weights.pt")
    torch.save(model.state_dict(), tmp_path)
    size_mb = os.path.getsize(tmp_path) / (1024 ** 2)
    os.remove(tmp_path)

    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            _ = model(dummy)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
    return params_m, size_mb, latency_ms

# ==============================================================================
# 6. TRAINING, TEMPERATURE SCALING & EVALUATION ENGINE
# ==============================================================================
def compute_ece(probs, labels, n_bins=15):
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop = np.mean(in_bin)
        if prop > 0:
            ece += np.abs(np.mean(accuracies[in_bin]) - np.mean(confidences[in_bin])) * prop
    return float(ece)

def fit_temperature(cal_logits, cal_labels):
    logits_t = torch.tensor(cal_logits, dtype=torch.float32, device=DEVICE)
    labels_t = torch.tensor(cal_labels, dtype=torch.long, device=DEVICE)
    temperature = nn.Parameter(torch.ones(1, device=DEVICE) * 1.2)
    optimizer = torch.optim.LBFGS([temperature], lr=0.05, max_iter=60)

    def eval_loss():
        optimizer.zero_grad()
        t_clamped = torch.clamp(temperature, min=0.05, max=10.0)
        loss = F.cross_entropy(logits_t / t_clamped, labels_t)
        loss.backward()
        return loss

    optimizer.step(eval_loss)
    return float(torch.clamp(temperature.detach(), min=0.05, max=10.0).item())

@torch.no_grad()
def predict_logits(model, loader):
    model.eval()
    all_logits, all_labels = [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            logits = model(x)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(y.numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)

def train_and_evaluate(arch_name, split_name, tr_df, cal_df, te_df, epochs=EPOCHS):
    print(f"\n--- Training {arch_name} [{split_name}] ---")
    seed_everything(SEED)
    tr_loader, cal_loader, te_loader = make_loaders(tr_df, cal_df, te_df)
    model = build_model(arch_name, num_classes=len(CLASS_NAMES))

    counts = np.bincount(tr_df["target"].values, minlength=len(CLASS_NAMES)).astype(np.float32)
    weights = (counts.sum() / (len(CLASS_NAMES) * counts)) ** 0.5
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE),
        label_smoothing=0.05
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    best_cal_f1 = -1.0
    best_state = None
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in tr_loader:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * x.size(0)
        scheduler.step()

        cal_logits, cal_y = predict_logits(model, cal_loader)
        cal_preds = np.argmax(cal_logits, axis=1)
        _, _, cal_f1, _ = precision_recall_fscore_support(cal_y, cal_preds, average="macro", zero_division=0)
        if cal_f1 > best_cal_f1:
            best_cal_f1 = cal_f1
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        if ep in [1, epochs // 2, epochs]:
            print(f"Epoch {ep:02d}/{epochs:02d} | Train Loss: {running_loss / len(tr_df):.4f} | Cal Macro-F1: {cal_f1*100:.2f}%")

    train_mins = (time.perf_counter() - t_start) / 60.0
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    cal_logits, cal_y = predict_logits(model, cal_loader)
    te_logits, te_y = predict_logits(model, te_loader)

    raw_te_probs = torch.softmax(torch.tensor(te_logits), dim=1).numpy()
    ece_before = compute_ece(raw_te_probs, te_y)

    temp = fit_temperature(cal_logits, cal_y)
    cal_probs = torch.softmax(torch.tensor(cal_logits) / temp, dim=1).numpy()
    te_probs = torch.softmax(torch.tensor(te_logits) / temp, dim=1).numpy()
    ece_after = compute_ece(te_probs, te_y)

    te_preds = np.argmax(te_probs, axis=1)
    acc = accuracy_score(te_y, te_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(te_y, te_preds, average="macro", zero_division=0)
    macro_auc = roc_auc_score(te_y, te_probs, multi_class="ovr", average="macro")
    params_m, size_mb, latency_ms = get_model_stats(model)

    metrics = {
        "Architecture": arch_name,
        "Split": split_name,
        "Params_M": round(params_m, 2),
        "Size_MB": round(size_mb, 2),
        "Latency_ms": round(latency_ms, 2),
        "Train_Min": round(train_mins, 2),
        "Accuracy_Pct": round(acc * 100, 2),
        "Macro_Precision_Pct": round(prec * 100, 2),
        "Macro_Recall_Pct": round(rec * 100, 2),
        "Macro_F1_Pct": round(f1 * 100, 2),
        "Macro_AUC": round(macro_auc, 4),
        "ECE_Before": round(ece_before, 4),
        "ECE_After": round(ece_after, 4),
        "Temperature": round(temp, 3),
    }
    print(f"Result -> Acc: {metrics['Accuracy_Pct']}% | Macro-F1: {metrics['Macro_F1_Pct']}% | AUC: {metrics['Macro_AUC']} | ECE: {ece_before:.4f}->{ece_after:.4f}")
    return model, metrics, cal_probs, cal_y, te_probs, te_y

# ==============================================================================
# 7. RUN ALL MODEL EXPERIMENTS
# ==============================================================================
all_metrics = []
clean_artifacts = {}

_, naive_metrics, _, _, _, _ = train_and_evaluate(
    "ConvNeXt-Tiny", "Naive_Random_Split", df_train_naive, df_cal_naive, df_test_naive, epochs=EPOCHS
)
all_metrics.append(naive_metrics)

for arch in ["MobileNetV3-Large", "EfficientNet-B0", "ConvNeXt-Tiny"]:
    model, m, cal_p, cal_y, te_p, te_y = train_and_evaluate(
        arch, "Clean_Grouped_Split", df_train_clean, df_cal_clean, df_test_clean, epochs=EPOCHS
    )
    all_metrics.append(m)
    clean_artifacts[arch] = {
        "model": model,
        "metrics": m,
        "cal_probs": cal_p,
        "cal_y": cal_y,
        "te_probs": te_p,
        "te_y": te_y,
    }

metrics_df = pd.DataFrame(all_metrics)
metrics_df.to_csv(os.path.join(OUT_DIR, "table2_benchmark_and_leakage.csv"), index=False)

best_arch = max(clean_artifacts.keys(), key=lambda a: clean_artifacts[a]["metrics"]["Macro_F1_Pct"])
best_art = clean_artifacts[best_arch]
print(f"\nBest Leak-Free Model: {best_arch} (Macro-F1: {best_art['metrics']['Macro_F1_Pct']}%)")

# ==============================================================================
# 8. MARGINAL vs. CLASS-CONDITIONAL (MONDRIAN) CONFORMAL PREDICTION
# ==============================================================================
def run_conformal_analysis(cal_probs, cal_y, te_probs, te_y, alpha=ALPHA):
    n_cal = len(cal_y)
    num_classes = cal_probs.shape[1]

    cal_scores = 1.0 - cal_probs[np.arange(n_cal), cal_y]
    te_scores_all = 1.0 - te_probs

    q_level_marg = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    q_hat_marg = float(np.quantile(cal_scores, q_level_marg, method="higher"))
    marg_sets = (te_scores_all <= q_hat_marg)

    empty_m = (marg_sets.sum(axis=1) == 0)
    if np.any(empty_m):
        marg_sets[empty_m, np.argmax(te_probs[empty_m], axis=1)] = True

    q_hats_mondrian = np.zeros(num_classes)
    for c in range(num_classes):
        cls_scores = cal_scores[cal_y == c]
        n_c = len(cls_scores)
        q_level_c = min(1.0, np.ceil((n_c + 1) * (1.0 - alpha)) / n_c)
        q_hats_mondrian[c] = float(np.quantile(cls_scores, q_level_c, method="higher"))

    mond_sets = (te_scores_all <= q_hats_mondrian[None, :])
    empty_c = (mond_sets.sum(axis=1) == 0)
    if np.any(empty_c):
        mond_sets[empty_c, np.argmax(te_probs[empty_c], axis=1)] = True

    rows = []
    for c, cname in enumerate(CLASS_NAMES):
        idx = (te_y == c)
        marg_cov = float(np.mean(marg_sets[idx, c])) * 100.0
        mond_cov = float(np.mean(mond_sets[idx, c])) * 100.0
        marg_size = float(np.mean(marg_sets[idx].sum(axis=1)))
        mond_size = float(np.mean(mond_sets[idx].sum(axis=1)))
        rows.append({
            "Class": cname,
            "Test_Support": int(idx.sum()),
            "Marginal_Cov_Pct": round(marg_cov, 2),
            "Mondrian_Cov_Pct": round(mond_cov, 2),
            "Marginal_Avg_SetSize": round(marg_size, 2),
            "Mondrian_Avg_SetSize": round(mond_size, 2),
            "Mondrian_Threshold_q": round(float(q_hats_mondrian[c]), 4),
        })

    overall_marg_cov = float(np.mean(marg_sets[np.arange(len(te_y)), te_y])) * 100.0
    overall_mond_cov = float(np.mean(mond_sets[np.arange(len(te_y)), te_y])) * 100.0
    overall_marg_size = float(np.mean(marg_sets.sum(axis=1)))
    overall_mond_size = float(np.mean(mond_sets.sum(axis=1)))
    abstention_rate = float(np.mean(mond_sets.sum(axis=1) > 1)) * 100.0

    cp_df = pd.DataFrame(rows)
    summary_cp = {
        "target_coverage_pct": round((1.0 - alpha) * 100.0, 1),
        "marginal_overall_cov_pct": round(overall_marg_cov, 2),
        "mondrian_overall_cov_pct": round(overall_mond_cov, 2),
        "marginal_worst_class_cov_pct": round(float(cp_df["Marginal_Cov_Pct"].min()), 2),
        "mondrian_worst_class_cov_pct": round(float(cp_df["Mondrian_Cov_Pct"].min()), 2),
        "marginal_avg_set_size": round(overall_marg_size, 2),
        "mondrian_avg_set_size": round(overall_mond_size, 2),
        "mondrian_abstention_referral_pct": round(abstention_rate, 2),
    }
    return cp_df, summary_cp, mond_sets

cp_df, cp_summary, mond_sets = run_conformal_analysis(
    best_art["cal_probs"], best_art["cal_y"], best_art["te_probs"], best_art["te_y"], alpha=ALPHA
)
cp_df.to_csv(os.path.join(OUT_DIR, "table3_conformal_coverage.csv"), index=False)

# ==============================================================================
# 9. GENERATE PUBLICATION-QUALITY FIGURES (300 DPI)
# ==============================================================================
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
clean_df = metrics_df[metrics_df["Split"] == "Clean_Grouped_Split"]

x = np.arange(len(clean_df))
w = 0.35
axes[0].bar(x - w/2, clean_df["Accuracy_Pct"], width=w, label="Top-1 Accuracy (%)", color="#2b5c8f")
axes[0].bar(x + w/2, clean_df["Macro_F1_Pct"], width=w, label="Macro-F1 (%)", color="#d95f02")
axes[0].set_xticks(x)
axes[0].set_xticklabels(clean_df["Architecture"], rotation=12)
axes[0].set_ylim(0, 100)
axes[0].set_ylabel("Score (%)")
axes[0].set_title("(a) Leak-Free Backbone Performance")
axes[0].legend(frameon=True)
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

leak_comp = metrics_df[metrics_df["Architecture"] == "ConvNeXt-Tiny"]
x2 = np.arange(2)
vals_acc = [
    leak_comp[leak_comp["Split"] == "Naive_Random_Split"]["Accuracy_Pct"].values[0],
    leak_comp[leak_comp["Split"] == "Clean_Grouped_Split"]["Accuracy_Pct"].values[0],
]
vals_f1 = [
    leak_comp[leak_comp["Split"] == "Naive_Random_Split"]["Macro_F1_Pct"].values[0],
    leak_comp[leak_comp["Split"] == "Clean_Grouped_Split"]["Macro_F1_Pct"].values[0],
]
axes[1].bar(x2 - w/2, vals_acc, width=w, label="Top-1 Accuracy (%)", color="#2b5c8f")
axes[1].bar(x2 + w/2, vals_f1, width=w, label="Macro-F1 (%)", color="#d95f02")
axes[1].set_xticks(x2)
axes[1].set_xticklabels([f"Naive Split\n({leakage_pct:.1f}% Leak)", "Grouped Split\n(0.0% Leak)"])
axes[1].set_ylim(0, 100)
axes[1].set_title("(b) Data-Leakage Inflation Audit (ConvNeXt-Tiny)")
axes[1].legend(frameon=True)
axes[1].grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig1_leakage_and_benchmark.png"), dpi=300)
plt.close()

te_y = best_art["te_y"]
te_preds = np.argmax(best_art["te_probs"], axis=1)
cm = confusion_matrix(te_y, te_preds)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0

fig, ax = plt.subplots(figsize=(7.2, 5.8))
sns.heatmap(
    cm_norm, annot=True, fmt=".1f", cmap="Blues",
    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax, cbar_kws={"label": "Row Recall (%)"}
)
ax.set_xlabel("Predicted Lesion Class")
ax.set_ylabel("True Histopathology / Clinical Class")
ax.set_title(f"Normalized Confusion Matrix — {best_arch} (Leak-Free Test Set)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig2_confusion_matrix.png"), dpi=300)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
xc = np.arange(len(CLASS_NAMES))
axes[0].bar(xc - w/2, cp_df["Marginal_Cov_Pct"], width=w, label="Marginal CP", color="#7570b3")
axes[0].bar(xc + w/2, cp_df["Mondrian_Cov_Pct"], width=w, label="Mondrian (Class-Cond.) CP", color="#1b9e77")
axes[0].axhline(90.0, color="crimson", linestyle="--", linewidth=1.4, label="Target Coverage (90%)")
axes[0].set_xticks(xc)
axes[0].set_xticklabels(CLASS_NAMES)
axes[0].set_ylim(0, 105)
axes[0].set_ylabel("Empirical Coverage (%)")
axes[0].set_title("(a) Per-Class Coverage Under Imbalance")
axes[0].legend(loc="lower right", frameon=True)
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

axes[1].bar(xc - w/2, cp_df["Marginal_Avg_SetSize"], width=w, label="Marginal CP", color="#7570b3")
axes[1].bar(xc + w/2, cp_df["Mondrian_Avg_SetSize"], width=w, label="Mondrian (Class-Cond.) CP", color="#1b9e77")
axes[1].set_xticks(xc)
axes[1].set_xticklabels(CLASS_NAMES)
axes[1].set_ylabel("Mean Prediction Set Size |C(x)|")
axes[1].set_title("(b) Prediction Set Efficiency by Class")
axes[1].legend(frameon=True)
axes[1].grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig3_conformal_coverage.png"), dpi=300)
plt.close()

def generate_gradcam_grid(model, arch_name, test_df, te_probs, mond_sets):
    model.eval()
    target_layer = model.features[-1]

    priority_classes = ["mel", "bcc", "akiec", "bkl", "vasc", "nv"]
    chosen_indices = []
    for c in priority_classes:
        matches = np.where((test_df["dx"].values == c) & (np.argmax(te_probs, axis=1) == LABEL_TO_IDX[c]))[0]
        if len(matches) == 0:
            matches = np.where(test_df["dx"].values == c)[0]
        if len(matches) > 0:
            chosen_indices.append(int(matches[0]))

    use_lib = False
    try:
        from pytorch_grad_cam import GradCAMPlusPlus
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
        from pytorch_grad_cam.utils.image import show_cam_on_image
        cam_extractor = GradCAMPlusPlus(model=model, target_layers=[target_layer])
        use_lib = True
    except Exception:
        use_lib = False

    fig, axes = plt.subplots(2, len(chosen_indices), figsize=(2.6 * len(chosen_indices), 5.6))
    for col, idx in enumerate(chosen_indices):
        img_pil = Image.open(test_df.iloc[idx]["path"]).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        rgb_float = np.asarray(img_pil, dtype=np.float32) / 255.0
        inp_tensor = eval_transform(img_pil).unsqueeze(0).to(DEVICE)

        true_cls = test_df.iloc[idx]["dx"]
        pred_idx = int(np.argmax(te_probs[idx]))
        pred_cls = CLASS_NAMES[pred_idx]
        conf = te_probs[idx, pred_idx] * 100.0
        c_set = [CLASS_NAMES[k] for k in np.where(mond_sets[idx])[0]]

        if use_lib:
            grayscale_cam = cam_extractor(input_tensor=inp_tensor, targets=[ClassifierOutputTarget(pred_idx)])[0]
            overlay = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)
        else:
            feats, grads = [], []
            h1 = target_layer.register_forward_hook(lambda m, i, o: feats.append(o))
            h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
            model.zero_grad()
            out = model(inp_tensor)
            out[0, pred_idx].backward()
            h1.remove()
            h2.remove()
            w_cam = grads[0].mean(dim=(2, 3), keepdim=True)
            cam_map = F.relu((w_cam * feats[0]).sum(dim=1, keepdim=True))
            cam_map = F.interpolate(cam_map, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
            cam_np = cam_map.detach().cpu().numpy()
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
            heatmap = plt.get_cmap("jet")(cam_np)[:, :, :3]
            overlay = np.uint8(255 * (0.55 * rgb_float + 0.45 * heatmap))

        axes[0, col].imshow(img_pil)
        axes[0, col].set_title(f"True: {true_cls}\nPred: {pred_cls} ({conf:.1f}%)", fontsize=9)
        axes[0, col].axis("off")

        axes[1, col].imshow(overlay)
        axes[1, col].set_title(f"Grad-CAM++\nSet: {{{','.join(c_set)}}}", fontsize=8.5)
        axes[1, col].axis("off")

    plt.suptitle(f"Grad-CAM++ Lesion Localization & Conformal Sets ({arch_name})", fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_gradcam_plusplus.png"), dpi=300, bbox_inches="tight")
    plt.close()

generate_gradcam_grid(best_art["model"], best_arch, df_test_clean, best_art["te_probs"], mond_sets)

# ==============================================================================
# 10. WRITE HUMAN-READABLE SUMMARY & ZIP ALL OUTPUTS
# ==============================================================================
naive_row = metrics_df[(metrics_df["Architecture"] == "ConvNeXt-Tiny") & (metrics_df["Split"] == "Naive_Random_Split")].iloc[0]
clean_row = metrics_df[(metrics_df["Architecture"] == "ConvNeXt-Tiny") & (metrics_df["Split"] == "Clean_Grouped_Split")].iloc[0]
f1_inflation = round(naive_row["Macro_F1_Pct"] - clean_row["Macro_F1_Pct"], 2)
acc_inflation = round(naive_row["Accuracy_Pct"] - clean_row["Accuracy_Pct"], 2)

summary_lines = [
    "======================================================================",
    "ICCICT 2K27 PAPER RESULTS SUMMARY (READY FOR MANUSCRIPT TABLES & TEXT)",
    "======================================================================",
    f"Dataset: HAM10000 ({total_images} dermoscopic images, {unique_lesions} unique lesions, 7 classes)",
    f"Clean Lesion-Grouped Split: Train={len(df_train_clean)}, Cal={len(df_cal_clean)}, Test={len(df_test_clean)} (0.0% lesion overlap)",
    f"Naive Random Split Leakage Rate: {leakage_pct:.2f}% of test images shared a lesion_id with train/cal",
    f"Data-Leakage Inflation (ConvNeXt-Tiny): +{acc_inflation}% Accuracy, +{f1_inflation}% Macro-F1",
    "",
    "--- TABLE 2: MODEL BENCHMARK & LEAKAGE AUDIT ---",
    metrics_df.to_string(index=False),
    "",
    f"--- TABLE 3: CONFORMAL PREDICTION ({best_arch}, Target Coverage = 90.0%) ---",
    json.dumps(cp_summary, indent=2),
    "",
    cp_df.to_string(index=False),
    "======================================================================",
]

summary_text = "\n".join(summary_lines)
with open(os.path.join(OUT_DIR, "paper_results_summary.txt"), "w") as f:
    f.write(summary_text)

print("\n" + summary_text)

zip_base = "/kaggle/working/iccict_2k27_results" if os.path.exists("/kaggle/working") else "./iccict_2k27_results"
shutil.make_archive(zip_base, "zip", OUT_DIR)
print(f"\nALL DONE! Download '{zip_base}.zip' from the Output tab.")
