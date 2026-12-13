import os
import gc
import sys
import time
import json
import shutil
import random
import urllib.request
import warnings
warnings.filterwarnings("ignore")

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
)

# ==============================================================================
# 1. CONFIGURATION, SEEDS & ENVIRONMENT CHECK
# ==============================================================================
SEEDS = [42, 101, 202]
ALPHA = 0.10          # Target 90.0% coverage (1 - alpha)
IMG_SIZE = 224
BATCH_SIZE = 64

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = "/kaggle/working/iccict_2k27_ext_outputs" if os.path.exists("/kaggle/working") else "./iccict_2k27_ext_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

def check_internet():
    try:
        urllib.request.urlopen("https://download.pytorch.org", timeout=4)
        return True
    except Exception:
        return False

def find_local_weights():
    found = {}
    if not os.path.exists("/kaggle/input"):
        return found
    for dirpath, _, filenames in os.walk("/kaggle/input"):
        for fn in filenames:
            low = fn.lower()
            if low.endswith((".pth", ".pt")):
                full = os.path.join(dirpath, fn)
                if "mobilenet_v3_large" in low:
                    found["MobileNetV3-Large"] = full
                elif "efficientnet_b0" in low:
                    found["EfficientNet-B0"] = full
                elif "convnext_tiny" in low:
                    found["ConvNeXt-Tiny"] = full
    return found

HAS_INTERNET = check_internet()
LOCAL_WEIGHTS = find_local_weights()
HAS_PRETRAINED = HAS_INTERNET or (len(LOCAL_WEIGHTS) > 0)

# Fast RAM caching lets us run 12 epochs (pretrained) or 20 epochs (from scratch)
EPOCHS = 12 if HAS_INTERNET else 20
LR = 3e-4 if HAS_INTERNET else 6e-4
WEIGHT_DECAY = 1e-4

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
LABEL_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

print(f"Device: {DEVICE} | Internet: {HAS_INTERNET} | Local Weights: {list(LOCAL_WEIGHTS.keys())} | Epochs/Run: {EPOCHS}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ==============================================================================
# 2. DISCOVER HAM10000 & OPTIONAL EXTERNAL PAD-UFES-20 + PRE-CACHE 224x224 RAM
# ==============================================================================
def locate_datasets():
    search_roots = ["/kaggle/input", "."]
    ham_meta, ham_imgs = None, {}
    pad_meta, pad_imgs = None, {}

    for root in search_roots:
        if not os.path.exists(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                low = fn.lower()
                full = os.path.join(dirpath, fn)
                if fn == "HAM10000_metadata.csv" and ham_meta is None:
                    ham_meta = full
                elif fn == "metadata.csv" and pad_meta is None:
                    try:
                        cols = pd.read_csv(full, nrows=2).columns
                        if "img_id" in cols and "diagnostic" in cols:
                            pad_meta = full
                    except Exception:
                        pass
                elif low.endswith(".jpg"):
                    stem = os.path.splitext(fn)[0]
                    if stem not in ham_imgs:
                        ham_imgs[stem] = full
                elif low.endswith(".png"):
                    if fn not in pad_imgs:
                        pad_imgs[fn] = full
                    stem = os.path.splitext(fn)[0]
                    if stem not in pad_imgs:
                        pad_imgs[stem] = full
    return ham_meta, ham_imgs, pad_meta, pad_imgs

ham_meta, ham_imgs, pad_meta, pad_imgs = locate_datasets()
if ham_meta is None or len(ham_imgs) == 0:
    raise FileNotFoundError("HAM10000 not found. Attach 'skin-cancer-mnist-ham10000' in Kaggle Input.")

df = pd.read_csv(ham_meta)
df["path"] = df["image_id"].map(ham_imgs)
df = df.dropna(subset=["path"]).reset_index(drop=True)
df["target"] = df["dx"].map(LABEL_TO_IDX)

print(f"HAM10000 loaded: {len(df)} images, {df['lesion_id'].nunique()} unique lesion_ids.")
print("Pre-caching resized 224x224 RGB uint8 images into RAM (~1.5 GB) for high-speed multi-seed training...")
t_cache = time.perf_counter()
X_CACHE = np.empty((len(df), IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
for idx, p in enumerate(df["path"].values):
    with Image.open(p) as im:
        X_CACHE[idx] = np.asarray(im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.uint8)
df["cache_idx"] = np.arange(len(df))
print(f"RAM cache ready in {time.perf_counter() - t_cache:.1f}s.")

# ==============================================================================
# 3. STRICT 4-WAY DISJOINT LESION-GROUPED SPLIT & NAIVE SPLIT
# ==============================================================================
def make_4way_grouped_splits(dataframe, seed):
    sgkf1 = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    dev_idx, test_idx = next(sgkf1.split(dataframe, dataframe["target"], dataframe["lesion_id"]))
    df_dev = dataframe.iloc[dev_idx].reset_index(drop=True)
    df_test = dataframe.iloc[test_idx].reset_index(drop=True)

    sgkf2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    tv_idx, cal_idx = next(sgkf2.split(df_dev, df_dev["target"], df_dev["lesion_id"]))
    df_tv = df_dev.iloc[tv_idx].reset_index(drop=True)
    df_cal_cp = df_dev.iloc[cal_idx].reset_index(drop=True)

    sgkf3 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr_idx, val_idx = next(sgkf3.split(df_tv, df_tv["target"], df_tv["lesion_id"]))
    df_train = df_tv.iloc[tr_idx].reset_index(drop=True)
    df_val = df_tv.iloc[val_idx].reset_index(drop=True)

    sets = [
        set(df_train["lesion_id"]),
        set(df_val["lesion_id"]),
        set(df_cal_cp["lesion_id"]),
        set(df_test["lesion_id"]),
    ]
    for i in range(4):
        for j in range(i + 1, 4):
            assert len(sets[i] & sets[j]) == 0, f"Lesion leakage between split {i} and {j}!"
    return df_train, df_val, df_cal_cp, df_test

def make_naive_4way_splits(dataframe, n_val, n_cal, n_test, seed):
    n_tot = len(dataframe)
    df_tv, df_test = train_test_split(dataframe, test_size=n_test / n_tot, stratify=dataframe["target"], random_state=seed)
    df_tv2, df_cal = train_test_split(df_tv, test_size=n_cal / len(df_tv), stratify=df_tv["target"], random_state=seed)
    df_train, df_val = train_test_split(df_tv2, test_size=n_val / len(df_tv2), stratify=df_tv2["target"], random_state=seed)
    leaked = df_test["lesion_id"].isin(
        set(df_train["lesion_id"]) | set(df_val["lesion_id"]) | set(df_cal["lesion_id"])
    ).sum()
    leak_pct = 100.0 * leaked / len(df_test)
    return df_train.reset_index(drop=True), df_val.reset_index(drop=True), df_cal.reset_index(drop=True), df_test.reset_index(drop=True), leak_pct

tr0, va0, ca0, te0 = make_4way_grouped_splits(df, SEEDS[0])
dist_rows = []
for cls in CLASS_NAMES:
    dist_rows.append({
        "Class": cls,
        "Total_Images": int((df["dx"] == cls).sum()),
        "Unique_Lesions": int(df[df["dx"] == cls]["lesion_id"].nunique()),
        "Train": int((tr0["dx"] == cls).sum()),
        "Val_ES_Temp": int((va0["dx"] == cls).sum()),
        "Cal_CP": int((ca0["dx"] == cls).sum()),
        "Test": int((te0["dx"] == cls).sum()),
    })
pd.DataFrame(dist_rows).to_csv(os.path.join(OUT_DIR, "table1_4way_dataset_split.csv"), index=False)

# ==============================================================================
# 4. DATASET & AUGMENTATION
# ==============================================================================
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=30),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

class CachedHAMDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.indices = dataframe["cache_idx"].values
        self.targets = dataframe["target"].values
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img = Image.fromarray(X_CACHE[self.indices[idx]])
        return self.transform(img), int(self.targets[idx])

def make_loaders(tr_df, val_df, cal_df, te_df):
    return (
        DataLoader(CachedHAMDataset(tr_df, train_transform), batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True),
        DataLoader(CachedHAMDataset(val_df, eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True),
        DataLoader(CachedHAMDataset(cal_df, eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True),
        DataLoader(CachedHAMDataset(te_df, eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True),
    )

# ==============================================================================
# 5. MODEL BUILDER (ONLINE PRETRAINED / LOCAL INPUT WEIGHTS / OFFLINE SCRATCH)
# ==============================================================================
def build_model(arch_name, num_classes=7):
    init_mode = "RandomInit"
    if arch_name == "MobileNetV3-Large":
        if HAS_INTERNET:
            model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
            init_mode = "ImageNet_Online"
        else:
            model = models.mobilenet_v3_large(weights=None)
            if arch_name in LOCAL_WEIGHTS:
                model.load_state_dict(torch.load(LOCAL_WEIGHTS[arch_name], map_location="cpu"), strict=False)
                init_mode = "Local_Pretrained"
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)

    elif arch_name == "EfficientNet-B0":
        if HAS_INTERNET:
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            init_mode = "ImageNet_Online"
        else:
            model = models.efficientnet_b0(weights=None)
            if arch_name in LOCAL_WEIGHTS:
                model.load_state_dict(torch.load(LOCAL_WEIGHTS[arch_name], map_location="cpu"), strict=False)
                init_mode = "Local_Pretrained"
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif arch_name == "ConvNeXt-Tiny":
        if HAS_INTERNET:
            model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
            init_mode = "ImageNet_Online"
        else:
            model = models.convnext_tiny(weights=None)
            if arch_name in LOCAL_WEIGHTS:
                model.load_state_dict(torch.load(LOCAL_WEIGHTS[arch_name], map_location="cpu"), strict=False)
                init_mode = "Local_Pretrained"
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    else:
        raise ValueError(f"Unknown arch: {arch_name}")
    return model.to(DEVICE), init_mode

def get_model_stats(model):
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    tmp_path = os.path.join(OUT_DIR, "_tmp_w.pt")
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
# 6. CALIBRATION, TEMPERATURE SCALING & TRAINING LOOP
# ==============================================================================
def compute_ece(probs, labels, n_bins=15):
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == labels).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1])
        if np.any(mask):
            ece += np.abs(np.mean(acc[mask]) - np.mean(conf[mask])) * np.mean(mask)
    return float(ece)

def compute_brier(probs, labels, num_classes=7):
    one_hot = np.eye(num_classes)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

def fit_temperature(val_logits, val_labels):
    logits_t = torch.tensor(val_logits, dtype=torch.float32, device=DEVICE)
    labels_t = torch.tensor(val_labels, dtype=torch.long, device=DEVICE)
    temp = nn.Parameter(torch.ones(1, device=DEVICE))
    opt = torch.optim.LBFGS([temp], lr=0.02, max_iter=60)

    def closure():
        opt.zero_grad()
        t_c = torch.clamp(temp, min=0.25, max=5.0)
        loss = F.cross_entropy(logits_t / t_c, labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.clamp(temp.detach(), min=0.25, max=5.0).item())

@torch.no_grad()
def predict_logits(model, loader):
    model.eval()
    logits_list, labels_list = [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            out = model(x)
        logits_list.append(out.float().cpu().numpy())
        labels_list.append(y.numpy())
    return np.concatenate(logits_list, axis=0), np.concatenate(labels_list, axis=0)

def train_and_eval_run(arch_name, split_name, seed, tr_df, val_df, cal_df, te_df, epochs=EPOCHS):
    seed_everything(seed)
    tr_loader, val_loader, cal_loader, te_loader = make_loaders(tr_df, val_df, cal_df, te_df)
    model, init_mode = build_model(arch_name, num_classes=len(CLASS_NAMES))

    counts = np.bincount(tr_df["target"].values, minlength=len(CLASS_NAMES)).astype(np.float32)
    weights = (counts.sum() / (len(CLASS_NAMES) * counts)) ** 0.5
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE),
        label_smoothing=0.05
    )

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    best_val_f1 = -1.0
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        for x, y in tr_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

        val_logits, val_y = predict_logits(model, val_loader)
        val_preds = np.argmax(val_logits, axis=1)
        _, _, val_f1, _ = precision_recall_fscore_support(val_y, val_preds, average="macro", zero_division=0)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    train_mins = (time.perf_counter() - t0) / 60.0
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    val_logits, val_y = predict_logits(model, val_loader)
    temp = fit_temperature(val_logits, val_y)

    cal_logits, cal_y = predict_logits(model, cal_loader)
    te_logits, te_y = predict_logits(model, te_loader)

    raw_te_probs = torch.softmax(torch.tensor(te_logits), dim=1).numpy()
    cal_probs = torch.softmax(torch.tensor(cal_logits) / temp, dim=1).numpy()
    te_probs = torch.softmax(torch.tensor(te_logits) / temp, dim=1).numpy()

    ece_before = compute_ece(raw_te_probs, te_y)
    ece_after = compute_ece(te_probs, te_y)
    brier_after = compute_brier(te_probs, te_y)

    te_preds = np.argmax(te_probs, axis=1)
    acc = accuracy_score(te_y, te_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(te_y, te_preds, average="macro", zero_division=0)
    auc = roc_auc_score(te_y, te_probs, multi_class="ovr", average="macro")
    params_m, size_mb, latency_ms = get_model_stats(model)

    metrics = {
        "Seed": seed,
        "Architecture": arch_name,
        "Split": split_name,
        "Init": init_mode,
        "Params_M": round(params_m, 2),
        "Size_MB": round(size_mb, 2),
        "Latency_ms": round(latency_ms, 2),
        "Train_Min": round(train_mins, 2),
        "Accuracy_Pct": round(acc * 100.0, 2),
        "Macro_Prec_Pct": round(prec * 100.0, 2),
        "Macro_Rec_Pct": round(rec * 100.0, 2),
        "Macro_F1_Pct": round(f1 * 100.0, 2),
        "Macro_AUC": round(auc, 4),
        "ECE_Before": round(ece_before, 4),
        "ECE_After": round(ece_after, 4),
        "Brier_After": round(brier_after, 4),
        "Temp": round(temp, 3),
    }
    print(f"[Seed {seed}] {arch_name} ({split_name}) -> Acc: {metrics['Accuracy_Pct']}% | F1: {metrics['Macro_F1_Pct']}% | AUC: {metrics['Macro_AUC']} | ECE: {ece_before:.4f}->{ece_after:.4f} | {train_mins:.1f}m")
    return model, metrics, cal_probs, cal_y, te_probs, te_y

# ==============================================================================
# 7. CONFORMAL PREDICTION: EXACT LAC (ALLOW EMPTY), TOP-1 FALLBACK & APS
# ==============================================================================
def conformal_quantile(scores, alpha):
    n = len(scores)
    level = np.ceil((n + 1) * (1.0 - alpha)) / n
    if level > 1.0:
        return 1.0
    return float(np.quantile(scores, level, method="higher"))

def aps_scores_batch(probs):
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum_p = np.cumsum(sorted_p, axis=1)
    inv_order = np.argsort(order, axis=1)
    return np.take_along_axis(cum_p, inv_order, axis=1)

def build_conformal_sets(cal_probs, cal_y, te_probs, alpha=ALPHA, method="lac", mondrian=False, allow_empty=True):
    n_cal, num_classes = cal_probs.shape
    if method == "lac":
        cal_matrix = 1.0 - cal_probs
        te_matrix = 1.0 - te_probs
    elif method == "aps":
        cal_matrix = aps_scores_batch(cal_probs)
        te_matrix = aps_scores_batch(te_probs)
    else:
        raise ValueError("method must be 'lac' or 'aps'")

    cal_scores = cal_matrix[np.arange(n_cal), cal_y]

    if not mondrian:
        q = conformal_quantile(cal_scores, alpha)
        pred_sets = (te_matrix <= q)
        thresholds = np.full(num_classes, q)
    else:
        thresholds = np.zeros(num_classes)
        for c in range(num_classes):
            thresholds[c] = conformal_quantile(cal_scores[cal_y == c], alpha)
        pred_sets = (te_matrix <= thresholds[None, :])

    if not allow_empty:
        empty_mask = (pred_sets.sum(axis=1) == 0)
        if np.any(empty_mask):
            pred_sets[empty_mask, np.argmax(te_probs[empty_mask], axis=1)] = True

    return pred_sets, thresholds

def evaluate_conformal_sets(pred_sets, te_y):
    sizes = pred_sets.sum(axis=1)
    overall_cov = float(np.mean(pred_sets[np.arange(len(te_y)), te_y])) * 100.0
    per_cls = []
    for c, cname in enumerate(CLASS_NAMES):
        idx = (te_y == c)
        cov_c = float(np.mean(pred_sets[idx, c])) * 100.0 if np.any(idx) else np.nan
        size_c = float(np.mean(sizes[idx])) if np.any(idx) else np.nan
        per_cls.append((cname, int(idx.sum()), cov_c, size_c))
    worst_cov = min(r[2] for r in per_cls if not np.isnan(r[2]))
    return {
        "Overall_Cov_Pct": round(overall_cov, 2),
        "Worst_Class_Cov_Pct": round(worst_cov, 2),
        "Avg_Set_Size": round(float(np.mean(sizes)), 2),
        "Empty_Set_Rate_Pct": round(float(np.mean(sizes == 0)) * 100.0, 2),
        "Singleton_Rate_Pct": round(float(np.mean(sizes == 1)) * 100.0, 2),
        "Referral_Rate_Pct": round(float(np.mean(sizes > 1)) * 100.0, 2),
    }, per_cls

# ==============================================================================
# 8. MULTI-SEED EXECUTION ACROSS ALL 3 ARCHITECTURES + LEAKAGE AUDIT
# ==============================================================================
all_runs = []
leak_rates = []
conformal_runs = []
best_seed42_bundle = None

for seed in SEEDS:
    tr_c, va_c, ca_c, te_c = make_4way_grouped_splits(df, seed)
    tr_n, va_n, ca_n, te_n, leak_pct = make_naive_4way_splits(df, len(va_c), len(ca_c), len(te_c), seed)
    leak_rates.append(leak_pct)
    print(f"\n================ SEED {seed} (Naive Leak Rate: {leak_pct:.2f}% | Grouped: 0.00%) ================")

    m_naive, met_naive, _, _, _, _ = train_and_eval_run(
        "ConvNeXt-Tiny", "Naive_Random_Split", seed, tr_n, va_n, ca_n, te_n
    )
    all_runs.append(met_naive)
    del m_naive
    torch.cuda.empty_cache()

    seed_artifacts = {}
    for arch in ["MobileNetV3-Large", "EfficientNet-B0", "ConvNeXt-Tiny"]:
        model, met, cal_p, cal_y, te_p, te_y = train_and_eval_run(
            arch, "Clean_Grouped_Split", seed, tr_c, va_c, ca_c, te_c
        )
        all_runs.append(met)

        for label, method, mond, allow_emp in [
            ("Marginal_LAC_AllowEmpty", "lac", False, True),
            ("Mondrian_LAC_AllowEmpty", "lac", True, True),
            ("Mondrian_LAC_NoEmpty", "lac", True, False),
            ("Mondrian_APS_NonEmpty", "aps", True, False),
        ]:
            psets, _ = build_conformal_sets(cal_p, cal_y, te_p, alpha=ALPHA, method=method, mondrian=mond, allow_empty=allow_emp)
            csum, _ = evaluate_conformal_sets(psets, te_y)
            csum.update({"Seed": seed, "Architecture": arch, "CP_Method": label})
            conformal_runs.append(csum)

        seed_artifacts[arch] = (model, met, cal_p, cal_y, te_p, te_y, te_c)

    if seed == SEEDS[0]:
        best_arch_s0 = max(
            seed_artifacts.keys(),
            key=lambda a: seed_artifacts[a][1]["Macro_F1_Pct"]
        )
        best_seed42_bundle = (best_arch_s0, *seed_artifacts[best_arch_s0])

        for arch_to_remove in list(seed_artifacts.keys()):
            if arch_to_remove != best_arch_s0:
                del seed_artifacts[arch_to_remove]
    else:
        seed_artifacts.clear()

    if "model" in locals():
        del model
    del seed_artifacts
    torch.cuda.empty_cache()
    gc.collect()

runs_df = pd.DataFrame(all_runs)
runs_df.to_csv(os.path.join(OUT_DIR, "table2_all_seed_runs.csv"), index=False)

def mean_sd_ci(series):
    arr = series.values.astype(float)
    m = np.mean(arr)
    sd = np.std(arr, ddof=1) if len(arr) > 1 else 0.0
    t_crit = 4.3027 if len(arr) == 3 else 1.96
    ci = t_crit * sd / np.sqrt(len(arr))
    return f"{m:.2f} +/- {sd:.2f} (95% CI: {m-ci:.2f}-{m+ci:.2f})"

summary_rows = []
for (arch, split), grp in runs_df.groupby(["Architecture", "Split"]):
    summary_rows.append({
        "Architecture": arch,
        "Split": split,
        "Params_M": grp["Params_M"].iloc[0],
        "Size_MB": grp["Size_MB"].iloc[0],
        "Latency_ms": round(grp["Latency_ms"].mean(), 2),
        "Accuracy_Mean_SD_CI": mean_sd_ci(grp["Accuracy_Pct"]),
        "Macro_F1_Mean_SD_CI": mean_sd_ci(grp["Macro_F1_Pct"]),
        "Macro_AUC_Mean": f"{grp['Macro_AUC'].mean():.4f} +/- {grp['Macro_AUC'].std(ddof=1):.4f}",
        "ECE_Before_Mean": round(grp["ECE_Before"].mean(), 4),
        "ECE_After_Mean": round(grp["ECE_After"].mean(), 4),
    })
summary_bench_df = pd.DataFrame(summary_rows)
summary_bench_df.to_csv(os.path.join(OUT_DIR, "table2_multiseed_summary.csv"), index=False)

best_arch = runs_df[runs_df["Split"] == "Clean_Grouped_Split"].groupby("Architecture")["Macro_F1_Pct"].mean().idxmax()
cp_all_df = pd.DataFrame(conformal_runs)
cp_best_df = cp_all_df[cp_all_df["Architecture"] == best_arch]
cp_agg_rows = []
for method_name, grp in cp_best_df.groupby("CP_Method"):
    cp_agg_rows.append({
        "CP_Method": method_name,
        "Overall_Cov_Mean_SD": f"{grp['Overall_Cov_Pct'].mean():.2f} +/- {grp['Overall_Cov_Pct'].std(ddof=1):.2f}",
        "Worst_Class_Cov_Mean_SD": f"{grp['Worst_Class_Cov_Pct'].mean():.2f} +/- {grp['Worst_Class_Cov_Pct'].std(ddof=1):.2f}",
        "Avg_Set_Size_Mean": round(grp["Avg_Set_Size"].mean(), 2),
        "Empty_Set_Rate_Pct": round(grp["Empty_Set_Rate_Pct"].mean(), 2),
        "Singleton_Rate_Pct": round(grp["Singleton_Rate_Pct"].mean(), 2),
        "Referral_Rate_Pct": round(grp["Referral_Rate_Pct"].mean(), 2),
    })
cp_agg_df = pd.DataFrame(cp_agg_rows)
cp_agg_df.to_csv(os.path.join(OUT_DIR, "table3_conformal_ablation_multiseed.csv"), index=False)

# ==============================================================================
# 9. DETAILED PER-CLASS METRICS & CLASS-WISE CALIBRATION (BEST MODEL, SEED 42)
# ==============================================================================
b_arch, b_model, b_met, b_cal_p, b_cal_y, b_te_p, b_te_y, b_te_df = best_seed42_bundle
b_preds = np.argmax(b_te_p, axis=1)
prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(b_te_y, b_preds, average=None, labels=range(7), zero_division=0)

marg_lac_sets, _ = build_conformal_sets(b_cal_p, b_cal_y, b_te_p, ALPHA, "lac", False, True)
mond_lac_sets, q_lac = build_conformal_sets(b_cal_p, b_cal_y, b_te_p, ALPHA, "lac", True, True)
mond_aps_sets, q_aps = build_conformal_sets(b_cal_p, b_cal_y, b_te_p, ALPHA, "aps", True, False)

per_class_rows = []
for c, cname in enumerate(CLASS_NAMES):
    idx = (b_te_y == c)
    p_c = b_te_p[:, c]
    y_bin = (b_te_y == c).astype(float)
    brier_c = float(np.mean((p_c - y_bin) ** 2))
    per_class_rows.append({
        "Class": cname,
        "Support": int(sup_c[c]),
        "Precision_Pct": round(prec_c[c] * 100.0, 2),
        "Recall_Pct": round(rec_c[c] * 100.0, 2),
        "F1_Pct": round(f1_c[c] * 100.0, 2),
        "Class_Brier": round(brier_c, 4),
        "Marg_LAC_Cov_Pct": round(float(np.mean(marg_lac_sets[idx, c])) * 100.0, 2),
        "Mond_LAC_Cov_Pct": round(float(np.mean(mond_lac_sets[idx, c])) * 100.0, 2),
        "Mond_LAC_Empty_Pct": round(float(np.mean(mond_lac_sets[idx].sum(axis=1) == 0)) * 100.0, 2),
        "Mond_APS_Cov_Pct": round(float(np.mean(mond_aps_sets[idx, c])) * 100.0, 2),
        "Mond_APS_SetSize": round(float(np.mean(mond_aps_sets[idx].sum(axis=1))), 2),
    })
per_class_df = pd.DataFrame(per_class_rows)
per_class_df.to_csv(os.path.join(OUT_DIR, "table4_per_class_metrics_and_cp.csv"), index=False)

# ==============================================================================
# 10. GENUINE EQUATION-19 GRAD-CAM++ vs. GRAD-CAM FAITHFULNESS AUDIT
# ==============================================================================
def compute_cam_map(model, target_layer, inp_tensor, class_idx, method="gradcam++"):
    model.eval()
    feats, grads = [], []
    h1 = target_layer.register_forward_hook(lambda m, i, o: feats.append(o.detach()))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0].detach()))
    model.zero_grad()
    out = model(inp_tensor)
    out[0, class_idx].backward()
    h1.remove()
    h2.remove()

    activations = feats[0].cpu().numpy()
    grad_np = grads[0].cpu().numpy()

    if method == "gradcam++":
        grads_power_2 = grad_np ** 2
        grads_power_3 = grads_power_2 * grad_np
        sum_activations = np.sum(activations, axis=(2, 3), keepdims=True)
        eps = 1e-6
        aij = grads_power_2 / (2.0 * grads_power_2 + sum_activations * grads_power_3 + eps)
        aij = np.where(grad_np != 0.0, aij, 0.0)
        weights = np.sum(np.maximum(grad_np, 0.0) * aij, axis=(2, 3))
    else:
        weights = np.mean(grad_np, axis=(2, 3))

    cam = np.sum(weights[:, :, None, None] * activations, axis=1)[0]
    cam = np.maximum(cam, 0.0)
    cam_t = F.interpolate(torch.tensor(cam)[None, None, ...], size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0].numpy()
    cam_min, cam_max = cam_t.min(), cam_t.max()
    if cam_max > cam_min:
        cam_t = (cam_t - cam_min) / (cam_max - cam_min)
    else:
        cam_t = np.zeros_like(cam_t)
    return cam_t

def evaluate_cam_faithfulness(model, test_df, te_probs, n_samples=100):
    target_layer = model.features[-1]
    sample_indices = np.linspace(0, len(test_df) - 1, min(n_samples, len(test_df)), dtype=int)
    res_rows = []

    for method in ["gradcam", "gradcam++"]:
        drops, inc_flags = [], []
        for idx in sample_indices:
            arr_rgb = X_CACHE[test_df.iloc[idx]["cache_idx"]]
            img_pil = Image.fromarray(arr_rgb)
            inp = eval_transform(img_pil).unsqueeze(0).to(DEVICE)
            pred_cls = int(np.argmax(te_probs[idx]))

            with torch.no_grad():
                orig_prob = float(torch.softmax(model(inp), dim=1)[0, pred_cls].item())

            cam_mask = compute_cam_map(model, target_layer, inp, pred_cls, method=method)
            masked_np = np.clip(arr_rgb.astype(np.float32) * cam_mask[:, :, None], 0, 255).astype(np.uint8)
            masked_inp = eval_transform(Image.fromarray(masked_np)).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                exp_prob = float(torch.softmax(model(masked_inp), dim=1)[0, pred_cls].item())

            drop = max(0.0, orig_prob - exp_prob) / max(orig_prob, 1e-8) * 100.0
            drops.append(drop)
            inc_flags.append(1.0 if exp_prob > orig_prob else 0.0)

        res_rows.append({
            "XAI_Method": "Grad-CAM" if method == "gradcam" else "Grad-CAM++ (Eq. 19)",
            "Samples_Audited": len(sample_indices),
            "Avg_Drop_Pct_LowerBetter": round(float(np.mean(drops)), 2),
            "Increase_In_Conf_Pct_HigherBetter": round(float(np.mean(inc_flags)) * 100.0, 2),
        })
    return pd.DataFrame(res_rows)

xai_df = evaluate_cam_faithfulness(b_model, b_te_df, b_te_p, n_samples=100)
xai_df.to_csv(os.path.join(OUT_DIR, "table5_xai_faithfulness.csv"), index=False)

# ==============================================================================
# 11. EXTERNAL VALIDATION ON PAD-UFES-20 (IF ATTACHED IN /kaggle/input)
# ==============================================================================
external_summary_text = "External Validation: PAD-UFES-20 not attached under /kaggle/input (skipped)."

if pad_meta is not None and len(pad_imgs) > 0:
    print("\n--- Running External Validation on PAD-UFES-20 ---")
    pad_df = pd.read_csv(pad_meta)
    pad_df["path"] = pad_df["img_id"].map(pad_imgs)
    pad_df = pad_df.dropna(subset=["path"]).reset_index(drop=True)

    pad_to_ham = {"MEL": "mel", "NEV": "nv", "BCC": "bcc", "ACK": "akiec", "SEK": "bkl"}
    pad_in = pad_df[pad_df["diagnostic"].isin(pad_to_ham.keys())].copy().reset_index(drop=True)
    pad_in["target"] = pad_in["diagnostic"].map(pad_to_ham).map(LABEL_TO_IDX)

    class ExtDataset(Dataset):
        def __init__(self, paths, targets):
            self.paths, self.targets = paths, targets
        def __len__(self):
            return len(self.paths)
        def __getitem__(self, i):
            with Image.open(self.paths[i]) as im:
                im = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
                return eval_transform(im), int(self.targets[i])

    ext_loader = DataLoader(ExtDataset(pad_in["path"].values, pad_in["target"].values), batch_size=BATCH_SIZE, shuffle=False)
    ext_logits, ext_y = predict_logits(b_model, ext_loader)
    ext_probs = torch.softmax(torch.tensor(ext_logits) / b_met["Temp"], dim=1).numpy()
    ext_preds = np.argmax(ext_probs, axis=1)

    ext_acc = accuracy_score(ext_y, ext_preds) * 100.0
    _, _, ext_f1, _ = precision_recall_fscore_support(ext_y, ext_preds, labels=[0, 1, 2, 4, 5], average="macro", zero_division=0)
    mel_idx = (ext_y == LABEL_TO_IDX["mel"])
    ext_mel_rec = float(np.mean(ext_preds[mel_idx] == LABEL_TO_IDX["mel"])) * 100.0 if np.any(mel_idx) else 0.0

    ext_mond_lac, _ = build_conformal_sets(b_cal_p, b_cal_y, ext_probs, ALPHA, "lac", True, True)
    ext_mond_aps, _ = build_conformal_sets(b_cal_p, b_cal_y, ext_probs, ALPHA, "aps", True, False)
    ext_lac_cov = float(np.mean(ext_mond_lac[np.arange(len(ext_y)), ext_y])) * 100.0
    ext_lac_empty = float(np.mean(ext_mond_lac.sum(axis=1) == 0)) * 100.0
    ext_aps_cov = float(np.mean(ext_mond_aps[np.arange(len(ext_y)), ext_y])) * 100.0

    pad_scc = pad_df[pad_df["diagnostic"] == "SCC"].copy().reset_index(drop=True)
    scc_empty, scc_ref = 0.0, 0.0
    if len(pad_scc) > 0:
        scc_loader = DataLoader(ExtDataset(pad_scc["path"].values, np.zeros(len(pad_scc), dtype=int)), batch_size=BATCH_SIZE, shuffle=False)
        scc_logits, _ = predict_logits(b_model, scc_loader)
        scc_probs = torch.softmax(torch.tensor(scc_logits) / b_met["Temp"], dim=1).numpy()
        scc_lac, _ = build_conformal_sets(b_cal_p, b_cal_y, scc_probs, ALPHA, "lac", True, True)
        scc_sizes = scc_lac.sum(axis=1)
        scc_empty = float(np.mean(scc_sizes == 0)) * 100.0
        scc_ref = float(np.mean(scc_sizes != 1)) * 100.0

    ext_res = {
        "Dataset": "PAD-UFES-20 (Clinical Smartphone Domain Shift)",
        "Shared_5Class_N": len(pad_in),
        "Acc_5Class_Pct": round(ext_acc, 2),
        "Macro_F1_5Class_Pct": round(ext_f1 * 100.0, 2),
        "Melanoma_Recall_Pct": round(ext_mel_rec, 2),
        "Mondrian_LAC_Cov_Pct": round(ext_lac_cov, 2),
        "Mondrian_LAC_Empty_OOD_Pct": round(ext_lac_empty, 2),
        "Mondrian_APS_Cov_Pct": round(ext_aps_cov, 2),
        "Unseen_SCC_N": len(pad_scc),
        "Unseen_SCC_Empty_Rate_Pct": round(scc_empty, 2),
        "Unseen_SCC_Abstain_Or_Refer_Pct": round(scc_ref, 2),
    }
    pd.DataFrame([ext_res]).to_csv(os.path.join(OUT_DIR, "table6_external_pad_ufes_20.csv"), index=False)
    external_summary_text = json.dumps(ext_res, indent=2)
    print("External Validation Result:\n" + external_summary_text)

# ==============================================================================
# 12. GENERATE 300-DPI PUBLICATION FIGURES
# ==============================================================================
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
clean_grp = runs_df[runs_df["Split"] == "Clean_Grouped_Split"].groupby("Architecture")
archs = ["MobileNetV3-Large", "EfficientNet-B0", "ConvNeXt-Tiny"]
acc_m = [clean_grp.get_group(a)["Accuracy_Pct"].mean() for a in archs]
acc_s = [clean_grp.get_group(a)["Accuracy_Pct"].std(ddof=1) for a in archs]
f1_m = [clean_grp.get_group(a)["Macro_F1_Pct"].mean() for a in archs]
f1_s = [clean_grp.get_group(a)["Macro_F1_Pct"].std(ddof=1) for a in archs]

x = np.arange(len(archs))
w = 0.35
axes[0].bar(x - w/2, acc_m, yerr=acc_s, capsize=4, width=w, label="Accuracy (%)", color="#2b5c8f")
axes[0].bar(x + w/2, f1_m, yerr=f1_s, capsize=4, width=w, label="Macro-F1 (%)", color="#d95f02")
axes[0].set_xticks(x)
axes[0].set_xticklabels(archs, rotation=10)
axes[0].set_ylim(0, 100)
axes[0].set_ylabel("Score (% Mean +/- SD, 3 Seeds)")
axes[0].set_title("(a) Multi-Seed Leak-Free Benchmark")
axes[0].legend(frameon=True)
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

conv_naive = runs_df[(runs_df["Architecture"] == "ConvNeXt-Tiny") & (runs_df["Split"] == "Naive_Random_Split")]
conv_clean = runs_df[(runs_df["Architecture"] == "ConvNeXt-Tiny") & (runs_df["Split"] == "Clean_Grouped_Split")]
x2 = np.arange(2)
axes[1].bar(x2 - w/2, [conv_naive["Accuracy_Pct"].mean(), conv_clean["Accuracy_Pct"].mean()],
            yerr=[conv_naive["Accuracy_Pct"].std(ddof=1), conv_clean["Accuracy_Pct"].std(ddof=1)],
            capsize=4, width=w, label="Accuracy (%)", color="#2b5c8f")
axes[1].bar(x2 + w/2, [conv_naive["Macro_F1_Pct"].mean(), conv_clean["Macro_F1_Pct"].mean()],
            yerr=[conv_naive["Macro_F1_Pct"].std(ddof=1), conv_clean["Macro_F1_Pct"].std(ddof=1)],
            capsize=4, width=w, label="Macro-F1 (%)", color="#d95f02")
axes[1].set_xticks(x2)
axes[1].set_xticklabels([f"Naive Split\n({np.mean(leak_rates):.1f}% Leak)", "4-Way Grouped\n(0.0% Leak)"])
axes[1].set_ylim(0, 100)
axes[1].set_title("(b) 3-Seed Leakage Audit (ConvNeXt-Tiny)")
axes[1].legend(frameon=True)
axes[1].grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig1_multiseed_benchmark.png"), dpi=300)
plt.close()

cm = confusion_matrix(b_te_y, b_preds)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0
fig, ax = plt.subplots(figsize=(7.2, 5.8))
sns.heatmap(cm_norm, annot=True, fmt=".1f", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax,
            cbar_kws={"label": "Row Recall (%)"})
ax.set_xlabel("Predicted Class")
ax.set_ylabel("True Class")
ax.set_title(f"Normalized Confusion Matrix — {b_arch} (Leak-Free Test Split)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig2_confusion_matrix.png"), dpi=300)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
xc = np.arange(len(CLASS_NAMES))
w3 = 0.27
axes[0].bar(xc - w3, per_class_df["Marg_LAC_Cov_Pct"], width=w3, label="Marginal LAC (AllowEmpty)", color="#7570b3")
axes[0].bar(xc, per_class_df["Mond_LAC_Cov_Pct"], width=w3, label="Mondrian LAC (AllowEmpty)", color="#1b9e77")
axes[0].bar(xc + w3, per_class_df["Mond_APS_Cov_Pct"], width=w3, label="Mondrian APS (Non-Empty)", color="#e6ab02")
axes[0].axhline(90.0, color="crimson", linestyle="--", linewidth=1.4, label="Target (90%)")
axes[0].set_xticks(xc)
axes[0].set_xticklabels(CLASS_NAMES)
axes[0].set_ylim(0, 108)
axes[0].set_ylabel("Empirical Coverage (%)")
axes[0].set_title("(a) Per-Class Coverage Across Conformal Methods")
axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

axes[1].bar(xc - w/2, per_class_df["Mond_LAC_Empty_Pct"], width=w, label="Mondrian LAC Empty Rate (%)", color="#d95f02")
axes[1].bar(xc + w/2, per_class_df["Mond_APS_SetSize"] * 10.0, width=w, label="Mondrian APS Size (x10)", color="#1b9e77")
axes[1].set_xticks(xc)
axes[1].set_xticklabels(CLASS_NAMES)
axes[1].set_ylabel("Empty Rate (%) / Scaled Set Size")
axes[1].set_title("(b) LAC Empty-Set Abstention vs. APS Size")
axes[1].legend(fontsize=8.5, frameon=True)
axes[1].grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig3_conformal_ablation.png"), dpi=300)
plt.close()

priority = ["mel", "bcc", "akiec", "bkl", "vasc", "nv"]
chosen = []
for c in priority:
    m = np.where((b_te_df["dx"].values == c) & (b_preds == LABEL_TO_IDX[c]))[0]
    if len(m) == 0:
        m = np.where(b_te_df["dx"].values == c)[0]
    if len(m) > 0:
        chosen.append(int(m[0]))

fig, axes = plt.subplots(2, len(chosen), figsize=(2.6 * len(chosen), 5.6))
for col, idx in enumerate(chosen):
    arr_rgb = X_CACHE[b_te_df.iloc[idx]["cache_idx"]]
    rgb_f = arr_rgb.astype(np.float32) / 255.0
    inp = eval_transform(Image.fromarray(arr_rgb)).unsqueeze(0).to(DEVICE)
    pred_i = int(b_preds[idx])
    cam_t = compute_cam_map(b_model, b_model.features[-1], inp, pred_i, method="gradcam++")
    heat = plt.get_cmap("jet")(cam_t)[:, :, :3]
    overlay = np.uint8(255 * (0.55 * rgb_f + 0.45 * heat))

    lac_set = [CLASS_NAMES[k] for k in np.where(mond_lac_sets[idx])[0]]
    aps_set = [CLASS_NAMES[k] for k in np.where(mond_aps_sets[idx])[0]]
    lac_str = "EMPTY" if len(lac_set) == 0 else ",".join(lac_set)

    axes[0, col].imshow(arr_rgb)
    axes[0, col].set_title(f"True: {b_te_df.iloc[idx]['dx']}\nPred: {CLASS_NAMES[pred_i]} ({b_te_p[idx, pred_i]*100:.1f}%)", fontsize=9)
    axes[0, col].axis("off")

    axes[1, col].imshow(overlay)
    axes[1, col].set_title(f"Eq.19 Grad-CAM++\nLAC:{{{lac_str}}} | APS:{{{','.join(aps_set)}}}", fontsize=7.8)
    axes[1, col].axis("off")

plt.suptitle(f"Genuine Eq. 19 Grad-CAM++ Localization & Conformal Sets ({b_arch})", fontsize=11, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig4_gradcam_plusplus_v2.png"), dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# 13. SAVE EXTENDED TEXT SUMMARY & ZIP ALL OUTPUTS
# ==============================================================================
summary_lines = [
    "==============================================================================",
    "ICCICT 2K27 EXTENDED RESULTS SUMMARY (MULTI-SEED, STRICT 4-WAY SPLIT)",
    "==============================================================================",
    f"Seeds Run: {SEEDS} | Epochs/Run: {EPOCHS} | Init: {'Pretrained' if HAS_PRETRAINED else 'From-Scratch'}",
    f"4-Way Lesion-Disjoint Split (Seed 42): Train={len(tr0)}, Val={len(va0)}, Cal_CP={len(ca0)}, Test={len(te0)}",
    f"Naive Random Split Lesion Leakage (3-Seed Mean): {np.mean(leak_rates):.2f}% +/- {np.std(leak_rates, ddof=1):.2f}%",
    "",
    "--- TABLE 2: MULTI-SEED BENCHMARK (MEAN +/- SD, 95% CI) ---",
    summary_bench_df.to_string(index=False),
    "",
    f"--- TABLE 3: CONFORMAL ABLATION ({best_arch}, 3-SEED MEAN +/- SD, alpha={ALPHA}) ---",
    cp_agg_df.to_string(index=False),
    "",
    f"--- TABLE 4: PER-CLASS METRICS & CONFORMAL BREAKDOWN ({b_arch}, SEED 42) ---",
    per_class_df.to_string(index=False),
    "",
    "--- TABLE 5: GRAD-CAM vs. GENUINE GRAD-CAM++ FAITHFULNESS (100 TEST IMAGES) ---",
    xai_df.to_string(index=False),
    "",
    "--- TABLE 6: EXTERNAL VALIDATION (PAD-UFES-20) ---",
    external_summary_text,
    "==============================================================================",
]

summary_text = "\n".join(summary_lines)
with open(os.path.join(OUT_DIR, "paper_results_summary_v2.txt"), "w") as f:
    f.write(summary_text)

print("\n" + summary_text)

zip_base = "/kaggle/working/iccict_2k27_extended_results" if os.path.exists("/kaggle/working") else "./iccict_2k27_extended_results"
shutil.make_archive(zip_base, "zip", OUT_DIR)
print(f"\nALL DONE! Download '{zip_base}.zip' from the Output tab.")
