import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from skimage.exposure import match_histograms
from sklearn.metrics import precision_recall_curve, roc_curve, auc, average_precision_score
import matplotlib.pyplot as plt
import pandas as pd

# Read in data from folder dir string
def load_data(dir_name):
    data = []
    for file_name in os.listdir(dir_name):
        if file_name.endswith(".png"):
            file_path = os.path.join(dir_name, file_name)
        image = cv2.imread(file_path, cv2.IMREAD_COLOR)
        data.append(image)
    return np.array(data)

# Apply transform function to list of patches
def transform_std(ff1, ff2, bg1, bg2):
    # Combine all patches from firefly and background
    all_patches = np.concatenate((ff1, ff2, bg1, bg2), axis=0)

    # Calculate mean and std for each channel across all patches
    target_mean = np.mean(all_patches, axis=(0, 1, 2))
    target_std = np.std(all_patches, axis=(0, 1, 2))

    # Normalize all patches to the global average
    epsilon = 1e-8
    ff1_transform = (ff1 - target_mean) / (target_std + epsilon)
    ff2_transform = (ff2 - target_mean) / (target_std + epsilon)
    bg1_transform = (bg1 - target_mean) / (target_std + epsilon)
    bg2_transform = (bg2 - target_mean) / (target_std + epsilon)

    return np.array(ff1_transform), np.array(ff2_transform), np.array(bg1_transform), np.array(bg2_transform)

def transform_per_species_std(ff1, ff2, bg1, bg2):
    epsilon = 1e-8
    
    # Normalize pyralis data
    pyralis_patches = np.concatenate((ff1, bg1), axis=0)
    pyralis_mean = np.mean(pyralis_patches, axis=(0, 1, 2))
    pyralis_std = np.std(pyralis_patches, axis=(0, 1, 2))
    ff1_transform = (ff1 - pyralis_mean) / (pyralis_std + epsilon)
    bg1_transform = (bg1 - pyralis_mean) / (pyralis_std + epsilon)
    
    # Normalize frontalis data
    frontalis_patches = np.concatenate((ff2, bg2), axis=0)
    frontalis_mean = np.mean(frontalis_patches, axis=(0, 1, 2))
    frontalis_std = np.std(frontalis_patches, axis=(0, 1, 2))
    ff2_transform = (ff2 - frontalis_mean) / (frontalis_std + epsilon)
    bg2_transform = (bg2 - frontalis_mean) / (frontalis_std + epsilon)
    
    return np.array(ff1_transform), np.array(ff2_transform), np.array(bg1_transform), np.array(bg2_transform)

def transform_hist(ff1, ff2, bg1, bg2):
    all_patches = np.concatenate((ff2, bg2), axis=0)

    # Flatten all patches to create the reference distribution
    reference = all_patches.reshape(-1, all_patches.shape[-1])
    
    print("Reference shape:", reference.shape)
    
    # Transform firefly patches
    ff1_transform = []
    for patch in ff1:
        h, w, c = patch.shape
        patch_flat = patch.reshape(-1, c)
        matched_flat = match_histograms(patch_flat, reference, channel_axis=-1)
        matched = matched_flat.reshape(h, w, c)
        ff1_transform.append(matched)
    
    ff2_transform = []
    for patch in ff2:
        h, w, c = patch.shape
        patch_flat = patch.reshape(-1, c)
        matched_flat = match_histograms(patch_flat, reference, channel_axis=-1)
        matched = matched_flat.reshape(h, w, c)
        ff2_transform.append(matched)
    
    # Transform background patches
    bg1_transform = []
    for patch in bg1:
        h, w, c = patch.shape
        patch_flat = patch.reshape(-1, c)
        matched_flat = match_histograms(patch_flat, reference, channel_axis=-1)
        matched = matched_flat.reshape(h, w, c)
        bg1_transform.append(matched)

    bg2_transform = []
    for patch in bg2:
        h, w, c = patch.shape
        patch_flat = patch.reshape(-1, c)
        matched_flat = match_histograms(patch_flat, reference, channel_axis=-1)
        matched = matched_flat.reshape(h, w, c)
        bg2_transform.append(matched)

    return np.array(ff1_transform), np.array(ff2_transform), np.array(bg1_transform), np.array(bg2_transform)


def learn_model(train_transform):
    import numpy as _np
    from tqdm import tqdm
    import torch, torch.nn as nn, torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

    # Unpack into X (N,C,H,W) and y (N,)
    if isinstance(train_transform, tuple) and len(train_transform) == 2:
        X, y = train_transform
        X = _np.asarray(X)
        y = _np.asarray(y).astype(_np.int64)
        if X.ndim != 4:
            raise ValueError("X_train must have shape (N,H,W,C) or (N,C,H,W)")
        X_nchw = X if X.shape[1] in (1,3) else _np.transpose(X, (0,3,1,2))
    elif isinstance(train_transform, dict):
        fire = _np.asarray(train_transform.get('firefly'))
        back = _np.asarray(train_transform.get('background'))
        if fire is None or back is None:
            raise ValueError("Dict must have 'firefly' and 'background' arrays")
        X = _np.concatenate([fire, back], axis=0)
        y = _np.concatenate([
            _np.ones(len(fire), dtype=_np.int64),
            _np.zeros(len(back), dtype=_np.int64)
        ], axis=0)
        if X.ndim != 4:
            raise ValueError("Input arrays must have shape (N,H,W,C) or (N,C,H,W)")
        X_nchw = X if X.shape[1] in (1,3) else _np.transpose(X, (0,3,1,2))
    else:
        raise ValueError("train_transform must be a (X,y) tuple or a dict with 'firefly'/'background'")

    X_t = torch.from_numpy(X_nchw).float()
    y_t = torch.from_numpy(y).long()

    DEVICE = ("mps" if torch.backends.mps.is_available()
              else "cuda" if torch.cuda.is_available() else "cpu")

    # Weighted sampler for class imbalance
    import numpy as _np2
    class_counts = _np2.bincount(y)
    total = class_counts.sum()
    weights = torch.tensor([total / max(c, 1) for c in class_counts], dtype=torch.float)
    sample_weights = weights[y_t]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(y_t), replacement=True)

    ds = TensorDataset(X_t, y_t)
    dl = DataLoader(ds, batch_size=128, sampler=sampler, shuffle=False)

    # Small CNN appropriate for tiny patches
    class TinyCNN(nn.Module):
        def __init__(self, in_ch, num_classes=2):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(in_ch, 16, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
            )
            self.fc = nn.Linear(32, num_classes)
        def forward(self, x):
            x = self.features(x)
            x = x.flatten(1)
            return self.fc(x)

    in_ch = X_t.shape[1]
    model = TinyCNN(in_ch).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights.to(DEVICE))
    optimizer = optim.AdamW(model.parameters(), lr=3e-4)

    for ep in range(1, 21):
        model.train();
        for xb, yb in tqdm(dl, desc=f"train {ep:02d}", ncols=100, leave=False):
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward(); optimizer.step()
    model.eval()
    return model

def plot_pr_roc_curves(df):
    detections = df[df['type'].isin(['TP', 'FP'])].copy()
            
    y_true = (detections['type'] == 'TP').astype(int)
    y_score = detections['firefly_logit']

    precision, recall, thresholds_pr = precision_recall_curve(y_true, y_score)
    fpr, tpr, thresholds_roc = roc_curve(y_true, y_score)

    avg_precision = average_precision_score(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    ax1.plot(recall, precision, color='b', label=f'AP = {avg_precision:.2f}')
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel('Recall')
    ax1.set_ylabel('Precision')
    ax1.set_title('Precision-Recall Curve')
    ax1.legend(loc='lower left')
    ax1.grid(True)

    ax2.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.2f}')
    ax2.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel('False Positive Rate')
    ax2.set_ylabel('True Positive Rate (Recall)')
    ax2.set_title('Receiver Operating Characteristic (ROC) Curve')
    ax2.legend(loc="lower right")
    ax2.grid(True)
        
    plt.tight_layout()
    plt.show()

def evaluate_model(model, test_transform, return_probs=False):
    import numpy as _np
    import torch, torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    if isinstance(test_transform, tuple) and len(test_transform) == 2:
        X, y = test_transform
        X = _np.asarray(X)
        y = _np.asarray(y).astype(_np.int64)
        if X.ndim != 4:
            raise ValueError("X_test must have shape (N,H,W,C) or (N,C,H,W)")
        X_nchw = X if X.shape[1] in (1,3) else _np.transpose(X, (0,3,1,2))
    elif isinstance(test_transform, dict):
        fire = _np.asarray(test_transform.get('firefly'))
        back = _np.asarray(test_transform.get('background'))
        if fire is None or back is None:
            raise ValueError("Dict must have 'firefly' and 'background' arrays")
        X = _np.concatenate([fire, back], axis=0)
        y = _np.concatenate([
            _np.ones(len(fire), dtype=_np.int64),
            _np.zeros(len(back), dtype=_np.int64)
        ], axis=0)
        if X.ndim != 4:
            raise ValueError("Input arrays must have shape (N,H,W,C) or (N,C,H,W)")
        X_nchw = X if X.shape[1] in (1,3) else _np.transpose(X, (0,3,1,2))
    else:
        raise ValueError("test_transform must be a (X,y) tuple or a dict with 'firefly'/'background'")

    X_t = torch.from_numpy(X_nchw).float()
    y_t = torch.from_numpy(y).long()
    dl = DataLoader(TensorDataset(X_t, y_t), batch_size=128, shuffle=False)

    DEVICE = ("mps" if torch.backends.mps.is_available()
              else "cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(DEVICE).eval()
    criterion = nn.CrossEntropyLoss()

    test_loss = corr = tot = 0
    all_preds = []
    all_labels = []
    all_probs = []
    with torch.no_grad():
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb)
            test_loss += criterion(out, yb).item()*xb.size(0)
            preds = out.argmax(1)
            probs = torch.softmax(out, dim=1)[:, 1]
            corr += (out.argmax(1)==yb).sum().item(); tot += xb.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(yb.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    print("Confusion Matrix:")
    print(cm)
    acc = (corr / tot) if tot else 0.0

    results = {"test_loss": (test_loss / tot) if tot else 0.0,
            "test_acc": acc,
            "n_samples": tot}
    
    if return_probs:
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        types = []
        for true_label, pred_label in zip(all_labels, all_preds):
            if true_label == 1 and pred_label == 1:
                types.append('TP')
            elif true_label == 0 and pred_label == 1:
                types.append('FP')
            elif true_label == 0 and pred_label == 0:
                types.append('TN')
            else:
                types.append('FN')
        
        df = pd.DataFrame({
            'type': types,
            'firefly_logit': all_probs,
            'true_label': all_labels,
            'pred_label': all_preds
        })
        results['df'] = df

    return results


def main():
    ff_paths = [
        'C:/Users/Sam/Desktop/CODING/Fireflies/datasets/frontalis and pyrallis balanced data/pyralis_firefly/',
        'C:/Users/Sam/Desktop/CODING/Fireflies/datasets/frontalis and pyrallis balanced data/frontalis_firefly/'
    ]
    firefly_pyrallis = load_data(ff_paths[0])
    firefly_frontalis = load_data(ff_paths[1])

    bg_paths = [
        'C:/Users/Sam/Desktop/CODING/Fireflies/datasets/frontalis and pyrallis balanced data/pyralis_background/',
        'C:/Users/Sam/Desktop/CODING/Fireflies/datasets/frontalis and pyrallis balanced data/frontalis_background/'
    ]
    background_pyrallis = load_data(bg_paths[0])
    background_frontalis = load_data(bg_paths[1])

    firefly_transform_pyrallis, firefly_transform_frontalis, background_transform_pyrallis, background_transform_frontalis = transform_hist(firefly_pyrallis, 
                                                                                                                                            firefly_frontalis, 
                                                                                                                                            background_pyrallis, 
                                                                                                                                            background_frontalis)

    # Split data:
    firefly_train_pyrallis, firefly_test_pyrallis = train_test_split(
        firefly_transform_pyrallis, test_size=0.25, random_state=1
    )
    background_train_pyrallis, background_test_pyrallis = train_test_split(
        background_transform_pyrallis, test_size=0.25, random_state=1
    )

    firefly_train_frontalis, firefly_test_frontalis = train_test_split(
        firefly_transform_frontalis, test_size=0.25, random_state=1
    )
    background_train_frontalis, background_test_frontalis = train_test_split(
        background_transform_frontalis, test_size=0.25, random_state=1
    )
    
    combined_train = {
        'firefly': np.concatenate((firefly_train_pyrallis, firefly_train_frontalis), axis=0),
        'background': np.concatenate((background_train_pyrallis, background_train_frontalis), axis=0)
    }
    combined_test = {
        'firefly': np.concatenate((firefly_test_pyrallis, firefly_test_frontalis), axis=0),
        'background': np.concatenate((background_test_pyrallis, background_test_frontalis), axis=0)
    }

    frontalis_test = {
        'firefly': firefly_test_frontalis,
        'background': background_test_frontalis
    }
    pyralis_test = {
        'firefly': firefly_test_pyrallis,
        'background': background_test_pyrallis
    }

    model = learn_model(combined_train)

    print("Combined Test Results:")
    results = evaluate_model(model, combined_test, return_probs=False)
    #plot_pr_roc_curves(results['df'])
    print(results)
    print("==================")
    print("Frontalis Test Results:")
    results_frontalis = evaluate_model(model, frontalis_test, return_probs=False)
    print(results_frontalis)
    print("==================")
    print("Pyralis Test Results:")
    results_pyralis = evaluate_model(model, pyralis_test, return_probs=False)
    print(results_pyralis)

if __name__ == "__main__":
    main()
