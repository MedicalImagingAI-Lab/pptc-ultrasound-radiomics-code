# -*- coding: utf-8 -*-
"""
TN5000 阶段一预训练脚本
- 三个模型: ResNet18, ConvNeXt V2-Tiny, EfficientNetV2-S
- 统一随机种子 42
- 按病例ID排序后分层划分 4000:500:500
- class_weight 平衡良恶性
- 保存验证集最优权重用于二阶段
"""

import os
import sys
import csv
import json
import random
import numpy as np
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models as tv_models
from PIL import Image
import timm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix

# ==================== 配置 ====================
SEED = 42
DATA_ROOT = Path(os.environ.get("TN5000_DATA", "data/TN5000"))
WEIGHT_DIR = Path(os.environ.get("TN5000_INITIAL_WEIGHTS", "local_weights/imagenet"))
OUTPUT_DIR = Path(os.environ.get("TN5000_OUTPUT", "local_weights/tn5000"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 划分比例 4000:500:500 = 8:1:1
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# 训练超参数（三模型统一训练条件，仅 lr/wd 差异化）
BATCH_SIZE = 32
NUM_EPOCHS = 50
EARLY_STOP_PATIENCE = 10
NUM_WORKERS = 0  # Windows 下设 0 更稳定

# ImageNet 归一化参数
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# 模型配置
MODEL_CONFIGS = {
    "resnet18": {
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "weight_file": "resnet18-f37072fd.pth",
    },
    "convnextv2_tiny": {
        "lr": 5e-4,
        "weight_decay": 1e-2,
        "weight_file": "convnextv2_tiny_imagenet.pth",
        "timm_name": "convnextv2_tiny.fcmae",
    },
    "efficientnetv2_s": {
        "lr": 5e-4,
        "weight_decay": 1e-2,
        "weight_file": "efficientnetv2_s_imagenet.pth",
        "timm_name": "tf_efficientnetv2_s.in21k_ft_in1k",
    },
}
# ============================================


def set_seed(seed=42):
    """统一设置所有随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"[Seed] 所有随机种子已设置为 {seed}")


def load_data_paths(data_root):
    """加载所有图片路径，按病例ID排序，返回 (paths, labels, case_ids)"""
    paths = []
    labels = []
    case_ids = []

    for label_name, label_id in [("benign", 0), ("malignant", 1)]:
        img_dir = data_root / label_name
        if not img_dir.exists():
            print(f"[Warning] 目录不存在: {img_dir}")
            continue
        for img_path in sorted(img_dir.glob("*.jpg")):
            # 从文件名提取病例ID: b_000001.jpg -> 000001
            stem = img_path.stem  # b_000001
            case_id = stem.split("_")[1] if "_" in stem else stem
            paths.append(str(img_path))
            labels.append(label_id)
            case_ids.append(case_id)

    # 按病例ID排序（先按标签分组，每组内按病例ID排序）
    combined = list(zip(paths, labels, case_ids))
    # 排序键: (标签, 病例ID)，保证良恶性各自按ID排序
    combined.sort(key=lambda x: (x[1], x[2]))
    paths = [x[0] for x in combined]
    labels = [x[1] for x in combined]
    case_ids = [x[2] for x in combined]

    print(f"[Data] 总样本数: {len(paths)}")
    print(f"[Data] 良性: {labels.count(0)}, 恶性: {labels.count(1)}")
    print(f"[Data] 已按病例ID排序（良性/恶性各自排序）")
    return paths, labels, case_ids


def stratified_split(paths, labels, case_ids, seed=42):
    """
    分层划分: 训练4000 / 验证500 / 测试500
    在排序后的数据上，按良恶性分层，用固定种子做随机划分
    """
    # 第一次划分: 训练 vs (验证+测试) = 8:2
    train_idx, temp_idx = train_test_split(
        np.arange(len(paths)),
        test_size=0.2,
        random_state=seed,
        stratify=labels,
    )
    # 第二次划分: 验证 vs 测试 = 1:1 (在 temp 中各占一半)
    temp_labels = [labels[i] for i in temp_idx]
    val_idx_rel, test_idx_rel = train_test_split(
        np.arange(len(temp_idx)),
        test_size=0.5,
        random_state=seed,
        stratify=temp_labels,
    )
    val_idx = temp_idx[val_idx_rel]
    test_idx = temp_idx[test_idx_rel]

    # 统计
    def count_split(idx_array):
        return Counter([labels[i] for i in idx_array])

    print(f"\n[Split] 训练集: {len(train_idx)} {count_split(train_idx)}")
    print(f"[Split] 验证集: {len(val_idx)} {count_split(val_idx)}")
    print(f"[Split] 测试集: {len(test_idx)} {count_split(test_idx)}")

    return train_idx, val_idx, test_idx


def save_split_indices(paths, labels, case_ids, train_idx, val_idx, test_idx, out_path):
    """保存划分索引到 CSV，保证可复现"""
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "case_id", "label", "label_name", "split"])
        label_map = {0: "benign", 1: "malignant"}
        split_map = {}
        for i in train_idx:
            split_map[i] = "train"
        for i in val_idx:
            split_map[i] = "val"
        for i in test_idx:
            split_map[i] = "test"
        for i in range(len(paths)):
            writer.writerow([
                paths[i], case_ids[i], labels[i],
                label_map[labels[i]], split_map[i]
            ])
    print(f"[Split] 划分索引已保存: {out_path}")


class TN5000Dataset(Dataset):
    """TN5000 数据集"""
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, label


def get_transforms():
    """数据增强: 训练集增强，验证/测试集仅归一化"""
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_transform, eval_transform


def build_model(model_name, weight_path, num_classes=2):
    """构建模型，加载 ImageNet 预训练权重，替换分类头"""
    if model_name == "resnet18":
        model = tv_models.resnet18(weights=None)
        state_dict = torch.load(weight_path, map_location="cpu")
        model.load_state_dict(state_dict)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
        feat_dim = num_ftrs

    elif model_name == "convnextv2_tiny":
        model = timm.create_model(
            MODEL_CONFIGS[model_name]["timm_name"],
            pretrained=False, num_classes=num_classes
        )
        state_dict = torch.load(weight_path, map_location="cpu")
        # 过滤掉原分类头权重
        state_dict = {k: v for k, v in state_dict.items() if "head.fc" not in k}
        model.load_state_dict(state_dict, strict=False)
        feat_dim = model.num_features

    elif model_name == "efficientnetv2_s":
        model = timm.create_model(
            MODEL_CONFIGS[model_name]["timm_name"],
            pretrained=False, num_classes=num_classes
        )
        state_dict = torch.load(weight_path, map_location="cpu")
        # 过滤掉原分类头权重
        state_dict = {k: v for k, v in state_dict.items() if "classifier" not in k}
        model.load_state_dict(state_dict, strict=False)
        feat_dim = model.num_features

    else:
        raise ValueError(f"未知模型: {model_name}")

    param_count = sum(p.numel() for p in model.parameters())
    print(f"[Model] {model_name}: {param_count/1e6:.1f}M 参数, 特征维度 {feat_dim}")
    return model


def compute_class_weights(labels):
    """计算 class_weight 平衡良恶性"""
    counts = Counter(labels)
    total = len(labels)
    n_classes = len(counts)
    weights = []
    for c in sorted(counts.keys()):
        w = total / (n_classes * counts[c])
        weights.append(w)
    print(f"[Class Weight] 良性(0): {weights[0]:.4f}, 恶性(1): {weights[1]:.4f}")
    return torch.FloatTensor(weights)


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个 epoch"""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    for batch_idx, (inputs, labels) in enumerate(dataloader):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds, average="macro")
    return epoch_loss, epoch_acc, epoch_f1


def evaluate(model, dataloader, criterion, device):
    """评估模型"""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds, average="macro")
    try:
        epoch_auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        epoch_auc = 0.0
    cm = confusion_matrix(all_labels, all_preds)
    return epoch_loss, epoch_acc, epoch_f1, epoch_auc, cm


def train_model(model_name, model, train_loader, val_loader, test_loader,
                class_weights, device, config):
    """完整训练流程"""
    print(f"\n{'='*60}")
    print(f"[Train] 开始训练 {model_name}")
    print(f"{'='*60}")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    best_val_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    history = []

    # 输出路径
    weight_out = OUTPUT_DIR / f"{model_name}_tn5000_best.pth"
    log_out = OUTPUT_DIR / f"{model_name}_training_log.csv"

    # 写日志表头
    with open(log_out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "train_f1",
                         "val_loss", "val_acc", "val_f1", "val_auc", "lr"])

    for epoch in range(1, NUM_EPOCHS + 1):
        current_lr = optimizer.param_groups[0]["lr"]

        # 训练
        train_loss, train_acc, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        # 验证
        val_loss, val_acc, val_f1, val_auc, val_cm = evaluate(
            model, val_loader, criterion, device
        )

        scheduler.step()

        # 记录
        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc, "train_f1": train_f1,
            "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1, "val_auc": val_auc,
        })

        # 写日志
        with open(log_out, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, f"{train_loss:.4f}", f"{train_acc:.4f}", f"{train_f1:.4f}",
                             f"{val_loss:.4f}", f"{val_acc:.4f}", f"{val_f1:.4f}",
                             f"{val_auc:.4f}", f"{current_lr:.6f}"])

        print(f"[Epoch {epoch:3d}/{NUM_EPOCHS}] "
              f"train_loss={train_loss:.4f} acc={train_acc:.4f} f1={train_f1:.4f} | "
              f"val_loss={val_loss:.4f} acc={val_acc:.4f} f1={val_f1:.4f} auc={val_auc:.4f} | "
              f"lr={current_lr:.6f}")

        # 早停 + 保存最优
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), weight_out)
            print(f"  >>> 新最优 val_f1={val_f1:.4f}, 权重已保存")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"[Early Stop] 连续 {EARLY_STOP_PATIENCE} 轮未提升，停止训练")
                break

    # 加载最优权重，在测试集评估
    print(f"\n[Test] 加载最优权重 (epoch {best_epoch}, val_f1={best_val_f1:.4f})")
    model.load_state_dict(torch.load(weight_out, map_location=device))
    test_loss, test_acc, test_f1, test_auc, test_cm = evaluate(
        model, test_loader, criterion, device
    )
    print(f"[Test] loss={test_loss:.4f} acc={test_acc:.4f} "
          f"macro_f1={test_f1:.4f} auc={test_auc:.4f}")
    print(f"[Test] 混淆矩阵:\n{test_cm}")

    # 保存测试结果
    test_result = {
        "model": model_name,
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "test_macro_f1": test_f1,
        "test_auc": test_auc,
        "test_confusion_matrix": test_cm.tolist(),
    }
    with open(OUTPUT_DIR / f"{model_name}_test_result.json", "w", encoding="utf-8") as f:
        json.dump(test_result, f, indent=2, ensure_ascii=False)

    return test_result


def main():
    set_seed(SEED)

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] 使用设备: {device}")

    # 1. 加载数据路径
    paths, labels, case_ids = load_data_paths(DATA_ROOT)

    # 2. 分层划分
    train_idx, val_idx, test_idx = stratified_split(paths, labels, case_ids, seed=SEED)

    # 3. 保存划分索引
    save_split_indices(
        paths, labels, case_ids,
        train_idx, val_idx, test_idx,
        OUTPUT_DIR / "data_split_indices.csv"
    )

    # 4. 数据增强
    train_transform, eval_transform = get_transforms()

    # 5. 构建数据集和数据加载器
    train_paths = [paths[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_paths = [paths[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]
    test_paths = [paths[i] for i in test_idx]
    test_labels = [labels[i] for i in test_idx]

    train_dataset = TN5000Dataset(train_paths, train_labels, transform=train_transform)
    val_dataset = TN5000Dataset(val_paths, val_labels, transform=eval_transform)
    test_dataset = TN5000Dataset(test_paths, test_labels, transform=eval_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    print(f"\n[DataLoader] train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")

    # 6. 计算 class_weight（基于训练集）
    class_weights = compute_class_weights(train_labels)

    # 7. 逐个模型训练
    all_results = {}
    for model_name, config in MODEL_CONFIGS.items():
        weight_path = WEIGHT_DIR / config["weight_file"]
        if not weight_path.exists():
            print(f"[Error] 权重文件不存在: {weight_path}, 跳过 {model_name}")
            continue

        print(f"\n{'#'*60}")
        print(f"[Model] 构建 {model_name}, 权重: {weight_path}")
        print(f"{'#'*60}")

        model = build_model(model_name, weight_path, num_classes=2)

        result = train_model(
            model_name, model, train_loader, val_loader, test_loader,
            class_weights, device, config
        )
        all_results[model_name] = result

        # 释放显存
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 8. 汇总结果
    print(f"\n{'='*60}")
    print("[Summary] 所有模型测试集结果汇总")
    print(f"{'='*60}")
    print(f"{'Model':<20} {'Acc':>8} {'Macro-F1':>10} {'AUC':>8} {'BestEpoch':>10}")
    print("-" * 60)
    for model_name, result in all_results.items():
        print(f"{model_name:<20} {result['test_acc']:>8.4f} {result['test_macro_f1']:>10.4f} "
              f"{result['test_auc']:>8.4f} {result['best_epoch']:>10}")

    # 保存汇总
    with open(OUTPUT_DIR / "all_models_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n[Done] 所有结果已保存至: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
