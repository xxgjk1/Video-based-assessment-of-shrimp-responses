import os
import gc
import copy
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import warnings

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold

warnings.filterwarnings('ignore')

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


# ===================== 显存清理工具 =====================
def cuda_cleanup(force=False):
    """
    显存清理：
    - 删除 Python 无引用对象
    - 释放 PyTorch cache
    - force=True 时做更彻底的同步清理
    """
    gc.collect()
    if torch.cuda.is_available():
        if force:
            torch.cuda.synchronize()
        torch.cuda.empty_cache()


def move_batch_to_device(batch, device):
    """
    安全搬运 batch 到 device
    """
    return {
        'tensor': batch['tensor'].to(device, non_blocking=True),
        'frame_mask': batch['frame_mask'].to(device, non_blocking=True),
        'labels': batch['labels'].to(device, non_blocking=True),
        'has_shrimp': batch['has_shrimp'].to(device, non_blocking=True),
        'count_feature': batch['count_feature'].to(device, non_blocking=True),
        'box_exists': batch['box_exists'].to(device, non_blocking=True),
        'video_names': batch['video_names'],
        'dropped_boxes': batch['dropped_boxes']
    }


# ===================== 全局常量 =====================
LABEL_SCALE = 50.0


# ===================== 工具函数 =====================
def safe_r2_score(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) < 2 or np.allclose(y_true, y_true[0]):
        return np.nan
    return r2_score(y_true, y_pred)


def safe_rmse(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def deterministic_seed_from_name(name, offset=2025):
    seed = offset
    for i, ch in enumerate(name):
        seed += (i + 1) * ord(ch)
    return seed % (2**32 - 1)


def split_train_val_indices(indices, val_ratio=0.2, seed=42):
    indices = list(indices)
    if len(indices) <= 1:
        return indices, indices

    rng = np.random.RandomState(seed)
    shuffled = indices.copy()
    rng.shuffle(shuffled)

    val_size = max(1, int(round(len(shuffled) * val_ratio)))
    val_size = min(val_size, len(shuffled) - 1)

    val_idx = shuffled[:val_size]
    train_idx = shuffled[val_size:]
    return train_idx, val_idx


def infer_point_mask_from_tensor(tensor, frame_mask, eps=1e-8):
    """
    tensor: (5, P, 2, T)
    frame_mask: (5, T)
    return: point_mask (5, P, T)
    """
    point_mask = (tensor.abs().sum(dim=2) > eps).float()
    point_mask = point_mask * frame_mask.unsqueeze(1).float()
    return point_mask


def build_auxiliary_features(tensor, frame_mask, point_mask=None):
    """
    构建显式辅助特征：
    - frame_mask
    - has_shrimp
    - count_feature
    """
    if point_mask is None:
        point_mask = infer_point_mask_from_tensor(tensor, frame_mask)
    else:
        point_mask = point_mask.float()
        point_mask = point_mask * frame_mask.unsqueeze(1).float()

    has_shrimp = (point_mask.sum(dim=1) > 0).float() * frame_mask.float()
    points_per_frame = point_mask.shape[1]
    count_feature = (point_mask.sum(dim=1).float() / points_per_frame) * frame_mask.float()

    return point_mask, has_shrimp, count_feature


def apply_random_box_dropout(tensor, frame_mask, labels, point_mask=None, num_corrupt=None, rng=None):
    """
    随机去掉 1~2 个框，返回修改后的数据与被去掉的框索引
    """
    if rng is None:
        rng = np.random.default_rng()

    tensor = tensor.clone()
    frame_mask = frame_mask.clone()
    labels = labels.clone()
    point_mask = point_mask.clone() if point_mask is not None else None
    box_exists = torch.ones(5, dtype=torch.float32)

    if num_corrupt is None:
        num_corrupt = int(rng.choice([1, 2]))

    corrupt_indices = rng.choice(5, num_corrupt, replace=False)
    corrupt_indices = sorted([int(x) for x in corrupt_indices])

    for idx_box in corrupt_indices:
        tensor[idx_box].zero_()
        frame_mask[idx_box].zero_()
        if point_mask is not None:
            point_mask[idx_box].zero_()
        labels[idx_box] = 0.0
        box_exists[idx_box] = 0.0

    return tensor, frame_mask, labels, point_mask, box_exists, corrupt_indices


def get_curriculum_corrupt_prob(epoch, total_epochs):
    """
    curriculum:
    - 前 30%：不缺框
    - 中间 40%：轻度缺框
    - 后 30%：中度缺框
    """
    ratio = (epoch + 1) / max(total_epochs, 1)
    if ratio <= 0.3:
        return 0.0
    elif ratio <= 0.7:
        return 0.3
    else:
        return 0.5


def make_group_norm(num_channels, preferred_groups=8):
    groups = min(preferred_groups, num_channels)
    while groups > 1 and num_channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, num_channels)


def denormalize_array(arr, label_scale=LABEL_SCALE):
    return np.asarray(arr) * label_scale


def materialize_sample(sample, corrupt_prob=0.0, deterministic=False, seed_offset=0, fixed_num_corrupt=None):
    """
    从原始 sample 构造可训练/评估样本
    labels 在这里归一化到 [0, 1]
    """
    tensor = sample['tensor'].clone()
    frame_mask = sample['mask'].clone().float()
    labels = sample['labels'].clone().float() / LABEL_SCALE
    point_mask = sample['point_mask'].clone().float() if sample['point_mask'] is not None else None
    video_name = sample['video_name']

    box_exists = torch.ones(5, dtype=torch.float32)
    dropped_indices = []

    if corrupt_prob > 0:
        if deterministic:
            rng = np.random.default_rng(deterministic_seed_from_name(video_name, offset=seed_offset))
        else:
            rng = np.random.default_rng()

        if rng.random() < corrupt_prob:
            tensor, frame_mask, labels, point_mask, box_exists, dropped_indices = apply_random_box_dropout(
                tensor=tensor,
                frame_mask=frame_mask,
                labels=labels,
                point_mask=point_mask,
                num_corrupt=fixed_num_corrupt,
                rng=rng
            )

    point_mask, has_shrimp, count_feature = build_auxiliary_features(
        tensor=tensor,
        frame_mask=frame_mask,
        point_mask=point_mask
    )

    return {
        'tensor': tensor,
        'frame_mask': frame_mask,
        'labels': labels,
        'has_shrimp': has_shrimp,
        'count_feature': count_feature,
        'box_exists': box_exists,
        'video_name': video_name,
        'dropped_indices': dropped_indices,
        'dropped_boxes': [i + 1 for i in dropped_indices]
    }


def compute_multitask_loss(reg_pred, exist_logits, labels, box_exists, exist_loss_weight=0.3, reg_beta=0.1):
    """
    回归损失只在存在框上计算
    这里 labels/reg_pred 都是归一化后的
    """
    exist_loss = F.binary_cross_entropy_with_logits(exist_logits, box_exists)

    reg_mask = box_exists > 0.5
    if reg_mask.any():
        reg_loss = F.smooth_l1_loss(reg_pred[reg_mask], labels[reg_mask], beta=reg_beta)
    else:
        reg_loss = torch.tensor(0.0, device=labels.device)

    total_loss = reg_loss + exist_loss_weight * exist_loss
    return total_loss, reg_loss.detach(), exist_loss.detach()


def predict_with_existence(model, tensor, frame_mask, has_shrimp, count_feature, exist_threshold=0.5):
    reg_pred, exist_logits = model(tensor, frame_mask, has_shrimp, count_feature)
    exist_prob = torch.sigmoid(exist_logits)
    final_pred = torch.where(exist_prob >= exist_threshold, reg_pred, torch.zeros_like(reg_pred))
    return final_pred, reg_pred, exist_prob


def shrimp_collate_fn(batch):
    """
    batch 内不同样本的时间维 T 可能不同，这里统一 pad 到该 batch 的最大 T
    """
    max_t = max(item['tensor'].shape[-1] for item in batch)

    tensors = []
    frame_masks = []
    labels_list = []
    has_shrimps = []
    count_features = []
    box_exists_list = []
    video_names = []
    dropped_boxes_list = []

    for item in batch:
        tensor = item['tensor']
        frame_mask = item['frame_mask']
        labels = item['labels']
        has_shrimp = item['has_shrimp']
        count_feature = item['count_feature']
        box_exists = item['box_exists']
        video_name = item['video_name']
        dropped_boxes = item['dropped_boxes']

        pad_t = max_t - tensor.shape[-1]
        if pad_t > 0:
            tensor = F.pad(tensor, (0, pad_t))
            frame_mask = F.pad(frame_mask, (0, pad_t))
            has_shrimp = F.pad(has_shrimp, (0, pad_t))
            count_feature = F.pad(count_feature, (0, pad_t))

        tensors.append(tensor)
        frame_masks.append(frame_mask)
        labels_list.append(labels)
        has_shrimps.append(has_shrimp)
        count_features.append(count_feature)
        box_exists_list.append(box_exists)
        video_names.append(video_name)
        dropped_boxes_list.append(dropped_boxes)

    return {
        'tensor': torch.stack(tensors, dim=0),
        'frame_mask': torch.stack(frame_masks, dim=0),
        'labels': torch.stack(labels_list, dim=0),
        'has_shrimp': torch.stack(has_shrimps, dim=0),
        'count_feature': torch.stack(count_features, dim=0),
        'box_exists': torch.stack(box_exists_list, dim=0),
        'video_names': video_names,
        'dropped_boxes': dropped_boxes_list
    }


# ===================== 数据集 =====================
class KFoldShrimpDataset(Dataset):
    """
    预加载多个视频样本，支持：
    - clean 测试
    - 随机缺框测试
    - 训练动态随机缺框
    """
    def __init__(self, pt_file_paths, corrupt_prob=0.0, deterministic=False, seed_offset=0):
        self.samples = []
        self.corrupt_prob = corrupt_prob
        self.deterministic = deterministic
        self.seed_offset = seed_offset

        for pt_path in pt_file_paths:
            data = torch.load(pt_path)
            self.samples.append({
                'tensor': data['tensor'].clone(),
                'mask': data['mask'].clone().float(),
                'labels': data['labels'].clone().float(),
                'point_mask': data.get('point_mask', None),
                'video_name': data.get('video_name', os.path.basename(pt_path).replace('.pt', ''))
            })

        print(f"KFold 数据集已加载 {len(self.samples)} 个视频样本 | corrupt_prob={corrupt_prob}, deterministic={deterministic}")

    def set_corrupt_prob(self, corrupt_prob):
        self.corrupt_prob = float(corrupt_prob)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return materialize_sample(
            self.samples[idx],
            corrupt_prob=self.corrupt_prob,
            deterministic=self.deterministic,
            seed_offset=self.seed_offset
        )


# ===================== 优化后的模型 =====================
class OptimizedPermutationInvariantMultiTaskModel(nn.Module):
    def __init__(self, feat_dim=128, time_steps=16, lstm_hidden=64, aux_dim=16, dropout=0.2):
        super().__init__()
        self.time_steps = time_steps
        self.feat_dim = feat_dim
        self.aux_dim = aux_dim

        self.box_encoder = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=(3, 1, 5), padding=(1, 0, 2)),
            make_group_norm(16, 4),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 1, 2)),

            nn.Conv3d(16, 32, kernel_size=(3, 1, 5), padding=(1, 0, 2)),
            make_group_norm(32, 8),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 1, 2)),

            nn.Conv3d(32, 64, kernel_size=(3, 1, 5), padding=(1, 0, 2)),
            make_group_norm(64, 8),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 1, 2)),

            nn.Conv3d(64, feat_dim, kernel_size=(3, 1, 5), padding=(1, 0, 2)),
            make_group_norm(feat_dim, 16),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, 1, time_steps))
        )

        self.aux_encoder = nn.Sequential(
            nn.Linear(3, aux_dim),
            nn.ReLU(),
            nn.Linear(aux_dim, aux_dim),
            nn.ReLU()
        )

        self.lstm = nn.LSTM(
            input_size=feat_dim + aux_dim,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            dropout=0.0
        )

        self.lstm_proj = nn.Linear(lstm_hidden * 2, feat_dim)

        fusion_in_dim = feat_dim * 3 + 3
        self.shared_fusion = nn.Sequential(
            nn.Linear(fusion_in_dim, feat_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.reg_head = nn.Linear(feat_dim, 1)
        self.exist_head = nn.Linear(feat_dim, 1)

    def _downsample_sequence_feature(self, seq, mode='nearest'):
        seq = seq.unsqueeze(1)
        if mode == 'linear':
            seq_ds = F.interpolate(seq, size=self.time_steps, mode='linear', align_corners=False)
        else:
            seq_ds = F.interpolate(seq, size=self.time_steps, mode='nearest')
        return seq_ds.squeeze(1)

    def forward(self, x, frame_mask, has_shrimp, count_feature):
        batch_size, num_boxes = x.shape[0], x.shape[1]

        x_reshaped = x.view(batch_size * num_boxes, 1, x.shape[2], x.shape[3], x.shape[4])
        box_feats = self.box_encoder(x_reshaped)

        box_feats = box_feats.view(batch_size * num_boxes, self.feat_dim, self.time_steps)
        box_feats = box_feats.permute(0, 2, 1)

        frame_mask_flat = frame_mask.view(batch_size * num_boxes, -1).float()
        has_shrimp_flat = has_shrimp.view(batch_size * num_boxes, -1).float()
        count_flat = count_feature.view(batch_size * num_boxes, -1).float()

        frame_mask_ds = self._downsample_sequence_feature(frame_mask_flat, mode='nearest')
        has_shrimp_ds = self._downsample_sequence_feature(has_shrimp_flat, mode='nearest')
        count_ds = self._downsample_sequence_feature(count_flat, mode='linear')

        aux_seq = torch.stack([frame_mask_ds, has_shrimp_ds, count_ds], dim=-1)
        aux_emb = self.aux_encoder(aux_seq.view(-1, 3)).view(batch_size * num_boxes, self.time_steps, self.aux_dim)

        lstm_input = torch.cat([box_feats, aux_emb], dim=-1)

        lengths = frame_mask_ds.sum(dim=1).round().long().clamp(min=1, max=self.time_steps)

        packed = pack_padded_sequence(
            lstm_input,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=self.time_steps
        )

        time_index = torch.arange(self.time_steps, device=x.device).unsqueeze(0)
        valid_steps = (time_index < lengths.unsqueeze(1)).float().unsqueeze(-1)

        pooled = (lstm_out * valid_steps).sum(dim=1) / valid_steps.sum(dim=1).clamp_min(1.0)
        temporal_feat = self.lstm_proj(pooled)
        temporal_feat = temporal_feat.view(batch_size, num_boxes, -1)

        box_summary = torch.stack([
            frame_mask.float().mean(dim=-1),
            has_shrimp.float().mean(dim=-1),
            count_feature.float().mean(dim=-1)
        ], dim=-1)

        box_presence_hint = (frame_mask.sum(dim=-1) > 0).float()

        masked_temporal = temporal_feat.masked_fill(
            box_presence_hint.unsqueeze(-1) == 0,
            -1e9
        )
        global_max, _ = masked_temporal.max(dim=1, keepdim=True)
        has_any_box = (box_presence_hint.sum(dim=1, keepdim=True) > 0).unsqueeze(-1)
        global_max = torch.where(has_any_box, global_max, torch.zeros_like(global_max))

        valid_box_count = box_presence_hint.sum(dim=1, keepdim=True).clamp_min(1.0)
        global_mean = (temporal_feat * box_presence_hint.unsqueeze(-1)).sum(dim=1, keepdim=True) / valid_box_count.unsqueeze(-1)

        global_max = global_max.expand(-1, num_boxes, -1)
        global_mean = global_mean.expand(-1, num_boxes, -1)

        fused = torch.cat([temporal_feat, global_max, global_mean, box_summary], dim=-1)
        fused = self.shared_fusion(fused.view(batch_size * num_boxes, -1))

        reg_pred = F.softplus(self.reg_head(fused)).view(batch_size, num_boxes)
        exist_logits = self.exist_head(fused).view(batch_size, num_boxes)

        return reg_pred, exist_logits


# ===================== 评估、保存、绘图 =====================
def evaluate_loader(model, loader, exist_threshold=0.5, return_results=False):
    model.eval()
    results = []

    with torch.inference_mode():
        for batch in loader:
            batch_gpu = move_batch_to_device(batch, device)

            tensor = batch_gpu['tensor']
            frame_mask = batch_gpu['frame_mask']
            labels = batch['labels']
            has_shrimp = batch_gpu['has_shrimp']
            count_feature = batch_gpu['count_feature']
            box_exists = batch['box_exists']
            video_names = batch['video_names']
            dropped_boxes_batch = batch['dropped_boxes']

            final_pred, reg_pred, exist_prob = predict_with_existence(
                model, tensor, frame_mask, has_shrimp, count_feature, exist_threshold=exist_threshold
            )

            pred_np = final_pred.detach().cpu().numpy()
            reg_np = reg_pred.detach().cpu().numpy()
            true_np = labels.numpy()
            exist_prob_np = exist_prob.detach().cpu().numpy()
            box_true_np = box_exists.numpy()

            for i in range(len(video_names)):
                y_true = denormalize_array(true_np[i])
                y_pred = denormalize_array(pred_np[i])
                reg_raw = denormalize_array(reg_np[i])
                exist_p = exist_prob_np[i]
                box_true = box_true_np[i]
                box_pred = (exist_p >= exist_threshold).astype(np.float32)

                results.append({
                    'video_name': video_names[i],
                    'y_true': y_true,
                    'y_pred': y_pred,
                    'reg_raw': reg_raw,
                    'exist_prob': exist_p,
                    'box_true': box_true,
                    'box_pred': box_pred,
                    'mae': mean_absolute_error(y_true, y_pred),
                    'rmse': safe_rmse(y_true, y_pred),
                    'r2': safe_r2_score(y_true, y_pred),
                    'exist_acc': float((box_true == box_pred).mean()),
                    'dropped_boxes': dropped_boxes_batch[i]
                })

            del batch_gpu
            del tensor, frame_mask, has_shrimp, count_feature
            del final_pred, reg_pred, exist_prob
            cuda_cleanup(force=False)

    metrics = aggregate_results(results)

    if return_results:
        return metrics, results
    return metrics


def aggregate_results(results):
    if len(results) == 0:
        return {
            'mae': np.nan,
            'rmse': np.nan,
            'r2': np.nan,
            'exist_acc': np.nan,
            'video_mae_mean': np.nan,
            'video_rmse_mean': np.nan
        }

    y_true_all = np.concatenate([r['y_true'] for r in results])
    y_pred_all = np.concatenate([r['y_pred'] for r in results])
    box_true_all = np.concatenate([r['box_true'] for r in results])
    box_pred_all = np.concatenate([r['box_pred'] for r in results])

    overall_r2 = safe_r2_score(y_true_all, y_pred_all)

    metrics = {
        'mae': float(mean_absolute_error(y_true_all, y_pred_all)),
        'rmse': float(np.sqrt(mean_squared_error(y_true_all, y_pred_all))),
        'r2': float(overall_r2) if np.isfinite(overall_r2) else np.nan,
        'exist_acc': float((box_true_all == box_pred_all).mean()),
        'video_mae_mean': float(np.mean([r['mae'] for r in results])),
        'video_rmse_mean': float(np.mean([r['rmse'] for r in results]))
    }
    return metrics


def save_result_table(results, csv_path):
    rows = []
    for r in results:
        row = {
            'Video': r['video_name'],
            'MAE': r['mae'],
            'RMSE': r['rmse'],
            'R2': r['r2'],
            'Exist_Acc': r['exist_acc'],
            'Dropped_Boxes': ','.join(map(str, r.get('dropped_boxes', []))) if len(r.get('dropped_boxes', [])) > 0 else ''
        }
        for i in range(5):
            row[f'True_{i+1}'] = r['y_true'][i]
            row[f'Pred_{i+1}'] = r['y_pred'][i]
            row[f'RegRaw_{i+1}'] = r['reg_raw'][i]
            row[f'ExistProb_{i+1}'] = r['exist_prob'][i]
            row[f'BoxTrue_{i+1}'] = r['box_true'][i]
            row[f'BoxPred_{i+1}'] = r['box_pred'][i]
        rows.append(row)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"结果已保存至：{csv_path}")
    return df


def plot_single_result(result, title_prefix, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    interest_cols = ['10%', '20%', '30%', '40%', '50%']
    y_true = result['y_true']
    y_pred = result['y_pred']
    dropped_boxes = result.get('dropped_boxes', [])

    plt.figure(figsize=(10, 6))
    plt.plot(interest_cols, y_true, 'o-', color='blue', label='True', markersize=8, linewidth=2)
    plt.plot(interest_cols, y_pred, 's--', color='orange', label='Pred', markersize=8, linewidth=2)

    for i, (t, p) in enumerate(zip(y_true, y_pred)):
        plt.text(i, t + 1, f'{t:.1f}', ha='center', fontsize=10, fontweight='bold')
        plt.text(i, p - 1.5, f'{p:.2f}', ha='center', fontsize=10, color='orange', fontweight='bold')

    r2_display = "nan" if not np.isfinite(result['r2']) else f"{result['r2']:.4f}"
    title = (
        f"{title_prefix} - {result['video_name']}\n"
        f"MAE={result['mae']:.4f}, RMSE={result['rmse']:.4f}, "
        f"R²={r2_display}, "
        f"ExistAcc={result['exist_acc']:.4f}"
    )
    if len(dropped_boxes) > 0:
        title += f"\nDropped Boxes: {dropped_boxes}"

    plt.title(title)
    plt.xlabel('Region')
    plt.ylabel('Fishmeal Value')
    plt.ylim(0, 60)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_prediction_summary(results, title, save_path):
    if len(results) == 0:
        return

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    interest_cols = ['10%', '20%', '30%', '40%', '50%']
    preds = np.array([r['y_pred'] for r in results])
    trues = np.array([r['y_true'] for r in results])

    pred_mean = np.mean(preds, axis=0)
    pred_std = np.std(preds, axis=0)
    true_mean = np.mean(trues, axis=0)
    true_std = np.std(trues, axis=0)

    plt.figure(figsize=(10, 6))
    plt.errorbar(interest_cols, true_mean, yerr=true_std, fmt='o-', color='blue',
                 label='True (mean±std)', capsize=5, markersize=8, linewidth=2)
    plt.errorbar(interest_cols, pred_mean, yerr=pred_std, fmt='s--', color='orange',
                 label='Pred (mean±std)', capsize=5, markersize=8, linewidth=2)

    for i, (t, p) in enumerate(zip(true_mean, pred_mean)):
        plt.text(i, t + 1, f'{t:.1f}', ha='center', fontsize=10, fontweight='bold', color='blue')
        plt.text(i, p - 1.5, f'{p:.1f}', ha='center', fontsize=10, color='orange', fontweight='bold')

    plt.title(title)
    plt.xlabel('Region')
    plt.ylabel('Fishmeal Value')
    plt.ylim(0, 60)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_scatter(results, title, save_path):
    if len(results) == 0:
        return

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    y_true = np.concatenate([r['y_true'] for r in results])
    y_pred = np.concatenate([r['y_pred'] for r in results])

    mae = mean_absolute_error(y_true, y_pred)
    rmse = safe_rmse(y_true, y_pred)
    r2 = safe_r2_score(y_true, y_pred)
    r2_display = "nan" if not np.isfinite(r2) else f"{r2:.4f}"

    plt.figure(figsize=(7, 7))
    plt.scatter(y_true, y_pred, alpha=0.7)
    min_v = min(y_true.min(), y_pred.min())
    max_v = max(y_true.max(), y_pred.max())
    plt.plot([min_v, max_v], [min_v, max_v], '--', color='red')

    plt.title(f"{title}\nMAE={mae:.4f}, RMSE={rmse:.4f}, R²={r2_display}")
    plt.xlabel('True')
    plt.ylabel('Pred')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_fold_training_curves(history, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    epochs = np.arange(1, len(history['train_loss']) + 1)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    axes[0, 0].plot(epochs, history['train_loss'], label='Train Loss')
    axes[0, 0].set_title('Train Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(epochs, history['val_clean_mae'], label='Val Clean MAE')
    axes[0, 1].plot(epochs, history['val_missing_mae'], label='Val Missing MAE')
    axes[0, 1].set_title('Validation MAE')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    axes[0, 2].plot(epochs, history['val_score'], label='Val Score')
    axes[0, 2].set_title('Validation Combined Score')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].grid(alpha=0.3)

    axes[1, 0].plot(epochs, history['val_clean_rmse'], label='Val Clean RMSE')
    axes[1, 0].plot(epochs, history['val_missing_rmse'], label='Val Missing RMSE')
    axes[1, 0].set_title('Validation RMSE')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(epochs, history['val_clean_exist_acc'], label='Val Clean ExistAcc')
    axes[1, 1].plot(epochs, history['val_missing_exist_acc'], label='Val Missing ExistAcc')
    axes[1, 1].set_title('Validation Exist Acc')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    axes[1, 2].plot(epochs, history['lr'], label='LR')
    axes[1, 2].set_title('Learning Rate')
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_crossval_metric_bars(fold_metrics_df, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    settings = fold_metrics_df['setting'].unique().tolist()
    metrics = ['mae', 'rmse', 'r2', 'exist_acc']

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for ax, metric in zip(axes, metrics):
        for setting in settings:
            sub = fold_metrics_df[fold_metrics_df['setting'] == setting]
            ax.plot(sub['fold'], sub[metric], marker='o', label=setting)
        ax.set_title(metric.upper())
        ax.set_xlabel('Fold')
        ax.grid(alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


# ===================== 训练循环（每个 fold） =====================
def train_one_fold(model, train_loader, val_clean_loader, val_missing_loader,
                   train_dataset,
                   epochs=600, lr=2e-4,
                   exist_loss_weight=0.3,
                   exist_threshold=0.5,
                   early_stop_patience=80,
                   early_stop_min_delta=1e-3,
                   best_model_path='best_model.pth'):
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=12, min_lr=1e-6
    )

    use_amp = torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    history = {
        'train_loss': [],
        'train_reg_loss': [],
        'train_exist_loss': [],
        'val_clean_mae': [],
        'val_clean_rmse': [],
        'val_clean_r2': [],
        'val_clean_exist_acc': [],
        'val_missing_mae': [],
        'val_missing_rmse': [],
        'val_missing_r2': [],
        'val_missing_exist_acc': [],
        'val_score': [],
        'lr': [],
        'train_corrupt_prob': []
    }

    best_val_score = float('inf')
    best_epoch = 0
    patience_counter = 0
    best_state_dict = None

    for epoch in range(epochs):
        current_corrupt_prob = get_curriculum_corrupt_prob(epoch, epochs)
        train_dataset.set_corrupt_prob(current_corrupt_prob)

        model.train()
        total_loss = 0.0
        total_reg_loss = 0.0
        total_exist_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):
            batch_gpu = move_batch_to_device(batch, device)

            tensor = batch_gpu['tensor']
            frame_mask = batch_gpu['frame_mask']
            labels = batch_gpu['labels']
            has_shrimp = batch_gpu['has_shrimp']
            count_feature = batch_gpu['count_feature']
            box_exists = batch_gpu['box_exists']

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                reg_pred, exist_logits = model(tensor, frame_mask, has_shrimp, count_feature)

                loss, reg_loss, exist_loss = compute_multitask_loss(
                    reg_pred=reg_pred,
                    exist_logits=exist_logits,
                    labels=labels,
                    box_exists=box_exists,
                    exist_loss_weight=exist_loss_weight,
                    reg_beta=0.1
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            total_reg_loss += reg_loss.item()
            total_exist_loss += exist_loss.item()

            del batch_gpu
            del tensor, frame_mask, labels, has_shrimp, count_feature, box_exists
            del reg_pred, exist_logits, loss, reg_loss, exist_loss

            if batch_idx % 5 == 0:
                cuda_cleanup(force=False)

        avg_loss = total_loss / max(len(train_loader), 1)
        avg_reg_loss = total_reg_loss / max(len(train_loader), 1)
        avg_exist_loss = total_exist_loss / max(len(train_loader), 1)

        cuda_cleanup(force=True)

        val_clean_metrics = evaluate_loader(model, val_clean_loader, exist_threshold=exist_threshold, return_results=False)
        val_missing_metrics = evaluate_loader(model, val_missing_loader, exist_threshold=exist_threshold, return_results=False)

        val_score = 0.7 * val_clean_metrics['mae'] + 0.3 * val_missing_metrics['mae']
        scheduler.step(val_score)

        history['train_loss'].append(avg_loss)
        history['train_reg_loss'].append(avg_reg_loss)
        history['train_exist_loss'].append(avg_exist_loss)

        history['val_clean_mae'].append(val_clean_metrics['mae'])
        history['val_clean_rmse'].append(val_clean_metrics['rmse'])
        history['val_clean_r2'].append(val_clean_metrics['r2'])
        history['val_clean_exist_acc'].append(val_clean_metrics['exist_acc'])

        history['val_missing_mae'].append(val_missing_metrics['mae'])
        history['val_missing_rmse'].append(val_missing_metrics['rmse'])
        history['val_missing_r2'].append(val_missing_metrics['r2'])
        history['val_missing_exist_acc'].append(val_missing_metrics['exist_acc'])

        history['val_score'].append(val_score)
        history['lr'].append(optimizer.param_groups[0]['lr'])
        history['train_corrupt_prob'].append(current_corrupt_prob)

        clean_r2_display = "nan" if not np.isfinite(val_clean_metrics['r2']) else f"{val_clean_metrics['r2']:.4f}"
        missing_r2_display = "nan" if not np.isfinite(val_missing_metrics['r2']) else f"{val_missing_metrics['r2']:.4f}"

        print(
            f"Epoch [{epoch + 1}/{epochs}] | "
            f"TrainProb={current_corrupt_prob:.2f} | "
            f"Loss: {avg_loss:.6f} (Reg: {avg_reg_loss:.6f}, Exist: {avg_exist_loss:.6f}) | "
            f"ValClean MAE: {val_clean_metrics['mae']:.4f} RMSE: {val_clean_metrics['rmse']:.4f} R²: {clean_r2_display} | "
            f"ValMissing MAE: {val_missing_metrics['mae']:.4f} RMSE: {val_missing_metrics['rmse']:.4f} R²: {missing_r2_display} | "
            f"Score: {val_score:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}"
        )

        if val_score < best_val_score - early_stop_min_delta:
            best_val_score = val_score
            best_epoch = epoch + 1
            patience_counter = 0
            best_state_dict = copy.deepcopy(model.state_dict())
            torch.save(best_state_dict, best_model_path)
            print(f"  -> 保存最佳模型到 {best_model_path} (Best Val Score={best_val_score:.4f})")
        else:
            patience_counter += 1

        cuda_cleanup(force=True)

        if patience_counter >= early_stop_patience:
            print(f"早停触发：Val Score 连续 {early_stop_patience} 轮未提升。")
            break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        print(f"已加载最佳模型（Epoch {best_epoch}, Best Val Score={best_val_score:.4f}）")
    else:
        torch.save(model.state_dict(), best_model_path)
        best_epoch = len(history['train_loss'])
        best_val_score = history['val_score'][-1] if len(history['val_score']) > 0 else np.nan
        print("未找到更优模型，使用最后一轮模型。")

    cuda_cleanup(force=True)
    return model, history, best_epoch, best_val_score


# ===================== 主程序：5折交叉验证 =====================
if __name__ == '__main__':
    DATASET_DIR = "dataset"
    OUTPUT_DIR = "cv5_results_optimized_memsafe"

    N_SPLITS = 5
    CV_SEED = 42
    VAL_RATIO = 0.2

    EPOCHS = 600
    LR = 2e-4
    BATCH_SIZE = 1   # 稳定优先；若显存足够可尝试 2

    FEAT_DIM = 128
    LSTM_HIDDEN = 64
    AUX_DIM = 16

    EXIST_LOSS_WEIGHT = 0.3
    EXIST_THRESHOLD = 0.5

    EARLY_STOP_PATIENCE = 80
    EARLY_STOP_MIN_DELTA = 1e-3

    TEST_CLEAN_CORRUPT_PROB = 0.0
    TEST_RANDOM_MISSING_CORRUPT_PROB = 1.0

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    config = {
        'DATASET_DIR': DATASET_DIR,
        'OUTPUT_DIR': OUTPUT_DIR,
        'LABEL_SCALE': LABEL_SCALE,
        'N_SPLITS': N_SPLITS,
        'CV_SEED': CV_SEED,
        'VAL_RATIO': VAL_RATIO,
        'EPOCHS': EPOCHS,
        'LR': LR,
        'BATCH_SIZE': BATCH_SIZE,
        'FEAT_DIM': FEAT_DIM,
        'LSTM_HIDDEN': LSTM_HIDDEN,
        'AUX_DIM': AUX_DIM,
        'EXIST_LOSS_WEIGHT': EXIST_LOSS_WEIGHT,
        'EXIST_THRESHOLD': EXIST_THRESHOLD,
        'EARLY_STOP_PATIENCE': EARLY_STOP_PATIENCE,
        'EARLY_STOP_MIN_DELTA': EARLY_STOP_MIN_DELTA,
        'TEST_CLEAN_CORRUPT_PROB': TEST_CLEAN_CORRUPT_PROB,
        'TEST_RANDOM_MISSING_CORRUPT_PROB': TEST_RANDOM_MISSING_CORRUPT_PROB
    }
    with open(os.path.join(OUTPUT_DIR, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print("\n=== 加载 split_info.pt ===")
    split_info_path = os.path.join(DATASET_DIR, 'split_info.pt')
    if not os.path.exists(split_info_path):
        raise FileNotFoundError(f"未找到划分信息文件：{split_info_path}")

    split_info = torch.load(split_info_path)
    train_videos = split_info['train_videos']
    test_videos = split_info['test_videos']

    all_video_names = sorted(set(train_videos + test_videos))
    print(f"总视频数（用于5折交叉）：{len(all_video_names)}")

    all_pt_paths = []
    for video_name in all_video_names:
        pt_path = os.path.join(DATASET_DIR, f"{video_name}.pt")
        if os.path.exists(pt_path):
            all_pt_paths.append(pt_path)
        else:
            print(f"警告：{video_name}.pt 不存在，已跳过")

    if len(all_pt_paths) < N_SPLITS:
        raise ValueError(f"可用样本数 {len(all_pt_paths)} 少于折数 {N_SPLITS}")

    print(f"实际参与5折交叉的样本数：{len(all_pt_paths)}")

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=CV_SEED)

    fold_metric_rows = []
    all_clean_results = []
    all_missing_results = []

    for fold_id, (trainval_idx, test_idx) in enumerate(kf.split(all_pt_paths), start=1):
        print(f"\n{'=' * 30}")
        print(f"开始 Fold {fold_id}/{N_SPLITS}")
        print(f"{'=' * 30}")

        fold_dir = os.path.join(OUTPUT_DIR, f'fold_{fold_id}')
        os.makedirs(fold_dir, exist_ok=True)

        trainval_paths = [all_pt_paths[i] for i in trainval_idx]
        test_paths = [all_pt_paths[i] for i in test_idx]

        train_sub_idx, val_sub_idx = split_train_val_indices(
            list(range(len(trainval_paths))),
            val_ratio=VAL_RATIO,
            seed=CV_SEED + fold_id
        )

        train_paths = [trainval_paths[i] for i in train_sub_idx]
        val_paths = [trainval_paths[i] for i in val_sub_idx]

        print(f"Fold {fold_id} | Train: {len(train_paths)} | Val: {len(val_paths)} | Test: {len(test_paths)}")

        train_dataset = KFoldShrimpDataset(
            train_paths,
            corrupt_prob=0.0,
            deterministic=False,
            seed_offset=1000 + fold_id
        )
        val_clean_dataset = KFoldShrimpDataset(
            val_paths,
            corrupt_prob=0.0,
            deterministic=True,
            seed_offset=2000 + fold_id
        )
        val_missing_dataset = KFoldShrimpDataset(
            val_paths,
            corrupt_prob=1.0,
            deterministic=True,
            seed_offset=2500 + fold_id
        )
        test_clean_dataset = KFoldShrimpDataset(
            test_paths,
            corrupt_prob=TEST_CLEAN_CORRUPT_PROB,
            deterministic=True,
            seed_offset=3000 + fold_id
        )
        test_missing_dataset = KFoldShrimpDataset(
            test_paths,
            corrupt_prob=TEST_RANDOM_MISSING_CORRUPT_PROB,
            deterministic=True,
            seed_offset=4000 + fold_id
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=shrimp_collate_fn,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False
        )
        val_clean_loader = DataLoader(
            val_clean_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            collate_fn=shrimp_collate_fn,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False
        )
        val_missing_loader = DataLoader(
            val_missing_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            collate_fn=shrimp_collate_fn,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False
        )
        test_clean_loader = DataLoader(
            test_clean_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            collate_fn=shrimp_collate_fn,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False
        )
        test_missing_loader = DataLoader(
            test_missing_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            collate_fn=shrimp_collate_fn,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False
        )

        model = OptimizedPermutationInvariantMultiTaskModel(
            feat_dim=FEAT_DIM,
            time_steps=16,
            lstm_hidden=LSTM_HIDDEN,
            aux_dim=AUX_DIM,
            dropout=0.2
        ).to(device)

        total_params = sum(p.numel() for p in model.parameters())
        print(f"Fold {fold_id} 模型参数量：{total_params:,}")

        best_model_path = os.path.join(fold_dir, 'best_model.pth')
        model, history, best_epoch, best_val_score = train_one_fold(
            model=model,
            train_loader=train_loader,
            val_clean_loader=val_clean_loader,
            val_missing_loader=val_missing_loader,
            train_dataset=train_dataset,
            epochs=EPOCHS,
            lr=LR,
            exist_loss_weight=EXIST_LOSS_WEIGHT,
            exist_threshold=EXIST_THRESHOLD,
            early_stop_patience=EARLY_STOP_PATIENCE,
            early_stop_min_delta=EARLY_STOP_MIN_DELTA,
            best_model_path=best_model_path
        )

        plot_fold_training_curves(history, os.path.join(fold_dir, 'training_curves.png'))

        clean_metrics, clean_results = evaluate_loader(
            model, test_clean_loader,
            exist_threshold=EXIST_THRESHOLD,
            return_results=True
        )
        save_result_table(clean_results, os.path.join(fold_dir, 'test_clean_results.csv'))

        for result in clean_results:
            plot_single_result(
                result,
                title_prefix=f"Fold {fold_id} Test Clean",
                save_path=os.path.join(fold_dir, 'test_clean_plots', f"{result['video_name']}_clean.png")
            )

        plot_prediction_summary(
            clean_results,
            title=f"Fold {fold_id} Test Clean Summary",
            save_path=os.path.join(fold_dir, 'test_clean_summary.png')
        )
        plot_scatter(
            clean_results,
            title=f"Fold {fold_id} Test Clean Scatter",
            save_path=os.path.join(fold_dir, 'test_clean_scatter.png')
        )

        missing_metrics, missing_results = evaluate_loader(
            model, test_missing_loader,
            exist_threshold=EXIST_THRESHOLD,
            return_results=True
        )
        save_result_table(missing_results, os.path.join(fold_dir, 'test_random_missing_results.csv'))

        for result in missing_results:
            dropped_tag = "drop_" + "_".join(map(str, result.get('dropped_boxes', []))) if len(result.get('dropped_boxes', [])) > 0 else "drop_none"
            plot_single_result(
                result,
                title_prefix=f"Fold {fold_id} Test RandomMissing",
                save_path=os.path.join(fold_dir, 'test_random_missing_plots', f"{result['video_name']}_{dropped_tag}.png")
            )

        plot_prediction_summary(
            missing_results,
            title=f"Fold {fold_id} Test Random Missing Summary",
            save_path=os.path.join(fold_dir, 'test_random_missing_summary.png')
        )
        plot_scatter(
            missing_results,
            title=f"Fold {fold_id} Test Random Missing Scatter",
            save_path=os.path.join(fold_dir, 'test_random_missing_scatter.png')
        )

        fold_metric_rows.append({
            'fold': fold_id,
            'setting': 'clean',
            'best_epoch': best_epoch,
            'best_val_score': best_val_score,
            **clean_metrics
        })
        fold_metric_rows.append({
            'fold': fold_id,
            'setting': 'random_missing',
            'best_epoch': best_epoch,
            'best_val_score': best_val_score,
            **missing_metrics
        })

        for r in clean_results:
            rr = dict(r)
            rr['fold'] = fold_id
            rr['setting'] = 'clean'
            all_clean_results.append(rr)

        for r in missing_results:
            rr = dict(r)
            rr['fold'] = fold_id
            rr['setting'] = 'random_missing'
            all_missing_results.append(rr)

        clean_r2_display = "nan" if not np.isfinite(clean_metrics['r2']) else f"{clean_metrics['r2']:.4f}"
        missing_r2_display = "nan" if not np.isfinite(missing_metrics['r2']) else f"{missing_metrics['r2']:.4f}"

        print(
            f"Fold {fold_id} 完成 | "
            f"Clean MAE={clean_metrics['mae']:.4f}, RMSE={clean_metrics['rmse']:.4f}, "
            f"R²={clean_r2_display} | "
            f"Missing MAE={missing_metrics['mae']:.4f}, RMSE={missing_metrics['rmse']:.4f}, "
            f"R²={missing_r2_display}"
        )

        del model
        cuda_cleanup(force=True)

    fold_metrics_df = pd.DataFrame(fold_metric_rows)
    fold_metrics_df.to_csv(os.path.join(OUTPUT_DIR, 'crossval_fold_metrics.csv'), index=False, encoding='utf-8-sig')

    agg_rows = []
    for setting in ['clean', 'random_missing']:
        sub = fold_metrics_df[fold_metrics_df['setting'] == setting]
        agg_rows.append({
            'setting': setting,
            'mae_mean': sub['mae'].mean(),
            'mae_std': sub['mae'].std(ddof=1) if len(sub) > 1 else 0.0,
            'rmse_mean': sub['rmse'].mean(),
            'rmse_std': sub['rmse'].std(ddof=1) if len(sub) > 1 else 0.0,
            'r2_mean': sub['r2'].mean(skipna=True),
            'r2_std': sub['r2'].std(ddof=1, skipna=True) if len(sub) > 1 else 0.0,
            'exist_acc_mean': sub['exist_acc'].mean(),
            'exist_acc_std': sub['exist_acc'].std(ddof=1) if len(sub) > 1 else 0.0,
            'video_mae_mean': sub['video_mae_mean'].mean(),
            'video_rmse_mean': sub['video_rmse_mean'].mean()
        })

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(os.path.join(OUTPUT_DIR, 'crossval_aggregate_metrics.csv'), index=False, encoding='utf-8-sig')

    save_result_table(all_clean_results, os.path.join(OUTPUT_DIR, 'all_folds_clean_results.csv'))
    save_result_table(all_missing_results, os.path.join(OUTPUT_DIR, 'all_folds_random_missing_results.csv'))

    plot_crossval_metric_bars(
        fold_metrics_df,
        os.path.join(OUTPUT_DIR, 'crossval_metrics_bar.png')
    )
    plot_prediction_summary(
        all_clean_results,
        title='All Folds Clean Summary',
        save_path=os.path.join(OUTPUT_DIR, 'all_folds_clean_summary.png')
    )
    plot_prediction_summary(
        all_missing_results,
        title='All Folds Random Missing Summary',
        save_path=os.path.join(OUTPUT_DIR, 'all_folds_random_missing_summary.png')
    )
    plot_scatter(
        all_clean_results,
        title='All Folds Clean Scatter',
        save_path=os.path.join(OUTPUT_DIR, 'all_folds_clean_scatter.png')
    )
    plot_scatter(
        all_missing_results,
        title='All Folds Random Missing Scatter',
        save_path=os.path.join(OUTPUT_DIR, 'all_folds_random_missing_scatter.png')
    )

    cuda_cleanup(force=True)

    print("\n==================== 5折交叉验证完成 ====================")
    print("每折指标：")
    print(fold_metrics_df)
    print("\n5折均值/标准差：")
    print(agg_df)
    print(f"\n全部结果已保存到文件夹：{OUTPUT_DIR}")