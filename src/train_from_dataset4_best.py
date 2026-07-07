import os
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import warnings
import itertools

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from sklearn.metrics import r2_score, mean_absolute_error

warnings.filterwarnings('ignore')

# 设置环境变量减少显存碎片
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# ===================== 工具函数 =====================
def safe_r2_score(y_true, y_pred):
    """
    若 y_true 全相同，R² 没有定义，返回 nan
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) < 2 or np.allclose(y_true, y_true[0]):
        return np.nan
    return r2_score(y_true, y_pred)


def deterministic_seed_from_name(name, offset=2025):
    """
    根据视频名生成稳定随机种子，保证每次运行同一视频得到相同的随机缺框结果
    """
    seed = offset
    for i, ch in enumerate(name):
        seed += (i + 1) * ord(ch)
    return seed % (2**32 - 1)


def infer_point_mask_from_tensor(tensor, frame_mask, eps=1e-8):
    """
    从 tensor 推断点级有效性掩码。
    tensor: (5, P, 2, T)
    frame_mask: (5, T)

    返回:
        point_mask: (5, P, T), 1 表示该点槽位有效，0 表示补零/无效
    """
    point_mask = (tensor.abs().sum(dim=2) > eps).float()  # (5, P, T)
    point_mask = point_mask * frame_mask.unsqueeze(1).float()
    return point_mask


def build_auxiliary_features(tensor, frame_mask, point_mask=None):
    """
    构建显式辅助特征，解决 “0 混淆”：
    - frame_mask: 真实帧 / padding 帧
    - has_shrimp: 该帧该框是否检测到至少一只虾
    - count_feature: 检测到的点数比例（count / P）

    Args:
        tensor: (5, P, 2, T)
        frame_mask: (5, T)
        point_mask: (5, P, T) or None

    Returns:
        point_mask: (5, P, T)
        has_shrimp: (5, T)
        count_feature: (5, T)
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


def compute_multitask_loss(reg_pred, exist_logits, labels, box_exists, exist_loss_weight=2.0):
    """
    reg_pred: (batch, 5)
    exist_logits: (batch, 5)
    labels: (batch, 5)
    box_exists: (batch, 5), 1 表示该框真实存在，0 表示缺失框

    回归损失只在存在框上计算
    """
    exist_loss = F.binary_cross_entropy_with_logits(exist_logits, box_exists)

    reg_mask = box_exists > 0.5
    if reg_mask.any():
        reg_loss = F.mse_loss(reg_pred[reg_mask], labels[reg_mask])
    else:
        reg_loss = torch.tensor(0.0, device=labels.device)

    total_loss = reg_loss + exist_loss_weight * exist_loss
    return total_loss, reg_loss.detach(), exist_loss.detach()


def predict_with_existence(model, tensor, frame_mask, has_shrimp, count_feature, exist_threshold=0.5):
    """
    返回:
        final_pred: 存在性门控后的最终预测 (batch, 5)
        reg_pred: 原始回归输出 (batch, 5)
        exist_prob: 存在概率 (batch, 5)
    """
    reg_pred, exist_logits = model(tensor, frame_mask, has_shrimp, count_feature)
    exist_prob = torch.sigmoid(exist_logits)
    final_pred = torch.where(exist_prob >= exist_threshold, reg_pred, torch.zeros_like(reg_pred))
    return final_pred, reg_pred, exist_prob


def shrimp_collate_fn(batch):
    """
    batch 内不同样本的时间维 T 可能不同，这里统一 pad 到该 batch 的最大 T
    """
    max_t = max(item[0].shape[-1] for item in batch)

    tensors = []
    frame_masks = []
    labels_list = []
    has_shrimps = []
    count_features = []
    box_exists_list = []
    video_names = []

    for tensor, frame_mask, labels, has_shrimp, count_feature, box_exists, video_name in batch:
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

    return (
        torch.stack(tensors, dim=0),         # (B, 5, P, 2, T_max)
        torch.stack(frame_masks, dim=0),     # (B, 5, T_max)
        torch.stack(labels_list, dim=0),     # (B, 5)
        torch.stack(has_shrimps, dim=0),     # (B, 5, T_max)
        torch.stack(count_features, dim=0),  # (B, 5, T_max)
        torch.stack(box_exists_list, dim=0), # (B, 5)
        video_names
    )


# ===================== 数据集：从预处理后的 .pt 文件加载 =====================
class PreprocessedShrimpDataset(Dataset):
    """
    从预处理后的 .pt 文件加载数据
    每个 .pt 文件包含：
        tensor, mask, labels, video_name
    若后期预处理阶段额外保存了 point_mask，这里也会自动读取并优先使用。

    corrupt_prob:
        用于控制是否模拟“框不足5个”的情况。
        若触发，则随机选 1~2 个框作为缺失框：
        - tensor 置 0
        - frame_mask 置 0
        - label 置 0
        - box_exists 置 0
    """

    def __init__(self, pt_file_path, corrupt_prob=1.0):
        self.pt_file_path = pt_file_path
        data = torch.load(pt_file_path)

        self.base_tensor = data['tensor'].clone()   # (5, P, 2, T)
        self.base_mask = data['mask'].clone().float()      # (5, T)
        self.base_labels = data['labels'].clone().float()  # (5,)
        self.base_point_mask = data.get('point_mask', None)
        if self.base_point_mask is not None:
            self.base_point_mask = self.base_point_mask.clone().float()

        self.corrupt_prob = corrupt_prob
        self.video_name = data.get(
            'video_name',
            os.path.basename(pt_file_path).replace('.pt', '')
        )

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        tensor = self.base_tensor.clone()
        frame_mask = self.base_mask.clone()
        labels = self.base_labels.clone()
        point_mask = self.base_point_mask.clone() if self.base_point_mask is not None else None

        box_exists = torch.ones(5, dtype=torch.float32)

        if np.random.rand() < self.corrupt_prob:
            rng = np.random.default_rng()
            tensor, frame_mask, labels, point_mask, box_exists, _ = apply_random_box_dropout(
                tensor=tensor,
                frame_mask=frame_mask,
                labels=labels,
                point_mask=point_mask,
                num_corrupt=None,
                rng=rng
            )

        point_mask, has_shrimp, count_feature = build_auxiliary_features(
            tensor=tensor,
            frame_mask=frame_mask,
            point_mask=point_mask
        )

        return tensor, frame_mask, labels, has_shrimp, count_feature, box_exists


class PreprocessedShrimpDatasetBatched(Dataset):
    """
    从多个 .pt 文件加载数据，支持批量加载
    目前主程序中未使用，但接口已与上面的 Dataset 对齐
    """

    def __init__(self, pt_file_paths, corrupt_prob=0.0):
        self.pt_file_paths = pt_file_paths
        self.corrupt_prob = corrupt_prob
        self.samples = []

        for pt_path in pt_file_paths:
            data = torch.load(pt_path)
            self.samples.append({
                'tensor': data['tensor'].clone(),
                'mask': data['mask'].clone().float(),
                'labels': data['labels'].clone().float(),
                'point_mask': data.get('point_mask', None),
                'video_name': data.get('video_name', os.path.basename(pt_path).replace('.pt', ''))
            })

        print(f"已加载 {len(self.samples)} 个样本")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        tensor = sample['tensor'].clone()
        frame_mask = sample['mask'].clone()
        labels = sample['labels'].clone()
        point_mask = sample['point_mask'].clone().float() if sample['point_mask'] is not None else None
        box_exists = torch.ones(5, dtype=torch.float32)

        if np.random.rand() < self.corrupt_prob:
            rng = np.random.default_rng()
            tensor, frame_mask, labels, point_mask, box_exists, _ = apply_random_box_dropout(
                tensor=tensor,
                frame_mask=frame_mask,
                labels=labels,
                point_mask=point_mask,
                num_corrupt=None,
                rng=rng
            )

        point_mask, has_shrimp, count_feature = build_auxiliary_features(
            tensor=tensor,
            frame_mask=frame_mask,
            point_mask=point_mask
        )

        return tensor, frame_mask, labels, has_shrimp, count_feature, box_exists, sample['video_name']


class MultiVideoShrimpDataset(Dataset):
    """
    一个 Dataset 里包含多个视频样本，供 DataLoader 做真正的 batch 训练
    """
    def __init__(self, pt_file_paths, corrupt_prob=0.0):
        self.datasets = []
        self.video_names = []

        for pt_path in pt_file_paths:
            ds = PreprocessedShrimpDataset(pt_path, corrupt_prob=corrupt_prob)
            self.datasets.append(ds)
            self.video_names.append(ds.video_name)

        print(f"批量数据集已加载 {len(self.datasets)} 个视频样本")

    def __len__(self):
        return len(self.datasets)

    def __getitem__(self, idx):
        tensor, frame_mask, labels, has_shrimp, count_feature, box_exists = self.datasets[idx][0]
        return tensor, frame_mask, labels, has_shrimp, count_feature, box_exists, self.video_names[idx]


# ===================== 多任务置换不变模型 =====================
class PermutationInvariantMultiTaskModel(nn.Module):
    """
    输入:
        x: (batch, 5, P, 2, T)
        frame_mask: (batch, 5, T)
        has_shrimp: (batch, 5, T)
        count_feature: (batch, 5, T)

    输出:
        reg_pred: (batch, 5)
        exist_logits: (batch, 5)
    """

    def __init__(self, points_per_frame=25, time_dim=36000, feat_dim=256, time_steps=16, lstm_hidden=128, aux_dim=32):
        super().__init__()
        self.time_steps = time_steps
        self.feat_dim = feat_dim
        self.aux_dim = aux_dim

        self.box_encoder = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=(3, 1, 5), padding=(1, 0, 2)),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 1, 2)),

            nn.Conv3d(16, 32, kernel_size=(3, 1, 5), padding=(1, 0, 2)),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 1, 2)),

            nn.Conv3d(32, 64, kernel_size=(3, 1, 5), padding=(1, 0, 2)),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 1, 2)),

            nn.Conv3d(64, 128, kernel_size=(3, 1, 5), padding=(1, 0, 2)),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 1, 2)),

            nn.Conv3d(128, feat_dim, kernel_size=(3, 1, 5), padding=(1, 0, 2)),
            nn.BatchNorm3d(feat_dim),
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
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )

        self.lstm_proj = nn.Linear(lstm_hidden * 2, feat_dim)

        self.shared_fusion = nn.Sequential(
            nn.Linear(feat_dim * 2 + 3, feat_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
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
        global_feat, _ = masked_temporal.max(dim=1, keepdim=True)

        has_any_box = (box_presence_hint.sum(dim=1, keepdim=True) > 0).unsqueeze(-1)
        global_feat = torch.where(has_any_box, global_feat, torch.zeros_like(global_feat))
        global_feat = global_feat.expand(-1, num_boxes, -1)

        fused = torch.cat([temporal_feat, global_feat, box_summary], dim=-1)
        fused = self.shared_fusion(fused.view(batch_size * num_boxes, -1))

        reg_pred = F.softplus(self.reg_head(fused)).view(batch_size, num_boxes)
        exist_logits = self.exist_head(fused).view(batch_size, num_boxes)

        return reg_pred, exist_logits


# ===================== 评估函数 =====================
def evaluate_single_video(model, dataset, video_name, dataset_type="Unknown", save_dir="evaluation_results3",
                          return_only_metrics=False, epoch=None, permutation_test=False, num_permutations=10,
                          exist_threshold=0.5, force_random_drop=False, random_drop_seed=None,
                          fixed_num_corrupt=None):
    model.eval()

    with torch.no_grad():
        dropped_indices = []

        if force_random_drop and hasattr(dataset, 'base_tensor'):
            tensor = dataset.base_tensor.clone()
            frame_mask = dataset.base_mask.clone()
            labels = dataset.base_labels.clone()
            point_mask = dataset.base_point_mask.clone() if dataset.base_point_mask is not None else None

            rng = np.random.default_rng(random_drop_seed)
            tensor, frame_mask, labels, point_mask, box_exists, dropped_indices = apply_random_box_dropout(
                tensor=tensor,
                frame_mask=frame_mask,
                labels=labels,
                point_mask=point_mask,
                num_corrupt=fixed_num_corrupt,
                rng=rng
            )
            _, has_shrimp, count_feature = build_auxiliary_features(
                tensor=tensor,
                frame_mask=frame_mask,
                point_mask=point_mask
            )
        else:
            tensor, frame_mask, labels, has_shrimp, count_feature, box_exists = dataset[0]

        tensor = tensor.unsqueeze(0).to(device)
        frame_mask = frame_mask.unsqueeze(0).to(device)
        has_shrimp = has_shrimp.unsqueeze(0).to(device)
        count_feature = count_feature.unsqueeze(0).to(device)

        final_pred_original, reg_pred_original, exist_prob_original = predict_with_existence(
            model, tensor, frame_mask, has_shrimp, count_feature, exist_threshold=exist_threshold
        )

        pred_original = final_pred_original.squeeze(0).cpu().numpy()
        reg_raw_original = reg_pred_original.squeeze(0).cpu().numpy()
        exist_prob_np = exist_prob_original.squeeze(0).cpu().numpy()

        if permutation_test:
            all_perms = [list(p) for p in itertools.permutations(range(5))]
            if len(all_perms) > num_permutations:
                perm_indices = np.random.choice(len(all_perms), num_permutations, replace=False)
                perms = [all_perms[i] for i in perm_indices]
            else:
                perms = all_perms

            perm_preds = []
            for perm in perms:
                perm_tensor = tensor[:, perm, :, :, :]
                perm_frame_mask = frame_mask[:, perm, :]
                perm_has_shrimp = has_shrimp[:, perm, :]
                perm_count_feature = count_feature[:, perm, :]

                final_pred_perm, _, _ = predict_with_existence(
                    model,
                    perm_tensor,
                    perm_frame_mask,
                    perm_has_shrimp,
                    perm_count_feature,
                    exist_threshold=exist_threshold
                )

                pred_perm = final_pred_perm.squeeze(0).cpu().numpy()

                inv_perm = [perm.index(i) for i in range(5)]
                pred_aligned = pred_perm[inv_perm]
                perm_preds.append(pred_aligned)

            perm_preds = np.array(perm_preds)

            mean_perm = np.mean(perm_preds, axis=0)
            std_perm = np.std(perm_preds, axis=0)
            max_diff = np.max(np.abs(perm_preds - pred_original), axis=0)
            mean_std = np.mean(std_perm)
            max_std = np.max(std_perm)
            max_abs_diff = np.max(max_diff)

    y_true = labels.numpy() if isinstance(labels, torch.Tensor) else labels
    y_pred = pred_original

    box_true = box_exists.numpy() if isinstance(box_exists, torch.Tensor) else box_exists
    box_pred = (exist_prob_np >= exist_threshold).astype(np.float32)
    exist_acc = float((box_pred == box_true).mean())

    r2 = safe_r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)

    dropped_boxes_1based = [idx + 1 for idx in dropped_indices]

    if return_only_metrics:
        result = {
            'video_name': video_name,
            'r2': r2,
            'mae': mae,
            'exist_acc': exist_acc,
            'y_true': y_true,
            'y_pred': y_pred,
            'reg_raw': reg_raw_original,
            'exist_prob': exist_prob_np,
            'box_true': box_true,
            'box_pred': box_pred,
            'dropped_indices': dropped_indices,
            'dropped_boxes': dropped_boxes_1based
        }
        if permutation_test:
            result.update({
                'perm_mean_std': mean_std,
                'perm_max_std': max_std,
                'perm_max_abs_diff': max_abs_diff,
                'perm_std_per_region': std_perm.tolist(),
                'perm_max_diff_per_region': max_diff.tolist()
            })
        return result

    os.makedirs(save_dir, exist_ok=True)
    epoch_info = f" (Epoch {epoch})" if epoch else ""
    r2_display = f"{r2:.4f}" if np.isfinite(r2) else "nan"

    if force_random_drop:
        drop_info = f" | 去掉框: {dropped_boxes_1based}"
    else:
        drop_info = ""

    print(f"\n=== {dataset_type} - {video_name}{epoch_info} ===")
    print(f"真实标签：{y_true}")
    print(f"最终预测：{np.round(y_pred, 2)}")
    print(f"原始回归：{np.round(reg_raw_original, 2)}")
    print(f"存在概率：{np.round(exist_prob_np, 3)}")
    print(f"真实存在：{box_true.astype(int)} | 预测存在：{box_pred.astype(int)}{drop_info}")
    print(f"R²: {r2_display}, MAE: {mae:.4f}, Exist Acc: {exist_acc:.4f}")

    if permutation_test:
        print(f"置换不变性测试（{len(perm_preds)}个排列）：")
        print(f"  各区域预测标准差：{np.round(std_perm, 3)}")
        print(f"  与原始预测最大差异：{np.round(max_diff, 3)}")
        print(f"  平均标准差：{mean_std:.4f}, 最大标准差：{max_std:.4f}, 最大绝对差异：{max_abs_diff:.4f}")

    interest_cols = ['10%', '20%', '30%', '40%', '50%']
    plt.figure(figsize=(10, 6))
    plt.plot(interest_cols, y_true, 'o-', color='blue', label='True', markersize=8, linewidth=2)
    plt.plot(interest_cols, y_pred, 's--', color='orange', label='Pred (final)', markersize=8, linewidth=2)

    for i, (t, p) in enumerate(zip(y_true, y_pred)):
        plt.text(i, t + 1, f'{t:.1f}', ha='center', fontsize=10, fontweight='bold')
        plt.text(i, p - 1.5, f'{p:.2f}', ha='center', fontsize=10, color='orange', fontweight='bold')

    if permutation_test:
        plt.errorbar(interest_cols, mean_perm, yerr=std_perm, fmt='none', ecolor='red', capsize=5,
                     label='Permutation std')

    title_suffix = f"\nR²={r2_display}, MAE={mae:.4f}, ExistAcc={exist_acc:.4f}"
    if force_random_drop:
        title_suffix += f"\nDropped Boxes: {dropped_boxes_1based}"

    plt.title(f"{dataset_type} - {video_name}{epoch_info}{title_suffix}")
    plt.xlabel('Region')
    plt.ylabel('Fishmeal Value')
    plt.ylim(0, 60)
    plt.legend()
    plt.grid(alpha=0.3)

    epoch_suffix = f"_epoch{epoch}" if epoch else ""
    if force_random_drop:
        drop_suffix = "_drop_" + "_".join(map(str, dropped_boxes_1based))
    else:
        drop_suffix = ""

    plot_path = os.path.join(save_dir, f'{dataset_type}_{video_name}{epoch_suffix}{drop_suffix}_Prediction.png')
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"可视化保存至：{plot_path}")

    result = {
        'video_name': video_name,
        'r2': r2,
        'mae': mae,
        'exist_acc': exist_acc,
        'y_true': y_true,
        'y_pred': y_pred,
        'reg_raw': reg_raw_original,
        'exist_prob': exist_prob_np,
        'box_true': box_true,
        'box_pred': box_pred,
        'dropped_indices': dropped_indices,
        'dropped_boxes': dropped_boxes_1based
    }

    if permutation_test:
        result.update({
            'perm_mean_std': mean_std,
            'perm_max_std': max_std,
            'perm_max_abs_diff': max_abs_diff,
            'perm_std_per_region': std_perm.tolist(),
            'perm_max_diff_per_region': max_diff.tolist()
        })

    return result


def evaluate_dataset(model, datasets, video_names, dataset_type, return_all=False, exist_threshold=0.5):
    maes = []
    r2s = []
    exist_accs = []
    all_preds = []
    all_trues = []

    for ds, name in zip(datasets, video_names):
        tensor, frame_mask, labels, has_shrimp, count_feature, box_exists = ds[0]

        tensor = tensor.unsqueeze(0).to(device)
        frame_mask = frame_mask.unsqueeze(0).to(device)
        has_shrimp = has_shrimp.unsqueeze(0).to(device)
        count_feature = count_feature.unsqueeze(0).to(device)

        with torch.no_grad():
            final_pred, _, exist_prob = predict_with_existence(
                model, tensor, frame_mask, has_shrimp, count_feature, exist_threshold=exist_threshold
            )

        pred = final_pred.squeeze(0).cpu().numpy()
        true = labels.numpy()

        box_true = box_exists.numpy()
        box_pred = (exist_prob.squeeze(0).cpu().numpy() >= exist_threshold).astype(np.float32)

        maes.append(mean_absolute_error(true, pred))
        r2s.append(safe_r2_score(true, pred))
        exist_accs.append(float((box_pred == box_true).mean()))

        if return_all:
            all_preds.append(pred)
            all_trues.append(true)

    avg_mae = float(np.mean(maes)) if len(maes) > 0 else np.nan
    avg_r2 = float(np.nanmean(r2s)) if len(r2s) > 0 else np.nan
    avg_exist_acc = float(np.mean(exist_accs)) if len(exist_accs) > 0 else np.nan

    if return_all:
        return avg_mae, avg_r2, avg_exist_acc, all_preds, all_trues
    else:
        return avg_mae, avg_r2, avg_exist_acc


def evaluate_loader(model, loader, dataset_type, return_all=False, exist_threshold=0.5):
    maes = []
    r2s = []
    exist_accs = []
    all_preds = []
    all_trues = []

    model.eval()
    with torch.no_grad():
        for tensor, frame_mask, labels, has_shrimp, count_feature, box_exists, video_names in loader:
            tensor = tensor.to(device)
            frame_mask = frame_mask.to(device)
            has_shrimp = has_shrimp.to(device)
            count_feature = count_feature.to(device)

            final_pred, _, exist_prob = predict_with_existence(
                model, tensor, frame_mask, has_shrimp, count_feature, exist_threshold=exist_threshold
            )

            pred_np = final_pred.cpu().numpy()
            true_np = labels.numpy()
            exist_prob_np = exist_prob.cpu().numpy()
            box_true_np = box_exists.numpy()

            for i in range(len(video_names)):
                pred = pred_np[i]
                true = true_np[i]
                box_true = box_true_np[i]
                box_pred = (exist_prob_np[i] >= exist_threshold).astype(np.float32)

                maes.append(mean_absolute_error(true, pred))
                r2s.append(safe_r2_score(true, pred))
                exist_accs.append(float((box_pred == box_true).mean()))

                if return_all:
                    all_preds.append(pred)
                    all_trues.append(true)

    avg_mae = float(np.mean(maes)) if len(maes) > 0 else np.nan
    avg_r2 = float(np.nanmean(r2s)) if len(r2s) > 0 else np.nan
    avg_exist_acc = float(np.mean(exist_accs)) if len(exist_accs) > 0 else np.nan

    if return_all:
        return avg_mae, avg_r2, avg_exist_acc, all_preds, all_trues
    else:
        return avg_mae, avg_r2, avg_exist_acc


# ===================== 绘图 =====================
def plot_epoch_summary(train_preds, train_trues, test_preds, test_trues, epoch, save_dir="evaluation_results3"):
    os.makedirs(save_dir, exist_ok=True)
    interest_cols = ['10%', '20%', '30%', '40%', '50%']

    train_preds = np.array(train_preds)
    train_trues = np.array(train_trues)
    test_preds = np.array(test_preds)
    test_trues = np.array(test_trues)

    train_pred_mean = np.mean(train_preds, axis=0)
    train_pred_std = np.std(train_preds, axis=0)
    train_true_mean = np.mean(train_trues, axis=0)
    train_true_std = np.std(train_trues, axis=0)

    test_pred_mean = np.mean(test_preds, axis=0)
    test_pred_std = np.std(test_preds, axis=0)
    test_true_mean = np.mean(test_trues, axis=0)
    test_true_std = np.std(test_trues, axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    ax1.errorbar(interest_cols, train_true_mean, yerr=train_true_std, fmt='o-', color='blue',
                 label='True (mean±std)', capsize=5, markersize=6)
    ax1.errorbar(interest_cols, train_pred_mean, yerr=train_pred_std, fmt='s--', color='orange',
                 label='Pred (mean±std)', capsize=5, markersize=6)
    ax1.set_title(f'Training Set (Epoch {epoch})\nSamples: {len(train_preds)}')
    ax1.set_xlabel('Region')
    ax1.set_ylabel('Fishmeal Value')
    ax1.set_ylim(0, 60)
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.errorbar(interest_cols, test_true_mean, yerr=test_true_std, fmt='o-', color='blue',
                 label='True (mean±std)', capsize=5, markersize=6)
    ax2.errorbar(interest_cols, test_pred_mean, yerr=test_pred_std, fmt='s--', color='orange',
                 label='Pred (mean±std)', capsize=5, markersize=6)
    ax2.set_title(f'Test Set (Epoch {epoch})\nSamples: {len(test_preds)}')
    ax2.set_xlabel('Region')
    ax2.set_ylabel('Fishmeal Value')
    ax2.set_ylim(0, 60)
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, f'Epoch_{epoch}_Summary.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"轮次 {epoch} 汇总图已保存至：{save_path}")


def plot_curves(history, save_dir="evaluation_results3"):
    os.makedirs(save_dir, exist_ok=True)

    plt.figure()
    plt.plot(history['loss'])
    plt.title('Training Total Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'Total_Loss_Curve.png'), dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(history['reg_loss'], label='Regression Loss')
    plt.plot(history['exist_loss'], label='Existence Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Regression / Existence Loss')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'Reg_Exist_Loss_Curve.png'), dpi=300)
    plt.close()

    epochs = range(1, len(history['train_mae']) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_mae'], 'o-', label='Train MAE')
    plt.plot(epochs, history['test_mae'], 's--', label='Test MAE')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.title('MAE over Epochs')
    plt.savefig(os.path.join(save_dir, 'MAE_Curve.png'), dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_exist_acc'], 'o-', label='Train Exist Acc')
    plt.plot(epochs, history['test_exist_acc'], 's--', label='Test Exist Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Existence Accuracy')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.title('Existence Accuracy over Epochs')
    plt.savefig(os.path.join(save_dir, 'Exist_Acc_Curve.png'), dpi=300)
    plt.close()

    print(f"曲线保存至 {save_dir}")


def save_summary(results, dataset_type, save_dir="evaluation_results3"):
    df_data = []
    for r in results:
        row = {
            'Video': r['video_name'],
            'R2': r['r2'],
            'MAE': r['mae'],
            'Exist_Acc': r['exist_acc'],
            'Dropped_Boxes': ','.join(map(str, r.get('dropped_boxes', []))) if len(r.get('dropped_boxes', [])) > 0 else '',
            **{f'Pred_{i + 1}': r['y_pred'][i] for i in range(5)},
            **{f'RegRaw_{i + 1}': r['reg_raw'][i] for i in range(5)},
            **{f'True_{i + 1}': r['y_true'][i] for i in range(5)},
            **{f'ExistProb_{i + 1}': r['exist_prob'][i] for i in range(5)},
            **{f'BoxTrue_{i + 1}': r['box_true'][i] for i in range(5)},
            **{f'BoxPred_{i + 1}': r['box_pred'][i] for i in range(5)}
        }

        if 'perm_mean_std' in r:
            row.update({
                'Perm_Mean_Std': r['perm_mean_std'],
                'Perm_Max_Std': r['perm_max_std'],
                'Perm_Max_Abs_Diff': r['perm_max_abs_diff'],
                **{f'Perm_Std_{j + 1}': r['perm_std_per_region'][j] for j in range(5)},
                **{f'Perm_MaxDiff_{j + 1}': r['perm_max_diff_per_region'][j] for j in range(5)}
            })

        df_data.append(row)

    df = pd.DataFrame(df_data)
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f'{dataset_type}_Summary.csv')
    df.to_csv(path, index=False, encoding='utf-8-sig')
    print(f"{dataset_type} 汇总保存至 {path}")
    return df


def plot_best_model_summary(model, test_datasets, test_names, best_epoch, save_dir="evaluation_results3", exist_threshold=0.5):
    _, _, _, test_preds, test_trues = evaluate_dataset(
        model, test_datasets, test_names, "Test",
        return_all=True, exist_threshold=exist_threshold
    )

    os.makedirs(save_dir, exist_ok=True)
    interest_cols = ['10%', '20%', '30%', '40%', '50%']
    test_preds = np.array(test_preds)
    test_trues = np.array(test_trues)

    pred_mean = np.mean(test_preds, axis=0)
    pred_std = np.std(test_preds, axis=0)
    true_mean = np.mean(test_trues, axis=0)
    true_std = np.std(test_trues, axis=0)

    plt.figure(figsize=(10, 6))
    plt.errorbar(interest_cols, true_mean, yerr=true_std, fmt='o-', color='blue',
                 label='True (mean±std)', capsize=5, markersize=8, linewidth=2)
    plt.errorbar(interest_cols, pred_mean, yerr=pred_std, fmt='s--', color='orange',
                 label='Pred (mean±std)', capsize=5, markersize=8, linewidth=2)

    for i, (t, p) in enumerate(zip(true_mean, pred_mean)):
        plt.text(i, t + 1, f'{t:.1f}', ha='center', fontsize=10, fontweight='bold', color='blue')
        plt.text(i, p - 1.5, f'{p:.1f}', ha='center', fontsize=10, color='orange', fontweight='bold')

    plt.title(f'Best Model (Epoch {best_epoch}) - Test Set Summary\nSamples: {len(test_preds)}')
    plt.xlabel('Region')
    plt.ylabel('Fishmeal Value')
    plt.ylim(0, 60)
    plt.legend()
    plt.grid(alpha=0.3)

    save_path = os.path.join(save_dir, 'Best_Model_Summary.png')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"最佳模型汇总图已保存至：{save_path}")


def plot_results_summary_from_list(results, title, save_path):
    """
    用已有结果列表（如随机缺框测试结果）画汇总图
    """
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
    print(f"汇总图已保存至：{save_path}")


# ===================== 训练循环（batch版） =====================
def train_model(model, train_loader, test_loader,
                epochs=100, lr=0.001, plot_interval=100,
                exist_loss_weight=2.0, exist_threshold=0.5,
                early_stop_patience=80, early_stop_min_delta=1e-4,
                best_model_path='best_model.pth'):
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    history = {
        'loss': [],
        'reg_loss': [],
        'exist_loss': [],
        'train_mae': [],
        'train_r2': [],
        'train_exist_acc': [],
        'test_mae': [],
        'test_r2': [],
        'test_exist_acc': []
    }

    best_test_mae = float('inf')
    best_epoch = 0
    patience_counter = 0
    best_state_dict = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_reg_loss = 0.0
        total_exist_loss = 0.0

        for tensor, frame_mask, labels, has_shrimp, count_feature, box_exists, video_names in train_loader:
            tensor = tensor.to(device)
            frame_mask = frame_mask.to(device)
            labels = labels.to(device)
            has_shrimp = has_shrimp.to(device)
            count_feature = count_feature.to(device)
            box_exists = box_exists.to(device)

            reg_pred, exist_logits = model(tensor, frame_mask, has_shrimp, count_feature)

            loss, reg_loss, exist_loss = compute_multitask_loss(
                reg_pred=reg_pred,
                exist_logits=exist_logits,
                labels=labels,
                box_exists=box_exists,
                exist_loss_weight=exist_loss_weight
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            total_reg_loss += reg_loss.item()
            total_exist_loss += exist_loss.item()

        avg_loss = total_loss / len(train_loader)
        avg_reg_loss = total_reg_loss / len(train_loader)
        avg_exist_loss = total_exist_loss / len(train_loader)

        history['loss'].append(avg_loss)
        history['reg_loss'].append(avg_reg_loss)
        history['exist_loss'].append(avg_exist_loss)

        scheduler.step()

        train_mae, train_r2, train_exist_acc = evaluate_loader(
            model, train_loader, "Training",
            return_all=False, exist_threshold=exist_threshold
        )
        test_mae, test_r2, test_exist_acc = evaluate_loader(
            model, test_loader, "Test",
            return_all=False, exist_threshold=exist_threshold
        )

        history['train_mae'].append(train_mae)
        history['train_r2'].append(train_r2)
        history['train_exist_acc'].append(train_exist_acc)
        history['test_mae'].append(test_mae)
        history['test_r2'].append(test_r2)
        history['test_exist_acc'].append(test_exist_acc)

        train_r2_display = f"{train_r2:.4f}" if np.isfinite(train_r2) else "nan"
        test_r2_display = f"{test_r2:.4f}" if np.isfinite(test_r2) else "nan"

        print(
            f"Epoch [{epoch + 1}/{epochs}] | "
            f"Loss: {avg_loss:.6f} (Reg: {avg_reg_loss:.6f}, Exist: {avg_exist_loss:.6f}) | "
            f"Train MAE: {train_mae:.4f} R²: {train_r2_display} ExistAcc: {train_exist_acc:.4f} | "
            f"Test MAE: {test_mae:.4f} R²: {test_r2_display} ExistAcc: {test_exist_acc:.4f} | "
            f"LR: {scheduler.get_last_lr()[0]:.6f}"
        )

        if test_mae < best_test_mae - early_stop_min_delta:
            best_test_mae = test_mae
            best_epoch = epoch + 1
            patience_counter = 0
            best_state_dict = copy.deepcopy(model.state_dict())
            torch.save(best_state_dict, best_model_path)
            print(f"  -> 保存最佳模型到 {best_model_path} (Best Test MAE={best_test_mae:.4f})")
        else:
            patience_counter += 1

        if (epoch + 1) % plot_interval == 0:
            _, _, _, train_preds, train_trues = evaluate_loader(
                model, train_loader, "Training",
                return_all=True, exist_threshold=exist_threshold
            )
            _, _, _, test_preds, test_trues = evaluate_loader(
                model, test_loader, "Test",
                return_all=True, exist_threshold=exist_threshold
            )
            plot_epoch_summary(train_preds, train_trues, test_preds, test_trues, epoch + 1)

        if patience_counter >= early_stop_patience:
            print(f"\n早停触发：Test MAE 连续 {early_stop_patience} 轮未提升。")
            break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        print(f"已加载最佳模型（Epoch {best_epoch}, Best Test MAE={best_test_mae:.4f}）")
    else:
        torch.save(model.state_dict(), best_model_path)
        best_epoch = len(history['loss'])
        best_test_mae = history['test_mae'][-1]
        print("未找到更优模型，使用最后一轮模型。")

    history['best_epoch'] = best_epoch
    history['best_test_mae'] = best_test_mae
    history['last_epoch'] = len(history['loss'])
    history['last_test_mae'] = history['test_mae'][-1]
    history['last_test_r2'] = history['test_r2'][-1]
    history['last_test_exist_acc'] = history['test_exist_acc'][-1]

    return model, history


# ===================== 主程序 =====================
if __name__ == '__main__':
    DATASET_DIR = "dataset"

    POINTS_PER_FRAME = 25
    FEAT_DIM = 256
    TIME_STEPS = 16
    LSTM_HIDDEN = 128
    EPOCHS = 1000
    LR = 0.0005
    PLOT_INTERVAL = 1000
    BATCH_SIZE = 4

    EXIST_LOSS_WEIGHT = 2.0
    EXIST_THRESHOLD = 0.5

    EARLY_STOP_PATIENCE = 1000
    EARLY_STOP_MIN_DELTA = 1e-4
    BEST_MODEL_PATH = 'best_model.pth'

    print("\n=== 加载预处理后的数据集 ===")

    split_info_path = os.path.join(DATASET_DIR, 'split_info.pt')
    if not os.path.exists(split_info_path):
        raise FileNotFoundError(f"未找到划分信息文件：{split_info_path}")

    split_info = torch.load(split_info_path)
    train_videos = split_info['train_videos']
    test_videos = split_info['test_videos']

    print(f"训练集：{len(train_videos)} 个视频")
    print(f"测试集：{len(test_videos)} 个视频")

    train_pt_paths = []
    test_pt_paths = []

    # 保留单样本 dataset，用于最终逐视频评估和画图
    train_datasets, train_names = [], []
    test_datasets, test_names = [], []

    print("\n=== 加载训练集数据 ===")
    for video_name in train_videos:
        pt_path = os.path.join(DATASET_DIR, f"{video_name}.pt")
        if os.path.exists(pt_path):
            train_pt_paths.append(pt_path)

            ds_single = PreprocessedShrimpDataset(pt_path, corrupt_prob=1.0)
            train_datasets.append(ds_single)
            train_names.append(video_name)
        else:
            print(f"警告：{video_name} 的 .pt 文件不存在，跳过")

    print("\n=== 加载测试集数据 ===")
    for video_name in test_videos:
        pt_path = os.path.join(DATASET_DIR, f"{video_name}.pt")
        if os.path.exists(pt_path):
            test_pt_paths.append(pt_path)

            ds_single = PreprocessedShrimpDataset(pt_path, corrupt_prob=0.0)
            test_datasets.append(ds_single)
            test_names.append(video_name)
        else:
            print(f"警告：{video_name} 的 .pt 文件不存在，跳过")

    if len(train_pt_paths) == 0 or len(test_pt_paths) == 0:
        raise ValueError("训练集或测试集为空，请检查数据集是否已正确预处理")

    print(f"\n训练集样本数：{len(train_pt_paths)}，测试集样本数：{len(test_pt_paths)}")

    # 真正用于 batch 训练的数据集与 DataLoader
    train_batch_dataset = MultiVideoShrimpDataset(train_pt_paths, corrupt_prob=1.0)
    test_batch_dataset = MultiVideoShrimpDataset(test_pt_paths, corrupt_prob=0.0)

    train_loader = DataLoader(
        train_batch_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=shrimp_collate_fn
    )

    test_loader = DataLoader(
        test_batch_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=shrimp_collate_fn
    )

    model = PermutationInvariantMultiTaskModel(
        points_per_frame=POINTS_PER_FRAME,
        time_dim=36000,
        feat_dim=FEAT_DIM,
        time_steps=TIME_STEPS,
        lstm_hidden=LSTM_HIDDEN,
        aux_dim=32
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n模型参数量：{total_params:,}")
    print(f"Batch Size: {BATCH_SIZE}")

    print("\n=== 开始训练 ===")
    model, history = train_model(
        model,
        train_loader,
        test_loader,
        epochs=EPOCHS,
        lr=LR,
        plot_interval=PLOT_INTERVAL,
        exist_loss_weight=EXIST_LOSS_WEIGHT,
        exist_threshold=EXIST_THRESHOLD,
        early_stop_patience=EARLY_STOP_PATIENCE,
        early_stop_min_delta=EARLY_STOP_MIN_DELTA,
        best_model_path=BEST_MODEL_PATH
    )

    plot_curves(history)

    # ======== 正常完整五框测试 ========
    print("\n=== 最终评估：完整五个框测试（不含置换测试） ===")
    train_results = []
    for ds, name in zip(train_datasets, train_names):
        res = evaluate_single_video(
            model, ds, name, "Training",
            epoch=history['best_epoch'],
            exist_threshold=EXIST_THRESHOLD
        )
        train_results.append(res)

    test_results = []
    for ds, name in zip(test_datasets, test_names):
        res = evaluate_single_video(
            model, ds, name, "Test",
            epoch=history['best_epoch'],
            exist_threshold=EXIST_THRESHOLD
        )
        test_results.append(res)

    save_summary(train_results, "Training_Set")
    save_summary(test_results, "Test_Set")

    # ======== 测试集随机去掉 1~2 个框的测试与可视化 ========
    print("\n=== 最终评估：测试集随机去掉 1~2 个框后的测试与可视化 ===")
    test_random_missing_results = []
    for ds, name in zip(test_datasets, test_names):
        seed = deterministic_seed_from_name(name, offset=history['best_epoch'])
        res = evaluate_single_video(
            model,
            ds,
            name,
            "Test_RandomMissing",
            epoch=history['best_epoch'],
            exist_threshold=EXIST_THRESHOLD,
            force_random_drop=True,
            random_drop_seed=seed,
            fixed_num_corrupt=None
        )
        test_random_missing_results.append(res)

    save_summary(test_random_missing_results, "Test_Set_RandomMissing")
    plot_results_summary_from_list(
        test_random_missing_results,
        title=f"Test Set Random Missing Boxes Summary (Epoch {history['best_epoch']})",
        save_path=os.path.join("evaluation_results3", "Test_Set_RandomMissing_Summary.png")
    )

    # ======== 正常测试集置换不变性测试 ========
    print("\n=== 测试集置换不变性测试（完整五框） ===")
    test_perm_results = []
    for ds, name in zip(test_datasets, test_names):
        res = evaluate_single_video(
            model, ds, name, "Test_Perm",
            epoch=history['best_epoch'],
            permutation_test=True,
            num_permutations=20,
            exist_threshold=EXIST_THRESHOLD
        )
        test_perm_results.append(res)

    save_summary(test_perm_results, "Test_Set_Permutation")

    # ======== 正常完整五框测试集汇总图 ========
    plot_best_model_summary(
        model,
        test_datasets,
        test_names,
        history['best_epoch'],
        exist_threshold=EXIST_THRESHOLD
    )

    best_r2 = history['test_r2'][history['best_epoch'] - 1]
    best_r2_display = f"{best_r2:.4f}" if np.isfinite(best_r2) else "nan"
    best_exist_acc = history['test_exist_acc'][history['best_epoch'] - 1]

    print(
        f"\n训练完成！最佳模型："
        f"MAE = {history['best_test_mae']:.4f}, "
        f"R² = {best_r2_display}, "
        f"Exist Acc = {best_exist_acc:.4f} "
        f"(Epoch {history['best_epoch']})"
    )