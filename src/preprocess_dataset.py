"""
数据集预处理脚本：将原始 polygon 坐标文件转换为快速读取的格式
保存为 .pt 文件（PyTorch 序列化格式）
"""

import os
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def process_video_folder(video_folder, points_per_frame=25, normalize_coords=True):
    """
    处理单个视频文件夹，生成标准化的数据张量和 mask
    
    Args:
        video_folder: 视频文件夹路径
        points_per_frame: 每帧采样点数
        normalize_coords: 是否归一化坐标
    
    Returns:
        tensor: (5, points_per_frame, 2, total_frames) 张量
        mask: (5, total_frames) 布尔掩码
        labels: (5,) 标签数组 [10,20,30,40,50]
    """
    labels = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32)
    
    # 收集每个多边形的帧数据
    polygon_frames = []
    for pid in range(1, 6):
        file_path = os.path.join(video_folder, f"polygon_{pid}_coordinates.txt")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"缺失文件：{file_path}")
        
        df = pd.read_csv(file_path, comment='#', header=0,
                         names=['frame_id', 'rel_x', 'rel_y', 'abs_x', 'abs_y'])
        frame_groups = df.groupby('frame_id')
        frames_data = []
        
        for frame_id, group in frame_groups:
            points = group[['abs_x', 'abs_y']].values.astype(np.float32)
            frames_data.append(points)
        
        # 归一化坐标
        if normalize_coords and frames_data:
            all_points = np.vstack([pts for pts in frames_data])
            x_min, x_max = all_points[:, 0].min(), all_points[:, 0].max()
            y_min, y_max = all_points[:, 1].min(), all_points[:, 1].max()
            
            for i in range(len(frames_data)):
                pts = frames_data[i]
                if x_max > x_min:
                    pts[:, 0] = (pts[:, 0] - x_min) / (x_max - x_min)
                if y_max > y_min:
                    pts[:, 1] = (pts[:, 1] - y_min) / (y_max - y_min)
        
        polygon_frames.append(frames_data)
    
    # 确定最大帧数
    total_frames = max(len(frames) for frames in polygon_frames)
    
    # 构建张量和 mask
    tensor = np.zeros((5, points_per_frame, 2, total_frames), dtype=np.float32)
    mask = np.zeros((5, total_frames), dtype=bool)
    
    for pid in range(5):
        frames_data = polygon_frames[pid]
        num_frames = len(frames_data)
        mask[pid, :num_frames] = True
        
        for t in range(num_frames):
            pts = frames_data[t]
            n_pts = len(pts)
            if n_pts == 0:
                continue
            
            if n_pts >= points_per_frame:
                idx = np.random.choice(n_pts, points_per_frame, replace=False)
                tensor[pid, :, :, t] = pts[idx]
            else:
                tensor[pid, :n_pts, :, t] = pts
    
    return tensor, mask, labels


def create_dataset(root_dir, save_dir, points_per_frame=25, normalize_coords=True):
    """
    遍历所有视频文件夹，预处理并保存为快速读取格式
    
    Args:
        root_dir: 根目录路径
        save_dir: 保存目录路径
        points_per_frame: 每帧采样点数
        normalize_coords: 是否归一化坐标
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 获取所有视频文件夹
    all_videos = [d for d in os.listdir(root_dir) 
                  if os.path.isdir(os.path.join(root_dir, d))]
    
    print(f"找到 {len(all_videos)} 个视频文件夹")
    
    # 划分训练集和测试集
    np.random.seed(42)
    np.random.shuffle(all_videos)
    split = int(0.8 * len(all_videos))
    train_videos = all_videos[:split]
    test_videos = all_videos[split:]
    
    print(f"训练集：{len(train_videos)} 个视频")
    print(f"测试集：{len(test_videos)} 个视频")
    
    # 保存划分信息
    split_info = {
        'train_videos': train_videos,
        'test_videos': test_videos,
        'points_per_frame': points_per_frame,
        'normalize_coords': normalize_coords
    }
    
    # 处理每个视频
    success_count = 0
    failed_videos = []
    
    for video_name in tqdm(all_videos, desc="处理视频"):
        video_path = os.path.join(root_dir, video_name)
        try:
            tensor, mask, labels = process_video_folder(
                video_path, 
                points_per_frame=points_per_frame,
                normalize_coords=normalize_coords
            )
            
            # 保存为.pt 文件
            save_path = os.path.join(save_dir, f"{video_name}.pt")
            torch.save({
                'tensor': torch.tensor(tensor, dtype=torch.float32),
                'mask': torch.tensor(mask, dtype=torch.bool),
                'labels': torch.tensor(labels, dtype=torch.float32),
                'video_name': video_name
            }, save_path)
            
            success_count += 1
            
        except Exception as e:
            failed_videos.append((video_name, str(e)))
            print(f"\n处理失败 {video_name}: {e}")
    
    # 保存元信息
    meta_info = {
        'total_videos': len(all_videos),
        'success_count': success_count,
        'failed_count': len(failed_videos),
        'failed_videos': failed_videos,
        'train_count': len(train_videos),
        'test_count': len(test_videos)
    }
    
    # 保存划分列表
    torch.save(split_info, os.path.join(save_dir, 'split_info.pt'))
    torch.save(meta_info, os.path.join(save_dir, 'meta_info.pt'))
    
    print(f"\n{'='*60}")
    print(f"处理完成！")
    print(f"成功：{success_count}/{len(all_videos)}")
    print(f"失败：{len(failed_videos)}")
    if failed_videos:
        print(f"\n失败的视频:")
        for name, err in failed_videos:
            print(f"  - {name}: {err}")
    print(f"\n数据保存至：{save_dir}")
    print(f"{'='*60}")
    
    return meta_info


if __name__ == '__main__':
    # 配置路径
    ROOT_DIR = "/media/xxgjk/ZX2 1TB/视频5_蓝大_正常_result"
    SAVE_DIR = "dataset"  # 相对路径，保存在项目根目录下
    
    # 超参数（与原代码保持一致）
    POINTS_PER_FRAME = 25
    NORMALIZE_COORDS = True
    
    print("=== 数据集预处理 ===")
    print(f"源目录：{ROOT_DIR}")
    print(f"保存目录：{SAVE_DIR}")
    print(f"每帧点数：{POINTS_PER_FRAME}")
    print(f"归一化坐标：{NORMALIZE_COORDS}")
    print(f"{'='*60}\n")
    
    # 创建数据集
    meta_info = create_dataset(
        ROOT_DIR, 
        SAVE_DIR,
        points_per_frame=POINTS_PER_FRAME,
        normalize_coords=NORMALIZE_COORDS
    )
    
    print("\n预处理完成！可以使用 train_from_dataset_old.py 进行训练")
