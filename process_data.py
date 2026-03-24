import torch
import trimesh
import numpy as np
import os
from plyfile import PlyData
import pandas as pd

# ==============================================================================
# 1. 颜色 -> 标签ID的映射关系 (与之前相同)
# ==============================================================================
LABEL_TO_COLOR = {
    0: (255, 255, 255, 255), 1: (0, 139, 139, 255), 2: (0, 191, 255, 255),
    3: (0, 0, 139, 255), 4: (139, 0, 0, 255), 5: (139, 0, 139, 255),
    6: (144, 238, 144, 255), 7: (200, 255, 255, 255), 8: (202, 255, 112, 255),
    9: (230, 230, 250, 255), 10: (255, 48, 48, 255), 11: (255, 105, 180, 255),
    12: (255, 155, 255, 255), 13: (255, 165, 0, 255), 14: (255, 228, 255, 255),
}
COLOR_TO_LABEL = {color[:3]: label for label, color in LABEL_TO_COLOR.items()} # 只用RGB进行匹配

# ==============================================================================
# 2. 生成边界标签的函数 (与之前相同)
# ==============================================================================
def generate_boundary_labels(face_labels, face_adjacency):
    """根据区域分割标签和面片邻接关系，生成边界标签。"""
    print("  Generating boundary labels...")
    labels1 = face_labels[face_adjacency[:, 0]]
    labels2 = face_labels[face_adjacency[:, 1]]
    is_boundary_edge = (labels1 != labels2)
    boundary_edges = face_adjacency[is_boundary_edge]
    boundary_face_indices = torch.unique(boundary_edges.flatten())
    boundary_labels = torch.zeros_like(face_labels, dtype=torch.float32)
    boundary_labels[boundary_face_indices] = 1.0
    print(f"  Found {len(boundary_face_indices)} boundary faces out of {len(face_labels)} total faces.")
    return boundary_labels

# ==============================================================================
# 3. 主处理函数 (这是关键)
#    这个函数整合了您原始的 get_data 逻辑和我们的新逻辑
# ==============================================================================
def process_single_ply(ply_path, save_dir):
    """
    读取一个PLY文件，执行所有特征提取、归一化和标签生成，
    然后将最终的张量保存到文件。
    """
    print(f"Processing {ply_path}...")
    file_name = os.path.basename(ply_path).split('.')[0]
    
    # --- Part A: 读取和解析PLY文件 (来自您的 get_data 函数) ---
    row_data = PlyData.read(ply_path)
    points = np.array(pd.DataFrame(row_data.elements[0].data))
    faces = np.array(pd.DataFrame(row_data.elements[1].data))
    n_face = faces.shape[0]
    xyz = points[:, :3]
    normal = points[:, 3:]
    index_face = np.vstack(faces[:, 0]) # 更高效的写法
    RGB_face = faces[:, 1:4]
    
    # --- Part B: 生成24维特征 (来自您的 get_data 函数) ---
    xyz_face = np.concatenate((xyz[index_face[:, 0], :], xyz[index_face[:, 1], :], xyz[index_face[:, 2], :]), axis=1)
    normal_vertex = np.concatenate((normal[index_face[:, 0], :], normal[index_face[:, 1], :], normal[index_face[:, 2], :]), axis=1)
    
    x1, y1, z1 = xyz_face[:, 0], xyz_face[:, 1], xyz_face[:, 2]
    x2, y2, z2 = xyz_face[:, 3], xyz_face[:, 4], xyz_face[:, 5]
    x3, y3, z3 = xyz_face[:, 6], xyz_face[:, 7], xyz_face[:, 8]
    x_centre = (x1 + x2 + x3) / 3
    y_centre = (y1 + y2 + y3) / 3
    z_centre = (z1 + z2 + z3) / 3
    centre_face = np.concatenate((x_centre.reshape(n_face, 1), y_centre.reshape(n_face, 1), z_centre.reshape(n_face, 1)), axis=1)
    
    # 假设您的PLY文件中已经包含了面法线
    # 如果没有，需要用trimesh计算: mesh.face_normals
    # 从您的代码看，似乎是faces的最后三列
    normal_face = faces[:, 5:] if faces.shape[1] > 5 else np.zeros_like(centre_face) # 做一个安全检查
    
    points_face = np.concatenate((xyz_face, centre_face, normal_vertex, normal_face), axis=1).astype('float32')

    # --- Part C: 归一化 (来自您的 get_data 函数) ---
    # 注意：这里的归一化是基于单个样本的统计数据，这是一种实例归一化(Instance Normalization)
    centre = points_face[:, 9:12].mean(axis=0)
    points_face[:, 0:3] -= centre
    points_face[:, 3:6] -= centre
    points_face[:, 6:9] -= centre
    points_face[:, 9:12] = (points_face[:, 0:3] + points_face[:, 3:6] + points_face[:, 6:9]) / 3
    
    # 使用所有顶点的统计数据进行归一化
    all_vertices_moved = xyz - centre
    maxs = all_vertices_moved.max(axis=0)
    mins = all_vertices_moved.min(axis=0)
    means = all_vertices_moved.mean(axis=0)
    stds = all_vertices_moved.std(axis=0)
    
    all_normals = normal
    nmeans = all_normals.mean(axis=0)
    nstds = all_normals.std(axis=0)
    
    nmeans_f = points_face[:, 21:].mean(axis=0)
    nstds_f = points_face[:, 21:].std(axis=0)
    
    for i in range(3):
        points_face[:, i] = (points_face[:, i] - means[i]) / stds[i]
        points_face[:, i + 3] = (points_face[:, i + 3] - means[i]) / stds[i]
        points_face[:, i + 6] = (points_face[:, i + 6] - means[i]) / stds[i]
        # Min-Max 归一化中心点
        if (maxs[i] - mins[i]) != 0:
            points_face[:, i + 9] = (points_face[:, i + 9] - mins[i]) / (maxs[i] - mins[i])
        
        points_face[:, i + 12] = (points_face[:, i + 12] - nmeans[i]) / nstds[i]
        points_face[:, i + 15] = (points_face[:, i + 15] - nmeans[i]) / nstds[i]
        points_face[:, i + 18] = (points_face[:, i + 18] - nmeans[i]) / nstds[i]
        if nstds_f[i] != 0:
            points_face[:, i + 21] = (points_face[:, i + 21] - nmeans_f[i]) / nstds_f[i]

    # --- Part D: 生成标签 ---
    # 1. 区域标签
    region_labels = np.zeros(n_face, dtype=np.int64)
    for rgb, label_id in COLOR_TO_LABEL.items():
        matches = np.all(RGB_face == np.array(rgb), axis=1)
        region_labels[matches] = label_id
    region_labels = torch.from_numpy(region_labels)

    # 2. 边界标签 (需要邻接关系)
    # 使用trimesh加载文件以获取邻接关系
    mesh = trimesh.load(ply_path)
    face_adjacency = torch.from_numpy(mesh.face_adjacency).long()
    boundary_labels = generate_boundary_labels(region_labels, face_adjacency)

    # --- Part E: 保存所有处理好的数据 ---
    os.makedirs(save_dir, exist_ok=True)
    torch.save(torch.from_numpy(points_face), os.path.join(save_dir, f"{file_name}_features.pt"))
    torch.save(region_labels, os.path.join(save_dir, f"{file_name}_region_labels.pt"))
    torch.save(boundary_labels, os.path.join(save_dir, f"{file_name}_boundary_labels.pt"))
    print(f"Successfully saved preprocessed files for {file_name}")

# ==============================================================================
# 4. 主程序入口
# ==============================================================================
if __name__ == '__main__':
    # --- 您需要修改这里的路径 ---
    # 包含您所有PLY文件的源文件夹
    source_ply_directory = 'data/small/test' # 假设这是您的训练数据文件夹
    # 您希望将生成的.pt标签文件保存到的目标文件夹
    target_processed_directory = 'data/processed/test' 
    
    # 遍历源文件夹中的所有.ply文件并进行处理
    for filename in os.listdir(source_ply_directory):
        if filename.endswith(".ply"):
            ply_file_path = os.path.join(source_ply_directory, filename)
            process_single_ply(ply_file_path, target_processed_directory)
            
    # 您可以为验证集/测试集重复此过程
    # source_ply_directory = 'data/val'
    # target_processed_directory = 'data/processed/val'
    # ...
