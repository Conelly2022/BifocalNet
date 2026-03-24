from plyfile import PlyData
import numpy as np
from torch.utils.data import DataLoader,Dataset,random_split
import os
import pandas as pd
import torch

labels = ((255, 255, 255), (255, 0, 0), (255, 125, 0),(255, 255, 0), (0, 255, 0), (0, 255, 255),
          (0, 0, 255), (255, 0, 255))
'''
(255, 0, 0) 1
(255, 125, 0) 7
(255, 255, 0) 6
(0, 255, 0)
(0, 255, 255)3
(0, 0, 255) 3
(255, 0, 255) 2

'''

def get_data(path=""):
    # labels = ([255,255,255], [255, 0, 0], [255, 125, 0], [255, 255, 0], [0, 255, 0], [0, 255, 255],[0, 0, 255], [255, 0, 255])
    # labels = ([255,255,255], [0, 0, 255], [0, 255, 0], [0, 255, 255], [30, 144, 255], [255, 0, 0],[255, 0, 255], [255, 255, 0])
    labels = ([0, 139, 139],[0, 191, 255],[0, 0, 139],[139, 0, 0],[139, 0, 139],[144, 238, 144],[200, 255, 255],[202, 255, 112],[230, 230, 250],[255, 48, 48],[255, 105, 180],[255, 155, 255],[255, 165, 0],[255, 228, 255],[255, 255, 255])
    row_data = PlyData.read(path)  # read ply file
    points = np.array(pd.DataFrame(row_data.elements[0].data))
    faces = np.array(pd.DataFrame(row_data.elements[1].data))
    n_face = faces.shape[0]  # number of faces
    xyz = points[:, :3] # coordinate of vertex shape=[N, 3]
    normal = points[:, 3:]  # normal of vertex shape=[N, 3]
    label_face = np.zeros([n_face,1]).astype('int32')
    label_face_onehot = np.zeros([n_face,41]).astype(('int32'))
    """ index of faces shape=[N, 3] """
    index_face = np.concatenate((faces[:, 0]), axis=0).reshape(n_face, 3)
    """ RGB of faces shape=[N, 3] """
    RGB_face = faces[:, 1:4]
    """ coordinate of 3 vertexes  shape=[N, 9] """
    xyz_face = np.concatenate((xyz[index_face[:, 0], :], xyz[index_face[:, 1], :],xyz[index_face[:, 2], :]), axis=1)
    """  normal of 3 vertexes  shape=[N, 9] """
    normal_vertex = np.concatenate((normal[index_face[:, 0], :], normal[index_face[:, 1], :],normal[index_face[:, 2], :]), axis=1)

    normal_face = faces[:, 5:]
    x1, y1, z1 = xyz_face[:, 0], xyz_face[:, 1], xyz_face[:, 2]
    x2, y2, z2 = xyz_face[:, 3], xyz_face[:, 4], xyz_face[:, 5]
    x3, y3, z3 = xyz_face[:, 6], xyz_face[:, 7], xyz_face[:, 8]
    x_centre = (x1 + x2 + x3) / 3
    y_centre = (y1 + y2 + y3) / 3
    z_centre = (z1 + z2 + z3) / 3
    centre_face = np.concatenate((x_centre.reshape(n_face,1),y_centre.reshape(n_face,1),z_centre.reshape(n_face,1)), axis=1)
    """ get points of each face, concat all of above, shape=[N, 24]"""
    points_face = np.concatenate((xyz_face, centre_face, normal_vertex, normal_face), axis=1).astype('float32')
    """ get label of each face """
    for i, label in enumerate(labels):
        label_face[(RGB_face == label).all(axis=1)] = i
        label_face_onehot[(RGB_face == label).all(axis=1), i] = 1
    return index_face, points_face, label_face, label_face_onehot, points




def generate_plyfile(index_face, point_face, label_face, path=" "):

    label_to_color = {
        0: [255, 228, 255],   # 11  16
        1: [0, 139, 139],     # 12  23
        2: [0, 191, 255],     # 13  12 
        3: [0, 0, 139],       # 14  24
        4: [139, 0, 0],       # 15  21 
        5: [139, 0, 139],     # 16  25
        6: [144, 238, 144],   # 17  22
        7: [200, 255, 255],   # 21  15
        8: [202, 255, 112],   # 22  14
        9: [230, 230, 250],   # 23  27
        10: [255, 48, 48],    # 24  11
        11: [255, 105, 180],  # 25  26
        12: [255, 155, 255],  # 26  17
        13: [255, 165, 0],    # 27  13
        14: [255, 255, 255],  # yayin
    }

    comments = {
        0: "11 16", 1: "12 23", 2: "13 12", 3: "14 24", 4: "15 21",
        5: "16 25", 6: "17 22", 7: "21 15", 8: "22 14", 9: "23 27",
        10: "24 11", 11: "25 26", 12: "26 17", 13: "27 13",
    }

    num2_to_target_label = {}
    for label, comment_str in comments.items():
        num2 = int(comment_str.split()[1])
        num2_to_target_label[num2] = label
        
    source_to_target_label_map = {}
    for source_label, comment_str in comments.items():
        num1 = int(comment_str.split()[0])
        target_label = num2_to_target_label[num1]
        source_to_target_label_map[source_label] = target_label

    source_to_target_label_map[14] = 14


    unique_index = np.unique(index_face.flatten())
    flag = np.zeros([unique_index.max() + 1, 2]).astype('uint64')
    order = 0

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write("comment VCGLIB generated\n")
        f.write("element vertex " + str(unique_index.shape[0]) + "\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property float nx\n")
        f.write("property float ny\n")
        f.write("property float nz\n")
        f.write("element face " + str(index_face.shape[0]) + "\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("property uchar alpha\n")
        f.write("end_header\n")

        for i, index in enumerate(index_face):
            for j, data in enumerate(index):
                if flag[data, 0] == 0:
                    xyz = point_face[i, 3 * j:3 * (j + 1)]
                    xyz_nor = point_face[i, 3 * (j + 3):3 * (j + 4)]
                    f.write(f"{xyz[0]} {xyz[1]} {xyz[2]} {xyz_nor[0]} {xyz_nor[1]} {xyz_nor[2]}\n")
                    flag[data, 0] = 1
                    flag[data, 1] = order
                    order += 1

        for i, data in enumerate(index_face):
            original_label = int(label_face[i, 0])
            
            target_label = source_to_target_label_map.get(original_label, original_label) 
            RGB = label_to_color.get(target_label, [0, 0, 0]) 

            idx0, idx1, idx2 = int(flag[data[0], 1]), int(flag[data[1], 1]), int(flag[data[2], 1])
            f.write(f"3 {idx0} {idx1} {idx2} {RGB[0]} {RGB[1]} {RGB[2]} 255\n")


class plydataset(Dataset):

    def __init__(self, path="data/train"):
        self.root_path = path
        self.file_list = os.listdir(path)
    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, item):
        read_path = os.path.join(self.root_path, self.file_list[item])
        index_face, points_face, label_face, label_face_onehot, points = get_data(path=read_path)
        raw_points_face = points_face.copy()

        # move all mesh to origin
        centre = points_face[:, 9:12].mean(axis=0)
        points_face[:, 0:3] -= centre
        points_face[:, 3:6] -= centre
        points_face[:, 6:9] -= centre
        points_face[:, 9:12] = (points_face[:, 0:3] + points_face[:, 3:6] + points_face[:, 6:9]) / 3
        points[:, :3] -= centre
        max = points.max()
        points_face[:, :12] = points_face[:, :12] / max

        # normalized data
        maxs = points[:, :3].max(axis=0)
        mins = points[:, :3].min(axis=0)
        means = points[:, :3].mean(axis=0)
        stds = points[:, :3].std(axis=0)
        nmeans = points[:, 3:].mean(axis=0)
        nstds = points[:, 3:].std(axis=0)
        nmeans_f = points_face[:, 21:].mean(axis=0)
        nstds_f = points_face[:, 21:].std(axis=0)
        for i in range(3):
            #normalize coordinate
            points_face[:, i] = (points_face[:, i] - means[i]) / stds[i]  # point 1
            points_face[:, i + 3] = (points_face[:, i + 3] - means[i]) / stds[i]  # point 2
            points_face[:, i + 6] = (points_face[:, i + 6] - means[i]) / stds[i]  # point 3
            points_face[:, i + 9] = (points_face[:, i + 9] - mins[i]) / (maxs[i] - mins[i])  # centre
            #normalize normal vector
            points_face[:, i + 12] = (points_face[:, i + 12] - nmeans[i]) / nstds[i]  # normal1
            points_face[:, i + 15] = (points_face[:, i + 15] - nmeans[i]) / nstds[i]  # normal2
            points_face[:, i + 18] = (points_face[:, i + 18] - nmeans[i]) / nstds[i]  # normal3
            points_face[:, i + 21] = (points_face[:, i + 21] - nmeans_f[i]) / nstds_f[i]  # face normal


        return index_face, points_face, label_face, label_face_onehot, self.file_list[item], raw_points_face


if __name__ == "__main__":
    processed_train_path = 'data/processed/train'
    
    train_dataset = plydataset(processed_data_path=processed_train_path)

    if len(train_dataset) > 0:
        features, region_labels, boundary_labels = train_dataset[0]
        print("Sample 0 - Features shape:", features.shape) # 应为 [24, 16000]
        print("Sample 0 - Region labels shape:", region_labels.shape) # 应为 [16000]
        print("Sample 0 - Boundary labels shape:", boundary_labels.shape) # 应为 [16000]





