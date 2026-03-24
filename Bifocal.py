import os
import sys
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from blocks import *
from torch.autograd import Variable
from cuda_lib.functional import assign_score_withk as assemble_dgcnn
from PAConv_util import get_scorenet_input, feat_trans_dgcnn, ScoreNet,get_graph_feature


def fps(xyz, npoint):
        device = xyz.device
        B, N, C = xyz.shape
        centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
        distance = torch.ones(B, N).to(device) * 1e10
        farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
        batch_indices = torch.arange(B, dtype=torch.long).to(device)
        for i in range(npoint):
            centroids[:, i] = farthest
            centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
            dist = torch.sum((xyz - centroid) ** 2, -1)
            mask = dist < distance
            distance[mask] = dist[mask]
            farthest = torch.max(distance, -1)[1]
        return centroids

def batched_index_select(input, dim, index):
    for ii in range(1, len(input.shape)):
        if ii != dim:
            index = index.unsqueeze(ii)
    expanse = list(input.shape)
    expanse[0] = -1
    expanse[dim] = -1
    index = index.expand(expanse)
    return torch.gather(input, dim, index)

def index_points(points, idx):
    """

    Input:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S]
    Return:
        new_points:, indexed points data, [B, S, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


class STNkd(nn.Module):
    def __init__(self, k=64):
        super(STNkd, self).__init__()
        self.conv1 = torch.nn.Conv1d(k, 64, 1)
        self.conv2 = torch.nn.Conv1d(64, 128, 1)
        self.conv3 = torch.nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)
        self.relu = nn.ReLU()

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)

        self.k = k

    def forward(self, x):
        batchsize = x.size()[0]
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 1024)

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        iden = Variable(torch.from_numpy(np.eye(self.k).flatten().astype(np.float32))).view(1, self.k * self.k).repeat(
            batchsize, 1)
        if x.is_cuda:
            iden = iden.cuda()
        x = x + iden
        x = x.view(-1, self.k, self.k)
        return x

class GraphAttention(nn.Module):
    def __init__(self,feature_dim,out_dim, K):
        super(GraphAttention, self).__init__()
        self.dropout = 0.6
        self.conv = nn.Sequential(nn.Conv2d(feature_dim * 2, out_dim, kernel_size=1, bias=False),
                                     nn.BatchNorm2d(out_dim),
                                     nn.LeakyReLU(negative_slope=0.2))
        self.K=K

    def forward(self, Graph_index, x, feature):

        B, C, N = x.shape
        x = x.contiguous().view(B, N, C)
        feature = feature.permute(0,2,3,1)
        neighbor_feature = index_points(x, Graph_index)
        centre = x.view(B, N, 1, C).expand(B, N, self.K, C)
        delta_f = torch.cat([centre-neighbor_feature, neighbor_feature], dim=3).permute(0,3,2,1)
        e = self.conv(delta_f)
        e = e.permute(0,3,2,1)
        attention = F.softmax(e, dim=2) # [B, npoint, nsample,D]
        graph_feature = torch.sum(torch.mul(attention, feature),dim = 2) .permute(0,2,1)
        return graph_feature



def knn(x, k):
    B, _, N = x.size()
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    idx = pairwise_distance.topk(k=k + 1, dim=-1)[1][:, :, 1:] 
    return idx

def get_graph_feature(x, k=20, idx=None, pos=None, edge_function='global'):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        if pos is None:
            idx = knn(x, k=k)
        else:
            idx = knn(pos, k=k)
    device = x.device

    idx_org = idx

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points

    idx = idx + idx_base

    idx = idx.view(-1)

    _, num_dims, _ = x.size()

    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

    if edge_function == 'global':
        feature = feature.permute(0, 3, 1, 2).contiguous()
    elif edge_function == 'local':
        feature = (feature - x).permute(0, 3, 1, 2).contiguous()
    elif edge_function == 'local_global':
        feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()
    return feature, idx_org  # (batch_size, 2*num_dims, num_points, k)

class DilatedEdgeGraphConvBlock(nn.Module):

    def __init__(self, in_channels, hidden_channels, out_channels, edge_function, dilation_k=128, k=32):
        super(DilatedEdgeGraphConvBlock, self).__init__()
        self.edge_function = edge_function
        self.in_channels = in_channels
        if dilation_k < k:
            raise ValueError(f'Dilation k {dilation_k} must be larger than k {k}')
        self.dilation_k = dilation_k
        self.k = k
        if edge_function not in ["global", "local", "local_global"]:
            raise ValueError(
                f'Edge Function {edge_function} is not allowed. Only "global", "local" or "local_global" are valid')
        if edge_function in ["local_global"]:
            self.in_channels = self.in_channels * 2
        self.conv = nn.Sequential(
            nn.Conv2d(self.in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels, track_running_stats=False),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels, track_running_stats=False),
            nn.LeakyReLU(negative_slope=0.2)
        )

    def forward(self, x, pos, cd=None):
        x_t = x.transpose(2, 1)
        B, N, C = x.shape
        if cd is None:
            cd = torch.cdist(pos, pos, p=2)
        dilation_k = min(self.dilation_k, N)
        idx_l = torch.topk(cd, dilation_k, largest=False)[1].reshape(B * N, -1)
        idx_fps = fps(pos.reshape(B * N, -1)[idx_l], self.k).long()
        idx_fps = batched_index_select(idx_l, 1, idx_fps).reshape(B, N, -1)
        out, idx = get_graph_feature(x_t, edge_function=self.edge_function, k=self.k, idx=idx_fps)
        out = self.conv(out)
        out = out.max(dim=-1, keepdim=False)[0]
        out = out.transpose(2, 1)
        return out, idx
    
class HierarchicalAttentionRefinementHead(nn.Module):
    def __init__(self, pyramid_channels, num_classes, attention_channels=128):
        super().__init__()
        self.num_levels = len(pyramid_channels)
        self.num_classes = num_classes
        self.attention_channels = attention_channels

        self.feature_projectors = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_ch, attention_channels, 1, bias=False),
                nn.BatchNorm1d(attention_channels),
                nn.LeakyReLU(0.2)
            ) for in_ch in pyramid_channels
        ])

        self.attention_generator = nn.Sequential(
            nn.Conv1d(attention_channels * self.num_levels + num_classes, 
                      attention_channels, 1, bias=False),
            nn.BatchNorm1d(attention_channels),
            nn.LeakyReLU(0.2),
            nn.Conv1d(attention_channels, self.num_levels, 1)
        )

        self.correction_generator = nn.Sequential(
            nn.Conv1d(attention_channels, attention_channels, 1, bias=False),
            nn.BatchNorm1d(attention_channels),
            nn.LeakyReLU(0.2),
            nn.Conv1d(attention_channels, num_classes, 1)
        )

    def forward(self, feature_pyramid, coarse_logits):
        B, _, N = coarse_logits.shape

        projected_features = []
        for i in range(self.num_levels):
            proj_feat = self.feature_projectors[i](feature_pyramid[i])
            projected_features.append(proj_feat)
        
        all_aligned_features = torch.cat(projected_features, dim=1)

        attention_input = torch.cat([all_aligned_features, coarse_logits], dim=1)
        
        attention_scores = self.attention_generator(attention_input)
        
        attention_weights = F.softmax(attention_scores, dim=1)
        
        weighted_sum_features = torch.sum(
            torch.stack(projected_features, dim=1) * attention_weights.unsqueeze(2),
            dim=1
        )

        correction_vector = self.correction_generator(weighted_sum_features)

        refined_logits = coarse_logits + correction_vector
        
        return refined_logits

class Bifocal(nn.Module):
    def __init__(self, k=16, in_channels=12, output_channels=8):
        super(Bifocal, self).__init__()
        self.k = k

        self.ftm_c = STNkd(k=in_channels)
        self.ftm_n = STNkd(k=in_channels)

        self.embedding = nn.Sequential(
            nn.Conv1d(in_channels * 2, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(negative_slope=0.2)
        )

        self.dilated_block1 = DilatedEdgeGraphConvBlock(64, 64, 64, "local_global", 64, self.k)
        self.fusion_mlp1 = nn.Sequential(nn.Conv1d(128, 128, 1, bias=False), nn.BatchNorm1d(128), nn.LeakyReLU(0.2))

        self.dilated_block2 = DilatedEdgeGraphConvBlock(128, 128, 128, "local_global", 128, self.k)
        self.fusion_mlp2 = nn.Sequential(nn.Conv1d(256, 256, 1, bias=False), nn.BatchNorm1d(256), nn.LeakyReLU(0.2))

        self.dilated_block3 = DilatedEdgeGraphConvBlock(256, 256, 256, "local_global", 128, self.k)
        self.fusion_mlp3 = nn.Sequential(nn.Conv1d(512, 512, 1, bias=False), nn.BatchNorm1d(512), nn.LeakyReLU(0.2))

        self.coarse_segmentation_head = nn.Sequential(
            nn.Conv1d(512, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Conv1d(256, 128, 1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3), 
            nn.Conv1d(128, output_channels, 1),
        )

        pyramid_channels = [64, 128, 256, 512]
        self.refinement_head = HierarchicalAttentionRefinementHead(
            pyramid_channels=pyramid_channels,
            num_classes=output_channels,
            attention_channels=256
        )

        self.hidden=[[12],[12]]
        self.m2=12
        self.m3=12
        self.m4=12
        i2 = 32*2  # channel dim of input_2nd
        o2 = 64
        i3 = 64*2
        o3 = 128
        i4 = 128*2
        o4 = 256
        self.scorenet2 = ScoreNet(48, 12, hidden_unit=self.hidden[0])
        self.bn2 = nn.BatchNorm1d(64, momentum=0.1)
        tensor2 = nn.init.kaiming_normal_(torch.empty(self.m2, i2 * 2, o2), nonlinearity='relu') \
            .permute(1, 0, 2).contiguous().view(i2 * 2, self.m2 * o2)
        self.matrice2 = nn.Parameter(tensor2, requires_grad=True)

        self.scorenet3 = ScoreNet(72, 12, hidden_unit=self.hidden[0])
        self.bn3 = nn.BatchNorm1d(128, momentum=0.1)
        tensor3 = nn.init.kaiming_normal_(torch.empty(self.m3, i3 * 2, o3), nonlinearity='relu') \
            .permute(1, 0, 2).contiguous().view(i3 * 2, self.m3 * o3)
        self.matrice3 = nn.Parameter(tensor3, requires_grad=True)

        self.scorenet4 = ScoreNet(96, 12, hidden_unit=self.hidden[0])
        self.bn4 = nn.BatchNorm1d(256, momentum=0.1)

        tensor4 = nn.init.kaiming_normal_(torch.empty(self.m4, i4 * 2, o4), nonlinearity='relu') \
            .permute(1, 0, 2).contiguous().view(i4 * 2, self.m4 * o4)
        self.matrice4 = nn.Parameter(tensor4, requires_grad=True)


def forward(self, x):
        B, C, N = x.shape
        
        coor_raw = x[:, :12, :]
        nor_raw = x[:, 12:, :]
        pos_3d = coor_raw[:, 9:12, :].contiguous()

        trans_c = self.ftm_c(coor_raw)
        coor = torch.bmm(coor_raw.transpose(2, 1), trans_c).transpose(2, 1)
        trans_n = self.ftm_n(nor_raw)
        nor = torch.bmm(nor_raw.transpose(2, 1), trans_n).transpose(2, 1)
        
        fused_features = torch.cat([coor, nor], dim=1)
        features = self.embedding(fused_features)
        
        features_l1 = features
        dilated_feat1, idx_1 = self.dilated_block1(features.transpose(1, 2), pos_3d.transpose(1, 2))

        attn_feat1 = self.attention_project1(features)
        idx = knn(coor_raw, self.k)
        score_c1 = get_scorenet_input(attn_feat1, k=self.k, idx=idx_1)
        point_cloud_feat1, center_feat_1 = feat_trans_dgcnn(point_input=features, kernel=self.matrice2, m=self.m2)
        
        score2 = self.scorenet2(score_c1, calc_scores="softmax", bias=0)
        dgcnn_feat1 = assemble_dgcnn(score=score2, point_input=point_cloud_feat1, center_input=center_feat_1, knn_idx=idx_1, aggregate='sum')
        dgcnn_feat1 = F.relu(self.bn2(dgcnn_feat1))

        fused_feat1 = torch.cat([dilated_feat1.transpose(1, 2), dgcnn_feat1], dim=1)
        features = self.fusion_mlp1(fused_feat1) 

        features_l2 = features
        dilated_feat2, idx_2 = self.dilated_block2(features.transpose(1, 2), pos_3d.transpose(1, 2))
        
        attn_feat2 = self.attention_project2(features)
        
        score_c2 = get_scorenet_input(attn_feat2, k=self.k, idx=idx_2)
        
        point_cloud_feat2, center_feat_2 = feat_trans_dgcnn(point_input=features, kernel=self.matrice3, m=self.m3)
        
        score3 = self.scorenet3(score_c2, calc_scores="softmax", bias=0)
        dgcnn_feat2 = assemble_dgcnn(score=score3, point_input=point_cloud_feat2, center_input=center_feat_2, knn_idx=idx_2, aggregate='sum')
        dgcnn_feat2 = F.relu(self.bn3(dgcnn_feat2))

        fused_feat2 = torch.cat([dilated_feat2.transpose(1, 2), dgcnn_feat2], dim=1)
        features = self.fusion_mlp2(fused_feat2)
        
        features_l3 = features
        dilated_feat3, idx_3 = self.dilated_block3(features.transpose(1, 2), pos_3d.transpose(1, 2))

        attn_feat3 = self.attention_project3(features) 
        score_c3 = get_scorenet_input(attn_feat3, k=self.k, idx=idx_3)

        point_cloud_feat3, center_feat_3 = feat_trans_dgcnn(point_input=features, kernel=self.matrice4, m=self.m4)
        
        score4 = self.scorenet4(score_c3, calc_scores="softmax", bias=0)
        dgcnn_feat3 = assemble_dgcnn(score=score4, point_input=point_cloud_feat3, center_input=center_feat_3, knn_idx=idx_3, aggregate='sum')
        dgcnn_feat3 = F.relu(self.bn4(dgcnn_feat3))
        fused_feat3 = torch.cat([dilated_feat3.transpose(1, 2), dgcnn_feat3], dim=1)
        features = self.fusion_mlp3(fused_feat3)
        features_l4 = features

        feature_pyramid = [features_l1, features_l2, features_l3, features_l4]
        coarse_logits = self.coarse_segmentation_head(features_l4) 
        refined_logits = self.refinement_head(feature_pyramid, coarse_logits)

        score = F.log_softmax(refined_logits, dim=1)
        score = score.permute(0, 2, 1) 

        return score
if __name__ == "__main__":

    os.environ["CUDA_VISIBLE_DEVICES"] = '0'
    x = torch.rand(1, 24, 16000)
    x = x.cuda()
    model = Bifocal(in_channels=12, output_channels=15, k=16)
    model = model.cuda()
    y = model(x)
    print("Output shape:", y.shape) 