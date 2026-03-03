from opencood.models.sub_modules.select2transmit import Select_AttFusion
import torch.nn as nn
import os
from opencood.models.sub_modules.base_bev_backbone_resnet import ResNetBEVBackbone
from opencood.models.sub_modules.downsample_conv import DownsampleConv
from opencood.models.sub_modules.naive_compress import NaiveCompressor
from opencood.models.sub_modules.pillar_vfe import PillarVFE
from opencood.models.sub_modules.point_pillar_scatter import PointPillarScatter
from opencood.models.sub_modules.competitive_fusion import Com_AttFusion, AttFusion_late
import torch
import numpy as np
import spconv.pytorch as spconv
import torch.nn.functional as F
from opencood.models.fuse_modules.self_attn import AttFusion
import matplotlib.pyplot as plt
import time

def regroup(x, record_len):
    cum_sum_len = torch.cumsum(record_len, dim=0)
    split_x = torch.tensor_split(x, cum_sum_len[:-1].cpu())
    return split_x



class PointPillarWhisper(nn.Module):
    def __init__(self, args):
        super(PointPillarWhisper, self).__init__()

        self.is_train = args['is_train']
        self.max_cav = args['max_cav']
        self.voxel_size = args['voxel_size']
        # Pillar VFE
        self.pillar_vfe = PillarVFE(args['pillar_vfe'],
                                    num_point_features=4,
                                    voxel_size=args['voxel_size'],
                                    point_cloud_range=args['lidar_range'])
        self.scatter = PointPillarScatter(args['point_pillar_scatter'])
        # self.backbone = BaseBEVBackbone(args['base_bev_backbone'], 64)
        self.backbone = ResNetBEVBackbone(args['base_bev_backbone'], 64)

        # Used to down-sample the feature map for efficient computation
        if 'shrink_header' in args:
            self.shrink_flag = True
            self.shrink_conv = DownsampleConv(args['shrink_header'])
        else:
            self.shrink_flag = False

        if args['compression']:
            self.compression = True
            self.naive_compressor = NaiveCompressor(256, args['compression'])
        else:
            self.compression = False

        self.multi_scale = args['fusion']['multi_scale']
        h = [96, 48, 24]
        w = [352, 176, 88]
        c_s = [200, 100, 50]
        if self.multi_scale:
            layer_nums = args['base_bev_backbone']['layer_nums']
            num_filters = args['base_bev_backbone']['num_filters']
            self.num_levels = len(layer_nums)
            self.fuse_modules = nn.ModuleList()

            for idx in range(self.num_levels):
                fuse_network = Select_AttFusion(num_filters[idx] ,h[idx],w[idx],c_s[idx])
                self.fuse_modules.append(fuse_network)

        else:
            self.fuse_modules = Select_AttFusion(args['fusion']['in_channels'])

        self.cls_head = nn.Conv2d(args['head_dim'], args['anchor_number'], kernel_size=1)
        self.reg_head = nn.Conv2d(args['head_dim'], 7 * args['anchor_number'], kernel_size=1)

        # self.backbone_fix()

    def backbone_fix(self):
        """
        Fix the parameters of all modules except uncertain_head1 and uncertain_head2.
        """

        # 冻结参数的辅助函数
        def freeze_module(module):
            for p in module.parameters():
                p.requires_grad = False

        # 冻结所有模块
        freeze_module(self.pillar_vfe)
        freeze_module(self.scatter)
        freeze_module(self.backbone)
        freeze_module(self.shrink_conv)
        if self.compression:
            freeze_module(self.naive_compressor)

        if self.multi_scale:
            for fuse_network in self.fuse_modules:
                # 首先冻结整个 Select_AttFusion 模块
                freeze_module(fuse_network)

                for p in fuse_network.channel_selection.attentionwindow.parameters():
                    p.requires_grad = True

        freeze_module(self.cls_head)
        freeze_module(self.reg_head)


    def regroup(self, x, record_len):
        cum_sum_len = torch.cumsum(record_len, dim=0)
        split_x = torch.tensor_split(x, cum_sum_len[:-1].cpu())
        return split_x

    def forward(self, data_dict):

        voxel_features = data_dict['processed_lidar']['voxel_features']
        voxel_coords = data_dict['processed_lidar']['voxel_coords']
        voxel_num_points = data_dict['processed_lidar']['voxel_num_points']
        record_len = data_dict['record_len']
        pairwise_t_matrix = data_dict['pairwise_t_matrix']

        batch_dict = {'voxel_features': voxel_features,
                      'voxel_coords': voxel_coords,
                      'voxel_num_points': voxel_num_points,
                      'record_len': record_len}
        
        # n, 4 -> n, c
        batch_dict = self.pillar_vfe(batch_dict)
        # n, c -> N, C, H, W
        batch_dict = self.scatter(batch_dict)

        spatial_features = batch_dict['spatial_features']


        # print(data_dict['T_correction_gt'])
        
        spatial_features = batch_dict['spatial_features']

        if self.compression:
            spatial_features = self.naive_compressor(spatial_features)

        # multiscale fusion
        feature_list = self.backbone.get_multiscale_feature(spatial_features)

        fused_feature_list = []
        for i, fuse_module in enumerate(self.fuse_modules):
            # print(feature_list[i].shape)
            fused_feature_list.append(fuse_module(feature_list[i], record_len))

        fused_feature = self.backbone.decode_multiscale_feature(fused_feature_list)

        if self.shrink_flag:
            fused_feature = self.shrink_conv(fused_feature)


        psm = self.cls_head(fused_feature) # B 2 H W
        rm = self.reg_head(fused_feature)
        
        # output_dict = {'psm': psm_singe, 'rm': rm_singe, }
        output_dict = {'psm': psm, 'rm': rm
                        }

        return output_dict



# # Single 
# class PointPillarSelect2trans(nn.Module):
#     def __init__(self, args):
#         super(PointPillarSelect2trans, self).__init__()

#         self.is_train = args['is_train']
#         self.max_cav = args['max_cav']
#         # Pillar VFE
#         self.pillar_vfe = PillarVFE(args['pillar_vfe'],
#                                     num_point_features=4,
#                                     voxel_size=args['voxel_size'],
#                                     point_cloud_range=args['lidar_range'])
#         self.scatter = PointPillarScatter(args['point_pillar_scatter'])
#         # self.backbone = BaseBEVBackbone(args['base_bev_backbone'], 64)
#         self.backbone = ResNetBEVBackbone(args['base_bev_backbone'], 64)

#         # Used to down-sample the feature map for efficient computation
#         if 'shrink_header' in args:
#             self.shrink_flag = True
#             self.shrink_conv = DownsampleConv(args['shrink_header'])
#         else:
#             self.shrink_flag = False

#         if args['compression']:
#             self.compression = True
#             self.naive_compressor = NaiveCompressor(256, args['compression'])
#         else:
#             self.compression = False

#         self.multi_scale = args['fusion']['multi_scale']
#         h = [96, 48, 24]
#         w = [352, 176, 88]
#         c_s = [200, 100, 50]

#         if self.multi_scale:
#             layer_nums = args['base_bev_backbone']['layer_nums']
#             num_filters = args['base_bev_backbone']['num_filters']
#             self.num_levels = len(layer_nums)
#             self.fuse_modules = nn.ModuleList()

#             for idx in range(self.num_levels):
#                 fuse_network = AttFusion_late(num_filters[idx])
#                 self.fuse_modules.append(fuse_network)

#         else:
#             self.fuse_modules = Select_AttFusion(args['fusion']['in_channels'])
        
#         self.select = Select_AttFusion(256, 96, 352, 200)


#         self.cls_head = nn.Conv2d(args['head_dim'], args['anchor_number'], kernel_size=1)
#         self.reg_head = nn.Conv2d(args['head_dim'], 7 * args['anchor_number'], kernel_size=1)

#         # self.backbone_fix()

#     def backbone_fix(self):
#         """
#         Fix the parameters of all modules except self.select.channel_selection.channelfuse.
#         """

#         # 冻结参数的辅助函数
#         def freeze_module(module):
#             for p in module.parameters():
#                 p.requires_grad = False
        
#         # 冻结所有模块
#         freeze_module(self.pillar_vfe)
#         freeze_module(self.scatter)
#         freeze_module(self.backbone)
#         if self.shrink_flag:
#             freeze_module(self.shrink_conv)
#         if self.compression:
#             freeze_module(self.naive_compressor)
        
#         # 冻结 multi_scale 模式下的所有 fuse_modules
#         if self.multi_scale:
#             for fuse_module in self.fuse_modules:
#                 freeze_module(fuse_module)
#         else:
#             # 冻结非 multi_scale 模式下的 fuse_modules，
#             # 这里self.fuse_modules是Select_AttFusion，
#             # 但用户指定只冻结self.select，所以这里保持self.fuse_modules和self.select分开处理
#             freeze_module(self.fuse_modules)

#         # 冻结 cls_head 和 reg_head
#         freeze_module(self.cls_head)
#         freeze_module(self.reg_head)

#         # -----------------------------------------------------------------
#         # >>> 关键修改部分：冻结 self.select 中的大部分参数，但排除 channel_selection.channelfuse
#         # -----------------------------------------------------------------
        
#         # 冻结 self.select 模块中的所有参数
#         freeze_module(self.select)

#         # 遍历 self.select.channel_selection.channelfuse 模块的参数，重新启用梯度
#         for p in self.select.channel_selection.channelfuse.parameters():
#             p.requires_grad = True

#     def regroup(self, x, record_len):
#         cum_sum_len = torch.cumsum(record_len, dim=0)
#         split_x = torch.tensor_split(x, cum_sum_len[:-1].cpu())
#         return split_x

#     def forward(self, data_dict):

#         voxel_features = data_dict['processed_lidar']['voxel_features']
#         voxel_coords = data_dict['processed_lidar']['voxel_coords']
#         voxel_num_points = data_dict['processed_lidar']['voxel_num_points']
#         record_len = data_dict['record_len']
#         pairwise_t_matrix = data_dict['pairwise_t_matrix']

#         batch_dict = {'voxel_features': voxel_features,
#                       'voxel_coords': voxel_coords,
#                       'voxel_num_points': voxel_num_points,
#                       'record_len': record_len}
#         # n, 4 -> n, c
#         batch_dict = self.pillar_vfe(batch_dict)
#         # n, c -> N, C, H, W
#         batch_dict = self.scatter(batch_dict)

#         spatial_features = batch_dict['spatial_features']

#         if self.compression:
#             spatial_features = self.naive_compressor(spatial_features)

#         # multiscale fusion
#         feature_list = self.backbone.get_multiscale_feature(spatial_features)

#         fused_feature_list = []
#         for i, fuse_module in enumerate(self.fuse_modules):
#             # print(feature_list[i].shape)
#             fused_feature_list.append(feature_list[i])

#         fused_feature = self.backbone.decode_multiscale_feature(fused_feature_list)

#         if self.shrink_flag:
#             fused_feature = self.shrink_conv(fused_feature)


#         confidence_maps = self.cls_head(fused_feature) # N 2 H W
#         fused_feature = self.select(fused_feature, record_len, confidence_maps)


#         psm = self.cls_head(fused_feature) # B 2 H W
#         rm = self.reg_head(fused_feature)
  

#         # # # ==================================================================
#         # # #                 ↓↓↓ 新的热力图可视化代码 ↓↓↓
#         # # # ==================================================================
        
#         # # 仅在非训练模式下执行，避免拖慢训练速度
        
#         # # --- 1. 可视化 psm 的前景热力图 ---
#         # # 将 logits 转换为概率
#         # psm_probs = torch.softmax(psm, dim=1)
#         # # 提取前景通道 (索引1), 并保持维度为 (B, 1, H, W)
#         # psm_foreground = psm_probs.detach().cpu().numpy()[:, 1:2, :, :]
#         # # 构建独一无二的文件路径
#         # psm_filepath = os.path.join(self.heatmap_output_dir, f"{self.plot_counter}_psm.png")
#         # # 保存热力图
#         # print(f"正在保存 psm 前景热力图至: {psm_filepath}")
#         # show_heatmaps(psm_foreground, path=psm_filepath, cmap='viridis')

#         # # --- 2. 可视化 psm_singe 的前景热力图 ---
#         # # 将 logits 转换为概率
#         # psm_singe_probs = torch.softmax(psm_singe, dim=1)
#         # # 提取前景通道
#         # psm_singe_foreground = psm_singe_probs.detach().cpu().numpy()[:, 1:2, :, :]
#         # # 构建独一无二的文件路径
#         # psm_singe_filepath = os.path.join(self.heatmap_output_dir, f"{self.plot_counter}_psm_singe.png")
#         # # 保存热力图
#         # print(f"正在保存 psm_singe 前景热力图至: {psm_singe_filepath}")
#         # show_heatmaps(psm_singe_foreground, path=psm_singe_filepath, cmap='viridis')

#         # # --- 3. 递增计数器，为下次调用准备 ---
#         # self.plot_counter += 1

#         # # # ==================================================================
#         # # #                 ↑↑↑ 可视化代码结束 ↑↑↑
#         # # # ==================================================================
        

#         # output_dict = {'psm': psm_singe, 'rm': rm_singe, }
#         output_dict = {'psm': psm, 'rm': rm
#                         }


#         return output_dict
