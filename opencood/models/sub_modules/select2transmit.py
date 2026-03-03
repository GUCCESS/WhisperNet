import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
import numpy as np


class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention proposed in "Attention Is All You Need"
    Compute the dot products of the query with all keys, divide each by sqrt(dim),
    and apply a softmax function to obtain the weights on the values
    Args: dim
        dim (int): dimension of attention
    Inputs: x
        - **x** (batch, seq_len, d_model): tensor containing the input sequence
    Returns: context, attn
        - **context**: tensor containing the context vector from attention mechanism.
        - **attn**: tensor containing the attention (alignment) from the encoder outputs.
    """

    def __init__(self, dim):
        super(ScaledDotProductAttention, self).__init__()
        self.sqrt_dim = np.sqrt(dim)
        self.query_linear = nn.Linear(dim, dim)
        self.key_linear = nn.Linear(dim, dim)
        self.value_linear = nn.Linear(dim, dim)

    def forward(self, x):
        # Generate query, key, and value from the input x
        query = self.query_linear(x)
        key = self.key_linear(x)
        value = self.value_linear(x)

        # Compute the attention scores
        score = torch.bmm(query, key.transpose(1, 2)) / self.sqrt_dim

        # Apply softmax to get attention weights
        attn = F.softmax(score, -1)

        # Compute the context vector
        context = torch.bmm(attn, value)

        return context




class AttentionWindow(nn.Module):
    """
    Final version of the Attention Module with a strict NCHW -> NCHW interface.

    Handles all preprocessing (batching, padding, mask generation) and
    postprocessing (slicing, unbatching) internally.
    """
    def __init__(
        self,
        dim=256,
        heads=4,
        spatial_window_size=4,
        max_agent_size=5,
        dropout=0.
    ):
        super().__init__()

        dim_head = dim // heads
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        
        if isinstance(spatial_window_size, int):
            self.spatial_window_size = (spatial_window_size, spatial_window_size)
        else:
            self.spatial_window_size = spatial_window_size
            
        self.max_agent_size = max_agent_size

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.attend = nn.Softmax(dim=-1)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim, bias=False),
            nn.Dropout(dropout)
        )

        max_win_d = self.max_agent_size
        max_win_h, max_win_w = self.spatial_window_size
        
        self.relative_position_bias_table = nn.Embedding(
            (2 * max_win_d - 1) * (2 * max_win_h - 1) * (2 * max_win_w - 1),
            self.heads
        )

    def _calculate_relative_position_index(self, N, H_win, W_win, device):
        coords_d = torch.arange(N, device=device)
        coords_h = torch.arange(H_win, device=device)
        coords_w = torch.arange(W_win, device=device)
        
        coords = torch.stack(torch.meshgrid([coords_d, coords_h, coords_w], indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()

        max_win_d, (max_win_h, max_win_w) = self.max_agent_size, self.spatial_window_size
        
        relative_coords[:, :, 0] += max_win_d - 1
        relative_coords[:, :, 1] += max_win_h - 1
        relative_coords[:, :, 2] += max_win_w - 1
        relative_coords[:, :, 0] *= (2 * max_win_h - 1) * (2 * max_win_w - 1)
        relative_coords[:, :, 1] *= (2 * max_win_w - 1)
        return relative_coords.sum(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: Input tensor of shape (N, C, H, W) with a variable N.
        """
        # 1. --- 预处理 (Preprocessing) ---
        assert x.dim() == 4, f"Input must be NCHW format, but got {x.dim()} dimensions."
        original_n, C, H, W = x.shape
        
        assert original_n <= self.max_agent_size, \
            f"Input agent size N={original_n} exceeds model's max_agent_size={self.max_agent_size}"

        # 1a. 添加 Batch 维度 (NCHW -> 1NCHW)
        x = x.unsqueeze(0) # Shape: (1, original_n, C, H, W)

        # 1b. 创建掩码 (Mask Generation)
        # 掩码表示有效数据的位置
        mask = torch.ones(1, original_n, dtype=torch.bool, device=x.device)

        # 1c. 填充 (Padding)
        num_padding = self.max_agent_size - original_n
        if num_padding > 0:
            # F.pad 的参数格式是 (pad_last_dim, pad_dim_-1, ...)
            # 我们要填充第1维 (N)，所以是第4个位置
            x = F.pad(x, (0, 0, 0, 0, 0, 0, 0, num_padding), 'constant', 0)
            
            # 填充 mask
            pad_mask = torch.zeros(1, num_padding, dtype=torch.bool, device=x.device)
            mask = torch.cat([mask, pad_mask], dim=1)
        
        # 预处理后, x 的形状为 (1, max_agent_size, C, H, W)
        # mask 的形状为 (1, max_agent_size)
        
        # 2. --- 核心注意力计算 (Core Attention Logic) ---
        B, N, C, H, W = x.shape # B=1, N=max_agent_size
        win_h, win_w = self.spatial_window_size
        x = rearrange(x, 'b n c h w -> b n h w c')
        x = rearrange(x, 'b n (h p1) (w p2) c -> (b h w) (n p1 p2) c', p1=win_h, p2=win_w)

        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        q = q * self.scale
        sim = torch.einsum('b h i d, b h j d -> b h i j', q, k)
        
        relative_position_index = self._calculate_relative_position_index(N, win_h, win_w, x.device)
        bias = self.relative_position_bias_table(relative_position_index)
        sim = sim + rearrange(bias, 'i j h -> h i j')

        # 应用我们之前生成的 mask
        mask = rearrange(mask, 'b n -> b n 1 1')
        window_mask = repeat(mask, 'b n 1 1 -> b (n p1 p2)', p1=win_h, p2=win_w)
        num_spatial_windows = (H // win_h) * (W // win_w)
        window_mask = repeat(window_mask, 'b s -> (b m) 1 s', m=num_spatial_windows)
        attn_mask = window_mask[:, :, :, None] * window_mask[:, :, None, :]
        sim = sim.masked_fill(attn_mask == 0, -torch.finfo(sim.dtype).max)

        attn = self.attend(sim)
        out = torch.einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        out = rearrange(out, '(b h w) (n p1 p2) c -> b n (h p1) (w p2) c',
                        b=B, h=(H // win_h), w=(W // win_w), p1=win_h, p2=win_w, n=N)
        out = rearrange(out, 'b n h w c -> b n c h w')
        
        # 计算后, out 的形状为 (1, max_agent_size, C, H, W)

        # 3. --- 后处理 (Postprocessing) ---
        # 3a. 切片 (Slicing) - 截取原始 agent 的数量
        out = out[:, :original_n, :, :, :] # Shape: (1, original_n, C, H, W)
        
        # 3b. 移除 Batch 维度 (1NCHW -> NCHW)
        out = out.squeeze(0) # Shape: (original_n, C, H, W)

        return out


class ChannelSelection(nn.Module):
    def __init__(self, feature_dims,  H=None, W=None):
        super(ChannelSelection, self).__init__()

        self.channelselect = CollaborativeFusionModule(C_orig=feature_dims, C_out=feature_dims, H=H, W=W, patch_size=1, 
                                                      score_fusion_weights=[0.6, 0.4], proportion=0.2)

        self.channelfuse = ChannelFusion(feature_dims)

        self.attention = ScaledDotProductAttention(feature_dims)
        # self.attentionwindow = AttentionWindow(dim=feature_dims, heads=4, spatial_window_size=2, max_agent_size=5, dropout=0.)


    def forward(self, features, confidence_maps=None):
        _ ,C, H, W = features[0].shape
        cav_num = len(features)
        
        fused = self.channelselect(features, confidence_maps)

        fused = self.channelfuse(fused)
        # out =fused
        cav_num = fused.shape[0]

        # scaledatt
        fused_reshaped = fused.view(cav_num, C, H * W).permute(2, 0, 1)
        out = self.attention(fused_reshaped)
        out = out.permute(1, 2, 0).reshape(cav_num, C, H, W)

        return out

def regroup(x, record_len):
    cum_sum_len = torch.cumsum(record_len, dim=0)
    split_x = torch.tensor_split(x, cum_sum_len[:-1].cpu())
    return split_x

class Select_AttFusion(nn.Module):
    def __init__(self, feature_dims,  H=None, W=None, chunk_size=None):
        super(Select_AttFusion, self).__init__()

        self.att = ScaledDotProductAttention(feature_dims)

        # mamba
        # self.att = VMAMBA2Block(feature_dims,input_resolution=[H,W],ssd_chunk_size=chunk_size)

        #linear
        #self.att = LinearAttention(feature_dims)

        self.channel_selection = ChannelSelection(feature_dims=feature_dims,  H=H, W=W)

    def forward(self, xx, record_len, confidence_maps=None):
        """
        Fusion forwarding.

        Parameters
        ----------
        xx : torch.Tensor
            input data, shape: (sum(n_cav), C, H, W)

        record_len : list
            shape: (B)

        normalized_affine_matrix : torch.Tensor
            The normalized affine transformation matrix from each cav to ego,
            shape: (B, L, L, 2, 3)

        Returns
        -------
        Fused feature : torch.Tensor
            shape: (B, C, H, W)
        """
        _, C, H, W = xx.shape

        split_x = regroup(xx, record_len)
        out = []
        # iterate each batch
        for xx in split_x:
            i = 0  # ego
            x = xx
            cav_num = x.shape[0]
            # print('x',x.shape)
            tensor_list = list(x.split(1, dim=0))
            x = self.channel_selection(tensor_list, confidence_maps)

            # 更新 cav_num，因为 channel_selection 可能丢弃了车辆 (drop neighbor vehicles)
            cav_num = x.shape[0]

            # att
            # print('x', x.shape)
            x = x.view(cav_num, C, -1).permute(2, 0, 1)  # (H*W, cav_num, C), perform self attention on each pixel.
            h = self.att(x)
            h = h.permute(1, 2, 0).view(cav_num, C, H, W)  # C, W, H before

            # # mamba
            # x = x.view(1, C, -1).permute(0,2,1)
            # #print('x before att',x.shape)
            # h = self.att(x, H, W)
            # h = h.permute(0, 2, 1).view(1, C, H, W)
            # #print('x after att',x.shape)


            out.append(h[0, ...])

        out = torch.stack(out)
        return out



import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import time
from typing import List, Dict, Any


class CollaborativeFusionModule(nn.Module):

    def __init__(self, C_orig: int, C_out: int, H: int, W: int, patch_size: int, score_fusion_weights: List[float] = [0.5, 0.5], proportion=0.5):

        super().__init__()
        
        self.proportion=proportion

        self.C_orig = C_orig
        self.C_out = C_out
        self.H = H
        self.W = W
        self.P = patch_size
        
        print('H W',H,W, patch_size)
        if H % patch_size != 0 or W % patch_size != 0:
            raise ValueError("特征图尺寸H和W必须能被 patch_size 整除")
        
        self.num_patches_h = H // patch_size
        self.num_patches_w = W // patch_size
        self.num_patches = self.num_patches_h * self.num_patches_w
        
        # 水平梯度核
        gx_kernel = torch.tensor([[-1., 0., 1.]], dtype=torch.float32).view(1, 1, 1, 3)
        # 垂直梯度核
        gy_kernel = torch.tensor([[-1.], [0.], [1.]], dtype=torch.float32).view(1, 1, 3, 1)
        
        # 注册为buffer，它们是模型状态的一部分但不是可训练参数
        self.register_buffer('gx_kernel', gx_kernel)
        self.register_buffer('gy_kernel', gy_kernel)
        
        # 3. 保存分数融合权重
        self.w_grad, self.w_act = score_fusion_weights

        # 你可以根据需要自行设计或训练这个核
        smooth_kernel_size = 3
        smooth_kernel = torch.ones(1, 1, smooth_kernel_size, smooth_kernel_size) / (smooth_kernel_size ** 2)
        self.smooth_kernel = nn.Parameter(smooth_kernel, requires_grad=False)

    def _compute_local_artifacts(self, feature_map: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        步骤一：本地计算。
        """
        with torch.no_grad():

            fm_reshaped = feature_map.unsqueeze(1)

            s2_scores = torch.abs(feature_map)
            # s2_scores = F.conv2d(fm_reshaped, self.smooth_kernel, padding='same').squeeze(1)

            # grad_x = F.conv2d(fm_reshaped, self.gx_kernel, padding='same')
            # grad_y = F.conv2d(fm_reshaped, self.gy_kernel, padding='same')

            # s1_scores = (torch.abs(grad_x) + torch.abs(grad_y)).squeeze(1)
            # s1_scores = torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + 1e-6).squeeze(1)

            # avg
            # # 在 dim=1 (通道维度) 上取平均值，得到 (1, 1, H, W)
            # mean_across_channels = torch.mean(fm_reshaped, dim=1, keepdim=True)
            # # 将 (1, 1, H, W) 广播到 (1, C, H, W)，然后移除批次维度得到 (C, H, W)
            # C = fm_reshaped.shape[1]
            # s1_scores = mean_across_channels.expand(-1, C, -1, -1).squeeze(1)


            s3_scores =  self.w_act * s2_scores  #+ self.w_grad * s1_scores
            # # print(s3_scores.shape)



            
            s3_patched = rearrange(s3_scores, 'c (nh p1) (nw p2) -> (nh nw) c p1 p2', p1=self.P, p2=self.P)
            
            # 元数据计算保持不变
            # # 1.
            k_for_metadata =  max(1, self.C_orig // 8 ) #1 #
            topk_scores_for_metadata, _ = torch.topk(s3_patched, k=k_for_metadata, dim=1)
            metadata_vector = torch.mean(topk_scores_for_metadata, dim=[1, 2, 3])
            # 2. 最大值
            # patch_scores_per_pixel, _ = torch.max(s3_patched, dim=1)
            # metadata_vector = torch.mean(patch_scores_per_pixel, dim=[1, 2])
            # 3. 平均
            # patch_scores_per_pixel = torch.mean(s3_patched, dim=1)
            # metadata_vector = torch.mean(patch_scores_per_pixel, dim=[1, 2])

            # 新增：计算并返回每个Patch内部的通道平均分，用于后续动态排序
            avg_channel_scores_per_patch = torch.mean(s3_patched, dim=[2, 3]) # [num_patches, C_orig]

        return {
            'metadata_vector': metadata_vector, # 特征图的元分数
            'original_feature_map': feature_map, # 返回原始的、未排序的特征图
            'avg_channel_scores_per_patch': avg_channel_scores_per_patch, # 返回用于排序的分数
        }

    # # 仅通道
    def _run_decision_logic(self, all_metadata: List[torch.Tensor], confidence_maps: torch.Tensor) -> torch.Tensor:
        stacked_metadata = torch.stack(all_metadata, dim=0)
        device = stacked_metadata.device
        C_orig_tensor = torch.tensor(self.C_orig, device=device)

        budget_proportions = torch.softmax(stacked_metadata, dim=0)
        contributions_float = budget_proportions * self.C_out
        
        excess_allocations = F.relu(contributions_float - C_orig_tensor)
        capped_contributions = torch.min(contributions_float, C_orig_tensor)
        total_excess_per_patch = torch.sum(excess_allocations, dim=0)
        
        recipient_mask = (contributions_float < C_orig_tensor).float()
        recipient_scores = stacked_metadata * recipient_mask
        sum_recipient_scores = torch.sum(recipient_scores, dim=0, keepdim=True)
        recipient_proportions = recipient_scores / (sum_recipient_scores + 1e-8)
        
        bonus_allocations = recipient_proportions * total_excess_per_patch.unsqueeze(0)
        
        final_float_contributions = capped_contributions + bonus_allocations
        
        initial_contributions = torch.floor(final_float_contributions)
        remaining_budget = self.C_out - initial_contributions.sum(dim=0)
        remainders = final_float_contributions - initial_contributions
        ranks = torch.argsort(torch.argsort(remainders, dim=0, descending=True), dim=0)
        correction_matrix = (ranks < remaining_budget).int()
        final_contribution_map = initial_contributions + correction_matrix
        
        return final_contribution_map.int()

    # 通道&空间
    # def _run_decision_logic(self, all_metadata: List[torch.Tensor], confidence_maps: torch.Tensor) -> torch.Tensor:
    #     """
    #     Args:
    #         all_metadata (List[torch.Tensor]): List of vehicle metadata.
    #         scene_total_budget (float): [New] Total expected valid channels to retain for the entire scene.
    #                                     Calculated dynamically in forward pass.
    #     """
    #     scene_total_budget = self.C_out * self.num_patches

    #     stacked_metadata = torch.stack(all_metadata, dim=0)
    #     device = stacked_metadata.device
    #     C_orig_tensor = torch.tensor(self.C_orig, device=device)

    #     # Dynamic spatial budget allocation
    #     # 1. Process external confidence maps to get global importance score for each Patch
    #     #    confidence_maps: [N, 2, H, W]
    #     #    Class 1: background, Class 0: foreground
    #     foreground_confidence = confidence_maps[:, 0, :, :] # -> [N, H, W]
        
    #     # Reshape confidence map into patches and calculate avg confidence per patch
    #     # 'n (nh p1) (nw p2)' -> 'n (nh nw) (p1 p2)'
    #     # [N, H, W] -> [N, num_patches, patch_area]
    #     confidence_patched = rearrange(foreground_confidence, 'n (nh p1) (nw p2) -> n (nh nw) (p1 p2)', 
    #                                    p1=self.P, p2=self.P)
        
    #     # per_vehicle_patch_importance: [N, num_patches]
    #     # - Importance of each Patch for each vehicle (based on classification results)
    #     per_vehicle_patch_importance = torch.mean(confidence_patched, dim=2)

    #     # patch_global_importance: [num_patches]
    #     # - Fusion (sum) of all vehicles' judgments to get final global Patch importance
    #     patch_global_importance = torch.sum(per_vehicle_patch_importance, dim=0)

    #     # 2. [Core Fix] Use incoming scene_total_budget directly as total budget to distribute.
    #     #    No longer incorrectly multiply by self.num_patches.
    #     total_budget_to_distribute = scene_total_budget

    #     # 3. Convert Patch importance to budget allocation ratio
    #     # Core Modification: New budget ratio calculation method
        
    #     # softmax
    #     patch_budget_proportions = torch.softmax(patch_global_importance, dim=0)
        
    #     # Mix with alpha
    #     # self.distribution_alpha = 1
    #     # #    Each Patch gets identical proportion
    #     # uniform_proportions = torch.ones_like(patch_global_importance) / self.num_patches
    #     # 
    #     # total_importance = torch.sum(patch_global_importance)
    #     # #    Fallback to uniform distribution if total importance is 0
    #     # if total_importance > 1e-8:
    #     #     linear_norm_proportions = patch_global_importance / total_importance
    #     # else:
    #     #     linear_norm_proportions = uniform_proportions

    #     # #    alpha*uniform + (1-alpha)*linear
    #     # patch_budget_proportions = self.distribution_alpha * uniform_proportions + \
    #     #                            (1 - self.distribution_alpha) * linear_norm_proportions

    #     # 4. Calculate float budget for each Patch
    #     dynamic_c_out_float = patch_budget_proportions * total_budget_to_distribute

    #     # 5. Precisely convert float budget to integer vector (ensure sum remains unchanged)
    #     initial_patch_budgets = torch.floor(dynamic_c_out_float)
    #     # .item() handles 0-dim tensor
    #     remaining_total_budget = total_budget_to_distribute - torch.sum(initial_patch_budgets)
    #     patch_remainders = dynamic_c_out_float - initial_patch_budgets
    #     ranks_patch = torch.argsort(torch.argsort(patch_remainders, descending=True))
    #     patch_correction = (ranks_patch < remaining_total_budget.item()).int()
    #     dynamic_c_out_int_vector = (initial_patch_budgets + patch_correction).int()
        
    #     # Stage 2.2: Vehicle contribution quota allocation
    #     # (Logic unchanged as it's based on corrected dynamic_c_out_int_vector)
        
    #     vehicle_proportions = torch.softmax(stacked_metadata, dim=0)
    #     contributions_float = vehicle_proportions * dynamic_c_out_int_vector.unsqueeze(0)

    #     excess_allocations = F.relu(contributions_float - C_orig_tensor)
    #     capped_contributions = torch.min(contributions_float, C_orig_tensor)
    #     total_excess_per_patch = torch.sum(excess_allocations, dim=0)
        
    #     recipient_mask = (contributions_float < C_orig_tensor).float()
    #     recipient_scores = stacked_metadata * recipient_mask
    #     sum_recipient_scores = torch.sum(recipient_scores, dim=0, keepdim=True)
    #     recipient_proportions = recipient_scores / (sum_recipient_scores + 1e-8)
        
    #     bonus_allocations = recipient_proportions * total_excess_per_patch.unsqueeze(0)
    #     final_float_contributions = capped_contributions + bonus_allocations
        
    #     initial_contributions = torch.floor(final_float_contributions)
    #     remaining_budget = dynamic_c_out_int_vector - initial_contributions.sum(dim=0)
    #     remainders = final_float_contributions - initial_contributions
        
    #     ranks_vehicle = torch.argsort(torch.argsort(remainders, dim=0, descending=True), dim=0)
    #     correction_matrix = (ranks_vehicle < remaining_budget).int()
    #     final_contribution_map = initial_contributions + correction_matrix
        
    #     return final_contribution_map.int()


    def _prepare_payload(self, artifacts: Dict[str, torch.Tensor], contribution_vector: torch.Tensor) -> torch.Tensor:
        """
        dynamic mask
        """
        original_feature_map = artifacts['original_feature_map']
        avg_channel_scores = artifacts['avg_channel_scores_per_patch'] # [num_patches, C_orig]
        f_patched = rearrange(original_feature_map, 'c (nh p1) (nw p2) -> (nh nw) c p1 p2', 
                              p1=self.P, p2=self.P) # [num_patches, C_orig, P, P]
        
        # 得到每个Patch内部，通道按重要性从高到低的索引
        sorted_indices = torch.argsort(avg_channel_scores, dim=1, descending=True) # [num_patches, C_orig]
        ranks = torch.argsort(sorted_indices, dim=1) # [num_patches, C_orig]
        
        channel_mask = ranks < contribution_vector.unsqueeze(1) # [num_patches, C_orig]
        mask_expanded = rearrange(channel_mask, 'np c -> np c 1 1')
        sparse_patches = f_patched * mask_expanded
        
        sparse_feature_map = rearrange(sparse_patches, '(nh nw) c p1 p2 -> c (nh p1) (nw p2)', 
                                       nh=self.num_patches_h, nw=self.num_patches_w)
        return sparse_feature_map
    
    def _reconstruct_from_payloads(self, all_payloads: List[Dict[str, torch.Tensor]], contribution_map: torch.Tensor) -> torch.Tensor:
            num_vehicles = len(all_payloads)
            
            final_map_patches = torch.zeros(self.num_patches, self.C_out, self.P, self.P, device=self.gx_kernel.device)

            for patch_idx in range(self.num_patches):
                
                current_channel_idx = 0
                
                for vehicle_idx in range(num_vehicles):
                    k = contribution_map[vehicle_idx, patch_idx].item()
                    
                    if k > 0:
                        vehicle_patch_data = all_payloads[vehicle_idx]['masked_values'][patch_idx]
                        
                        non_empty_channels = vehicle_patch_data[:k, :, :]
                        
                        start = current_channel_idx
                        end = current_channel_idx + k
                        final_map_patches[patch_idx, start:end, :, :] = non_empty_channels
                        
                        current_channel_idx = end

            final_map = rearrange(final_map_patches, '(nh nw) c p1 p2 -> 1 c (nh p1) (nw p2)', 
                                nh=self.num_patches_h, nw=self.num_patches_w)
            return final_map

    def forward(self, feature_list: List[torch.Tensor], confidence_maps=None) -> torch.Tensor:
 
        if self.training:
            self.proportion=random.uniform(0, 0.6)
            if random.random() < 0.2:
                self.proportion = random.random() * random.random()

        num_vehicles = len(feature_list)

        self.C_out = num_vehicles* self.C_orig * self.proportion # 每辆车每个patch的总和 对应的通道贡献个数
        

        # --- 阶段一: 所有车辆并行进行本地计算 ---
        all_local_artifacts = [self._compute_local_artifacts(f.squeeze(0)) for f in feature_list]
        
        # --- 阶段二: 收集元数据并进行中央决策 ---
        all_metadata_vectors = [artifacts['metadata_vector'] for artifacts in all_local_artifacts]

        contribution_map = self._run_decision_logic(all_metadata_vectors, confidence_maps) # [N, num_patches]
        # contribution_map = self._run_decision_logic(all_metadata_vectors) # [N, num_patches]

        # --- 阶段三: 各车根据决策生成自己的稀疏特征图 ---
        sparse_feature_maps = []

        # 车辆丢弃概率 (drop_prob)
        drop_prob = 0.0
        for i in range(num_vehicles):
            artifacts = all_local_artifacts[i]

            # corrected index from 10 to 0 for ego
            is_ego = (i == 0)

            # 丢弃逻辑 Check if we should drop this vehicle
            # 只有邻居车会被丢弃
            if not is_ego and random.random() < drop_prob:
                continue

            if is_ego:
                full_map = artifacts['original_feature_map']
                sparse_feature_maps.append(full_map)
            else:
                contribution_vector = contribution_map[i, :]
                sparse_map = self._prepare_payload(artifacts, contribution_vector)
                sparse_feature_maps.append(sparse_map)
        
        # --- 阶段四: 将所有稀疏特征图堆叠成最终输出 ---
        # 输出: [N, C_orig, H, W]
        return torch.stack(sparse_feature_maps, dim=0)



class SEBlock(nn.Module):
    """标准的Squeeze-and-Excitation模块。"""
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 此函数现在只返回权重，不与x相乘
        return self.fc(self.avg_pool(x))


class MultiScaleExpert(nn.Module):

    def __init__(self, in_channels, out_channels):

        super(MultiScaleExpert, self).__init__()

        self.branch3x3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.branch5x5 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.branch7x7 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.fusion_conv = nn.Sequential(
            nn.Conv2d(out_channels * 3, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        out3x3 = self.branch3x3(x)
        out5x5 = self.branch5x5(x)
        out7x7 = self.branch7x7(x)
        
        combined_features = torch.cat([out3x3, out5x5, out7x7], dim=1)
        final_output = self.fusion_conv(combined_features)

        return final_output+x



class ChannelFusion(nn.Module):

    def __init__(self, channels, groups=4, reduction=8):
        super(ChannelFusion, self).__init__()
        
        if channels % groups != 0:
            raise ValueError("通道数 'channels' 必须能被 'groups' 整除。")
            
        self.channels = channels
        self.groups = groups
        self.group_channels = channels // groups
        
        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels * groups, kernel_size=1)
        )
        self.experts = nn.ModuleList([
            MultiScaleExpert(self.group_channels, self.group_channels)
            for _ in range(self.groups)
        ])
        
        self.se_block = SEBlock(channels)  

    def forward(self, x, temperature=1.0, is_training=True):
        # Input x: (N, C, H, W)
        cav_nums = x.shape[0]
        
        # Path B: Generate global channel adjustment weights
        se_weights = self.se_block(x)
        # Output se_weights: (N, C, 1, 1)
        chunks_permuted = torch.chunk(x, self.groups, dim=1)
        
        # Expert processing
        processed_chunks = []
        for i in range(self.groups):
            processed_chunk = self.experts[i](chunks_permuted[i])
            processed_chunks.append(processed_chunk)
        # Output processed_chunks: List of G tensors, each (N, C/G, H, W)
        
        # Concatenate processed chunks
        x_processed_permuted = torch.cat(processed_chunks, dim=1)
        # Output x_processed_permuted: (N, C, H, W)

        x_processed_restored = x_processed_permuted
        
        # Final fusion: Multiply with global channel weights
        final_output = x_processed_restored * se_weights
        # Final output: (N, C, H, W)

        return final_output


