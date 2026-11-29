# ------------------------------------------------------------------------------
# Copyright (c) Microsoft
# Licensed under the MIT License.
# Modified from Keypoint Transformer, HFL-Net, DenseMutualAttention, and AlignSDF
# ------------------------------------------------------------------------------


import random
import torch
import torch._utils
from transformers import BertTokenizer
import torch.nn as nn
import torch.nn.functional as F
from common.nets.layer import MLP
from common.nets.loss import JointHeatmapLoss, JointvoteLoss, ManoLoss, SepSDFLoss
from common.nets.mano_head import ManoHead
from common.nets.backbone import BackboneNet, DecoderNet
from common.nets.sdf_net import SDFDecoder
from common.nets.transformer import (
    Transformer,
    VoteTransformer,
    TextImageFusion,
    block_mask_pointcloud,
    find_obj_anchors,
)
from common.utils.misc import get_mano_tgt_mask, get_mano_memory_mask
from main.config import cfg
from common.utils.sdf_utils import get_nerf_embedder
from data.dataset_util import mask_tokens
from manopth.manopth.manolayer import ManoLayer
from common.nets.pointnet import PointNetfeat
from common.nets.layer import make_conv_layers


class Model(nn.Module):

    def __init__(
        self,
        backbone_net,
        hand_point_mlp,
        obj_point_mlp,
        decoder_net,
        hand_sdf_decoder,
        obj_sdf_decoder,
        hand_transformer,
        obj_transformer,
        mano_layer,
        pretrained_text=False,
    ):
        super(Model, self).__init__()
        self.backbone_net = backbone_net
        self.hand_point_mlp = hand_point_mlp
        self.obj_point_mlp = obj_point_mlp
        self.decoder_net = decoder_net
        self.hand_sdf_decoder = hand_sdf_decoder
        self.obj_sdf_decoder = obj_sdf_decoder
        self.hand_transformer = hand_transformer
        self.obj_transformer = obj_transformer
        self.hand_sigmoid_beta = nn.Parameter(0.1 * torch.ones(1))
        self.obj_sigmoid_beta = nn.Parameter(0.1 * torch.ones(1))
        self.tokenizer = BertTokenizer.from_pretrained(
            cfg.bert_model_dir, local_files_only=True
        )
        output_dim = cfg.hidden_dim - cfg.PointFeatSize
        self.norm1 = nn.LayerNorm(cfg.mutliscale_dim)
        self.linear_transformerin = MLP(
            input_dim=cfg.mutliscale_dim,
            hidden_dim=[1024, 512, 256],
            output_dim=output_dim,
            num_layers=4,
            is_activation_last=True,
        )
        self.linear_sdfin = MLP(
            input_dim=cfg.mutliscale_dim,
            hidden_dim=[512],
            output_dim=int(cfg.hidden_dim),
            num_layers=2,
            is_activation_last=True,
        )
        self.activation = nn.functional.relu
        self.obj_rgbd_fuse = MLP(
            input_dim=446,
            hidden_dim=[256],
            output_dim=223,
            num_layers=2,
            is_activation_last=True,
        )
        self.hand_rgbd_fuse = MLP(
            input_dim=446,
            hidden_dim=[256],
            output_dim=223,
            num_layers=2,
            is_activation_last=True,
        )
        self.fusion_causal = MLP(
            input_dim=446,
            hidden_dim=[256],
            output_dim=223,
            num_layers=2,
            is_activation_last=True,
        )
        self.hand_point_recon = MLP(
            input_dim=223,
            hidden_dim=[128],
            output_dim=3,
            num_layers=2,
            is_activation_last=True,
        )
        self.obj_point_recon = MLP(
            input_dim=223,
            hidden_dim=[128],
            output_dim=3,
            num_layers=2,
            is_activation_last=True,
        )
        self.anchors = MLP(
            input_dim=3,
            hidden_dim=[32],
            output_dim=61,
            num_layers=2,
            is_activation_last=True,
        )
        self.rotation = MLP(
            input_dim=6,
            hidden_dim=[32],
            output_dim=64,
            num_layers=2,
            is_activation_last=True,
        )
        coord_change_mat = torch.tensor(
            [[1.0, 0.0, 0.0], [0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=torch.float32
        )
        self.mano_query_embed = nn.Embedding(cfg.mano_num_queries, cfg.hidden_dim)
        self.mano_head = ManoHead(mano_layer, coord_change_mat=coord_change_mat)
        pose_fan_out = 6
        self.linear_pose = MLP(cfg.hidden_dim, cfg.hidden_dim, pose_fan_out, 3)
        self.linear_shape = MLP(cfg.hidden_dim, cfg.hidden_dim, 10, 3)
        self.linear_handvote = MLP(cfg.hidden_dim, cfg.hidden_dim, 20 * 3, 4)
        self.linear_handcls = MLP(cfg.hidden_dim, cfg.hidden_dim, 20, 3)
        self.linear_objvote = MLP(cfg.hidden_dim, cfg.hidden_dim, 8 * 3, 4)
        self.linear_objcls = MLP(cfg.hidden_dim, cfg.hidden_dim, 8, 3)
        self.linear_obj_rel_trans = MLP(cfg.hidden_dim + 64, cfg.hidden_dim, 3, 3)
        self.linear_obj_rot = MLP(cfg.hidden_dim + 64, cfg.hidden_dim, 3, 3)
        self.joint_heatmap_loss = JointHeatmapLoss()
        self.obj_seg_loss = torch.nn.BCELoss(reduction="none")
        self.hand_seg_loss = torch.nn.BCELoss(reduction="none")
        self.joints_vote_loss = JointvoteLoss()
        self.obj_rot_loss = nn.SmoothL1Loss(reduction="mean")
        self.obj_trans_loss = nn.SmoothL1Loss(reduction="mean")
        self.mano_loss = ManoLoss(
            lambda_verts3d=cfg.lambda_verts3d,
            lambda_joints3d=cfg.lambda_joints3d,
            lambda_manopose=cfg.lambda_manopose,
            lambda_manoshape=cfg.lambda_manoshape,
        )
        self.sdf_loss = SepSDFLoss()
        self.mask_loss = nn.MSELoss()
        self.freeze_stages()
        self.fusion = TextImageFusion(cfg.bert_model_dir, pretrained=pretrained_text)
        self.mask_conv = make_conv_layers([768, 768])

    def freeze_stages(self):
        for name, param in self.backbone_net.named_parameters():
            if "bn" in name:
                param.requires_grad = False

    def sdf_activation(self, input, beta):
        beta.data.copy_(max(torch.zeros_like(beta.data) + 0.002, beta.data))
        sigma = torch.sigmoid(input / beta) / beta
        return sigma

    def render_gaussian_heatmap(self, joint_coord):
        x = torch.arange(cfg.output_hm_shape[2])
        y = torch.arange(cfg.output_hm_shape[1])
        (yy, xx) = torch.meshgrid(y, x)
        xx = xx[None, None, :, :].to(self.hand_sigmoid_beta.device).float()
        yy = yy[None, None, :, :].to(self.hand_sigmoid_beta.device).float()
        x = joint_coord[:, :, 0, None, None]
        y = joint_coord[:, :, 1, None, None]
        heatmap = torch.exp(
            -(((xx - x) / cfg.sigma) ** 2) / 2 - ((yy - y) / cfg.sigma) ** 2 / 2
        )
        heatmap = torch.sum(heatmap, 1)
        heatmap = heatmap * 255
        return heatmap

    def get_input_transformer(
        self,
        feature_pyramid,
        sdf_points,
        center_joint,
        cam_intr,
        sdf_scale,
        mode,
        type="hand",
    ):
        cam_sdf_points = sdf_points / sdf_scale + center_joint[:, None, :]
        sdf_2D = torch.bmm(cam_sdf_points, cam_intr.transpose(1, 2))
        sdf_2D = sdf_2D[:, :, :2] / sdf_2D[:, :, [2]]
        normalizer = (
            torch.tensor([cfg.input_img_shape[1] - 1, cfg.input_img_shape[0] - 1]) / 2
        )
        normalizer = normalizer.to(sdf_2D.device)
        grids = (sdf_2D.detach().clone() - normalizer) / normalizer
        multiscale_features = []
        grids_tensor = grids.unsqueeze(1).to(
            feature_pyramid[cfg.mutliscale_layers[0]].device
        )
        for layer_name in cfg.mutliscale_layers:
            multiscale_features.append(
                torch.nn.functional.grid_sample(
                    feature_pyramid[layer_name],
                    grids_tensor,
                    padding_mode="border",
                    align_corners=True,
                )
            )
        multiscale_features = torch.cat(multiscale_features, dim=1).squeeze(2)
        multiscale_features = multiscale_features.permute(0, 2, 1).contiguous()
        if mode == "train":
            (mask_cam_sdf_points, _) = block_mask_pointcloud(
                cam_sdf_points, mask_ratio=0.3, grid_size=5
            )
        else:
            mask_cam_sdf_points = cam_sdf_points
        transformer_latent = self.linear_transformerin(multiscale_features)
        if type == "hand":
            (_, point_feat) = self.hand_point_mlp(mask_cam_sdf_points.permute(0, 2, 1))
            rgbd_feat = self.hand_rgbd_fuse(
                torch.cat((transformer_latent, point_feat.permute(0, 2, 1)), dim=-1)
            )
            if mode == "train":
                recon_points = self.hand_point_recon(point_feat.permute(0, 2, 1))
                loss_points = F.mse_loss(cam_sdf_points, recon_points)
            else:
                recon_points = cam_sdf_points
                loss_points = None
        elif type == "obj":
            (_, point_feat) = self.obj_point_mlp(mask_cam_sdf_points.permute(0, 2, 1))
            rgbd_feat = self.obj_rgbd_fuse(
                torch.cat((transformer_latent, point_feat.permute(0, 2, 1)), dim=-1)
            )
            if mode == "train":
                recon_points = self.obj_point_recon(point_feat.permute(0, 2, 1))
                loss_points = F.mse_loss(cam_sdf_points, recon_points)
            else:
                recon_points = cam_sdf_points
                loss_points = None
        return (rgbd_feat, cam_sdf_points, loss_points)

    def sdf_forward(
        self,
        feature_pyramid,
        sdf_points,
        center_joint,
        cam_intr,
        sdf_scale,
        type="hand",
    ):
        cam_sdf_points = sdf_points / sdf_scale + center_joint[:, None, :]
        sdf_2D = torch.bmm(cam_sdf_points, cam_intr.transpose(1, 2))
        sdf_2D = sdf_2D[:, :, :2] / sdf_2D[:, :, [2]]
        normalizer = (
            torch.tensor([cfg.input_img_shape[1] - 1, cfg.input_img_shape[0] - 1]) / 2
        )
        normalizer = normalizer.to(sdf_2D.device)
        grids = (sdf_2D.detach().clone() - normalizer) / normalizer
        grids_tensor = grids.unsqueeze(1).to(
            feature_pyramid[cfg.mutliscale_layers[0]].device
        )
        multiscale_features = []
        for layer_name in cfg.mutliscale_layers:
            multiscale_features.append(
                torch.nn.functional.grid_sample(
                    feature_pyramid[layer_name],
                    grids_tensor,
                    padding_mode="border",
                    align_corners=True,
                )
            )
        multiscale_features = torch.cat(multiscale_features, dim=1).squeeze(2)
        multiscale_features = multiscale_features.permute(0, 2, 1).contiguous()
        points_fea = self.linear_sdfin(multiscale_features)
        (nerf_embedding, _) = get_nerf_embedder((cfg.PointFeatSize - 3) // 6)
        pos_enc3d = nerf_embedding(sdf_points.reshape(-1, 3))
        decoder_inputs = torch.cat(
            [
                points_fea.reshape((-1, points_fea.shape[-1])),
                pos_enc3d,
                sdf_points.reshape(-1, 3),
            ],
            1,
        ).contiguous()
        if type == "hand":
            (pred_sdf, pred_class) = self.hand_sdf_decoder(decoder_inputs)
        elif type == "obj":
            (pred_sdf, pred_class) = self.obj_sdf_decoder(decoder_inputs)
        pred_sdf = pred_sdf.reshape((sdf_points.shape[0], sdf_points.shape[1], 1))
        pred_sdf = torch.clamp(pred_sdf, -cfg.ClampingDistance, cfg.ClampingDistance)
        pos_enc3d = pos_enc3d.reshape((sdf_points.shape[0], sdf_points.shape[1], -1))
        return (pred_sdf, pred_class, pos_enc3d)

    def sdf_infer(
        self,
        feature_pyramid,
        center_joint,
        cam_intr,
        bbox,
        sdf_scale,
        num_points,
        type="hand",
    ):
        batch_size = center_joint.shape[0]
        voxel_origin = [-1, -1, -1]
        voxel_size = 2.0 / (cfg.bins_n - 1)
        overall_index = torch.arange(0, cfg.bins_n**3, 1, out=torch.LongTensor())
        samples = torch.zeros(cfg.bins_n**3, 3)
        samples[:, 2] = overall_index % cfg.bins_n
        samples[:, 1] = overall_index.long() / cfg.bins_n % cfg.bins_n
        samples[:, 0] = overall_index.long() / cfg.bins_n / cfg.bins_n % cfg.bins_n
        samples[:, 0] = samples[:, 0] * voxel_size + voxel_origin[2]
        samples[:, 1] = samples[:, 1] * voxel_size + voxel_origin[1]
        samples[:, 2] = samples[:, 2] * voxel_size + voxel_origin[0]
        pose_points = (
            torch.zeros((batch_size, num_points, 3))
            .float()
            .to(self.hand_sigmoid_beta.device)
        )
        pose_sdf = (
            torch.zeros((batch_size, num_points, 1))
            .float()
            .to(self.hand_sigmoid_beta.device)
        )
        pose_posenc3d = (
            torch.zeros((batch_size, num_points, cfg.PointFeatSize - 3))
            .float()
            .to(self.hand_sigmoid_beta.device)
        )
        pose_class = None
        for bth_i in range(batch_size):
            b_cam_xyz_points = (
                samples.clone() / sdf_scale + center_joint[bth_i].unsqueeze(0).cpu()
            )
            b_bbox = bbox[bth_i].cpu()
            b_sdf_2D = torch.mm(b_cam_xyz_points, cam_intr[bth_i].transpose(0, 1).cpu())
            b_sdf_2D = b_sdf_2D[:, :2] / b_sdf_2D[:, [2]]
            filtered_id = torch.logical_and(
                torch.logical_and(
                    b_sdf_2D[:, 0] > b_bbox[0], b_sdf_2D[:, 0] < b_bbox[2]
                ),
                torch.logical_and(
                    b_sdf_2D[:, 1] > b_bbox[1], b_sdf_2D[:, 1] < b_bbox[3]
                ),
            )
            b_sdf_2D = (
                b_sdf_2D[filtered_id].unsqueeze(0).to(self.hand_sigmoid_beta.device)
            )
            b_samples = (
                samples[filtered_id].detach().clone().to(self.hand_sigmoid_beta.device)
            )
            normalizer = (
                torch.tensor([cfg.input_img_shape[1] - 1, cfg.input_img_shape[0] - 1])
                / 2
            )
            normalizer = normalizer.to(b_sdf_2D.device)
            grids = (b_sdf_2D.detach().clone() - normalizer) / normalizer
            grids_tensor = grids.unsqueeze(1).to(
                feature_pyramid[cfg.mutliscale_layers[0]].device
            )
            multiscale_features = []
            for layer_name in cfg.mutliscale_layers:
                multiscale_features.append(
                    torch.nn.functional.grid_sample(
                        feature_pyramid[layer_name][bth_i].unsqueeze(0),
                        grids_tensor,
                        padding_mode="border",
                        align_corners=True,
                    )
                )
            multiscale_features = torch.cat(multiscale_features, dim=1).squeeze(2)
            multiscale_features = multiscale_features.permute(0, 2, 1)
            b_points_fea = self.linear_sdfin(multiscale_features)
            (nerf_embedding, _) = get_nerf_embedder((cfg.PointFeatSize - 3) // 6)
            b_pos_enc3d = nerf_embedding(b_samples)
            decoder_inputs = torch.cat(
                [b_points_fea.squeeze(0), b_pos_enc3d, b_samples], 1
            ).contiguous()
            if type == "hand":
                (b_pred_sdf, b_pred_class) = self.hand_sdf_decoder(decoder_inputs)
            elif type == "obj":
                (b_pred_sdf, b_pred_class) = self.obj_sdf_decoder(decoder_inputs)
            b_pred_sdf = b_pred_sdf.squeeze(1)
            (_, value_indices) = torch.sort(b_pred_sdf.abs().detach())
            value_indices = value_indices[:num_points]
            pose_points[bth_i] = b_samples[value_indices].detach().clone()
            pose_sdf[bth_i] = b_pred_sdf[value_indices].unsqueeze(-1).clone()
            pose_posenc3d[bth_i] = b_pos_enc3d[value_indices].detach().clone()
        pose_sdf = torch.clamp(pose_sdf, -cfg.ClampingDistance, cfg.ClampingDistance)
        return (pose_points, pose_sdf, pose_posenc3d, pose_class)

    def forward(
        self,
        inputs,
        targets,
        meta_info,
        mode="eval",
        epoch_cnt=100000000.0,
        batch_ratio=0,
    ):
        loss = {}
        out = {}
        masked_img = inputs["img_masked"]
        text = inputs["text"]
        encoding = self.tokenizer(
            text, padding=True, truncation=True, return_tensors="pt"
        )
        input_ids = encoding["input_ids"]
        input_ids = input_ids.detach().to(self.hand_sigmoid_beta.device)
        attention_mask = (
            encoding["attention_mask"].detach().to(self.hand_sigmoid_beta.device)
        )
        mano_root = meta_info["mano_root"]
        obj_center_cam = meta_info["obj_center_cam"]
        cam_intr = meta_info["cam_intr"]
        if mode == "train":
            (input_ids, text_label) = mask_tokens(input_ids, self.tokenizer)
        else:
            text_label = input_ids.clone()
        (img_feat, enc_skip_conn_layers) = self.backbone_net(masked_img)
        (_, loss_text, _) = self.fusion(input_ids, attention_mask, text_label, img_feat)
        (feature_pyramid, decoder_out, recon_img) = self.decoder_net(
            img_feat, enc_skip_conn_layers
        )
        hand_sdf_points = inputs["hand_sdf_points"]
        obj_sdf_points = inputs["obj_sdf_points"]
        hand_sdf_gt = targets["hand_sdf"]
        obj_sdf_gt = targets["obj_sdf"]
        (hand_sdf_sample, _, _) = self.sdf_forward(
            feature_pyramid,
            hand_sdf_points,
            mano_root,
            cam_intr,
            cfg.hand_sdf_scale,
            type="hand",
        )
        (obj_sdf_sample, _, _) = self.sdf_forward(
            feature_pyramid,
            obj_sdf_points,
            obj_center_cam,
            cam_intr,
            cfg.obj_sdf_scale,
            type="obj",
        )
        hand_sdf_gt = torch.clamp(
            hand_sdf_gt, -cfg.ClampingDistance, cfg.ClampingDistance
        )
        obj_sdf_gt = torch.clamp(
            obj_sdf_gt, -cfg.ClampingDistance, cfg.ClampingDistance
        )
        (loss["sdfhand_loss"], loss["sdfobj_loss"]) = self.sdf_loss(
            hand_sdf_sample, obj_sdf_sample, hand_sdf_gt, obj_sdf_gt
        )
        joint_heatmap_out = decoder_out[:, 0]
        hand_seg_out = decoder_out[:, 1]
        hand_seg_gt = targets["hand_seg"]
        obj_seg_out = decoder_out[:, 2]
        obj_seg_gt = targets["obj_seg"]
        recon_img_gt = inputs["img"]
        mask_loss = self.mask_loss(recon_img, recon_img_gt)
        loss["mask_loss"] = mask_loss
        loss["text_loss"] = loss_text
        out["joint_heatmap_out"] = joint_heatmap_out
        out["hand_seg_gt_out"] = hand_seg_gt
        out["hand_seg_pred_out"] = hand_seg_out
        out["obj_seg_gt_out"] = obj_seg_gt
        out["obj_seg_pred_out"] = obj_seg_out
        target_joint_heatmap = self.render_gaussian_heatmap(targets["joint_coord"])
        loss["joint_heatmap"] = self.joint_heatmap_loss(
            joint_heatmap_out, target_joint_heatmap
        )
        loss["obj_seg"] = self.obj_seg_loss(obj_seg_out, obj_seg_gt)
        loss["hand_seg"] = self.hand_seg_loss(hand_seg_out, hand_seg_gt)
        bbox_hand = meta_info["bbox_hand"]
        bbox_obj = meta_info["bbox_obj"]
        p = random.uniform(0, 1)
        if (p < 0.4 or epoch_cnt < cfg.point_sampling_epoch) and mode == "train":
            hand_pre_points = inputs["hand_pre_points"]
            obj_pre_points = inputs["obj_pre_points"]
            dist_range = cfg.random_move_dist[
                len([aa for aa in cfg.random_ratio if batch_ratio > aa])
            ]
            hand_points = hand_pre_points + torch.empty_like(hand_pre_points).uniform_(
                -dist_range, dist_range
            ).to(self.hand_sigmoid_beta.device)
            obj_points = obj_pre_points + torch.empty_like(obj_pre_points).uniform_(
                -dist_range, dist_range
            ).to(self.hand_sigmoid_beta.device)
            (hand_sdf, _, hand_posenc3d) = self.sdf_forward(
                feature_pyramid,
                hand_points,
                mano_root,
                cam_intr,
                cfg.hand_sdf_scale,
                type="hand",
            )
            (obj_sdf, _, obj_posenc3d) = self.sdf_forward(
                feature_pyramid,
                obj_points,
                obj_center_cam,
                cam_intr,
                cfg.obj_sdf_scale,
                type="obj",
            )
        else:
            with torch.no_grad():
                (hand_points, hand_sdf, hand_posenc3d, hand_class) = self.sdf_infer(
                    feature_pyramid,
                    mano_root,
                    cam_intr,
                    bbox_hand,
                    cfg.hand_sdf_scale,
                    cfg.num_samp_hand,
                    type="hand",
                )
                (obj_points, obj_sdf, obj_posenc3d, _) = self.sdf_infer(
                    feature_pyramid,
                    obj_center_cam,
                    cam_intr,
                    bbox_obj,
                    cfg.obj_sdf_scale,
                    cfg.num_samp_obj,
                    type="obj",
                )
        sigma_hand = self.sdf_activation(hand_sdf.detach(), self.hand_sigmoid_beta)
        sigma_obj = self.sdf_activation(obj_sdf.detach(), self.obj_sigmoid_beta)
        (hand_fea, hand_points_cam, loss_hand_points) = self.get_input_transformer(
            feature_pyramid,
            hand_points,
            mano_root,
            cam_intr,
            cfg.hand_sdf_scale,
            mode,
            type="hand",
        )
        hand_points_notrans = hand_points_cam - mano_root[:, None, :]
        (obj_fea, obj_points_cam, loss_obj_points) = self.get_input_transformer(
            feature_pyramid,
            obj_points,
            obj_center_cam,
            cam_intr,
            cfg.obj_sdf_scale,
            mode,
            type="obj",
        )
        obj_points_notrans = obj_points_cam - obj_center_cam[:, None, :]
        hand_o_points = (
            hand_points_cam - obj_center_cam[:, None, :]
        ) * cfg.obj_sdf_scale
        hand_o_points_notrans = hand_points_cam - obj_center_cam[:, None, :]
        (hand_o_sdf, _, hand_o_posenc3d) = self.sdf_forward(
            feature_pyramid,
            hand_o_points,
            obj_center_cam,
            cam_intr,
            cfg.obj_sdf_scale,
            type="obj",
        )
        obj_h_points = (obj_points_cam - mano_root[:, None, :]) * cfg.hand_sdf_scale
        obj_h_points_notrans = obj_points_cam - mano_root[:, None, :]
        (obj_h_sdf, _, obj_h_posenc3d) = self.sdf_forward(
            feature_pyramid,
            obj_h_points,
            mano_root,
            cam_intr,
            cfg.hand_sdf_scale,
            type="hand",
        )
        sigma_hand_o = self.sdf_activation(hand_o_sdf.detach(), self.obj_sigmoid_beta)
        sigma_obj_h = self.sdf_activation(obj_h_sdf.detach(), self.hand_sigmoid_beta)
        hand_transformer_in = (
            torch.cat(
                [hand_points_notrans, hand_posenc3d, hand_fea * sigma_hand], dim=2
            )
            .permute(1, 0, 2)
            .contiguous()
        )
        obj_h_transformer_in = (
            torch.cat(
                [obj_h_points_notrans, obj_h_posenc3d, obj_fea * sigma_obj_h], dim=2
            )
            .permute(1, 0, 2)
            .contiguous()
        )
        hand_transformer_in = torch.cat(
            [hand_transformer_in, obj_h_transformer_in.detach()], dim=0
        )
        hand_positions = torch.zeros_like(hand_transformer_in).to(
            hand_transformer_in.device
        )
        obj_transformer_in = (
            torch.cat([obj_points_notrans, obj_posenc3d, obj_fea * sigma_obj], dim=2)
            .permute(1, 0, 2)
            .contiguous()
        )
        hand_o_transformer_in = (
            torch.cat(
                [hand_o_points_notrans, hand_o_posenc3d, hand_fea * sigma_hand_o], dim=2
            )
            .permute(1, 0, 2)
            .contiguous()
        )
        tgt_mask = get_mano_tgt_mask().to(hand_transformer_in.device)
        memory_mask = get_mano_memory_mask().to(hand_transformer_in.device)
        (hand_transformer_out, memory, hand_encoder_out, attn_wts) = (
            self.hand_transformer(
                src=hand_transformer_in,
                mask=None,
                pos_embed=hand_positions,
                src_mask=None,
                query_embed=self.mano_query_embed.weight,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
            )
        )
        hand_off = self.linear_handvote(hand_encoder_out[:, : cfg.num_samp_hand])
        hand_cls = self.linear_handcls(hand_encoder_out[:, : cfg.num_samp_hand])
        mano_pose6d = self.linear_pose(hand_transformer_out[:, : cfg.mano_shape_indx])
        mano_shape = self.linear_shape(hand_transformer_out[:, cfg.mano_shape_indx])
        mano_params = targets["mano_param"]
        (pred_mano_results, gt_mano_results, mano_faces) = self.mano_head(
            mano_pose6d, mano_shape, mano_params=mano_params
        )
        out["mano_mesh_out"] = pred_mano_results["verts3d"][-1]
        out["mano_joints_out"] = pred_mano_results["joints3d"][-1]
        out["mano_face_out"] = mano_faces
        out["mano_joints_gt_out"] = gt_mano_results["joints3d"]
        out["mano_mesh_gt_out"] = gt_mano_results["verts3d"]
        joints3d_gt = targets["joint_cam_no_trans"][:, 1:]
        anchors = find_obj_anchors(
            pred_mano_results["joints3d"][-1], obj_points_notrans
        )
        anchor_context = torch.cat([anchors, self.anchors(anchors)], dim=-1).mean(dim=1)
        rotation_context = self.rotation(mano_pose6d[-1]).mean(dim=0)
        obj_transformer_in = torch.cat(
            [obj_transformer_in, hand_o_transformer_in.detach()], dim=0
        )
        obj_positions = torch.zeros_like(obj_transformer_in)
        (_, obj_encoder_out) = self.obj_transformer(
            src=obj_transformer_in, mask=None, pos_embed=obj_positions, src_mask=None
        )
        obj_features = obj_encoder_out[:, : cfg.num_samp_obj]
        shape = obj_features.shape[:-1] + (64,)
        rotation_context = rotation_context[None, None].expand(shape)
        anchor_context = anchor_context[None, None].expand(shape)
        obj_rot = self.linear_obj_rot(
            torch.cat([obj_features, rotation_context], dim=-1)
        )
        obj_trans = self.linear_obj_rel_trans(
            torch.cat([obj_features, anchor_context], dim=-1)
        )
        if mode != "train":
            out["obj_rot_out"] = obj_rot[-1].permute(1, 0, 2).contiguous()
            out["obj_trans_out"] = obj_trans[-1].permute(1, 0, 2).contiguous()
        (
            loss["loss_joint_3d"],
            loss["loss_joint_cls"],
            loss["loss_all_joint_3d"],
            hand_joints,
        ) = self.joints_vote_loss(hand_points_notrans, hand_off, hand_cls, joints3d_gt)
        out["hand_joints_out"] = hand_joints[-1]
        (
            loss["mano_mesh_loss"],
            loss["mano_joint_loss"],
            loss["pose_param_loss"],
            loss["shape_param_loss"],
            _,
            _,
        ) = self.mano_loss(pred_mano_results, gt_mano_results)
        loss["obj_rot"] = self.obj_rot_loss(
            obj_rot, targets["obj_rot"].unsqueeze(0).unsqueeze(0).expand_as(obj_rot)
        )
        loss["obj_trans"] = self.obj_trans_loss(
            obj_trans,
            targets["rel_obj_trans"].unsqueeze(0).unsqueeze(0).expand_as(obj_trans),
        )
        if mode == "train":
            loss["loss_hand_points"] = loss_hand_points
            loss["loss_obj_points"] = loss_obj_points
        out1 = {**loss, **out}
        return out1


def init_weights(m):
    if isinstance(m, nn.ConvTranspose2d):
        nn.init.normal_(m.weight, std=0.001)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Conv2d):
        nn.init.normal_(m.weight, std=0.001)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, std=0.01)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


def get_model(mode):
    backbone_net = BackboneNet()
    hand_point_mlp = PointNetfeat()
    obj_point_mlp = PointNetfeat()
    decoder_net = DecoderNet()
    hand_sdf_decoder = SDFDecoder(
        latent_size=cfg.hidden_dim,
        point_feat_size=cfg.PointFeatSize,
        use_classifier=False,
    )
    obj_sdf_decoder = SDFDecoder(
        latent_size=cfg.hidden_dim,
        point_feat_size=cfg.PointFeatSize,
        use_classifier=False,
    )
    hand_transformer = Transformer(
        d_model=cfg.hidden_dim,
        dropout=cfg.dropout,
        nhead=cfg.nheads,
        dim_feedforward=cfg.dim_feedforward,
        num_encoder_layers=cfg.enc_layers,
        num_decoder_layers=cfg.dec_layers,
        normalize_before=cfg.pre_norm,
        return_intermediate_dec=True,
    )
    obj_transformer = VoteTransformer(
        d_model=cfg.hidden_dim,
        dropout=cfg.dropout,
        nhead=cfg.nheads,
        dim_feedforward=cfg.dim_feedforward,
        num_encoder_layers=cfg.enc_layers // 2,
        normalize_before=cfg.pre_norm,
        return_intermediate_dec=True,
    )
    print(
        "decoder_net No. of Params = %d"
        % sum((p.numel() for p in decoder_net.parameters() if p.requires_grad))
    )
    print(
        "hand transformer No. of Params = %d"
        % sum((p.numel() for p in hand_transformer.parameters() if p.requires_grad))
    )
    mano_layer = ManoLayer(
        ncomps=45,
        center_idx=0,
        flat_hand_mean=True,
        side="right",
        mano_root=cfg.mano_model_dir,
        use_pca=False,
    )
    if mode == "train":
        backbone_net.init_weights()
        hand_point_mlp.apply(init_weights)
        obj_point_mlp.apply(init_weights)
        decoder_net.apply(init_weights)
        hand_sdf_decoder.apply(init_weights)
        obj_sdf_decoder.apply(init_weights)
        hand_transformer.apply(init_weights)
        obj_transformer.apply(init_weights)
    model = Model(
        backbone_net,
        hand_point_mlp,
        obj_point_mlp,
        decoder_net,
        hand_sdf_decoder,
        obj_sdf_decoder,
        hand_transformer,
        obj_transformer,
        mano_layer,
        pretrained_text=mode == "train",
    )
    print(
        "Total No. of Params = %d"
        % sum((p.numel() for p in model.parameters() if p.requires_grad))
    )
    return model
