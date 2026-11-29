# ------------------------------------------------------------------------------
# Copyright (c) Microsoft
# Licensed under the MIT License.
# Modified from Keypoint Transformer
# ------------------------------------------------------------------------------

import copy
from typing import Optional
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import BertModel, BertConfig
from common.nets.attention import FCAM


class VoteTransformer(nn.Module):

    def __init__(
        self,
        d_model=512,
        nhead=8,
        num_encoder_layers=6,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        normalize_before=False,
        return_intermediate_dec=False,
    ):
        super().__init__()
        encoder_layer = TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, activation, normalize_before
        )
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        encoder_inter_norm = nn.LayerNorm(d_model)
        self.encoder = TransformerEncoder(
            encoder_layer,
            num_encoder_layers,
            encoder_norm,
            encoder_inter_norm,
            return_intermediate_dec,
        )
        self._reset_parameters()
        self.d_model = d_model
        self.nhead = nhead

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, mask, pos_embed, src_mask=None):
        if mask is not None:
            mask = mask.flatten(1)
        (memory, intermediate) = self.encoder(
            src + pos_embed, mask=src_mask, src_key_padding_mask=mask, pos=pos_embed
        )
        return (memory, intermediate)


class Transformer(nn.Module):

    def __init__(
        self,
        d_model=512,
        nhead=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        normalize_before=False,
        return_intermediate_dec=False,
    ):
        super().__init__()
        encoder_layer = TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, activation, normalize_before
        )
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        encoder_inter_norm = nn.LayerNorm(d_model)
        self.encoder = TransformerEncoder(
            encoder_layer,
            num_encoder_layers,
            encoder_norm,
            encoder_inter_norm,
            return_intermediate_dec,
        )
        decoder_layer = TransformerDecoderLayer(
            d_model, nhead, dim_feedforward, dropout, activation, normalize_before
        )
        decoder_norm = nn.LayerNorm(d_model)
        self.decoder = TransformerDecoder(
            decoder_layer,
            num_decoder_layers,
            decoder_norm,
            return_intermediate=return_intermediate_dec,
        )
        self._reset_parameters()
        self.d_model = d_model
        self.nhead = nhead

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        src,
        mask,
        query_embed,
        pos_embed,
        tgt_mask=None,
        src_mask=None,
        memory_mask=None,
    ):
        (hw, bs, c) = src.shape
        query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1)
        if mask is not None:
            mask = mask.flatten(1)
        tgt = torch.zeros_like(query_embed)
        (memory, intermediate) = self.encoder(
            src + pos_embed, mask=src_mask, src_key_padding_mask=mask, pos=pos_embed
        )
        tgt_key_padding_mask = None
        (hs, attn_wts_all_layers) = self.decoder(
            tgt,
            memory,
            memory_key_padding_mask=mask,
            pos=pos_embed,
            query_pos=query_embed,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_mask=memory_mask,
        )
        return (hs, memory, intermediate, attn_wts_all_layers)


class TransformerEncoder(nn.Module):

    def __init__(
        self,
        encoder_layer,
        num_layers,
        norm=None,
        inter_norm=None,
        return_intermediate=False,
    ):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.inter_norm = inter_norm
        self.return_intermediate = return_intermediate

    def forward(
        self,
        src,
        mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
    ):
        output = src
        intermediate = []
        for layer in self.layers:
            output = layer(
                output,
                src_mask=mask,
                src_key_padding_mask=src_key_padding_mask,
                pos=pos,
            )
            if self.return_intermediate:
                intermediate.append(self.inter_norm(output))
        if self.norm is not None:
            output = self.norm(output)
        if self.return_intermediate and self.num_layers > 0:
            intermediate = torch.stack(intermediate)
        return (output, intermediate)


class TransformerDecoder(nn.Module):

    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(
        self,
        tgt,
        memory,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        output = tgt
        intermediate = []
        attn_wts_all_layers = []
        for layer in self.layers:
            (output, attn_wts) = layer(
                output,
                memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                pos=pos,
                query_pos=query_pos,
            )
            attn_wts_all_layers.append(attn_wts)
            if self.return_intermediate:
                intermediate.append(self.norm(output))
        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)
        if self.return_intermediate:
            return (torch.stack(intermediate), attn_wts_all_layers)
        return (output.unsqueeze(0), attn_wts_all_layers)


class TransformerEncoderLayer(nn.Module):

    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        normalize_before=False,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        src,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
    ):
        q = k = self.with_pos_embed(src, pos)
        src2 = self.self_attn(
            q, k, value=src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask
        )[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

    def forward_pre(
        self,
        src,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
    ):
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.self_attn(
            q, k, value=src2, attn_mask=src_mask, key_padding_mask=src_key_padding_mask
        )[0]
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src

    def forward(
        self,
        src,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
    ):
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)


class TransformerDecoderLayer(nn.Module):

    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        normalize_before=False,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        tgt,
        memory,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(
            q, k, value=tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
        )[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        (tgt2, attn_wts) = self.multihead_attn(
            query=self.with_pos_embed(tgt, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return (tgt, attn_wts)

    def forward_pre(
        self,
        tgt,
        memory,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(
            q, k, value=tgt2, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
        )[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        (tgt2, attn_wts) = self.multihead_attn(
            query=self.with_pos_embed(tgt2, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return (tgt, attn_wts)

    def forward(
        self,
        tgt,
        memory,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        if self.normalize_before:
            return self.forward_pre(
                tgt,
                memory,
                tgt_mask,
                memory_mask,
                tgt_key_padding_mask,
                memory_key_padding_mask,
                pos,
                query_pos,
            )
        return self.forward_post(
            tgt,
            memory,
            tgt_mask,
            memory_mask,
            tgt_key_padding_mask,
            memory_key_padding_mask,
            pos,
            query_pos,
        )


class TextImageFusion(nn.Module):

    def __init__(
        self,
        bert_model_name,
        img_feat_dim=2048,
        fusion_dim=768,
        num_heads=16,
        pretrained=False,
    ):
        super().__init__()
        if pretrained:
            self.bert = BertModel.from_pretrained(
                bert_model_name, local_files_only=True
            )
        else:
            self.bert = BertModel(
                BertConfig.from_pretrained(bert_model_name, local_files_only=True)
            )
        txt_hidden_dim = self.bert.config.hidden_size
        vocab_size = self.bert.config.vocab_size
        if txt_hidden_dim == fusion_dim:
            self.txt_proj = nn.Identity()
        else:
            self.txt_proj = nn.Linear(txt_hidden_dim, fusion_dim)
        self.img_down = nn.Linear(img_feat_dim, fusion_dim)
        self.img_up = nn.Linear(fusion_dim, img_feat_dim)
        self.fusion_t_i = FCAM(fusion_dim, num_heads, True, None, 0.0, 0.0)
        self.fusion_i_t = FCAM(fusion_dim, num_heads, True, None, 0.0, 0.0)
        self.mlm_head = nn.Linear(fusion_dim, vocab_size)
        self.temperature = nn.Parameter(torch.tensor(0.07))

    def forward(self, input_ids, attention_mask, labels, img_feature):
        txt_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        txt_hidden = txt_outputs.last_hidden_state
        txt_hidden = self.txt_proj(txt_hidden)
        (batch_size, text_length, _) = txt_hidden.shape
        if batch_size != img_feature.shape[0]:
            raise ValueError(
                f"Text/image batch mismatch before cross-attention: text={tuple(txt_hidden.shape)}, image={tuple(img_feature.shape)}. Tokenize text before DataParallel so input_ids and attention_mask are scattered with the image tensors."
            )
        img_feature_original = img_feature
        img_global = img_feature.mean(dim=(2, 3))
        img_global = self.img_down(img_global)
        img_global = img_global.unsqueeze(1)
        img_tokens = img_global.expand(-1, text_length, -1)
        fusion_t = self.fusion_t_i(txt_hidden, img_tokens, img_tokens)
        fusion_t = txt_hidden + fusion_t
        fusion_i = self.fusion_i_t(img_tokens, txt_hidden, txt_hidden)
        valid_mask = attention_mask.to(
            device=fusion_i.device, dtype=fusion_i.dtype
        ).unsqueeze(-1)
        fusion_i = (fusion_i * valid_mask).sum(dim=1)
        fusion_i = fusion_i / valid_mask.sum(dim=1).clamp_min(1.0)
        fusion_img = self.img_up(fusion_i)
        fusion_img = fusion_img[:, :, None, None]
        fusion_img = fusion_img.expand_as(img_feature_original)
        fusion_img = img_feature_original + fusion_img
        logits = self.mlm_head(fusion_t)
        if labels is None or not labels.ne(-100).any():
            loss_text = logits.sum() * 0.0
        else:
            loss_text = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
            )
        return (logits, loss_text, fusion_img)


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}.")


def block_mask_pointcloud(points, mask_ratio=0.3, grid_size=4):
    """
    Args:
        points: Tensor of shape [B, N, 3]
        mask_ratio: Fraction of blocks to mask (e.g., 0.3 means 30% blocks will be masked)
        grid_size: Divide 3D space into grid_size x grid_size x grid_size blocks

    Returns:
        masked_points: same shape as points, with some blocks set to [0, 0, 0]
        mask: Boolean mask of shape [B, N], True if point is masked
    """
    (B, N, _) = points.shape
    masked_points = points.clone()
    min_coords = points.min(dim=1, keepdim=True)[0]
    max_coords = points.max(dim=1, keepdim=True)[0]
    norm_points = (points - min_coords) / (max_coords - min_coords + 1e-06)
    grid_coords = (norm_points * grid_size).long().clamp(0, grid_size - 1)
    voxel_ids = (
        grid_coords[..., 0] * grid_size**2
        + grid_coords[..., 1] * grid_size
        + grid_coords[..., 2]
    )
    mask = torch.zeros((B, N), dtype=torch.bool, device=points.device)
    for b in range(B):
        unique_voxels = voxel_ids[b].unique()
        num_mask_voxels = int(len(unique_voxels) * mask_ratio)
        masked_voxels = unique_voxels[
            torch.randperm(len(unique_voxels))[:num_mask_voxels]
        ]
        mask[b] = torch.isin(voxel_ids[b], masked_voxels)
    masked_points[mask] = 0.0
    return (masked_points, mask)


def find_obj_anchors(joints, obj_surface, joint_indices=None):
    """
    joints: (B, 21, 3)
    obj_surface: (B, 200, 3)
    joint_indices: optional joint indices used to align anchors with another
        joint/token convention
    return: anchors (B, J, 3), where J is len(joint_indices) when provided
    """
    if joint_indices is not None:
        joint_indices = torch.as_tensor(
            joint_indices, dtype=torch.long, device=joints.device
        )
        joints = joints.index_select(1, joint_indices)
    (B, J, _) = joints.shape
    (_, N, _) = obj_surface.shape
    diff = joints[:, :, None, :] - obj_surface[:, None, :, :]
    dist = (diff**2).sum(-1)
    idx = dist.argmin(-1)
    anchors = torch.gather(obj_surface, 1, idx[..., None].expand(-1, -1, 3))
    return anchors
