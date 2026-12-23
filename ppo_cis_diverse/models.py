"""Classifier architectures used by PPO-CIS.

Every classifier shares the same call signature:
    forward(input_ids, attention_mask, toxic_ids=None, stance_ids=None) -> logits (B, 2)

Source mapping:
    electra_small   <- TransformerClassifier on Chinese ELECTRA-small (stage 1, RTD 预训练)
    albert_small    <- TransformerClassifier on Chinese ALBERT-small (stage 1, 跨层参数共享)
    macbert_base    <- TransformerClassifier on Chinese MacBERT-base (stage 2, 纠错式 MLM)
    roformer_small  <- TransformerClassifier on Chinese RoFormer-small (stage 2, 旋转位置编码)
    tke_bert        <- src/BERT.py (knowledge embeddings) + src/Models.py (FFNN head)

The TKE-BERT implementation below reproduces the original architecture with the
modern ``transformers`` BertModel: the toxic/stance knowledge embeddings are added
to the word embeddings *before* the position/token-type/LayerNorm step, which is
mathematically identical to the original ``BertEmbeddings`` code.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
from transformers import AutoModel, AutoModelForSequenceClassification

from .config import resolve_model_name


# ===================== 公共工具 =====================
# _base_encoder 从 HF 模型里取出 transformer 主干，_freeze_layers 冻结前 N 层。
def _base_encoder(model: nn.Module) -> nn.Module:
    """Return the transformer backbone of an HF model (BertModel / RoBERTaModel)."""
    # 不同模型的属性名不同（bert / roberta / distilbert ...），逐个尝试，命中即返回。
    for attr in ("bert", "roberta", "deberta", "electra", "distilbert"):
        base = getattr(model, attr, None)
        if base is not None:
            return base
    return model        # 兜底：找不到已知属性时把模型本身当作主干


def _freeze_layers(model: nn.Module, freeze_layers: int) -> None:
    """Freeze the first ``freeze_layers`` transformer blocks (0 = train all)."""
    if freeze_layers <= 0:
        return          # 0 表示全量微调，不做任何冻结
    base = _base_encoder(model)
    # encoder.layer 是 nn.ModuleList；DistilBERT 等没有该结构时直接跳过。
    layers = getattr(getattr(base, "encoder", None), "layer", None)
    if layers is None:
        return
    # 只关掉前 freeze_layers 层的梯度：这些层参数不再更新，后面的层与分类头照常训练。
    for layer in layers[:freeze_layers]:
        for param in layer.parameters():
            param.requires_grad = False


# ===================== 三种分类器实现 =====================
# 普通 HF 序列分类器：electra_small、albert_small、macbert_base、roformer_small 四个都直接用它。
class TransformerClassifier(nn.Module):
    """HF ``AutoModelForSequenceClassification``, as used by bert-safe-chat/train.py."""

    def __init__(self, model_name: str, num_classes: int = 2, dropout: float = 0.1,
                 freeze_layers: int = 0):
        super().__init__()
        # AutoModelForSequenceClassification 自带 [CLS] 分类头，num_labels=2 即二分类。
        # hidden_dropout_prob 覆盖主干内部 dropout；local_files_only 禁止联网下载。
        self.encoder = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_classes, hidden_dropout_prob=dropout,
            local_files_only=True)
        _freeze_layers(self.encoder, freeze_layers)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                toxic_ids: Optional[torch.Tensor] = None,
                stance_ids: Optional[torch.Tensor] = None):
        # 本架构不使用知识 id，两个参数仅为与其他分类器保持统一调用签名。
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)   # 缺失时退化为全 1，不做 mask
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits        # logits 形状 (B, 2)


# RoBERTa + BiGRU + 多尺度 TextCNN：两路特征拼接后过两层全连接（roberta_fusion）。
class RoBertFusionClassifier(nn.Module):
    """RoBERTa + BiGRU + TextCNN, following CHSD/model.py :: RoBertFusion."""

    def __init__(self, model_name: str, num_classes: int = 2, gru_hidden: int = 64,
                 num_filters: int = 50, kernel_sizes: Sequence[int] = (3, 4, 5),
                 dropout: float = 0.5, freeze_layers: int = 8):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, local_files_only=True)
        hidden = self.encoder.config.hidden_size    # 主干隐层维度 H

        self.dropout = nn.Dropout(dropout)
        # 双向 GRU：batch_first 使输出为 (B, L, 2 * gru_hidden)。
        self.gru = nn.GRU(hidden, gru_hidden, bidirectional=True, batch_first=True)
        # 每个卷积核把 (k, H) 的窗口压成 1 个标量，等价于 k-gram 文本卷积。
        self.textcnn = nn.ModuleList([
            nn.Conv2d(1, num_filters, (k, hidden)) for k in kernel_sizes
        ])
        # 拼接特征维度 = GRU 双向输出 + 每个卷积核的 max-pool 结果。
        combined_size = gru_hidden * 2 + num_filters * len(kernel_sizes)
        self.fc1 = nn.Linear(combined_size, 64)
        self.fc2 = nn.Linear(64, num_classes)
        _freeze_layers(self.encoder, freeze_layers)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                toxic_ids: Optional[torch.Tensor] = None,
                stance_ids: Optional[torch.Tensor] = None):
        # 同样不使用知识 id，仅保持统一签名。
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs[0]        # last_hidden_state: (B, L, H)
        last_hidden = self.dropout(last_hidden)

        # GRU 路：取双向最后一个时间步（正反向已拼接），再过 dropout。
        gru_out, _ = self.gru(last_hidden)
        gru_feat = self.dropout(gru_out[:, -1, :])

        x = last_hidden.unsqueeze(1)                    # (B, 1, L, H)
        cnn_feats = []
        for conv in self.textcnn:
            conv_out = torch.relu(conv(x)).squeeze(3)   # (B, filters, L')
            cnn_feats.append(torch.max(conv_out, dim=2).values)   # 时间维 max-pool
        # 多尺度卷积结果按通道维拼接，形状 (B, filters * len(kernel_sizes))。
        cnn_feat = self.dropout(torch.cat(cnn_feats, dim=1))

        features = torch.cat((gru_feat, cnn_feat), dim=1)
        hidden = torch.relu(self.fc1(features))
        return self.fc2(self.dropout(hidden))     # logits 形状 (B, 2)


# BERT + 毒性子类 / 立场两路知识嵌入，再经池化 + 两层 FFNN 输出 logits（tke_bert）。
class TKEBertClassifier(nn.Module):
    """BERT + toxic/stance knowledge embeddings + two-layer FFNN (ToxiCN_ex).

    Reproduces ``src/BERT.py :: BertEmbeddings`` + ``src/Models.py :: TwoLayerFFNNLayer``
    without depending on the old transformers-3.1 modelling file.
    """

    def __init__(self, model_name: str, num_classes: int = 2,
                 num_toxic_types: int = 6, dropout: float = 0.5,
                 freeze_layers: int = 0, fc_hidden_dim: int = 256):
        super().__init__()
        # 用不带分类头的 AutoModel，forward 里手动取 embeddings / encoder / pooler。
        self.bert = AutoModel.from_pretrained(model_name, local_files_only=True)
        hidden = self.bert.config.hidden_size

        # 毒性知识嵌入：6 行（0=未命中，1..5=五类词典），与词嵌入同维度逐位置相加。
        self.toxic_embeddings = nn.Embedding(num_toxic_types, hidden)
        # 立场嵌入：2 行（0=中立 / 1=攻击）；当前 stance_ids 全 0，只会用到第 0 行。
        self.stance_embeddings = nn.Embedding(2, hidden)
        # 与 BERT 原生 embedding 一致的小方差初始化。
        nn.init.normal_(self.toxic_embeddings.weight, std=0.02)
        nn.init.normal_(self.stance_embeddings.weight, std=0.02)

        self.dropout = nn.Dropout(dropout)
        self.embedding_projection = nn.Linear(hidden, hidden)   # 池化向量的线性变换
        # 两层 FFNN 头：hidden -> fc_hidden_dim -> num_classes，中间 Tanh。
        self.classifier = nn.Sequential(
            nn.Linear(hidden, fc_hidden_dim),
            nn.Tanh(),
            nn.Linear(fc_hidden_dim, num_classes),
        )
        _freeze_layers(self.bert, freeze_layers)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                toxic_ids: Optional[torch.Tensor] = None,
                stance_ids: Optional[torch.Tensor] = None):
        input_shape = input_ids.size()
        device = input_ids.device
        if attention_mask is None:
            attention_mask = torch.ones(input_shape, device=device)
        # 单句分类没有句对信息，token_type_ids 全 0。
        token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=device)

        # 先查词嵌入得到 (B, L, H)，再加上两路知识嵌入（同形状，逐位置相加）。
        embeds = self.bert.embeddings.word_embeddings(input_ids)
        if toxic_ids is not None:
            embeds = embeds + self.toxic_embeddings(toxic_ids)
        if stance_ids is not None:
            embeds = embeds + self.stance_embeddings(stance_ids)

        # 把已含知识信息的 embeds 当作 inputs_embeds 传回，补齐位置/类型嵌入与 LayerNorm。
        embeds = self.bert.embeddings(inputs_embeds=embeds, token_type_ids=token_type_ids)
        # 手写加性 mask：有效位置 +0，padding 位置加 dtype 最小值，softmax 后权重≈0。
        # （transformers 5.x 已移除 ModuleUtilsMixin.get_extended_attention_mask。）
        extended_mask = (1.0 - attention_mask[:, None, None, :].to(embeds.dtype)) * \
            torch.finfo(embeds.dtype).min
        sequence_output = self.bert.encoder(embeds, attention_mask=extended_mask)[0]  # (B, L, H)
        pooled = self.bert.pooler(sequence_output)      # [CLS] 位过 tanh: (B, H)

        # 池化向量先 dropout 再线性投影 + tanh，最后交给两层 FFNN 出 logits。
        hidden = torch.tanh(self.embedding_projection(self.dropout(pooled)))
        return self.classifier(self.dropout(hidden))


# 工厂函数：按 spec.kind 实例化上面三种架构之一。
def build_classifier(spec, vocab_size: int = 0, pad_id: int = 0) -> nn.Module:
    """Instantiate a classifier from its ``ClassifierSpec``.

    ``spec.model_name`` is passed through ``resolve_model_name`` so that both
    ``MODEL_ROOT`` paths and old checkpoints storing plain HuggingFace ids load
    from the local model folders.
    """
    # vocab_size / pad_id 仅为兼容旧调用签名保留，当前三种架构都不使用。
    model_name = resolve_model_name(spec.model_name)
    # spec.kind 决定骨架；dropout / freeze_layers 从 spec 原样透传。
    if spec.kind == "bert":
        return TransformerClassifier(model_name, dropout=spec.dropout,
                                     freeze_layers=spec.freeze_layers)
    if spec.kind == "roberta_fusion":
        return RoBertFusionClassifier(model_name, dropout=spec.dropout,
                                      freeze_layers=spec.freeze_layers)
    if spec.kind == "tke_bert":
        return TKEBertClassifier(model_name, dropout=spec.dropout,
                                 freeze_layers=spec.freeze_layers)
    raise ValueError(f"Unknown classifier kind: {spec.kind}")
