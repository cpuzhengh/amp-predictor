"""Model architectures from the v1.0.5 inference bundle."""

import math

import torch
from torch import nn


class HybridCNN(torch.nn.Module):
    def __init__(self, vocab_size, blosum_dim, aa_index_dim,
                 embed_dim, dropout_rate, num_filters1, num_filters2, num_filters3):
        super(HybridCNN, self).__init__()

        self.embedding = torch.nn.Embedding(vocab_size, embed_dim)
        total_feature_dim = embed_dim + blosum_dim + aa_index_dim

        self.conv1 = torch.nn.Sequential(
            torch.nn.Conv1d(total_feature_dim, num_filters1, kernel_size=3, padding=1),
            torch.nn.BatchNorm1d(num_filters1),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.MaxPool1d(2)
        )
        self.conv2 = torch.nn.Sequential(
            torch.nn.Conv1d(num_filters1, num_filters2, kernel_size=3, padding=1),
            torch.nn.BatchNorm1d(num_filters2),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.MaxPool1d(2)
        )
        self.conv3 = torch.nn.Sequential(
            torch.nn.Conv1d(num_filters2, num_filters3, kernel_size=3, padding=1),
            torch.nn.BatchNorm1d(num_filters3),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.AdaptiveMaxPool1d(1)
        )
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(num_filters3, 128),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(128, 2)
        )

    def forward(self, inputs):
        indices = inputs['indices']
        blosum = inputs['blosum']
        aaindex = inputs['aaindex']

        embed_out = self.embedding(indices)
        combined = torch.cat([embed_out, blosum, aaindex], dim=2)
        combined = combined.permute(0, 2, 1)

        x = self.conv1(combined)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=50):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class AttentionPooling(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        weights = torch.softmax(self.attention(x), dim=1)
        return torch.sum(weights * x, dim=1)


class HybridTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim, blosum_dim, aa_index_dim,
                 num_heads, ff_dim, num_layers, dropout=0.2):
        super(HybridTransformer, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim)

        total_feature_dim = embed_dim + blosum_dim + aa_index_dim

        # 确保维度兼容
        if total_feature_dim % num_heads != 0:
            # 找到最接近的兼容维度
            new_dim = total_feature_dim
            while new_dim % num_heads != 0:
                new_dim += 1
            print(f"Warning: d_model ({total_feature_dim}) not divisible by num_heads ({num_heads})")
            print(f"Adjusting d_model to {new_dim} for compatibility")
            total_feature_dim = new_dim

        self.feature_fusion = nn.Sequential(
            nn.Linear(total_feature_dim, total_feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.pos_encoder = PositionalEncoding(total_feature_dim, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=total_feature_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

        self.pool = AttentionPooling(total_feature_dim)

        self.classifier = nn.Sequential(
            nn.Linear(total_feature_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)
        )

    def forward(self, inputs):
        indices = inputs['indices']
        blosum = inputs['blosum']
        aaindex = inputs['aaindex']

        embed_out = self.embedding(indices)

        combined = torch.cat([embed_out, blosum, aaindex], dim=2)

        # 如果需要调整维度
        if combined.size(2) != self.feature_fusion[0].in_features:
            # 使用线性层调整维度
            combined = nn.Linear(combined.size(2), self.feature_fusion[0].in_features).to(combined.device)(combined)

        fused = self.feature_fusion(combined)

        fused = self.pos_encoder(fused)

        transformer_out = self.transformer(fused)

        pooled = self.pool(transformer_out)

        return self.classifier(pooled)
