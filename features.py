"""Amino-acid features and padding used by the archived models."""

import numpy as np
import pandas as pd
import torch


BLOSUM62 = {
    'A': [4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],
    'R': [-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3],
    'N': [-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3],
    'D': [-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3],
    'C': [0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],
    'Q': [-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2],
    'E': [-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2],
    'G': [0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3],
    'H': [-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3],
    'I': [-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3],
    'L': [-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1],
    'K': [-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2],
    'M': [-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1],
    'F': [-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1],
    'P': [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2],
    'S': [1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2],
    'T': [0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0],
    'W': [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3],
    'Y': [-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1],
    'V': [0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4],
    'X': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # 未知氨基酸
}


AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWYX'


aa_to_idx = {aa: i for i, aa in enumerate(AMINO_ACIDS)}


def preprocess_sequence(seq, aa_index_features, blosum_dim, aa_index_dim):
    """将单个序列转换为模型输入张量"""
    indices = []
    blosum_matrix = np.zeros((50, blosum_dim))
    aaindex_matrix = np.zeros((50, aa_index_dim))

    for i, aa in enumerate(seq[:50]):
        if aa in aa_to_idx:
            idx_val = aa_to_idx[aa]
        else:
            idx_val = aa_to_idx['X']
        indices.append(idx_val)

        if aa in BLOSUM62:
            blosum_matrix[i] = BLOSUM62[aa]
        else:
            blosum_matrix[i] = BLOSUM62['X']

        if aa in aa_index_features:
            aaindex_matrix[i] = aa_index_features[aa]
        else:
            aaindex_matrix[i] = aa_index_features['X']

    if len(seq) < 50:
        for i in range(len(seq), 50):
            indices.append(aa_to_idx['X'])
            blosum_matrix[i] = BLOSUM62['X']
            aaindex_matrix[i] = aa_index_features['X']
    else:
        indices = indices[:50]

    return {
        'indices': torch.tensor(indices, dtype=torch.long).unsqueeze(0),  # 添加批次维度
        'blosum': torch.tensor(blosum_matrix, dtype=torch.float32).unsqueeze(0),
        'aaindex': torch.tensor(aaindex_matrix, dtype=torch.float32).unsqueeze(0)
    }


def load_aa_index_features(file_path):
    aa_index_df = pd.read_excel(file_path)
    feature_dict = {}

    if 'Name' not in aa_index_df.columns:
        raise ValueError("AAIndex文件必须包含'Name'列")

    for _, row in aa_index_df.iterrows():
        aa = row['Name']
        features = [val for col, val in row.items() if col != 'Name' and isinstance(val, (int, float))]
        feature_dict[aa] = features

    all_features = np.array(list(feature_dict.values()))
    mean_features = np.mean(all_features, axis=0).tolist()
    feature_dict['X'] = mean_features


    return feature_dict, len(mean_features)
