import numpy as np
from sklearn.model_selection import train_test_split


SEED = 42


def create_splits(labels):
    """
    Create the fixed train/validation/test split used by
    both Baseline GCN and ACE-GNN.
    """

    labelled_indices = np.where(
        labels != -1
    )[0]

    labelled_labels = labels[
        labelled_indices
    ]

    train_idx, temp_idx = train_test_split(
        labelled_indices,
        test_size=0.30,
        random_state=SEED,
        stratify=labelled_labels,
    )

    temp_labels = labels[temp_idx]

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_labels,
    )

    return train_idx, val_idx, test_idx