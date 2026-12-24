"""
Data analysis, splitting and normalization utilities for the data
preprocessing pipeline.

This module provides functions to analyze the class distributions of the
processed MESA dataset (sleep stages, respiratory events, and signal
quality) and perform stratified train/val/test splits using K-Means
clustering to ensure highly balanced datasets. Additionally, it includes
routines to compute robust and standard scaling statistics (Median, IQR,
Mean, Std) exclusively on high-quality signal segments, as well as
statistical estimations for empirical distribution functions.
"""


import os
import json
import math
from typing import cast

import h5py
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from src.formatting_utils import full_time_string


RESP_LABELS = {
    -1: 'SpO2 artifact / Unsure',
    0: 'Normal Breathing',
    1: 'Central Apnea',
    2: 'Obstructive Apnea',
    3: 'Hypopnea',
    4: 'SpO2 Desaturation'
}

OX_LABELS = {
    0: 'Good',
    1: 'Marginal',
    2: 'Poor',
    3: 'Sensor Off'
}

SLEEP_LABELS = {
    0: 'Wake',
    1: 'Sleep'
}


def analyze_dataset_distribution(
    hdf5_dir: str,
    output_csv_path: str | None = None,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Analyzes the dataset HDF5 files to compute class distribution
    percentages.

    Extracts the percentages of respiratory events, sleep stages and
    `OxStatus` values for each subject, along with total recording
    duration. Results are saved to a `DataFrame` and global statistics
    are printed to the console.

    Args:
        hdf5_dir (str): Path to the directory containing the dataset
            `.hdf5` files.
        output_csv_path (str | None, optional): Path to save the
            resulting CSV. Defaults to `None`.
        verbose (bool, optional): Set to `False` to suppress the final
            printed summary report. Defaults to `True`.

    Returns:
        pd.DataFrame: A `DataFrame` containing per-subject durations and
            class percentages.
    """

    hdf5_files = sorted([
        entry.path for entry in os.scandir(hdf5_dir)
    ])

    total_samples = 0
    total_duration_sec = 0.0

    global_resp_counts = {class_value: 0 for class_value in RESP_LABELS.keys()}
    global_ox_counts = {class_value: 0 for class_value in OX_LABELS.keys()}
    global_sleep_counts = {
        class_value: 0 for class_value in SLEEP_LABELS.keys()
    }

    subject_records = []

    print('Inspecting dataset distributions...')

    for file_path in tqdm(hdf5_files, desc='HDF5 Files', ncols=68):
        subject_id = os.path.basename(file_path).replace('.hdf5', '')

        with h5py.File(file_path, 'r') as f:
            resp_events = cast(h5py.Dataset, f['Resp_events'])[:]
            sleep_stages = cast(h5py.Dataset, f['Sleep_stages'])[:]
            ox_status = cast(h5py.Dataset, f['OxStatus'])[:]
            fs = f['Pleth'].attrs['fs']

        n_samples = len(resp_events)
        duration_sec = n_samples / fs

        total_samples += n_samples
        total_duration_sec += duration_sec

        resp_types, resp_counts = np.unique(resp_events, return_counts=True)
        sleep_types, sleep_counts = np.unique(sleep_stages, return_counts=True)
        ox_types, ox_counts = np.unique(ox_status, return_counts=True)

        resp_dict = dict(zip(resp_types, resp_counts))
        sleep_dict = dict(zip(sleep_types, sleep_counts))
        ox_dict = dict(zip(ox_types, ox_counts))

        for class_value in global_resp_counts:
            global_resp_counts[class_value] += resp_dict.get(class_value, 0)

        for class_value in global_ox_counts:
            global_ox_counts[class_value] += ox_dict.get(class_value, 0)

        for class_value in global_sleep_counts:
            global_sleep_counts[class_value] += sleep_dict.get(class_value, 0)

        record = {'Subject_ID': subject_id, 'Duration_sec': duration_sec}

        for class_value, class_label in RESP_LABELS.items():
            class_count = resp_dict.get(class_value, 0)
            record[f'{class_label} %'] = (class_count / n_samples) * 100

        for class_value, class_label in SLEEP_LABELS.items():
            class_count = sleep_dict.get(class_value, 0)
            record[f'{class_label} %'] = (class_count / n_samples) * 100

        for class_value, class_label in OX_LABELS.items():
            class_count = ox_dict.get(class_value, 0)
            record[f'{class_label} %'] = (class_count / n_samples) * 100

        subject_records.append(record)

    records_df = pd.DataFrame(subject_records)

    if output_csv_path:
        records_df.to_csv(output_csv_path, index=False)

    print('\nDataset Distribution Analysis complete!')

    if verbose:
        line_len = 60

        print('\n' + '='*line_len)
        print('Dataset Distribution Analysis'.center(line_len))
        print('=' * line_len)
        print(f'\nTotal Subjects       : {len(hdf5_files)}')
        print(
            f'Total Recording Time : {full_time_string(total_duration_sec)} '
            f'({total_duration_sec:.3f}sec)'
        )

        print('\n'+ '-'*10 + ' Respiratory Events ' +  '-'*10)
        for class_value, class_label in RESP_LABELS.items():
            percentage = (
                (global_resp_counts[class_value] / total_samples) * 100
            )
            print(f'{class_label:<22} : {percentage:>7.3f}%')

        print('\n'+ '-'*10 + ' Sleep Stages ' + '-'*10)
        for class_value, class_label in SLEEP_LABELS.items():
            percentage = (
                (global_sleep_counts[class_value] / total_samples) * 100
            )
            print(f'{class_label:<5} : {percentage:>6.3f}%')

        print('\n'+ '-'*10 + ' OxStatus '  + '-'*10)
        for class_value, class_label in OX_LABELS.items():
            percentage = (
                (global_ox_counts[class_value] / total_samples) * 100
            )
            print(f'{class_label:<10} : {percentage:>6.3f}%')

        print('\n' + '='*line_len)

    return records_df


def subject_kmeans_clustering(
    subject_ids: list[str],
    distributions_df: pd.DataFrame,
    min_cluster_size: int,
    n_clusters: int = 10,
    random_state: int = 1,
    silent: bool = False
) -> list[int]:
    """
    Uses K-Means to groups subjects into clusters based on their sleep
    and respiratory class distributions to enable stratified data
    splitting.

    This functions uses the sleep and respitory class distributions as
    features for performing K-Means clustering. The subjects of clusters
    that are invalid due to their small size are reassigned to the
    closest valid cluster based on their Eucledean distance from the
    corresponding centroid.

    Args:
        subject_ids (list[str]): List of subject IDs to be clustered.
        distributions_df (pd.DataFrame): `DataFrame` containing the
            subject class distributions.
        min_cluster_size (int): The absolute minimum number of subjects
            required per cluster.
        n_clusters (int, optional): The initial number of K-Means
            clusters. Defaults to `10`.
        random_state (int, optional): Seed for reproducibility. Defaults
            to `1`.
        silent (bool, optional): If `True`, disables printing to
            standard output. Defaults to `False`.

    Returns:
        list[int]: A list of integer cluster labels corresponding to the
            input `subject_ids`.
    """

    p = (print, lambda *args, **kwargs: None)[silent]

    distributions_df = (
        distributions_df.set_index('Subject_ID').loc[subject_ids]
    )

    features = [
        'Sleep %',
        'Central Apnea %',
        'Obstructive Apnea %',
        'Hypopnea %',
        'SpO2 Desaturation %'
    ]

    X = distributions_df[features].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(
        n_clusters=n_clusters,
        n_init=10,
        random_state=random_state
    )
    cluster_memberships = kmeans.fit_predict(X_scaled)
    centroids = kmeans.cluster_centers_

    cluster_indices, counts = np.unique(
        cluster_memberships,
        return_counts=True
    )

    invalid_clusters = cluster_indices[counts < min_cluster_size]
    valid_clusters = cluster_indices[counts >= min_cluster_size]

    line_len = 51

    p('-' * line_len)
    p('Subject K-Means Clustering'.center(line_len))
    p('-' * line_len)

    p('\n+++ Initial Clusters +++')

    for cluster_idx, count in zip(cluster_indices, counts):
        status = 'Valid' if count >= min_cluster_size else 'INVALID'
        p(f'Cluster {cluster_idx:>2}: {count:>4} subjects ({status})')

    if len(valid_clusters) == 0:
        print(
            '\n[WARNING] No valid clusters found. '
            'Reassigning all subjects into same cluster.'
        )
        return [0] * len(subject_ids)

    if len(invalid_clusters) > 0:
        if not silent:
            total_invalid = sum(counts[counts < min_cluster_size])
            print(
                f'\nReassigning {total_invalid} subjects from '
                'invalid clusters to nearest valid centroids...'
            )

        for invalid_cluster in invalid_clusters:
            invalid_members = (
                np.where(cluster_memberships == invalid_cluster)[0]
            )

            for invalid_member in invalid_members:
                subject_distributions = X_scaled[invalid_member]
                distances = [
                    np.linalg.norm(
                        subject_distributions
                        - centroids[valid_cluster]
                    )
                    for valid_cluster in valid_clusters
                ]

                closest_valid_idx = np.argmin(distances)
                new_label = valid_clusters[closest_valid_idx]
                cluster_memberships[invalid_member] = new_label

        if not silent:
            final_indices, final_counts = np.unique(
                cluster_memberships,
                return_counts=True
            )
            print('\n+++ Final Clusters +++')
            for cluster_idx, count in zip(final_indices, final_counts):
                print(f'Cluster {cluster_idx:>2}: {count:>4} subjects')

    p('\n' + '-'*line_len)

    return cluster_memberships.tolist()


def print_data_split_report(
    splits: dict[str, list[str]],
    distributions_df: pd.DataFrame,
    cluster_map: dict[str, int] | None = None
) -> None:
    """
    Prints an extensive data report verifying the correct operation of
    the data split.

    Displays the absolute count and percentage of subjects in each
    split, the percentage of each K-Means clusters across the splits and
    the true and the percentage of each class accross all sets.

    Args:
        splits (dict[str, list[str]]): Dictionary containing `'train'`,
            `'val'`, `'test'`, `'optuna_train'` and `'optuna_val'`
            subject lists.
        distributions_df (pd.DataFrame): `DataFrame` containing the
            subject class distributions.
        cluster_map (dict[str, int] | None, optional): Dictionary
            mapping subject IDs to their cluster labels. Defaults to
            `None`.

    Returns:
        None: This function only prints to standard output.
    """

    line_len = 86

    print('-' * line_len)
    print('+ Data Split Report +'.center(line_len))
    print('-' * line_len)

    train_subjects = len(splits['train'])
    val_subjects = len(splits['val'])
    test_subjects = len(splits['test'])
    optuna_train_subjects = len(splits['optuna_train'])
    optuna_val_subjects = len(splits['optuna_val'])

    total_subjects = train_subjects + val_subjects + test_subjects

    print(
        f" {'Metric':^24} | {'Train':^7} | {'Val':^7} | {'Test':^7} "
        f"| {'Optuna Train':^12} | {'Optuna Val':^12}"
    )
    print('-' * line_len)
    print(
        f" {'Subjects (Count)':<24} | {train_subjects:>7} "
        f'| {val_subjects:>7} | {test_subjects:>7} '
        f'| {optuna_train_subjects:>12} | {optuna_val_subjects:>12}'
    )
    print(
        f" {'Subjects (%)':<24} "
        f'| {train_subjects/total_subjects * 100:>6.3f}% '
        f'| {val_subjects/total_subjects * 100:>6.3f}% '
        f'| {test_subjects/total_subjects * 100:>6.3f}% '
        f'| {optuna_train_subjects/total_subjects * 100:>11.3f}% '
        f'| {optuna_val_subjects/total_subjects * 100:>11.3f}%'
    )

    print('-' * line_len)

    if cluster_map is not None:

        unique_clusters = sorted(set(cluster_map.values()))

        for cluster in unique_clusters:
            cluster_counts = {}
            for split_name in [
                'train', 'val', 'test', 'optuna_train', 'optuna_val'
            ]:
                cluster_counts[split_name] = sum(
                    1 for sub_id in splits[split_name]
                    if cluster_map[sub_id] == cluster
                )

            train_percentage = cluster_counts['train']/train_subjects * 100
            val_percentage = cluster_counts['val']/val_subjects * 100
            test_percentage = cluster_counts['test']/test_subjects * 100
            optuna_train_percentage = (
                cluster_counts['optuna_train']/optuna_train_subjects * 100
            )
            optuna_val_percentage = (
                cluster_counts['optuna_val']/optuna_val_subjects * 100
            )

            print(
                f' Cluster {cluster:<16} | {train_percentage:>6.2f}% '
                f'| {val_percentage:>6.2f}% | {test_percentage:>6.2f}% '
                f'| {optuna_train_percentage:>11.2f}% '
                f'| {optuna_val_percentage:>11.2f}%'
            )

        print('-' * line_len)

    distributions_df = distributions_df.set_index('Subject_ID')

    main_features= [
        'Wake %',
        'Sleep %',
        'Normal Breathing %',
        'Central Apnea %',
        'Obstructive Apnea %',
        'Hypopnea %',
        'SpO2 Desaturation %'
    ]

    secondary_features = [
        'SpO2 artifact / Unsure %',
        'Good %',
        'Marginal %',
        'Poor %',
        'Sensor Off %'
    ]


    for feature_list in [main_features, secondary_features]:
        for feature in feature_list:
            percentages = []
            
            for split_name in [
                'train', 'val', 'test', 'optuna_train', 'optuna_val'
            ]:
                split_subjects = splits[split_name]                    
                split_df = distributions_df.loc[split_subjects]

                total_duration = split_df['Duration_sec'].sum()
                feature_duration = (
                    (split_df[feature] * split_df['Duration_sec']).sum()
                )

                feature_percentage = feature_duration / total_duration
                percentages.append(feature_percentage)

            print(
                f' {feature:<24} | {percentages[0]:>6.2f}% '
                f'| {percentages[1]:>6.2f}% | {percentages[2]:>6.2f}% '
                f'| {percentages[3]:>11.2f}% | {percentages[4]:>11.2f}%'
            )
        
        print('-' * line_len)


def data_splitting(
    hdf5_dir: str,
    distributions_df: pd.DataFrame,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    optuna_train_size: int = 50,
    optuna_val_size: int = 13,
    n_clusters: int = 10,
    optuna_n_clusters: int = 5,
    output_json_path: str | None = None,
    random_state: int = 1,
    verbose: bool = True
) -> dict[str, list[str]]:
    """
    Executes a stratified train/val/test data split and a stratified
    train/val split aimed for Optuna, in both cases retaining the class
    distributions across all sets.

    This function performs the following pipeline:
    - Calculates the absolute minimum cluster size required for global
      clustering.
    - Globally clusters the subjects via K-Means based on class
      distributions using
      [`subject_kmeans_clustering()`][subject_kmeans_clustering].
    - Splits subjects among training, validation and testing sets while
      maintaining cluster ratios.
    - After re-calculating the absolute minimum cluster size required,
      independently re-clusters the resulting train and validation sets
      to perform stratified subsampling for hyperparameter tuning using
      Optuna.
    - Optionally exports the IDs of the subjects across all splits to a
      JSON file.

    Args:
        hdf5_dir (str): Directory containing the target subject `.hdf5`
            files.
        distributions_df (pd.DataFrame): `DataFrame` containing the
            subject class distributions.
        train_ratio (float, optional): Portion of the data for training.
            Defaults to `0.6`.
        val_ratio (float, optional): Portion of the data for validation.
            Defaults to `0.2`.
        optuna_train_size (int, optional): Absolute number of subjects
            to sample from the train set for Optuna. Defaults to `50`.
        optuna_val_size (int, optional): Absolute number of subjects to
            sample from the val set for Optuna. Defaults to `13`.
        n_clusters (int, optional): Number of initial clusters for
            global K-Means clustering. Defaults to `10`.
        optuna_n_clusters (int, optional): Number of initial clusters
            for Optuna K-Means clustering. This parameter is used for
            both train and val K-Means. Defaults to `5`.
        output_json_path (str | None, optional): Path where the output
            data split JSON file will be saved. Defaults to `None`.
        random_state (int, optional): Seed for reproducibility. Defaults
            to `1`.
        verbose (bool, optional): If `True`, prints an extensive K-Means
            and data split report using
            [`print_data_split_report()`][print_data_split_report].
            Defaults to `True`.

    Returns:
        dict[str, list[str]]: Dictionary with `'train'`, `'val'`,
            `'test'`, `'optuna_train'` and `'optuna_val'` subject lists.
    """

    line_len = 60

    p = (print, lambda *args, **kwargs: None)[not verbose]


    p('=' * line_len)
    p('Dataset Splitting'.center(line_len))
    p('=' * line_len)

    hdf5_files = sorted([
        entry.path for entry in os.scandir(hdf5_dir)
        if entry.name.endswith('.hdf5')
    ])
    subject_ids = [
        os.path.basename(f).replace('.hdf5', '') for f in hdf5_files
    ]

    total_subjects = len(subject_ids)
    print(f'\nFound {total_subjects} subjects for splitting.')

    p('\n\n--- Global K-Means Subject Clustering ---\n')

    test_ratio = 1.0 - train_ratio - val_ratio

    min_train_req = math.ceil(1.0 / train_ratio)
    min_val_req = math.ceil(1.0 / val_ratio)
    min_test_req = math.ceil(1.0 / test_ratio)

    min_cluster_size = max(min_train_req, min_val_req, min_test_req)

    p(
        'Global K-Means: Required minimum cluster size for split constraints '
        f'-> {min_cluster_size} subjects\n'
    )


    stratify_labels = subject_kmeans_clustering(
        subject_ids,
        distributions_df,
        min_cluster_size=min_cluster_size,
        n_clusters=n_clusters,
        random_state=random_state,
        silent=not verbose
    )

    train_ids, temp_ids, _, temp_labels = train_test_split(
        subject_ids,
        stratify_labels,
        train_size=train_ratio,
        random_state=random_state,
        stratify=stratify_labels
    )

    val_portion = val_ratio / (val_ratio+test_ratio)

    val_ids, test_ids, _, _ = train_test_split(
        temp_ids,
        temp_labels,
        train_size=val_portion,
        random_state=random_state,
        stratify=temp_labels
    )

    cluster_map = dict(zip(subject_ids, stratify_labels))


    p('\n--- Optuna Train K-Means Subject Clustering ---\n')

    if len(train_ids) <= optuna_train_size:
        optuna_train_ids = train_ids
        print(
            f'[Warning] Train set ({len(train_ids)}) '
            f'<= requested Optuna train size ({optuna_train_size}). '
            'Using full train set.\n'
        )
    else:
        optuna_train_ratio = optuna_train_size / len(train_ids)
        min_optuna_train_req = math.ceil(1.0 / optuna_train_ratio)

        p(
            'Optuna Train K-Means: Required minimum cluster size for split '
            f'constraints -> {min_optuna_train_req} subjects\n'
        )

        train_labels = subject_kmeans_clustering(
            train_ids,
            distributions_df,
            min_cluster_size=min_optuna_train_req,
            n_clusters=optuna_n_clusters,
            random_state=random_state,
            silent=not verbose
        )

        optuna_train_ids, _ = train_test_split(
            train_ids, 
            train_size=optuna_train_size,
            stratify=train_labels, 
            random_state=random_state
        )


    p('\n--- Optuna Val K-Means Subject Clustering ---\n')

    if len(val_ids) <= optuna_val_size:
        optuna_val_ids = val_ids
        print(
            f'[Warning] Val set ({len(val_ids)}) <= '
            f'requested Optuna val size ({optuna_val_size}). '
            'Using full val set.\n'
        )
    else:
        optuna_val_ratio = optuna_val_size / len(val_ids)
        min_optuna_val_req = math.ceil(1.0 / optuna_val_ratio)

        p(
            'Optuna Val K-Means: Required minimum cluster size for split '
            f'constraints -> {min_optuna_val_req} subjects\n'
        )

        val_labels = subject_kmeans_clustering(
            val_ids,
            distributions_df,
            min_cluster_size=min_optuna_val_req,
            n_clusters=optuna_n_clusters,
            random_state=random_state,
            silent=not verbose
        )

        optuna_val_ids, _ = train_test_split(
            val_ids, 
            train_size=optuna_val_size,
            stratify=val_labels, 
            random_state=random_state
        )


    splits = {
        'train': sorted(train_ids),
        'val': sorted(val_ids),
        'test': sorted(test_ids),
        'optuna_train': sorted(optuna_train_ids),
        'optuna_val': sorted(optuna_val_ids)
    }

    print('\nData splitting complete!')

    if output_json_path:
        with open(output_json_path, 'w') as json_file:
            json.dump(splits, json_file, indent=4)

        print(f'Split blueprint saved to: {output_json_path}.\n')

    if verbose:
        print_data_split_report(splits, distributions_df, cluster_map)

    p('\n' + '='*line_len)

    return splits


def append_optuna_splits(
    splits: dict[str, list[str]],
    distributions_df: pd.DataFrame,
    optuna_train_size: int = 50,
    optuna_val_size: int = 13,
    optuna_n_clusters: int = 10,
    output_json_path: str | None = None,
    random_state: int = 1,
    verbose: bool = True
) -> dict[str, list[str]]:
    """
    Appends stratified Optuna training and validation splits to an
    existing data split dictionary.

    This function isolates the subjects from previously generated train
    and validation sets. It uses K-Means (see
    [`subject_kmeans_clustering()`][subject_kmeans_clustering] for
    details) to re-clusters these subsets based on the new minimum
    cluster constraints imposed by the Optuna split sizes. Finally, it
    performs stratified sampling to extract the `'optuna_train'` and
    `'optuna_val'` subsets.

    Args:
        splits (dict[str, list[str]]): The existing data splits
            dictionary containing `'train'`, `'val'` and `'test'`
            splits.
        distributions_df (pd.DataFrame): `DataFrame` containing the
            subject class distributions.
        optuna_train_size (int, optional): Absolute number of subjects
            to sample from the `'train'` set for Optuna. Defaults to
            `50`.
        optuna_val_size (int, optional): Absolute number of subjects to
            sample from the `'val'` set for Optuna. Defaults to `13`.
        optuna_n_clusters (int, optional): Number of initial clusters
            for Optuna K-Means clustering. This parameter is used for
            both train and val K-Means. Defaults to `5`.
        output_json_path (str | None, optional): Path where the updated
            JSON data split file will be saved. Defaults to `None`.
        random_state (int, optional): Seed for reproducibility. Defaults
            to `1`.
        verbose (bool, optional): If `True`, prints extensive K-Means
            and data split report using
            [`print_data_split_report()`][print_data_split_report].
            Defaults to `True`.

    Returns:
        dict[str, list[str]]: The updated split dictionary containing
            all five split subsets.
    """

    p = (print, lambda *args, **kwargs: None)[not verbose]

    appended_splits = splits.copy()
    train_ids = appended_splits['train']
    val_ids = appended_splits['val']

    p('--- Optuna Train K-Means Subject Clustering ---\n')

    if len(train_ids) <= optuna_train_size:
        print(
            f'[Warning] Train set ({len(train_ids)}) '
            f'<= requested Optuna train size ({optuna_train_size}). '
            'Using full train set.'
        )
        appended_splits['optuna_train'] = train_ids
    else:
        optuna_train_ratio = optuna_train_size / len(train_ids)
        min_optuna_train_req = math.ceil(1.0 / optuna_train_ratio)

        p(
            'Optuna Train K-Means: Required minimum cluster size for split '
            f'constraints -> {min_optuna_train_req} subjects\n'
        )

        train_labels = subject_kmeans_clustering(
            train_ids,
            distributions_df,
            min_cluster_size=min_optuna_train_req,
            n_clusters=optuna_n_clusters,
            random_state=random_state,
            silent=not verbose
        )

        optuna_train_ids, _ = train_test_split(
            train_ids, 
            train_size=optuna_train_size,
            stratify=train_labels, 
            random_state=random_state
        )

        appended_splits['optuna_train'] = sorted(optuna_train_ids)

    p('\n--- Optuna Val K-Means Subject Clustering ---\n')

    if len(val_ids) <= optuna_val_size:
        print(
            f'[Warning] Val set ({len(val_ids)}) '
            f'<= requested Optuna val size ({optuna_val_size}). '
            'Using full validation set.'
        )
        appended_splits['optuna_val'] = val_ids
    else:
        optuna_val_ratio = optuna_val_size / len(val_ids)
        min_optuna_val_req = math.ceil(1.0 / optuna_val_ratio)

        p(
            'Optuna Val K-Means: Required minimum cluster size for split '
            f'constraints -> {min_optuna_val_req} subjects\n'
        )

        val_labels = subject_kmeans_clustering(
            val_ids,
            distributions_df,
            min_cluster_size=min_optuna_val_req,
            n_clusters=optuna_n_clusters,
            random_state=random_state,
            silent=not verbose
        )

        optuna_val_ids, _ = train_test_split(
            val_ids, 
            train_size=optuna_val_size,
            stratify=val_labels, 
            random_state=random_state
        )

        appended_splits['optuna_val'] = sorted(optuna_val_ids)

    if output_json_path:
        with open(output_json_path, 'w') as f:
            json.dump(appended_splits, f, indent=4)

        print(
            '\nSuccessfully added Optuna splits '
            f'and saved to: {output_json_path}'
        )

    if verbose:
        print()
        print_data_split_report(
            appended_splits,
            distributions_df,
            cluster_map=None
        )
    
    return appended_splits


def filtered_robust_scaling_stats(
    hdf5_dir: str,
    train_ids: list[str],
    signal_keys: list[str],
    samples_per_subject: int = 5000,
    output_json_path: str | None = None,
    random_state: int = 1,
    verbose: bool = True
) -> dict[str, dict[str, float]]:
    """
    Computes Median and IQR of specified signals across a random valid
    subset of all train subjects.

    This function computes the Robust Scaling statistics (Median and
    IQR) for the provided signal keys. The derived statistics correspond
    to the subjects of the train set and only a specified number of
    their samples participate in the calculations. The samples used from
    each subject are random and are filtered so only samples of
    `OxStatus == 0` (good signal quality) are drawn.

    Args:
        hdf5_dir (str): Directory containing the subject `.hdf5` files.
        train_ids (list[str]): List of IDs of the training set subjects.
        signal_keys (list[str]): List of the signal channel names to
            scale.
        samples_per_subject (int, optional): Number of samples to draw
            from each subject. Defaults to `5000`.
        output_json_path (str, optional): Path where the output JSON
            stats file will be saved. Defaults to `None`.
        random_state (int, optional): Seed for reproducibility. Defaults
            to `1`.
        verbose (bool, optional): Set `False` for minimal printed
            messages. Defaults to `True`.

    Returns:
        dict[str, dict[str, float]]: A dictionary containing the
            computed Median and IQR stats for each of the specified
            signals.
    """

    line_len = 60

    np.random.seed(random_state)
    p = (print, lambda *args, **kwargs: None)[not verbose]

    p('=' * line_len)
    p('Filtered Robust Scaling Stat Calculation'.center(line_len))
    p('=' * line_len)

    sampled_data: dict[str,list[np.ndarray]] = {
        signal: [] for signal in signal_keys
    }

    print('\nSampling subjects for Robust Scaling...')

    for subject_id in tqdm(
        train_ids,
        desc='Sampled Subjects',
        ncols=68,
        disable=not verbose
    ):
        file_path = os.path.join(hdf5_dir, f'{subject_id}.hdf5')

        with h5py.File(file_path, 'r') as file:

            ox_status_dataset = cast(h5py.Dataset, file['OxStatus'])
            ox_status = ox_status_dataset[:]
            valid_mask = (ox_status == 0)
            valid_count = np.sum(valid_mask)

            n_samples = min(valid_count, samples_per_subject)
            random_indices = np.random.choice(
                valid_count,
                n_samples,
                replace=False
            )

            for signal in signal_keys:
                signal_dataset = cast(h5py.Dataset, file[signal])
                signal_valid = signal_dataset[:][valid_mask]
                sampled_data[signal].append(signal_valid[random_indices])

    print('\nPerforming median and IQRs calculations...')
    stats = {}

    for signal in signal_keys:
        combined = np.concatenate(sampled_data[signal])
        q25, median, q75 = np.percentile(
            combined,
            [25, 50, 75],
            overwrite_input=True
        )
        iqr = float(q75 - q25)

        stats[signal] = {
            'median': float(median),
            'iqr': iqr if iqr != 0 else 1.0
        }

    if output_json_path:
        with open(output_json_path, 'w') as file:
            json.dump(stats, file, indent=4)

        print(f'\nStatistics saved to {output_json_path}')

    if verbose:
        secondary_line_len = 36

        print('\n' + '-'*secondary_line_len)
        print(f" {'Signal':^12} | {'Median':^8} | {'IQR':^8}")
        print('-' * secondary_line_len)

        for signal in signal_keys:
            print(
                f" {signal:<12} | {stats[signal]['median']:>8.4f} "
                f"| {stats[signal]['iqr']:>8.4f}"
            )

        print('-' * secondary_line_len)

    p('\n' + '='*line_len)

    return stats


def filtered_standard_scaling_stats(
    hdf5_dir: str,
    train_ids: list[str],
    signal_keys: list[str],
    output_json_path: str | None = None,
    verbose: bool = True
) -> dict[str, dict[str, float]]:
    """
    Computes Mean and Standard Deviation of specified signals across all
    valid data of the train subjects.

    This function computes the Standard Scaling statistics (Mean and
    Std) for the provided signal keys. The derived statistics correspond
    to the subjects of the train set, which are filtered so only samples
    of `OxStatus == 0` (good signal quality) participate in the
    calculations.

    Args:
        hdf5_dir (str): Directory containing the subject `.hdf5` files.
        train_ids (list[str]): List of IDs of the training set subjects.
        signal_keys (list[str]): List of the signal channel names to
            scale.
        output_json_path (str | None, optional): Path where the output
            JSON stats file will be saved. Defaults to `None`.
        verbose (bool, optional): Set `False` for minimal printed
            messages. Defaults to `True`.

    Returns:
        dict[str, dict[str, float]]: A dictionary containing the
            computed Mean and Std stats for each of the specified
            signals.
    """

    line_len = 60

    p = (print, lambda *args, **kwargs: None)[not verbose]

    p('=' * line_len)
    p('Filtered Standard Scaling Stat Calculation'.center(line_len))
    p('=' * line_len)

    total_clean_samples = 0
    sums = {signal: 0.0 for signal in signal_keys}
    sq_sums = {signal: 0.0 for signal in signal_keys}

    print('\nProcessing subjects for Standard Scaling...')

    for subject_id in tqdm(
        train_ids,
        desc='Processed Subjects',
        ncols=68,
        disable=not verbose
    ):
        file_path = os.path.join(hdf5_dir, f'{subject_id}.hdf5')

        with h5py.File(file_path, 'r') as f:

            ox_status_dataset = cast(h5py.Dataset, f['OxStatus'])
            ox_status = ox_status_dataset[:]
            valid_mask = (ox_status == 0)
            valid_count = np.sum(valid_mask)

            total_clean_samples += valid_count

            for signal in signal_keys:
                signal_dataset = cast(h5py.Dataset, f[signal])
                signal_valid = signal_dataset[:][valid_mask]
                sums[signal] += np.sum(signal_valid, dtype=np.float64)
                sq_sums[signal] += np.sum(
                    np.square(signal_valid, dtype=np.float64)
                )

    print('\nPerforming mean and std calculations...')

    stats = {}

    for signal in signal_keys:
        mean = sums[signal] / total_clean_samples
        variance = (sq_sums[signal] / total_clean_samples) - (mean ** 2)
        std = np.sqrt(max(0.0, variance))

        stats[signal] = {
            'mean': float(mean),
            'std': float(std) if std != 0 else 1.0
        }

    if output_json_path:
        with open(output_json_path, 'w') as f:
            json.dump(stats, f, indent=4)

        print(f'\nStatistics saved to {output_json_path}')

    if verbose:
        secondary_line_len = 36

        print('\n' + '-'*secondary_line_len)
        print(f" {'Signal':^12} | {'Mean':^8} | {'Std':^8}")
        print('-' * secondary_line_len)

        for signal in signal_keys:
            print(
                f" {signal:<12} | {stats[signal]['mean']:>8.4f} "
                f"| {stats[signal]['std']:>8.4f}"
            )

        print('-' * secondary_line_len)

    p('\n' + '='*line_len)

    return stats


def filtered_full_robust_scaling_stats(
    hdf5_dir: str,
    train_ids: list[str],
    signal_keys: list[str],
    output_json_path: str | None = None,
    verbose: bool = True
) -> dict[str, dict[str, float]]:
    """
    Computes Median and IQR of specified signals across all valid data
    of the train subjects.

    This function computes the Robust Scaling statistics (Median and
    IQR) for the provided signal keys. The derived statistics correspond
    to all available data of the subjects of the train set, filtered so
    only samples of `OxStatus == 0` (good signal quality) participate in
    the calculations.

    Args:
        hdf5_dir (str): Directory containing the subject `.hdf5` files.
        train_ids (list[str]): List of IDs of the training set subjects.
        signal_keys (list[str]): List of the signal channel names to
            scale.
        output_json_path (str | None, optional): Path where the output
            JSON stats file will be saved. Defaults to `None`.
        verbose (bool, optional): Set to `False` for minimal printed
            messages. Defaults to `True`.

    Returns:
        dict[str, dict[str, float]]: A dictionary containing the
            computed Median and IQR stats for each of the specified
            signals.
    """

    line_len = 60

    p = (print, lambda *args, **kwargs: None)[not verbose]

    p('=' * line_len)
    p('Full Filtered Robust Scaling Stat Calculation'.center(line_len))
    p('=' * line_len)

    sampled_data: dict[str,list[np.ndarray]] = {
        signal: [] for signal in signal_keys
    }

    print('\nLoading subjects for Full Robust Scaling...')

    for subject_id in tqdm(
        train_ids,
        desc='Loaded Subjects',
        ncols=68,
        disable=not verbose
    ):
        file_path = os.path.join(hdf5_dir, f'{subject_id}.hdf5')

        with h5py.File(file_path, 'r') as f:

            ox_status_dataset = cast(h5py.Dataset, f['OxStatus'])
            ox_status = ox_status_dataset[:]
            valid_mask = (ox_status == 0)

            for signal in signal_keys:
                signal_dataset = cast(h5py.Dataset, f[signal])
                signal_valid = signal_dataset[:][valid_mask]
                sampled_data[signal].append(signal_valid)

    print('\nPerforming median and IQRs calculations...')
    stats = {}

    for signal in signal_keys:
        combined = np.concatenate(sampled_data[signal])
        q25, median, q75 = np.percentile(
            combined,
            [25, 50, 75], 
            overwrite_input=True
        )
        iqr = float(q75 - q25)

        stats[signal] = {
            'median': float(median),
            'iqr': iqr if iqr != 0 else 1.0
        }

    if output_json_path:
        with open(output_json_path, 'w') as f:
            json.dump(stats, f, indent=4)

        print(f'\nStatistics saved to {output_json_path}')

    if verbose:
        secondary_line_len = 36

        print('\n' + '-'*secondary_line_len)
        print(f" {'Signal':^12} | {'Median':^8} | {'IQR':^8}")
        print('-' * secondary_line_len)

        for signal in signal_keys:
            print(
                f" {signal:<12} | {stats[signal]['median']:>8.4f} "
                f"| {stats[signal]['iqr']:>8.4f}"
            )

        print('-' * secondary_line_len)

    p('\n' + '='*line_len)

    return stats


def optimal_n_samples_DKW(alpha: float, epsilon: float) -> int:
    r"""
    Estimates the optimal num of samples that satisfy the DKW
    inequality.

    This function calculates the number of samples required to bound the
    error of an empirical distribution function using the
    Dvoretzky-Kiefer-Wolfowitz (DKW) inequality (tightened by Massart)
    for a specific confidence level $1 - \alpha$ and a maximum
    acceptable error margin $/epsilon$.

    Let $X_1, X_2, \dots, X_n$ be $n$ independent and identically
    distributed real-valued random variables with cumulative
    distribution function $F$. The probability $P$ that the absolute
    worst-case error between the empirical distribution $\hat{F}_n(x)$
    and the true CDF $F(x)$ exceeds the threshold $\epsilon$ is bounded
    according to:

    $$
    P\left(
        \sup_{x \in \mathbb{R}}|\hat{F}_n(x) - F(x)|>\epsilon
    \right) \le 2e^{-2n\epsilon^2}
    $$

    Using this inequality, the minimum number of samples $n$ required to
    achieve a confidence level of $1 - \alpha$ is derived from:

    $$n = \left\lceil\frac{\ln(2/\alpha)}{2\epsilon^2}\right\rceil$$

    Args:
        alpha (float): The significance level $\alpha$ (where confidence
            level is $1 - \alpha$. Must be strictly between `0` and `1`.
        epsilon (float): Maximum acceptable error margin $/epsilon$.
            Must be strictly between `0` and `1`.

    Raises:
        ValueError: If `alpha` or `epsilon` are not in the valid range
            $(0, 1)$.

    Returns:
        int: The optimal number of samples $n$ that satisfy the DKW
            inequality.

    References:
        1. Dvoretzky, A., Kiefer, J., & Wolfowitz, J. (1956). Asymptotic
           Minimax Character of the Sample Distribution Function and of
           the Classical Multinomial Estimator. Annals of Mathematical
           Statistics, 27, 642-669.
        2. Massart, Pascal. (1990). The Tight Constant in the
           Dvoretzky-Kiefer-Wolfowitz Inequality. The Annals of
           Probability. 18. 10.1214/aop/1176990746.
        3. Wasserman, L. (2010). All of statistics: A concise course in
           statistical inference. Springer.
    """

    if not (0 < alpha < 1):
        raise ValueError('Alpha must be strictly between 0 and 1.')
    if not (0 < epsilon < 1):
        raise ValueError('Epsilon must be strictly between 0 and 1.')

    optimal_n_samples = math.ceil(math.log(2.0 / alpha) / (2.0 * epsilon**2))

    return optimal_n_samples
