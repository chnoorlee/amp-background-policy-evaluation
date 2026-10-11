from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from feature_extraction import compute_physicochemical
from real_data_pipeline import (
    VALID_AA,
    filter_sequences,
    parse_fasta,
    remove_duplicates,
    remove_overlap,
    resolve_nonamp_fasta_path,
)

MATCH_WINDOWS = {
    'length': 2.0,
    'net_charge': 0.5,
    'mean_hydrophobicity': 0.1,
}


def _covariates(sequence: str) -> dict[str, float]:
    pcp = compute_physicochemical(sequence)
    return {
        'length': int(pcp[9]),
        'net_charge': float(pcp[4]),
        'mean_hydrophobicity': float(pcp[0]),
    }


def _entries_to_frame(entries, label: int, source: str) -> pd.DataFrame:
    rows = []
    for header, sequence in entries:
        covariates = _covariates(sequence)
        rows.append({
            'header': header,
            'sequence': sequence,
            'label': int(label),
            'source': source,
            'length': covariates['length'],
            'net_charge': covariates['net_charge'],
            'mean_hydrophobicity': covariates['mean_hydrophobicity'],
        })
    return pd.DataFrame(rows)


def load_amp_nonamp_frames(data_dir: str | Path):
    data_dir = Path(data_dir)
    amp_entries = parse_fasta(data_dir / 'apd3_natural_amps.fasta')
    amp_entries = filter_sequences(amp_entries, min_len=10, max_len=100)
    amp_entries = remove_duplicates(amp_entries)

    nonamp_entries = parse_fasta(resolve_nonamp_fasta_path(data_dir))
    nonamp_entries = filter_sequences(nonamp_entries, min_len=10, max_len=100)
    nonamp_entries = remove_duplicates(nonamp_entries)

    amp_set = {sequence for _, sequence in amp_entries}
    nonamp_entries = remove_overlap(nonamp_entries, amp_set)

    amp_df = _entries_to_frame(amp_entries, label=1, source='APD3').reset_index(drop=True)
    nonamp_df = _entries_to_frame(nonamp_entries, label=0, source='UniProt').reset_index(drop=True)
    return amp_df, nonamp_df


def load_apd3_sequence_set(data_dir: str | Path) -> set[str]:
    data_dir = Path(data_dir)
    amp_entries = parse_fasta(data_dir / 'apd3_natural_amps.fasta')
    amp_entries = filter_sequences(amp_entries, min_len=10, max_len=100)
    amp_entries = remove_duplicates(amp_entries)
    return {sequence for _, sequence in amp_entries}


def _clean_hc50_frame(frame: pd.DataFrame, split_name: str, apd3_sequences: set[str]) -> pd.DataFrame:
    out = frame.copy()
    out = out.rename(columns={'SEQUENCE': 'sequence', 'μM': 'hc50_uM', 'label': 'source_label'})
    out['sequence'] = out['sequence'].fillna('').astype(str).str.strip().str.upper()
    out['hc50_uM'] = pd.to_numeric(out['hc50_uM'], errors='coerce')
    out['source_label'] = pd.to_numeric(out['source_label'], errors='coerce')
    mask = out['sequence'].str.len().between(10, 100)
    mask &= out['sequence'].map(lambda seq: bool(seq) and all(char in VALID_AA for char in seq))
    mask &= out['hc50_uM'].notna()
    out = out.loc[mask, ['sequence', 'hc50_uM', 'source_label']].copy()
    out = out.drop_duplicates(subset=['sequence']).reset_index(drop=True)
    out['binary_label'] = (out['hc50_uM'] < 100.0).astype(int)
    out['apd3_overlap'] = out['sequence'].isin(apd3_sequences)
    out['split'] = split_name
    covariates = out['sequence'].map(_covariates)
    out['length'] = covariates.map(lambda item: item['length'])
    out['net_charge'] = covariates.map(lambda item: item['net_charge'])
    out['mean_hydrophobicity'] = covariates.map(lambda item: item['mean_hydrophobicity'])
    return out


def load_hc50_snapshot(data_dir: str | Path):
    data_dir = Path(data_dir)
    apd3_sequences = load_apd3_sequence_set(data_dir)
    cross_validation = pd.read_csv(data_dir / 'hemopi2' / 'hemopi2' / 'Dataset' / 'cross_val_dataset.csv')
    independent = pd.read_csv(data_dir / 'hemopi2' / 'hemopi2' / 'Dataset' / 'independent_dataset.csv')
    cross_validation = _clean_hc50_frame(cross_validation, 'cross_validation', apd3_sequences)
    independent = _clean_hc50_frame(independent, 'independent', apd3_sequences)
    metadata = {
        'source_chain': 'Local HemoPI2 snapshot derived from DBAASP/Hemolytik-linked experimental HC50 data',
        'cross_validation_rows': int(len(cross_validation)),
        'independent_rows': int(len(independent)),
        'cross_validation_positive_100uM': int(cross_validation['binary_label'].sum()),
        'cross_validation_negative_100uM': int((1 - cross_validation['binary_label']).sum()),
        'independent_positive_100uM': int(independent['binary_label'].sum()),
        'independent_negative_100uM': int((1 - independent['binary_label']).sum()),
        'cross_validation_apd3_overlap': int(cross_validation['apd3_overlap'].sum()),
        'independent_apd3_overlap': int(independent['apd3_overlap'].sum()),
        'cross_validation_source_label_mismatch': int((cross_validation['source_label'].astype(int) != cross_validation['binary_label']).sum()),
        'independent_source_label_mismatch': int((independent['source_label'].astype(int) != independent['binary_label']).sum()),
    }
    return {
        'cross_validation': cross_validation,
        'independent': independent,
        'metadata': metadata,
    }


def _candidate_mask(amp_row: pd.Series, lengths, charges, hydrophobicities, mode: str):
    mask = np.ones(lengths.shape[0], dtype=bool)
    if mode in {'full', 'length'}:
        mask &= np.abs(lengths - amp_row['length']) <= MATCH_WINDOWS['length']
    if mode in {'full', 'covariate'}:
        mask &= np.abs(charges - amp_row['net_charge']) <= MATCH_WINDOWS['net_charge']
        mask &= np.abs(hydrophobicities - amp_row['mean_hydrophobicity']) <= MATCH_WINDOWS['mean_hydrophobicity']
    return mask


def _candidate_score(amp_row: pd.Series, candidate_rows: pd.DataFrame, mode: str):
    scores = np.zeros(len(candidate_rows), dtype=float)
    if mode in {'full', 'length'}:
        scores += np.abs(candidate_rows['length'].to_numpy() - amp_row['length']) / MATCH_WINDOWS['length']
    if mode in {'full', 'covariate'}:
        scores += np.abs(candidate_rows['net_charge'].to_numpy() - amp_row['net_charge']) / MATCH_WINDOWS['net_charge']
        scores += np.abs(candidate_rows['mean_hydrophobicity'].to_numpy() - amp_row['mean_hydrophobicity']) / MATCH_WINDOWS['mean_hydrophobicity']
    return scores


def _standardize_pair_table(pair_rows, mode: str) -> pd.DataFrame:
    table = pd.DataFrame(pair_rows)
    if table.empty:
        return table
    table = table.drop(columns=['pair_id', 'match_mode'], errors='ignore')
    table = table.sort_values('amp_index').reset_index(drop=True)
    table.insert(0, 'pair_id', np.arange(len(table), dtype=int))
    table['match_mode'] = mode
    return table


def _random_pairs(amp_df: pd.DataFrame, nonamp_df: pd.DataFrame, seed: int, mode: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sample_size = min(len(amp_df), len(nonamp_df))
    amp_subset = amp_df.sort_values('amp_index').head(sample_size).reset_index(drop=True)
    non_indices = rng.permutation(len(nonamp_df))[:sample_size]
    non_subset = nonamp_df.iloc[non_indices].reset_index(drop=True)
    pair_rows = []
    for amp_row, non_row in zip(amp_subset.to_dict('records'), non_subset.to_dict('records')):
        pair_rows.append({
            'amp_index': int(amp_row['amp_index']),
            'amp_header': amp_row['header'],
            'amp_sequence': amp_row['sequence'],
            'amp_length': int(amp_row['length']),
            'amp_net_charge': float(amp_row['net_charge']),
            'amp_mean_hydrophobicity': float(amp_row['mean_hydrophobicity']),
            'nonamp_header': non_row['header'],
            'nonamp_sequence': non_row['sequence'],
            'nonamp_length': int(non_row['length']),
            'nonamp_net_charge': float(non_row['net_charge']),
            'nonamp_mean_hydrophobicity': float(non_row['mean_hydrophobicity']),
            'length_abs_diff': abs(int(amp_row['length']) - int(non_row['length'])),
            'net_charge_abs_diff': abs(float(amp_row['net_charge']) - float(non_row['net_charge'])),
            'mean_hydrophobicity_abs_diff': abs(float(amp_row['mean_hydrophobicity']) - float(non_row['mean_hydrophobicity'])),
            'matching_score': np.nan,
        })
    return _standardize_pair_table(pair_rows, mode=mode)


def _greedy_match(amp_df: pd.DataFrame, nonamp_df: pd.DataFrame, mode: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    nonamp_view = nonamp_df.iloc[rng.permutation(len(nonamp_df))].reset_index(drop=True)
    lengths = nonamp_view['length'].to_numpy(dtype=float)
    charges = nonamp_view['net_charge'].to_numpy(dtype=float)
    hydrophobicities = nonamp_view['mean_hydrophobicity'].to_numpy(dtype=float)
    candidate_counts = []
    for _, amp_row in amp_df.iterrows():
        mask = _candidate_mask(amp_row, lengths, charges, hydrophobicities, mode)
        candidate_counts.append(int(mask.sum()))
    amp_order = np.argsort(np.asarray(candidate_counts), kind='stable')
    available = np.ones(len(nonamp_view), dtype=bool)
    pair_rows = []
    for order_index in amp_order:
        amp_row = amp_df.iloc[order_index]
        mask = available & _candidate_mask(amp_row, lengths, charges, hydrophobicities, mode)
        if not mask.any():
            continue
        candidate_index = np.flatnonzero(mask)
        candidate_rows = nonamp_view.iloc[candidate_index]
        scores = _candidate_score(amp_row, candidate_rows, mode)
        chosen_offset = int(np.argmin(scores))
        chosen_index = int(candidate_index[chosen_offset])
        chosen_row = nonamp_view.iloc[chosen_index]
        available[chosen_index] = False
        pair_rows.append({
            'amp_index': int(amp_row['amp_index']),
            'amp_header': amp_row['header'],
            'amp_sequence': amp_row['sequence'],
            'amp_length': int(amp_row['length']),
            'amp_net_charge': float(amp_row['net_charge']),
            'amp_mean_hydrophobicity': float(amp_row['mean_hydrophobicity']),
            'nonamp_header': chosen_row['header'],
            'nonamp_sequence': chosen_row['sequence'],
            'nonamp_length': int(chosen_row['length']),
            'nonamp_net_charge': float(chosen_row['net_charge']),
            'nonamp_mean_hydrophobicity': float(chosen_row['mean_hydrophobicity']),
            'length_abs_diff': abs(int(amp_row['length']) - int(chosen_row['length'])),
            'net_charge_abs_diff': abs(float(amp_row['net_charge']) - float(chosen_row['net_charge'])),
            'mean_hydrophobicity_abs_diff': abs(float(amp_row['mean_hydrophobicity']) - float(chosen_row['mean_hydrophobicity'])),
            'matching_score': float(scores[chosen_offset]),
        })
    return _standardize_pair_table(pair_rows, mode=mode)


def _pair_table_to_benchmark(pair_table: pd.DataFrame, benchmark_name: str) -> pd.DataFrame:
    if pair_table.empty:
        return pd.DataFrame(columns=['pair_id', 'benchmark', 'sequence', 'label', 'source', 'length', 'net_charge', 'mean_hydrophobicity'])
    amp_part = pair_table[['pair_id', 'amp_sequence', 'amp_length', 'amp_net_charge', 'amp_mean_hydrophobicity']].copy()
    amp_part.columns = ['pair_id', 'sequence', 'length', 'net_charge', 'mean_hydrophobicity']
    amp_part['label'] = 1
    amp_part['source'] = 'APD3'
    amp_part['benchmark'] = benchmark_name

    nonamp_part = pair_table[['pair_id', 'nonamp_sequence', 'nonamp_length', 'nonamp_net_charge', 'nonamp_mean_hydrophobicity']].copy()
    nonamp_part.columns = ['pair_id', 'sequence', 'length', 'net_charge', 'mean_hydrophobicity']
    nonamp_part['label'] = 0
    nonamp_part['source'] = 'UniProt'
    nonamp_part['benchmark'] = benchmark_name

    benchmark = pd.concat([amp_part, nonamp_part], ignore_index=True)
    return benchmark[['pair_id', 'benchmark', 'sequence', 'label', 'source', 'length', 'net_charge', 'mean_hydrophobicity']]


def build_matched_negative_benchmarks(data_dir: str | Path, seed: int = 42, max_pairs: int = 3000):
    amp_df, nonamp_df = load_amp_nonamp_frames(data_dir)
    rng = np.random.default_rng(seed)
    amp_indices = rng.permutation(len(amp_df))[:min(max_pairs, len(amp_df))]
    amp_subset = amp_df.iloc[amp_indices].reset_index(drop=True).copy()
    amp_subset['amp_index'] = np.arange(len(amp_subset), dtype=int)

    full_pairs = _greedy_match(amp_subset, nonamp_df, mode='full', seed=seed)
    comparable_amp_indices = sorted(full_pairs['amp_index'].unique().tolist())
    comparable_amps = amp_subset.loc[amp_subset['amp_index'].isin(comparable_amp_indices)].copy()

    length_pairs = _greedy_match(comparable_amps, nonamp_df, mode='length', seed=seed + 1)
    covariate_pairs = _greedy_match(comparable_amps, nonamp_df, mode='covariate', seed=seed + 2)

    common_amp_indices = set(full_pairs['amp_index'].unique())
    common_amp_indices &= set(length_pairs['amp_index'].unique())
    common_amp_indices &= set(covariate_pairs['amp_index'].unique())
    common_amp_indices = sorted(common_amp_indices)

    full_pairs = full_pairs.loc[full_pairs['amp_index'].isin(common_amp_indices)].copy()
    length_pairs = length_pairs.loc[length_pairs['amp_index'].isin(common_amp_indices)].copy()
    covariate_pairs = covariate_pairs.loc[covariate_pairs['amp_index'].isin(common_amp_indices)].copy()
    common_amps = comparable_amps.loc[comparable_amps['amp_index'].isin(common_amp_indices)].copy()
    original_pairs = _random_pairs(common_amps, nonamp_df, seed=seed + 3, mode='original')

    full_pairs = _standardize_pair_table(full_pairs.to_dict('records'), mode='full')
    length_pairs = _standardize_pair_table(length_pairs.to_dict('records'), mode='length')
    covariate_pairs = _standardize_pair_table(covariate_pairs.to_dict('records'), mode='covariate')
    original_pairs = _standardize_pair_table(original_pairs.to_dict('records'), mode='original')

    pair_tables = {
        'original_unmatched': original_pairs,
        'length_only_matched': length_pairs,
        'covariate_only_matched': covariate_pairs,
        'fully_matched': full_pairs,
    }
    benchmarks = {name: _pair_table_to_benchmark(table, name) for name, table in pair_tables.items()}
    metadata = {
        'initial_amp_subset': int(len(amp_subset)),
        'comparable_amp_subset_after_full_match': int(len(comparable_amps)),
        'common_pairs_across_all_benchmarks': int(len(common_amp_indices)),
        'match_windows': MATCH_WINDOWS,
        'amp_pool_available': int(len(amp_df)),
        'nonamp_pool_available': int(len(nonamp_df)),
    }
    return {
        'metadata': metadata,
        'pair_tables': pair_tables,
        'benchmarks': benchmarks,
    }


def summarize_pair_table(pair_table: pd.DataFrame) -> dict[str, float]:
    if pair_table.empty:
        return {
            'n_pairs': 0,
            'mean_length_abs_diff': float('nan'),
            'mean_net_charge_abs_diff': float('nan'),
            'mean_hydrophobicity_abs_diff': float('nan'),
        }
    return {
        'n_pairs': int(len(pair_table)),
        'mean_length_abs_diff': float(pair_table['length_abs_diff'].mean()),
        'mean_net_charge_abs_diff': float(pair_table['net_charge_abs_diff'].mean()),
        'mean_hydrophobicity_abs_diff': float(pair_table['mean_hydrophobicity_abs_diff'].mean()),
    }


def windows_to_wsl_path(path: str | Path) -> str:
    resolved = Path(path).resolve()
    if not resolved.drive:
        return resolved.as_posix()
    drive = resolved.drive.rstrip(':').lower()
    as_posix = resolved.as_posix()
    return f'/mnt/{drive}{as_posix[2:]}'


def run_wsl(command: str):
    completed = subprocess.run(
        ['wsl', 'bash', '-lc', command],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError((completed.stderr or completed.stdout).strip() or 'WSL command failed')
    return completed


def _build_assignment_frame(cluster_pairs: pd.DataFrame, n_sequences: int) -> pd.DataFrame:
    representative_to_cluster = {}
    member_to_cluster = {}
    member_to_representative = {}
    for representative, member in cluster_pairs.itertuples(index=False):
        if representative not in representative_to_cluster:
            representative_to_cluster[representative] = len(representative_to_cluster)
        cluster_id = representative_to_cluster[representative]
        member_to_cluster[member] = cluster_id
        member_to_cluster[representative] = cluster_id
        member_to_representative[member] = representative
        member_to_representative[representative] = representative

    sample_ids = [f'seq{index}' for index in range(n_sequences)]
    for sample_id in sample_ids:
        if sample_id not in member_to_cluster:
            cluster_id = len(representative_to_cluster)
            representative_to_cluster[sample_id] = cluster_id
            member_to_cluster[sample_id] = cluster_id
            member_to_representative[sample_id] = sample_id

    assignments = pd.DataFrame({
        'sample_id': sample_ids,
        'cluster_id': [int(member_to_cluster[sample_id]) for sample_id in sample_ids],
        'representative': [member_to_representative[sample_id] for sample_id in sample_ids],
    })
    cluster_sizes = assignments.groupby('cluster_id').size().rename('cluster_size').reset_index()
    assignments = assignments.merge(cluster_sizes, on='cluster_id', how='left')
    return assignments


def cluster_sequences_mmseqs(sequences, output_dir: str | Path, identity_threshold: float, mmseqs_binary: str = 'mmseqs'):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / f'mmseqs_{int(identity_threshold * 100)}'
    fasta_path = output_dir / f'sequences_{int(identity_threshold * 100)}.fasta'
    with open(fasta_path, 'w', encoding='utf-8', newline='\n') as handle:
        for index, sequence in enumerate(sequences):
            handle.write(f'>seq{index}\n{sequence}\n')

    wsl_prefix = windows_to_wsl_path(prefix)
    wsl_fasta = windows_to_wsl_path(fasta_path)
    wsl_tmp = windows_to_wsl_path(output_dir / f'tmp_{int(identity_threshold * 100)}')
    command = 'set -euo pipefail; '
    command += f'{shlex.quote(mmseqs_binary)} --help >/dev/null 2>&1; '
    command += f'rm -rf {shlex.quote(wsl_tmp)}; '
    command += f'{shlex.quote(mmseqs_binary)} easy-cluster {shlex.quote(wsl_fasta)} {shlex.quote(wsl_prefix)} {shlex.quote(wsl_tmp)} --min-seq-id {identity_threshold}'
    run_wsl(command)

    cluster_tsv = output_dir / f'{prefix.name}_cluster.tsv'
    if not cluster_tsv.exists():
        raise RuntimeError(f'MMseqs2 completed without producing cluster TSV: {cluster_tsv}')

    cluster_pairs = pd.read_csv(cluster_tsv, sep='\t', header=None, names=['representative', 'member'])
    assignments = _build_assignment_frame(cluster_pairs, len(sequences))
    assignment_path = output_dir / f'cluster_assignments_{int(identity_threshold * 100)}.csv'
    assignments.to_csv(assignment_path, index=False)
    return assignments, assignment_path, cluster_tsv


def _cdhit_word_size(identity_threshold: float) -> int:
    if identity_threshold >= 0.7:
        return 5
    if identity_threshold >= 0.6:
        return 4
    if identity_threshold >= 0.5:
        return 3
    return 2


def parse_cdhit_cluster_pairs(cluster_path: str | Path) -> pd.DataFrame:
    """Resolve each complete cluster before assigning its representative."""
    clusters = []
    members = []
    representative = None
    member_pattern = re.compile(r'>(seq\d+)\.\.\.')

    def finish_cluster():
        if members:
            if representative is None:
                raise ValueError('CD-HIT cluster has no marked representative')
            clusters.extend({'representative': representative, 'member': member}
                            for member in members)

    with open(cluster_path, 'r', encoding='utf-8') as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith('>Cluster '):
                finish_cluster()
                members = []
                representative = None
                continue
            match = member_pattern.search(line)
            if not match:
                raise ValueError(f'Malformed CD-HIT member line: {line}')
            member = match.group(1)
            members.append(member)
            if line.endswith('*'):
                if representative is not None:
                    raise ValueError('CD-HIT cluster has multiple representatives')
                representative = member
    finish_cluster()
    pairs = pd.DataFrame(clusters, columns=['representative', 'member'])
    if pairs['member'].duplicated().any():
        raise ValueError('Sequence appears in multiple CD-HIT membership records')
    return pairs


def cluster_sequences_cdhit(sequences, output_dir: str | Path, identity_threshold: float, cdhit_binary: str = 'cd-hit'):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / f'cdhit_{int(identity_threshold * 100)}'
    fasta_path = output_dir / f'sequences_{int(identity_threshold * 100)}.fasta'
    with open(fasta_path, 'w', encoding='utf-8', newline='\n') as handle:
        for index, sequence in enumerate(sequences):
            handle.write(f'>seq{index}\n{sequence}\n')

    wsl_output = windows_to_wsl_path(prefix)
    wsl_fasta = windows_to_wsl_path(fasta_path)
    word_size = _cdhit_word_size(identity_threshold)
    command = 'set -euo pipefail; '
    command += f'{shlex.quote(cdhit_binary)} -i {shlex.quote(wsl_fasta)} -o {shlex.quote(wsl_output)} '
    command += f'-c {identity_threshold} -n {word_size} -l 5 -M 0 -T 0'
    run_wsl(command)

    cluster_path = output_dir / f'{prefix.name}.clstr'
    if not cluster_path.exists():
        raise RuntimeError(f'CD-HIT completed without producing cluster file: {cluster_path}')

    cluster_pairs = parse_cdhit_cluster_pairs(cluster_path)
    expected = {f'seq{index}' for index in range(len(sequences))}
    if set(cluster_pairs['member']) != expected:
        raise ValueError('CD-HIT membership does not match the input sequences')
    assignments = _build_assignment_frame(cluster_pairs, len(sequences))
    assignment_path = output_dir / f'cluster_assignments_{int(identity_threshold * 100)}.csv'
    assignments.to_csv(assignment_path, index=False)
    return assignments, assignment_path, cluster_path


def cluster_sequences(sequences, output_dir: str | Path, identity_threshold: float, backend: str = 'mmseqs', binary_path: str = ''):
    backend = backend.lower()
    if backend == 'mmseqs':
        return cluster_sequences_mmseqs(
            sequences,
            output_dir,
            identity_threshold=identity_threshold,
            mmseqs_binary=binary_path or 'mmseqs',
        )
    if backend == 'cdhit':
        return cluster_sequences_cdhit(
            sequences,
            output_dir,
            identity_threshold=identity_threshold,
            cdhit_binary=binary_path or 'cd-hit',
        )
    raise ValueError(f'Unknown clustering backend: {backend}')
