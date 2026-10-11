"""
Real-World AMP Data Pipeline

Loads experimentally validated AMPs from APD3 (3,306 natural AMPs)
and non-AMPs from UniProt Swiss-Prot reviewed short proteins.

Constructs:
1. Balanced dataset (1:1 AMP:non-AMP)
2. Imbalanced datasets (1:5, 1:10, 1:20) simulating real screening
3. Hemolytic toxicity labels (heuristic based on known hemolytic motifs)
"""

import numpy as np
import json
import os
import sys

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
NONAMP_FASTA_CANDIDATES = (
    'uniprot_non_amps_curated.fasta',
    'uniprot_non_amps.fasta',
)
NONAMP_METADATA_FILENAME = 'uniprot_non_amps_curated_metadata.json'


def parse_fasta(filepath):
    """Parse FASTA file, return list of (header, sequence) tuples."""
    entries = []
    header = None
    seq_lines = []

    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if header is not None and seq_lines:
                    entries.append((header, ''.join(seq_lines)))
                header = line[1:]
                seq_lines = []
            elif line:
                seq_lines.append(line.upper())
        if header is not None and seq_lines:
            entries.append((header, ''.join(seq_lines)))

    return entries


def filter_sequences(entries, min_len=10, max_len=100):
    """Filter sequences: valid AAs, length range, no ambiguous residues."""
    filtered = []
    for header, seq in entries:
        seq = seq.strip()
        if len(seq) < min_len or len(seq) > max_len:
            continue
        if not all(c in VALID_AA for c in seq):
            continue
        filtered.append((header, seq))
    return filtered


def remove_duplicates(entries):
    """Remove duplicate sequences."""
    seen = set()
    unique = []
    for header, seq in entries:
        if seq not in seen:
            seen.add(seq)
            unique.append((header, seq))
    return unique


def remove_overlap(non_amp_entries, amp_seqs_set):
    """Remove non-AMP entries whose sequence appears in AMP set."""
    return [(h, s) for h, s in non_amp_entries if s not in amp_seqs_set]


def resolve_nonamp_fasta_path(data_dir):
    for filename in NONAMP_FASTA_CANDIDATES:
        path = os.path.join(data_dir, filename)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"Could not find a UniProt negative FASTA in {data_dir}; expected one of {NONAMP_FASTA_CANDIDATES}"
    )


def load_nonamp_metadata(data_dir):
    metadata_path = os.path.join(data_dir, NONAMP_METADATA_FILENAME)
    if not os.path.exists(metadata_path):
        return {}, ''
    with open(metadata_path, 'r', encoding='utf-8') as handle:
        return json.load(handle), metadata_path


def estimate_hemolytic_risk(sequence):
    """
    Heuristic hemolytic risk estimation based on known properties.
    
    High hemolytic risk AMPs tend to have:
    - Very high hydrophobicity (>50% hydrophobic residues)
    - Very high net positive charge (>+7)
    - High leucine content (membrane-lytic helix formers)
    - Low selectivity (high hydrophobic moment)
    
    Returns: 0 (low risk) or 1 (high risk)
    
    Based on: Greco et al. (2020) "Correlation between hemolytic activity,
    cytotoxicity and systemic in vivo toxicity of synthetic antimicrobial peptides"
    and Plisson et al. (2020) "Machine learning-guided discovery and design
    of non-hemolytic peptides"
    """
    n = len(sequence)
    if n == 0:
        return 0

    hydrophobic = set("AILMFWVP")
    positive = set("RKH")

    hydro_frac = sum(1 for aa in sequence if aa in hydrophobic) / n
    pos_charge = sum(1 for aa in sequence if aa in positive)
    leu_frac = sequence.count('L') / n
    trp_frac = sequence.count('W') / n

    risk_score = 0.0
    risk_score += 2.0 * max(0, hydro_frac - 0.50)  # excess hydrophobicity
    risk_score += 0.15 * max(0, pos_charge - 6)      # excess charge
    risk_score += 1.5 * max(0, leu_frac - 0.15)      # excess leucine
    risk_score += 1.0 * max(0, trp_frac - 0.08)      # excess tryptophan
    risk_score += 0.02 * max(0, n - 40)               # longer peptides more toxic

    return 1 if risk_score > 0.25 else 0


def build_datasets(data_dir='../data', seed=42):
    """Build all datasets from real FASTA files."""
    rng = np.random.default_rng(seed)
    nonamp_metadata, nonamp_metadata_path = load_nonamp_metadata(data_dir)

    print("Loading APD3 AMPs...")
    amp_entries = parse_fasta(os.path.join(data_dir, 'apd3_natural_amps.fasta'))
    amp_entries = filter_sequences(amp_entries, min_len=10, max_len=100)
    amp_entries = remove_duplicates(amp_entries)
    print(f"  Valid AMPs after filtering: {len(amp_entries)}")

    nonamp_path = resolve_nonamp_fasta_path(data_dir)
    print(f"Loading UniProt non-AMPs from {os.path.basename(nonamp_path)}...")
    nonamp_entries = parse_fasta(nonamp_path)
    nonamp_entries = filter_sequences(nonamp_entries, min_len=10, max_len=100)
    nonamp_entries = remove_duplicates(nonamp_entries)

    amp_seqs = set(s for _, s in amp_entries)
    nonamp_entries = remove_overlap(nonamp_entries, amp_seqs)
    print(f"  Valid non-AMPs after filtering and dedup: {len(nonamp_entries)}")

    amp_seqs_list = [s for _, s in amp_entries]
    nonamp_seqs_list = [s for _, s in nonamp_entries]

    rng.shuffle(amp_seqs_list)
    rng.shuffle(nonamp_seqs_list)

    datasets = {}

    # 1. Balanced dataset (1:1)
    n_balanced = min(len(amp_seqs_list), 3000)
    bal_amps = amp_seqs_list[:n_balanced]
    bal_noamps = nonamp_seqs_list[:n_balanced]
    datasets['balanced'] = {
        'sequences': bal_amps + bal_noamps,
        'labels': [1]*n_balanced + [0]*n_balanced,
        'name': f'Balanced (1:1, n={2*n_balanced})'
    }
    print(f"  Balanced dataset: {n_balanced} AMPs + {n_balanced} non-AMPs")

    # 2. Imbalanced datasets
    n_amp_imb = min(len(amp_seqs_list), 1000)
    for ratio in [5, 10, 20]:
        n_neg = min(n_amp_imb * ratio, len(nonamp_seqs_list))
        actual_ratio = n_neg / n_amp_imb
        imb_amps = amp_seqs_list[:n_amp_imb]
        imb_noamps = nonamp_seqs_list[:n_neg]
        datasets[f'imbalanced_1:{ratio}'] = {
            'sequences': imb_amps + imb_noamps,
            'labels': [1]*n_amp_imb + [0]*n_neg,
            'name': f'Imbalanced (1:{ratio}, {n_amp_imb} AMPs + {n_neg} non-AMPs)'
        }
        print(f"  Imbalanced 1:{ratio}: {n_amp_imb} AMPs + {n_neg} non-AMPs")

    # 3. Hemolytic risk labels for AMPs
    hemo_labels = [estimate_hemolytic_risk(seq) for seq in amp_seqs_list[:n_balanced]]
    n_hemo = sum(hemo_labels)
    n_safe = n_balanced - n_hemo
    datasets['hemolysis'] = {
        'sequences': amp_seqs_list[:n_balanced],
        'labels': hemo_labels,
        'name': f'Hemolysis prediction ({n_hemo} high-risk, {n_safe} low-risk, n={n_balanced})'
    }
    print(f"  Hemolysis dataset: {n_hemo} high-risk + {n_safe} low-risk")

    # 4. Dual pipeline dataset: AMP + safe AMPs
    dual_seqs = bal_amps + bal_noamps
    amp_labels = [1]*n_balanced + [0]*n_balanced
    hemo_full = [estimate_hemolytic_risk(seq) if lab == 1 else -1
                 for seq, lab in zip(dual_seqs, amp_labels)]
    datasets['dual_pipeline'] = {
        'sequences': dual_seqs,
        'amp_labels': amp_labels,
        'hemo_labels': hemo_full,
        'name': f'Dual pipeline (n={2*n_balanced})'
    }

    # Save all datasets
    nonamp_source = 'UniProt Swiss-Prot reviewed short proteins'
    if os.path.basename(nonamp_path) == 'uniprot_non_amps_curated.fasta':
        nonamp_source = 'UniProt Swiss-Prot reviewed short proteins (curated annotation-exclusion set)'
    output = {
        'metadata': {
            'amp_source': 'APD3 (2024 natural AMPs, https://aps.unmc.edu)',
            'nonamp_source': nonamp_source,
            'nonamp_source_path': nonamp_path,
            'nonamp_metadata_path': nonamp_metadata_path,
            'nonamp_source_kind': nonamp_metadata.get('source_kind', 'legacy_local_fasta'),
            'nonamp_input_entries': nonamp_metadata.get('n_input_entries'),
            'nonamp_removed_by_annotation_filters': nonamp_metadata.get('n_removed_by_annotation_filters'),
            'nonamp_annotation_filter_counts': nonamp_metadata.get('annotation_filter_counts', {}),
            'total_amps_available': len(amp_seqs_list),
            'total_nonamps_available': len(nonamp_seqs_list),
            'seed': seed,
        }
    }
    for key, ds in datasets.items():
        info = {k: v for k, v in ds.items() if k != 'sequences'}
        info['n_samples'] = len(ds['sequences'])
        output[key] = info

    with open(os.path.join(data_dir, 'dataset_info.json'), 'w') as f:
        json.dump(output, f, indent=2)

    return datasets, amp_seqs_list, nonamp_seqs_list


if __name__ == '__main__':
    io_wrap = sys.stdout
    if hasattr(sys.stdout, 'buffer'):
        io_wrap = __import__('io').TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        sys.stdout = io_wrap

    datasets, amps, noamps = build_datasets()
    print(f"\nDatasets built successfully!")
    print(f"Total AMPs: {len(amps)}, Total non-AMPs: {len(noamps)}")

    print("\nAMP sequence length stats:")
    amp_lens = [len(s) for s in amps]
    print(f"  Mean: {np.mean(amp_lens):.1f}, Median: {np.median(amp_lens):.0f}, "
          f"Min: {min(amp_lens)}, Max: {max(amp_lens)}")
