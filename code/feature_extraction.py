"""
Multi-Scale Feature Extraction for Antimicrobial Peptide Sequences

Implements four levels of sequence-derived descriptors:
1. Amino Acid Composition (AAC) - 20 features
2. Dipeptide Composition (DPC) - 400 features
3. Physicochemical Properties (PCP) - 15 features
4. Pseudo Amino Acid Composition (PseAAC) - 20 + lambda features

Based on:
- Chou (2001) Prediction of protein cellular attributes using PseAAC
- Chen et al. (2018) iFeature: A Python package for extracting features from sequences
"""

import numpy as np

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")
HYDROPHOBIC = set("AILMFWVP")
POSITIVE = set("RKH")
NEGATIVE = set("DE")

AA_PROPERTIES = {
    'A': {'hydrophobicity': 0.62, 'charge': 0, 'mw': 89.1, 'pI': 6.00, 'flexibility': 0.36},
    'C': {'hydrophobicity': 0.29, 'charge': 0, 'mw': 121.2, 'pI': 5.07, 'flexibility': 0.35},
    'D': {'hydrophobicity': -0.90, 'charge': -1, 'mw': 133.1, 'pI': 2.77, 'flexibility': 0.51},
    'E': {'hydrophobicity': -0.74, 'charge': -1, 'mw': 147.1, 'pI': 3.22, 'flexibility': 0.50},
    'F': {'hydrophobicity': 1.19, 'charge': 0, 'mw': 165.2, 'pI': 5.48, 'flexibility': 0.31},
    'G': {'hydrophobicity': 0.48, 'charge': 0, 'mw': 75.0, 'pI': 5.97, 'flexibility': 0.54},
    'H': {'hydrophobicity': -0.40, 'charge': 0.5, 'mw': 155.2, 'pI': 7.59, 'flexibility': 0.32},
    'I': {'hydrophobicity': 1.38, 'charge': 0, 'mw': 131.2, 'pI': 6.02, 'flexibility': 0.46},
    'K': {'hydrophobicity': -1.50, 'charge': 1, 'mw': 146.2, 'pI': 9.74, 'flexibility': 0.47},
    'L': {'hydrophobicity': 1.06, 'charge': 0, 'mw': 131.2, 'pI': 5.98, 'flexibility': 0.40},
    'M': {'hydrophobicity': 0.64, 'charge': 0, 'mw': 149.2, 'pI': 5.74, 'flexibility': 0.30},
    'N': {'hydrophobicity': -0.78, 'charge': 0, 'mw': 132.1, 'pI': 5.41, 'flexibility': 0.46},
    'P': {'hydrophobicity': 0.12, 'charge': 0, 'mw': 115.1, 'pI': 6.30, 'flexibility': 0.51},
    'Q': {'hydrophobicity': -0.85, 'charge': 0, 'mw': 146.2, 'pI': 5.65, 'flexibility': 0.49},
    'R': {'hydrophobicity': -2.53, 'charge': 1, 'mw': 174.2, 'pI': 10.76, 'flexibility': 0.53},
    'S': {'hydrophobicity': -0.18, 'charge': 0, 'mw': 105.1, 'pI': 5.68, 'flexibility': 0.51},
    'T': {'hydrophobicity': -0.05, 'charge': 0, 'mw': 119.1, 'pI': 5.60, 'flexibility': 0.44},
    'V': {'hydrophobicity': 1.08, 'charge': 0, 'mw': 117.1, 'pI': 5.96, 'flexibility': 0.39},
    'W': {'hydrophobicity': 0.81, 'charge': 0, 'mw': 204.2, 'pI': 5.89, 'flexibility': 0.31},
    'Y': {'hydrophobicity': 0.26, 'charge': 0, 'mw': 181.2, 'pI': 5.66, 'flexibility': 0.42},
}

def compute_aac(sequence):
    """Amino Acid Composition: frequency of each amino acid."""
    n = len(sequence)
    if n == 0:
        return np.zeros(20)
    counts = np.zeros(20)
    for aa in sequence:
        if aa in AMINO_ACIDS:
            counts[AMINO_ACIDS.index(aa)] += 1
    return counts / n


def compute_dpc(sequence):
    """Dipeptide Composition: frequency of each amino acid pair."""
    n = len(sequence) - 1
    if n <= 0:
        return np.zeros(400)

    dipeptides = [a + b for a in AMINO_ACIDS for b in AMINO_ACIDS]
    dpc_map = {dp: i for i, dp in enumerate(dipeptides)}

    counts = np.zeros(400)
    for i in range(len(sequence) - 1):
        dp = sequence[i:i+2]
        if dp in dpc_map:
            counts[dpc_map[dp]] += 1

    return counts / n


def compute_physicochemical(sequence):
    """
    Physicochemical property descriptors (15 features):
    - Mean, std of hydrophobicity
    - Mean, std of molecular weight
    - Net charge
    - Charge density
    - Hydrophobic ratio
    - Amphipathicity index (simplified)
    - Isoelectric point estimate
    - Sequence length
    - Boman index (protein-protein binding potential)
    - Flexibility mean
    - Instability-related features
    - Aromaticity
    - Aliphatic index
    """
    n = len(sequence)
    if n == 0:
        return np.zeros(15)

    hydro_vals = []
    mw_vals = []
    charge_sum = 0.0
    flexibility_vals = []
    aromatic_count = 0
    aliphatic_count = 0

    for aa in sequence:
        if aa in AA_PROPERTIES:
            props = AA_PROPERTIES[aa]
            hydro_vals.append(props['hydrophobicity'])
            mw_vals.append(props['mw'])
            charge_sum += props['charge']
            flexibility_vals.append(props['flexibility'])
            if aa in 'FWY':
                aromatic_count += 1
            if aa in 'AILV':
                aliphatic_count += 1

    hydro = np.array(hydro_vals) if hydro_vals else np.array([0.0])
    mw = np.array(mw_vals) if mw_vals else np.array([0.0])
    flex = np.array(flexibility_vals) if flexibility_vals else np.array([0.0])

    hydrophobic_ratio = sum(1 for aa in sequence if aa in HYDROPHOBIC) / n
    positive_ratio = sum(1 for aa in sequence if aa in POSITIVE) / n
    negative_ratio = sum(1 for aa in sequence if aa in NEGATIVE) / n

    boman_index = sum(AA_PROPERTIES.get(aa, {}).get('hydrophobicity', 0) for aa in sequence) / n

    amphipathicity = 0.0
    if n >= 4:
        for i in range(n - 3):
            window = sequence[i:i+4]
            h_count = sum(1 for aa in window if aa in HYDROPHOBIC)
            p_count = sum(1 for aa in window if aa in POSITIVE or aa in NEGATIVE or aa in {'S','T','N','Q'})
            amphipathicity += abs(h_count - p_count)
        amphipathicity /= (n - 3)

    features = np.array([
        np.mean(hydro),          # 0: mean hydrophobicity
        np.std(hydro),           # 1: std hydrophobicity
        np.mean(mw),             # 2: mean molecular weight
        np.std(mw),              # 3: std molecular weight
        charge_sum,              # 4: net charge
        charge_sum / n,          # 5: charge density
        hydrophobic_ratio,       # 6: hydrophobic ratio
        amphipathicity,          # 7: amphipathicity index
        positive_ratio,          # 8: positive charge ratio
        float(n),                # 9: sequence length
        -boman_index,            # 10: Boman index (binding potential)
        np.mean(flex),           # 11: mean flexibility
        aromatic_count / n,      # 12: aromaticity
        aliphatic_count / n,     # 13: aliphatic index (ratio)
        negative_ratio,          # 14: negative charge ratio
    ])

    return features


def compute_pseaac(sequence, lamda=5):
    """
    Pseudo Amino Acid Composition (Type I PseAAC).
    Incorporates sequence-order information through correlation factors.

    Features: 20 AAC features + lamda correlation features
    """
    n = len(sequence)
    if n == 0:
        return np.zeros(20 + lamda)

    aac = compute_aac(sequence)

    h1 = np.array([AA_PROPERTIES.get(aa, {}).get('hydrophobicity', 0) for aa in sequence])
    h2 = np.array([AA_PROPERTIES.get(aa, {}).get('mw', 0) for aa in sequence])

    h1_mean = np.mean(h1) if len(h1) > 0 else 0
    h2_mean = np.mean(h2) if len(h2) > 0 else 0
    h1_std = np.std(h1) if len(h1) > 1 else 1.0
    h2_std = np.std(h2) if len(h2) > 1 else 1.0

    if h1_std < 1e-10:
        h1_std = 1.0
    if h2_std < 1e-10:
        h2_std = 1.0

    h1_norm = (h1 - h1_mean) / h1_std
    h2_norm = (h2 - h2_mean) / h2_std

    theta = np.zeros(lamda)
    for lag in range(1, lamda + 1):
        if lag >= n:
            break
        corr = 0.0
        count = 0
        for i in range(n - lag):
            corr += (h1_norm[i] - h1_norm[i + lag]) ** 2 + (h2_norm[i] - h2_norm[i + lag]) ** 2
            count += 1
        if count > 0:
            theta[lag - 1] = corr / (2.0 * count)

    w = 0.05
    denom = 1.0 + w * np.sum(theta)

    pseaac_features = np.concatenate([
        aac / denom,
        w * theta / denom
    ])

    return pseaac_features


def extract_all_features(sequence, lamda=5):
    """Extract all feature sets from a sequence."""
    aac = compute_aac(sequence)            # 20 features
    dpc = compute_dpc(sequence)            # 400 features
    pcp = compute_physicochemical(sequence) # 15 features
    pseaac = compute_pseaac(sequence, lamda) # 20 + lamda features

    return {
        'aac': aac,
        'dpc': dpc,
        'pcp': pcp,
        'pseaac': pseaac,
    }


def extract_feature_matrix(sequences, feature_set='all', lamda=5):
    """
    Extract feature matrix for a list of sequences.
    
    feature_set: 'aac', 'dpc', 'pcp', 'pseaac', 'aac+pcp', 'all'
    """
    all_features = []

    for seq in sequences:
        feats = extract_all_features(seq, lamda)

        if feature_set == 'aac':
            vec = feats['aac']
        elif feature_set == 'dpc':
            vec = feats['dpc']
        elif feature_set == 'pcp':
            vec = feats['pcp']
        elif feature_set == 'pseaac':
            vec = feats['pseaac']
        elif feature_set == 'aac+pcp':
            vec = np.concatenate([feats['aac'], feats['pcp']])
        elif feature_set == 'all':
            vec = np.concatenate([feats['aac'], feats['dpc'], feats['pcp'], feats['pseaac']])
        else:
            raise ValueError(f"Unknown feature_set: {feature_set}")

        all_features.append(vec)

    return np.array(all_features)


def get_feature_names(feature_set='all', lamda=5):
    """Get feature names for a given feature set."""
    names = {
        'aac': [f'AAC_{aa}' for aa in AMINO_ACIDS],
        'dpc': [f'DPC_{a}{b}' for a in AMINO_ACIDS for b in AMINO_ACIDS],
        'pcp': ['HydroMean', 'HydroStd', 'MWMean', 'MWStd', 'NetCharge',
                'ChargeDensity', 'HydroRatio', 'Amphipathicity', 'PosChargeRatio',
                'SeqLength', 'BomanIndex', 'Flexibility', 'Aromaticity',
                'AliphaticIndex', 'NegChargeRatio'],
        'pseaac': [f'PseAAC_{aa}' for aa in AMINO_ACIDS] + [f'Theta_{i+1}' for i in range(lamda)],
    }

    if feature_set in names:
        return names[feature_set]
    elif feature_set == 'aac+pcp':
        return names['aac'] + names['pcp']
    elif feature_set == 'all':
        return names['aac'] + names['dpc'] + names['pcp'] + names['pseaac']
    return []


if __name__ == '__main__':
    test_amp = "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK"
    test_non = "MTEYKLVVVGAGGVGKSALTIQLIQ"

    print(f"AMP sequence ({len(test_amp)} aa): {test_amp}")
    print(f"Non-AMP sequence ({len(test_non)} aa): {test_non}")

    for name, seq in [("AMP", test_amp), ("Non-AMP", test_non)]:
        feats = extract_all_features(seq)
        print(f"\n{name} Features:")
        print(f"  AAC dim: {feats['aac'].shape[0]}")
        print(f"  DPC dim: {feats['dpc'].shape[0]}")
        print(f"  PCP dim: {feats['pcp'].shape[0]}")
        print(f"  PseAAC dim: {feats['pseaac'].shape[0]}")
        pcp = feats['pcp']
        print(f"  Net charge: {pcp[4]:.1f}")
        print(f"  Hydrophobic ratio: {pcp[6]:.3f}")
        print(f"  Mean hydrophobicity: {pcp[0]:.3f}")
