import numpy as np
import pandas as pd
from rdkit import Chem


def calculate_descriptors(smiles, selected_descriptors):
    """Convert one SMILES string into the selected RDKit descriptors."""

    if not isinstance(smiles, str) or not smiles.strip():
        return {name: np.nan for name in selected_descriptors}

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return {name: np.nan for name in selected_descriptors}

    results = {}

    for name, descriptor_function in selected_descriptors.items():
        try:
            results[name] = descriptor_function(mol)
        except Exception:
            results[name] = np.nan

    return results


def build_descriptor_dataframe(smiles_series, selected_descriptors):
    """Calculate molecular descriptors for a series of SMILES strings."""

    rows = [
        calculate_descriptors(smiles, selected_descriptors)
        for smiles in smiles_series
    ]

    return pd.DataFrame(
        rows,
        index=smiles_series.index,
        columns=list(selected_descriptors.keys())
    )
