import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator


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


# ---------------------------------------------------------------------------
# Assignment 2: extended features
# ---------------------------------------------------------------------------

def calculate_backbone_features(mol):
    """
    Describe the repeat unit as a chain.

    In these SMILES the two '*' atoms mark where the repeat unit is connected
    to its neighbours. The shortest path between them is the polymer backbone;
    everything outside that path (excluding backbone rings) is side chain.
    """

    names = [
        "BackboneLength", "BackboneFraction", "BackboneAromaticFraction",
        "BackboneRingFraction", "BackboneHeteroFraction",
        "BackboneRotatableFraction", "SideChainAtoms", "NumAttachmentPoints"
    ]
    results = dict.fromkeys(names, np.nan)

    stars = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]
    results["NumAttachmentPoints"] = len(stars)

    if len(stars) < 2:
        return results

    path = Chem.GetShortestPath(mol, stars[0], stars[1])
    path_atoms = [mol.GetAtomWithIdx(i) for i in path if i not in stars]

    if not path_atoms:
        return results

    path_indices = {atom.GetIdx() for atom in path_atoms}

    # A ring crossed by the path belongs to the backbone as a whole.
    backbone = set(path_indices)
    for ring in mol.GetRingInfo().AtomRings():
        if len(path_indices.intersection(ring)) >= 2:
            backbone.update(ring)

    path_bonds = [
        mol.GetBondBetweenAtoms(a, b) for a, b in zip(path[:-1], path[1:])
    ]
    flexible_bonds = sum(
        bond.GetBondTypeAsDouble() == 1.0 and not bond.IsInRing()
        for bond in path_bonds
    )

    number_of_real_atoms = max(
        sum(atom.GetAtomicNum() > 1 for atom in mol.GetAtoms()), 1
    )
    length = len(path_atoms)

    results["BackboneLength"] = length
    results["BackboneFraction"] = length / number_of_real_atoms
    results["BackboneAromaticFraction"] = (
        sum(atom.GetIsAromatic() for atom in path_atoms) / length
    )
    results["BackboneRingFraction"] = (
        sum(atom.IsInRing() for atom in path_atoms) / length
    )
    results["BackboneHeteroFraction"] = (
        sum(atom.GetAtomicNum() != 6 for atom in path_atoms) / length
    )
    results["BackboneRotatableFraction"] = flexible_bonds / len(path_bonds)
    results["SideChainAtoms"] = number_of_real_atoms - len(backbone)

    return results


def cap_attachment_points(mol):
    """
    Replace the '*' atoms with carbon.

    RDKit has no charge or mass for '*', so partial-charge and BCUT2D
    descriptors are undefined for the raw repeat unit. A carbon cap imitates
    the bond to the neighbouring unit and makes them computable.
    """

    capped = Chem.RWMol(mol)
    for atom in capped.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetAtomicNum(6)
            atom.SetNoImplicit(False)

    capped = capped.GetMol()
    Chem.SanitizeMol(capped)
    return capped


def build_extended_features(smiles_series, fingerprint_size=1024, radius=2):
    """
    Build the Assignment 2 feature table: all RDKit 2D descriptors of the
    capped repeat unit, the backbone features and a Morgan count fingerprint
    ("fp_*" columns).
    """

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=fingerprint_size
    )
    descriptor_rows = []
    fingerprints = np.zeros((len(smiles_series), fingerprint_size), dtype=np.float32)

    for position, smiles in enumerate(smiles_series):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None

        if mol is None:
            descriptor_rows.append({})
            continue

        row = Descriptors.CalcMolDescriptors(
            cap_attachment_points(mol), missingVal=np.nan, silent=True
        )
        row.update(calculate_backbone_features(mol))
        descriptor_rows.append(row)
        fingerprints[position] = generator.GetCountFingerprintAsNumPy(mol)

    descriptors = pd.DataFrame(descriptor_rows, index=smiles_series.index)

    # Ipc grows exponentially with molecule size; the log keeps it usable.
    if "Ipc" in descriptors:
        descriptors["Ipc"] = np.log1p(descriptors["Ipc"].clip(lower=0))

    descriptors = descriptors.astype(float).replace([np.inf, -np.inf], np.nan)
    fingerprint_table = pd.DataFrame(
        fingerprints,
        index=smiles_series.index,
        columns=[f"fp_{i}" for i in range(fingerprint_size)]
    )

    return pd.concat([descriptors, fingerprint_table], axis=1)


def structure_groups(smiles_series):
    """
    Return one group key per polymer: the canonical SMILES without
    stereochemistry. Stereoisomers share a key, so a grouped
    cross-validation never places them on both sides of a split.
    """

    def key(smiles):
        mol = Chem.MolFromSmiles(smiles)
        return smiles if mol is None else Chem.MolToSmiles(mol, isomericSmiles=False)

    return smiles_series.map(key)
