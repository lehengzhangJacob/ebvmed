from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import DataStructs
import json
import numpy as np
import pandas as pd
from utils import reconstruct_from_sequence
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')  # Disable RDKit warnings
import os
import pickle
import syntheseus
from collections import defaultdict

def provide_route(path, algorithm_name='mcts'):
    rxns = []
    scores = []
    route = pickle.load(open(path, 'rb'))
    if algorithm_name == 'mcts':
        sorted_route = sorted(route, key=lambda x: x.creation_time)
        for i in range(len(sorted_route) - 1):
            reactant = [mol.smiles for mol in sorted_route[i+1].mols]
            product = [mol.smiles for mol in sorted_route[i].mols]
            real_reactant = [r for r in reactant if r not in product]
            real_product = [r for r in product if r not in reactant]
            rxn = '.'.join(real_reactant) + '>>' + '.'.join(real_product)
            score = sorted_route[i+1].data
            rxns.append(rxn)
            scores.append(score)
    else:
        for rxn in route:
            if isinstance(rxn, syntheseus.search.graph.and_or.AndNode):
                rxn = '.'.join([r.smiles for r in rxn.reaction.reactants]) + '>>' + rxn.reaction.product.smiles
                rxns.append(rxn)
            else:
                continue
    mols = []
    for rxn in rxns:
        reactant, product = rxn.split('>>')
        reactants = reactant.split('.')
        while len(reactants) < 3:
            reactants.append('*')
        mols += [Chem.MolFromSmiles(r) for r in reactants]
        mols.append(Chem.MolFromSmiles(product))
    return rxns, scores
    

def morgan_fingerprint(mol, radius=2, nBits=4096):
    """
    Calculate Morgan fingerprints for a given molecule.

    Parameters:
    mol (rdkit.Chem.Mol): The input molecule.
    radius (int): The radius of the Morgan fingerprint.
    nBits (int): The number of bits in the fingerprint.

    Returns:
    numpy.ndarray: The Morgan fingerprint as a bit vector.
    """
    if isinstance(mol, str):
        mol = Chem.MolFromSmiles(mol)
        if mol is None:
            raise ValueError("Invalid SMILES string provided.")
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nBits)

def recover_mol_from_edits(res):
    """
    A placeholder for your function that recovers molecules.
    This should return (edited_smiles, original_smiles).
    """
    try:
        from utils import reconstruct_from_sequence
        orig_mol = Chem.MolFromSmiles(res['smiles'])
        for idx, atom in enumerate(orig_mol.GetAtoms()):
            atom.SetAtomMapNum(idx + 1)
        orig_sml_mapped = Chem.MolToSmiles(orig_mol)
        
        result_dict = reconstruct_from_sequence(orig_sml_mapped, res['edits'])
        return result_dict['smiles'], res['smiles']
    except Exception:
        return None, res['smiles']

def get_result_and_calc_similarity(orig_pred_path, result_path, legend=""):
    # --- 1. Data loading and preprocessing ---

    predictions = defaultdict(list)
    orig_smls_total = set()

    with open(orig_pred_path, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            
            res = json.loads(line)
            orig_smls_total.add(res['smiles'])

            if not res.get('status'):
                continue

            edited_sml = None
            orig_sml = res['smiles']

            if 'edits' in res:
                if 'sml_mapped' not in res:
                    edited_sml, _ = recover_mol_from_edits(res)
                else:
                    edited_sml = reconstruct_from_sequence(res['sml_mapped'], res['edits'])['smiles']
            elif 'modified_smiles' in res:
                edited_sml = res['modified_smiles']
            
            # *** START OF FIX: Add chemical validity verification ***
            # Only consider it a valid candidate if edited_sml exists and can be parsed by RDKit
            if edited_sml and Chem.MolFromSmiles(edited_sml) is not None:
                predictions[orig_sml].append(edited_sml)
            # *** END OF FIX ***

    solved_smls_set = set()
    for d in os.listdir(result_path):
        stats_path = os.path.join(result_path, d, 'stats.json')
        if not os.path.exists(stats_path):
            continue
        
        try:
            with open(stats_path, 'r') as f:
                stats = json.load(f)
                if isinstance(stats.get('soln_time_rxn_model_calls'), int):
                    # Use CanonSmiles to ensure consistency
                    solved_smls_set.add(Chem.CanonSmiles(stats['smiles']))
        except (json.JSONDecodeError, KeyError, TypeError): # Added TypeError to catch potential RDKit errors
            continue

    # --- 2. Filter best solutions and calculate similarity ---

    best_similarities = []
    solved_orig_smls_set = set()
    total_solved_candidates = []
    for orig_sml, edited_sml_list in predictions.items():
        
        solved_candidates = []
        for edited_sml in edited_sml_list:
            try:
                # Use CanonSmiles again to ensure comparison accuracy
                if Chem.CanonSmiles(edited_sml) in solved_smls_set:
                    solved_candidates.append(edited_sml)
            except TypeError: # Catch error if edited_sml has issues again
                continue
        
        if not solved_candidates:
            continue

        total_solved_candidates.extend(solved_candidates)
        solved_orig_smls_set.add(orig_sml)
        
        best_sim_for_this_orig = -1.0
        fp_orig = morgan_fingerprint(orig_sml)
        
        if fp_orig is None:
            continue

        for candidate_sml in solved_candidates:
            fp_candidate = morgan_fingerprint(candidate_sml)
            if fp_candidate is None:
                continue
            
            sim = DataStructs.TanimotoSimilarity(fp_orig, fp_candidate)
            if sim > best_sim_for_this_orig:
                best_sim_for_this_orig = sim
        
        if best_sim_for_this_orig != -1.0:
            best_similarities.append(best_sim_for_this_orig)

    # --- 3. Result Report ---
    
    num_orig_total = len(orig_smls_total)
    # *** Modification: num_edited_valid now only counts chemically valid molecules ***
    num_edited_valid = sum(len(v) for v in predictions.values())
    num_orig_solved = len(solved_orig_smls_set)
    num_best_sims = len(best_similarities)

    print("--- Result Analysis Report (Chemical Validity Verification Added) ---")
    print(f"Total number of original molecules: {num_orig_total}")
    print(f"Number of original molecules with generated editing plans: {len(predictions)}")
    print(f"Total number of [chemically valid] editing plans generated: {num_edited_valid}")
    print(f"Number of original molecules successfully solved (Top-1 @ k): {num_orig_solved}")
    
    if num_orig_total > 0:
        solved_ratio = num_orig_solved / num_orig_total
        print(f"Success rate: {num_orig_solved}/{num_orig_total} = {solved_ratio:.2%}")
    else:
        print("Success rate: N/A (No original molecules)")

    if num_best_sims > 0:
        mean_sim = np.mean(best_similarities)
        std_sim = np.std(best_similarities)
        print(f"\nIn {num_best_sims} successful plans:")
        print(f"  Average highest similarity: {mean_sim:.3f} ± {std_sim:.3f}")

        for threshold in [0.5, 0.6, 0.7, 0.8, 0.9]:
            count = sum(1 for s in best_similarities if s > threshold)
            ratio = count / num_orig_total if num_orig_total > 0 else 0
            print(f"  Number of plans with similarity > {threshold:.1f} / Total original molecules: {count}/{num_orig_total} = {ratio:.2%}")
    else:
        print("\nNo solved molecules found, cannot calculate similarity statistics.")

    return predictions, total_solved_candidates