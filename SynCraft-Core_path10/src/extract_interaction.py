import os
from subprocess import run, CalledProcessError
import xml.etree.ElementTree as ET
from rdkit import Chem
from rdkit.Chem import AllChem
from meeko import MoleculePreparation
# suppressing warnings from meeko
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module='meeko')
import json
from openbabel import openbabel
from loguru import logger
import tempfile
import uuid
from pathlib import Path

def run_docking(smiles_string: str, receptor_pdbqt: str, config_dir, output_dir: str = "docking_results"):
    """
    Automatically executes Vina docking for a given SMILES string.
    Returns the PDBQT file path of the best docking pose.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # --- 1. Prepare ligand ---
    mol = Chem.MolFromSmiles(smiles_string)
    if not mol:
        logger.error(f"RDKit cannot parse SMILES: {smiles_string}")
        return None
    
    mol = Chem.AddHs(mol) # Add hydrogen atoms
    try:
        AllChem.EmbedMolecule(mol)
        AllChem.MMFFOptimizeMolecule(mol) # Optimize conformation
    except:
        smiles_string = smiles_string.replace('@', '')  # Remove stereochemistry info
        mol = Chem.MolFromSmiles(smiles_string)
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol)
        AllChem.MMFFOptimizeMolecule(mol)
    
    ligand_name = f"ligand_{hash(smiles_string)}"
    ligand_pdbqt_path = os.path.join(output_dir, f"{ligand_name}.pdbqt")

    preparator = MoleculePreparation()
    preparator.prepare(mol)
    preparator.write_pdbqt_file(ligand_pdbqt_path)

    docking_output_path = os.path.join(output_dir, f"{ligand_name}_out.pdbqt")
    
    vina_executable = "../vina/vina"
    command = [
        vina_executable,
        "--config", config_dir,
        "--ligand", ligand_pdbqt_path,
        "--receptor", receptor_pdbqt,
        "--out", docking_output_path,
    ]
    
    logger.info(f"Running Vina for {smiles_string}...")
    try:
        run(command, check=True, capture_output=True, text=True)
    except CalledProcessError as e:
        logger.error(f"Vina docking failed: {e.stderr}")
        return None
            
    return docking_output_path


def analyze_interactions_with_plip(docked_ligand_pdbqt: str, receptor_pdb: str) -> list:
    """
    Analyzes interactions using the PLIP command line tool and extracts all types and ligand atom indices.
    """
    if not docked_ligand_pdbqt:
        return [], None

    output_dir = os.path.dirname(docked_ligand_pdbqt)
    # Create a unique run directory to avoid filename collisions when running concurrently
    run_id = uuid.uuid4().hex
    run_dir = os.path.join(output_dir, f"run_{run_id}")
    os.makedirs(run_dir, exist_ok=True)
    complex_pdb_path = os.path.join(run_dir, "plip_complex_input.pdb")
    print(complex_pdb_path)

    # try:
    # 1. Build mapping from PDB atom serial number to RDKit index
    serial_to_rdkit_idx = {}
    rdkit_idx_counter = 0
    base_idx = int(open(receptor_pdb,'r').read().splitlines()[-1].split()[1])
    with open(docked_ligand_pdbqt, 'r') as f_ligand:
        in_model = False
        for line in f_ligand:
            if line.startswith("MODEL 1"):
                in_model = True
                continue
            if line.startswith("ENDMDL") and in_model:
                break
            if in_model and (line.startswith("HETATM") or line.startswith("ATOM")):
                # In PDB format, atom serial number is in columns 7-11
                pdb_serial = int(line[6:11])
                serial_to_rdkit_idx[pdb_serial + base_idx] = rdkit_idx_counter
                rdkit_idx_counter += 1

    # 2. Build complex PDB file (write to unique run_dir to avoid conflicts)
    with open(complex_pdb_path, 'w') as f_out:
        with open(receptor_pdb, 'r') as f_receptor:
            for line in f_receptor:
                if line.strip().startswith('END'): break
                f_out.write(line)
        f_out.write("TER\n")
        # Reuse logic for reading ligand above
        with open(docked_ligand_pdbqt, 'r') as f_ligand:
            in_model = False
            for line in f_ligand:
                if line.startswith("MODEL 1"): in_model = True; continue
                if line.startswith("ENDMDL"): break
                if in_model and (line.startswith("HETATM") or line.startswith("ATOM")):
                    f_out.write("HETATM" + line[6:])
        f_out.write("END\n")

    # 3. Call PLIP
    # PLIP output directory is also placed under run_dir to avoid concurrency conflicts
    plip_out_dir = os.path.join(run_dir, "plip_results")
    command = ["plip", "-f", complex_pdb_path, "-x", "-o", plip_out_dir]
    run(command, check=True, capture_output=True, text=True)
    
    # PLIP generates a report.xml for each ligand found in the specified output directory
    report_xml_path = os.path.join(plip_out_dir, "report.xml")
    
    # 4. Generalized XML parsing
    tree = ET.parse(report_xml_path)
    root = tree.getroot()
    
    interactions = []
    
    # Define all interaction types to parse and their paths and tags in XML
    INTERACTION_PARSERS = {
        "hydrophobic": {"path": ".//hydrophobic_interactions/hydrophobic_interaction", "type": "Hydrophobic", "lig_atom_tag": "ligcarbonidx"},
        "hbond": {"path": ".//hydrogen_bonds/hydrogen_bond", "type": "HydrogenBond", "lig_atom_tag": "acceptoridx"},
        "hdonorbond": {"path": ".//hydrogen_bonds/hydrogen_bond", "type": "HydrogenBond", "lig_atom_tag": "donoridx"},
        "saltbridge": {"path": ".//salt_bridges/salt_bridge", "type": "SaltBridge", "lig_atom_tag": "lig_idx_list"},
        "pistacking": {"path": ".//pi_stacks/pi_stack", "type": "PiStacking", "lig_atom_tag": "lig_ring_atoms_idx/idx"},
        "pication": {"path": ".//pi_cation_interactions/pi_cation_interaction", "type": "PiCation", "lig_atom_tag": "lig_ring_atoms_idx/idx"},
        "halogen": {"path": ".//halogen_bonds/halogen_bond", "type": "HalogenBond", "lig_atom_tag": "don_idx"},
        "waterbridge": {"path": ".//water_bridges/water_bridge", "type": "WaterBridge", "lig_atom_tag": "ligatom_idx"},
        "metal": {"path": ".//metal_complexes/metal_complex", "type": "MetalComplex", "lig_atom_tag": "ligatom_idx"},
    }

    for config in INTERACTION_PARSERS.values():
        for interaction_node in root.findall(config["path"]):
            if len(interaction_node) == 0:
                continue
            res_info = f"{interaction_node.find('restype').text}{interaction_node.find('resnr').text}.{interaction_node.find('reschain').text}"
            try:
                lig_pdb_serials = [int(idx.text) for idx in interaction_node.findall(config["lig_atom_tag"])]
            except:
                lig_pdb_serials = []
                for indices in interaction_node.findall(config["lig_atom_tag"]):
                    lig_pdb_serials.extend([int(idx.text.strip()) for idx in indices.findall('idx')])

            # Use the previously built mapping to convert PDB serial numbers to 0-based RDKit indices
            lig_rdkit_indices = sorted(list(set([serial_to_rdkit_idx[s] for s in lig_pdb_serials if s in serial_to_rdkit_idx])))

            if not lig_rdkit_indices:
                if config["type"] != "HydrogenBond":  # Hydrogen bonds sometimes may not find donor/acceptor indices
                    print("Warning: Ligand atom indices not found, skipping this interaction.")
                    print(config)
                continue

            interactions.append({
                "type": config["type"],
                "residue": res_info,
                "ligand_atom_indices": lig_rdkit_indices # This is the 0-based index corresponding to the original SMILES
            })
    
    # Return interactions and the complex_pdb_path generated for this run (for subsequent parsing)
    return interactions, complex_pdb_path

    # except FileNotFoundError:
    #     logger.error("PLIP 命令未找到。请确保它已安装并在您的PATH中。")
    #     return [], None
    # except Exception as e:
    #     logger.error(f"PLIP 分析失败: {e}")
    #     if hasattr(e, 'stderr'):
    #         logger.error(f"PLIP stderr: {e.stderr}")
    #     return [], None
    
def read_pdbqt_with_smiles_template(complex_pdb_path: str, original_smiles: str) -> str:
    """
    Uses the original SMILES as a topological template to read coordinates from PDBQT.
    Ensures the resulting molecule has:
    1. Chemical properties (bond orders, charges, protonation) entirely from original_smiles.
    2. The first N atoms in atom order exactly match the order in the PDBQT file.
    3. 3D coordinates from PDBQT (docking conformation).
    """
    
    # ---------------------------------------------------------
    # Step 1: Extract PDBQT block and parse with OpenBabel (get correct elements and coordinates)
    # ---------------------------------------------------------
    obConversion = openbabel.OBConversion()
    obConversion.SetInAndOutFormats("pdbqt", "sdf")
    
    with open(complex_pdb_path, 'r') as f:
        content = f.read()
    
    if 'TER' not in content:
        return None
        
    ligand_block = content.split('TER')[-1].strip('\n')
    
    # Create temporary PDBQT file
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdbqt') as tmp_pdbqt:
        tmp_pdbqt_path = tmp_pdbqt.name
        tmp_pdbqt.write(ligand_block.encode('utf-8'))
        
    pdbqt_mol_raw = None
    try:
        mol_ob = openbabel.OBMol()
        if obConversion.ReadFile(mol_ob, tmp_pdbqt_path):
            sdf_string = obConversion.WriteString(mol_ob)
            # In this step we only want 3D coordinates and element types, don't care if bond orders are correct
            # sanitize=False is important to prevent RDKit from erroring due to bad bond orders in PDBQT
            pdbqt_mol_raw = Chem.MolFromMolBlock(sdf_string, sanitize=False, removeHs=False)
    finally:
        try:
            os.remove(tmp_pdbqt_path)
        except:
            pass

    if pdbqt_mol_raw is None:
        return None

    # ---------------------------------------------------------
    # Step 2: Prepare SMILES template molecule (Source of Truth)
    # ---------------------------------------------------------
    # Must add hydrogens because docking usually involves hydrogens and we need to match atoms
    template_mol = Chem.MolFromSmiles(original_smiles)
    if template_mol is None:
        return None
    template_mol = Chem.AddHs(template_mol)

    # ---------------------------------------------------------
    # Step 3: Substructure matching and reordering (The Magic Step)
    # ---------------------------------------------------------
    # Bond orders in PDBQT molecules are usually messy, direct matching might fail.
    # We construct a "lenient" query molecule that only matches element types, ignoring bond orders.
    
    # Copy PDBQT molecule for generating query
    pdbqt_query = Chem.Mol(pdbqt_mol_raw)
    for bond in pdbqt_query.GetBonds():
        bond.SetBondType(Chem.BondType.UNSPECIFIED) # Ignore bond type, only look at connectivity
    
    # Find match of pdbqt_query in template_mol
    # Note: PDBQT might be united atom model (missing non-polar hydrogens), so use SubstructMatch instead of ExactMatch
    if not template_mol.HasSubstructMatch(pdbqt_query):
        print("Warning: Original SMILES does not match PDBQT structure (possibly different atom count or chemical formula)")
        return None
        
    # Get matching index tuple
    # match_indices[i] means the i-th atom in PDBQT corresponds to which atom in template_mol
    match_indices = template_mol.GetSubstructMatch(pdbqt_query)
    
    # Construct new atom order:
    # [Matched atoms (in PDBQT order), Unmatched atoms (e.g. missing non-polar hydrogens)]
    all_indices = list(range(template_mol.GetNumAtoms()))
    unmatched_indices = [i for i in all_indices if i not in match_indices]
    new_order = list(match_indices) + unmatched_indices
    
    # Reorder: Generate final molecule object
    final_mol = Chem.RenumberAtoms(template_mol, new_order)

    # # ---------------------------------------------------------
    # # Step 4: Transplant coordinates
    # # ---------------------------------------------------------
    # conf = final_mol.GetConformer()
    # pdbqt_conf = pdbqt_mol_raw.GetConformer()
    
    # # Only need to iterate over PDBQT atom count, because first N atoms of final_mol are PDBQT atoms
    # for i in range(pdbqt_mol_raw.GetNumAtoms()):
    #     pos = pdbqt_conf.GetAtomPosition(i)
    #     conf.SetAtomPosition(i, pos)
        
    # ---------------------------------------------------------
    # Step 5 (Optional): Handle hydrogen atoms not present in PDBQT
    # ---------------------------------------------------------
    # For non-polar hydrogens missing in PDBQT, their current coordinates might be 0,0,0 or messy.
    # We can choose to simply leave them as is (usually doesn't affect calculation), or optimize their positions with RDKit.
    # Here we just do simple distance correction or return directly.

    for atom in final_mol.GetAtoms():
        if atom.GetAtomicNum() > 1:
            atom.SetAtomMapNum(atom.GetIdx() + 1)

    smiles = Chem.MolToSmiles(final_mol, isomericSmiles=True).replace('*.', '')
    smiles = Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=True)  # Normalize SMILES
    return smiles
    


def generate_interaction_prompt_for_smiles(smiles: str, receptor_pdbqt: str, receptor_analysis_pdb: str, vina_config: str):
    """
    End-to-end process: From SMILES to final list of interaction constraints.
    """
    docked_ligand_path = run_docking(smiles, receptor_pdbqt, vina_config)

    
    
    if not docked_ligand_path:
        logger.error(f"Docking process failed for molecule {smiles}, cannot perform interaction analysis.")
        return [], None

    interactions, complex_pdb_path = analyze_interactions_with_plip(docked_ligand_path, receptor_analysis_pdb)
    if not interactions:
        logger.error(f"Failed to get interaction info from PLIP, skipping molecule {smiles}.")
        return [], None

    docked_smiles = read_pdbqt_with_smiles_template(complex_pdb_path, smiles)

    return interactions, docked_smiles

def format_interactions_for_llm(interactions: list, smiles: str) -> str:
    """
    Converts the structured interaction list generated by PLIP into a high-quality natural language Prompt text.
    """
    if not interactions:
        return "No specific interactions were identified. Focus only on improving synthesizability based on general chemical principles."

    # --- Step 1: Aggregate information, group by atom index ---
    # { atom_idx: [list of interaction descriptions] }
    atom_centric_interactions = {}
    for inter in interactions:
        interaction_type = inter['type']
        residue = inter['residue']
        
        # Create more natural descriptions for different types of interactions
        if interaction_type == 'HydrogenBond':
            desc = f"forms a critical Hydrogen Bond with {residue}"
        elif interaction_type == 'Hydrophobic':
            desc = f"is involved in a key Hydrophobic interaction with {residue}"
        elif interaction_type == 'SaltBridge':
            desc = f"forms a crucial Salt Bridge with {residue}"
        elif interaction_type == 'PiStacking':
            desc = f"participates in Pi-Stacking with {residue}"
        elif interaction_type == 'PiCation':
            desc = f"forms a Pi-Cation interaction with {residue}"
        else:
            desc = f"has a {interaction_type} interaction with {residue}"

        # Assign description to each involved atom
        for atom_idx in inter['ligand_atom_indices']:
            if atom_idx not in atom_centric_interactions:
                atom_centric_interactions[atom_idx] = []
            atom_centric_interactions[atom_idx].append(desc)

    # --- Step 2: Build final Prompt text ---
    prompt_parts = [
        "CRITICAL BIOLOGICAL CONSTRAINTS:",
        "The following atoms from the source molecule are critical for binding to the target protein and you should be careful when modifying them. Only when they are really obstacles in synthesis can you remove them, and you should supply some similar group to compensentate for their rules. "
    ]
    
    # --- Step 3 (Optional but highly recommended): Add atom context ---
    # To let LLM better understand what "Atom 5" is, we can provide some context
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        # If SMILES is invalid, fallback to mode without context
        for atom_idx in sorted(atom_centric_interactions.keys()):
            # +1 because chemists and atom mapping numbers usually start from 1
            atom_map_num = atom_idx + 1
            descriptions = "; ".join(atom_centric_interactions[atom_idx])
            prompt_parts.append(f"- Atom with map number [{atom_map_num}] {descriptions}.")
    else:
        # SMILES is valid, add richer context
        for atom_idx in sorted(atom_centric_interactions.keys()):
            atom_map_num = atom_idx + 1
            for atom in mol.GetAtoms():
                if atom.GetAtomMapNum() == atom_map_num:
                    break
            atom_symbol = atom.GetSymbol()
            
            # Describe atom's local environment
            neighbors = [f"{n.GetSymbol()}:{n.GetAtomMapNum()}" for n in atom.GetNeighbors()]
            env_desc = f"(a {atom_symbol} atom connected to [{', '.join(neighbors)}])"
            
            descriptions = "; ".join(atom_centric_interactions[atom_idx])
            prompt_parts.append(f"- Atom with map number [{atom_map_num}] {env_desc} {descriptions}.")

    prompt_parts.append("\nYour proposed edits should be careful withthese critical atoms and should not interfere with their binding roles, if they have to be modified, please provide similar functional groups to compensate for their roles.")
    
    return "\n".join(prompt_parts)

def generate_docked_prompt_for_smiles(smiles: str, receptor_pdbqt='/home/jrli/syncraft/vina/3nup_clean.pdbqt', receptor_analysis_pdb="/home/jrli/syncraft/vina/3nup_analysis.pdb", vina_config='/home/jrli/syncraft/vina/3nup_config.txt'):
    """
    End-to-end process: From SMILES to final LLM Prompt text.
    """
    interactions, docked_smiles = generate_interaction_prompt_for_smiles(
        smiles, receptor_pdbqt, receptor_analysis_pdb, vina_config
    )
    
    if not interactions:
        return None, None

    llm_prompt_text = format_interactions_for_llm(interactions, docked_smiles)
    
    return llm_prompt_text, docked_smiles

# --- Usage Example ---
if __name__ == "__main__":
    
    if not os.path.exists("docking_results"):
        os.makedirs("docking_results")

    protein = '9KSA'
    receptor_file_for_docking = f"/home/jrli/syncraft/vina/{protein}_clean.pdbqt"
    receptor_file_for_analysis = f"/home/jrli/syncraft/vina/{protein}_analysis.pdb"
    vina_config_file = f"/home/jrli/syncraft/vina/{protein}_config.txt"

    test_smiles = 'O=C(O)c1c(Cl)cccc1Oc1ccc(F)cc1' # 8K2E

    key_interactions, docked_smiles = generate_interaction_prompt_for_smiles(
        test_smiles, 
        receptor_file_for_docking, 
        receptor_file_for_analysis,
        vina_config_file
    )

    if key_interactions:
        llm_prompt_text = format_interactions_for_llm(key_interactions, docked_smiles)
        
        print("--- Step 2: Natural Language Prompt generated for LLM ---")
        print(llm_prompt_text)
        print(docked_smiles)
        
    else:
        print(f"Failed to generate interaction constraints for molecule {test_smiles}.")

    # clean up temporary files like docking_results/plip_results/plipfixed* and docking_results/ligand_*
    for root, dirs, files in os.walk("docking_results/plip_results"):
        for file in files:
            if file.startswith("plipfixed"):
                os.remove(os.path.join(root, file))
    for file in os.listdir("docking_results"):
        if file.startswith("ligand_"):
            os.remove(os.path.join("docking_results", file))