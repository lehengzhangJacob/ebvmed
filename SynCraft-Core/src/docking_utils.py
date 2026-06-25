import os
import re
import tempfile
from subprocess import run, CalledProcessError
from typing import Optional, Tuple, List
import shutil

from rdkit import Chem
from rdkit.Chem import AllChem
from meeko import MoleculePreparation
from loguru import logger

def _process_pdbqt_to_pdb(pdbqt_text: str, start_atom_index: int = 1) -> Tuple[List[str], int]:
    """
    A more robust helper function that converts PDBQT format text content into a list of PDB format lines.
    It renumbers atom serial numbers to be consecutive starting from `start_atom_index`.
    
    Args:
        pdbqt_text (str): Text in PDBQT format.
        start_atom_index (int): Starting atom serial number.

    Returns:
        Tuple[List[str], int]: A tuple containing the list of PDB format lines and the next available atom serial number.
    """
    pdb_lines = []
    current_atom_index = start_atom_index
    
    for line in pdbqt_text.splitlines():
        # Only process atom records, ignore Vina metadata
        if line.startswith("ATOM") or line.startswith("HETATM"):
            # PDB format requires atom serial number to be right-aligned, occupying 5 characters
            atom_serial_str = str(current_atom_index).rjust(5)
            
            # Reconstruct line: Record type (6) + New serial (5) + Original content starting from column 12 (to 78)
            # line[0:6] is "ATOM  " or "HETATM"
            # line[11:78] contains atom name, residue info, coordinates, etc.
            new_line = line[0:6] + atom_serial_str + line[11:78]
            pdb_lines.append(new_line.rstrip())
            current_atom_index += 1
        # Keep chain terminator
        elif line.startswith("TER"):
            pdb_lines.append("TER")
            
    return pdb_lines, current_atom_index


def dock_and_get_score(
    smiles: str,
    receptor_pdbqt: str,
    config_file: str,
    vina_executable: str = "/home/jrli/syncraft/vina/vina",
    save_path: Optional[str] = None,
    receptor_pdb: Optional[str] = None,
) -> Optional[float]:
    """
    Automates Vina docking for a SMILES string and returns the best binding affinity score.

    Args:
        smiles (str): SMILES string of the molecule to dock.
        receptor_pdbqt (str): Path to the target protein PDBQT file.
        config_file (str): Path to Vina configuration file, must contain search box info
                           (center_x/y/z, size_x/y/z).
        vina_executable (str, optional): Name or path of the Vina executable.
                                         Defaults to "vina". Can be changed to "vina_gpu", etc.
        save_path (Optional[str], optional): If provided, saves all docking poses combined with the protein
                                             into a multi-model PDB file at this path.
                                             Defaults to None.
        receptor_pdb (Optional[str], optional): Path to the original, cleaner receptor PDB file.
                                                If provided, this file will be used to build the final complex.
                                                Defaults to None.

    Returns:
        Optional[float]: The best docking score calculated by Vina (unit: kcal/mol).
                         Returns None if any step fails.
    """
    # --- 0. Input validation ---
    if not os.path.exists(receptor_pdbqt):
        logger.error(f"Receptor file not found: {receptor_pdbqt}")
        return None
    if not os.path.exists(config_file):
        logger.error(f"Vina config file not found: {config_file}")
        return None

    # Use a temporary directory to manage all generated files, ensuring automatic cleanup on function exit or error
    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            # --- 1. Prepare ligand PDBQT file ---
            mol = Chem.MolFromSmiles(smiles)
            if not mol:
                logger.warning(f"Cannot build molecule from SMILES: {smiles}")
                return None
            
            mol = Chem.AddHs(mol)
            AllChem.EmbedMolecule(mol, AllChem.ETKDGv3()) # Use ETKDG algorithm to generate 3D conformation

            ligand_pdbqt_path = os.path.join(temp_dir, "ligand.pdbqt")

            preparator = MoleculePreparation()
            preparator.prepare(mol)
            preparator.write_pdbqt_file(ligand_pdbqt_path)

            # --- 2. Run Vina docking ---
            docking_output_path = os.path.join(temp_dir, "ligand_out.pdbqt")
            log_path = os.path.join(temp_dir, "vina_log.txt")

            command = [
                vina_executable,
                "--config", config_file,
                "--receptor", receptor_pdbqt,
                "--ligand", ligand_pdbqt_path,
                "--out", docking_output_path,
            ]

            logger.info(f"Running docking for molecule '{smiles}...'")
            print(command)
            result = run(command, check=True, capture_output=True, text=True)
            log_content = result.stdout

            match = re.search(r"^\s+1\s+([-\d\.]+)", log_content, re.MULTILINE)
            
            if match:
                best_score = float(match.group(1))
                logger.success(f"Docking successful! Best score: {best_score} kcal/mol")

                if save_path:
                    try:
                        # 1. Prepare receptor PDB lines and next atom start index
                        receptor_pdb_lines = []
                        next_atom_idx = 1
                        if receptor_pdb and os.path.exists(receptor_pdb):
                            logger.info(f"Using provided original PDB file for splicing: {receptor_pdb}")
                            with open(receptor_pdb, 'r') as f:
                                receptor_content = f.read()
                            max_atom_id = 0
                            clean_lines = []
                            for line in receptor_content.splitlines():
                                if line.startswith("ATOM") or line.startswith("HETATM"):
                                    clean_lines.append(line)
                                    try:
                                        atom_id = int(line[6:11])
                                        if atom_id > max_atom_id: max_atom_id = atom_id
                                    except (ValueError, IndexError): pass
                            receptor_pdb_lines = clean_lines
                            next_atom_idx = max_atom_id + 1
                        else:
                            logger.info("Original PDB file not provided, converting receptor structure from PDBQT.")
                            with open(receptor_pdbqt, 'r') as f:
                                receptor_pdbqt_content = f.read()
                            receptor_pdb_lines, next_atom_idx = _process_pdbqt_to_pdb(receptor_pdbqt_content)

                        # 2. Read all docking poses
                        with open(docking_output_path, 'r') as f:
                            ligand_poses_content = f.read()
                        
                        # 3. Extract all poses (MODEL ... ENDMDL blocks)
                        pose_blocks = re.findall(r"MODEL\s+\d+.*?ENDMDL", ligand_poses_content, re.DOTALL)
                        if not pose_blocks:
                            # If no MODEL block found, maybe only one pose, treat whole file as one block
                            if "ATOM" in ligand_poses_content or "HETATM" in ligand_poses_content:
                                logger.warning("No 'MODEL' block found in docking output, treating entire ligand file as single pose.")
                                pose_blocks = [ligand_poses_content]

                        # 4. Create complex for each pose and combine into multi-model PDB
                        all_complex_lines = []
                        for i, pose_pdbqt in enumerate(pose_blocks):
                            model_num = i + 1
                            all_complex_lines.append(f"MODEL        {model_num}")
                            
                            # Add receptor
                            all_complex_lines.extend(receptor_pdb_lines)
                            all_complex_lines.append("TER")
                            
                            # Add and renumber ligand
                            ligand_pdb_lines, _ = _process_pdbqt_to_pdb(pose_pdbqt, start_atom_index=next_atom_idx)
                            all_complex_lines.extend(ligand_pdb_lines)
                            
                            all_complex_lines.append("ENDMDL")

                        # 5. Write to target file
                        if all_complex_lines:
                            with open(save_path, 'w') as f:
                                f.write("\n".join(all_complex_lines))
                            logger.info(f"Protein-ligand complex PDB file with {len(pose_blocks)} poses saved to: {save_path}")
                        else:
                            logger.warning("No valid ligand poses found for saving.")

                    except Exception as e:
                        logger.error(f"Failed to save PDB complex file to {save_path}: {e}")

                return best_score
            else:
                logger.warning("Docking score not found in Vina log.")
                return None

        except (CalledProcessError, FileNotFoundError) as e:
            logger.error(f"Vina execution failed: {e}")
            if hasattr(e, 'stderr'): logger.error(f"Vina error message: {e.stderr}")
            return None
        except Exception as e:
            logger.error(f"Unknown error occurred while processing molecule '{smiles}': {e}")
            return None

# ==============================================================================
# Usage Example
# ==============================================================================
if __name__ == "__main__":
    # --- Preparation: Create a dummy target and config file for testing ---
    # In actual usage, you need to provide real target and config files
    
    # 1. Create a dummy target PDBQT file
    receptor_filename_pdbqt = "/home/jrli/syncraft/vina/7YDX_clean.pdbqt"
    # Assume we have a corresponding original PDB file
    receptor_filename_pdb = "/home/jrli/syncraft/vina/7YDX_clean.pdb" # Assume this file exists
    # 2. Create a Vina config file
    config_filename = "/home/jrli/syncraft/vina/7YDX_config.txt"
    # --- Test function ---
    
    # A famous drug molecule SMILES (Imatinib)
    imatinib_smiles = "CCOc1ccn2c(-c3ccnc(NC(=O)CC(C)c4ccccc4OC)n3)ccc2n1"
    
    # Ensure Vina is installed on your system and 'vina' command is available
    print("\n--- Testing a valid molecule (and saving as multi-model PDB complex) ---")
    try:
        output_complex_path = None # "./7YDX_7_1.pdb" # Note extension is .pdb
        score = dock_and_get_score(
            smiles=imatinib_smiles,
            receptor_pdbqt=receptor_filename_pdbqt,
            config_file=config_filename,
            save_path=output_complex_path,
            receptor_pdb=receptor_filename_pdb # Pass original PDB path
        )
        if score is not None:
            print(f"\nFinal Result: Docking score for Imatinib is {score} kcal/mol")
            if os.path.exists(output_complex_path):
                print(f"Multi-model docking complex PDB file saved to: {output_complex_path}")
        else:
            print("\nFinal Result: Docking failed. Please check if Vina is correctly installed and in system path, and if input files are correct.")
    except Exception as e:
        print(f"Error occurred: {e}")
