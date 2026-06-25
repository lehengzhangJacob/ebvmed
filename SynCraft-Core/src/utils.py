from collections import deque
from rdkit import Chem
from rdkit.Chem import rdFMCS, rdchem
import torch
from rdkit.Chem import rdmolops  # noqa: F401 Convenient for explicit reference direction setting

# ------------------------------ Constants and Helpers ------------------------------

NEW_BASE_INDEX = 500  # All new atom indices >= 500

def _serialize_bond_type(bt: rdchem.BondType) -> str:
    s = str(bt).upper()
    if "AROMATIC" in s: return "AROMATIC"
    if "TRIPLE" in s: return "TRIPLE"
    if "DOUBLE" in s: return "DOUBLE"
    return "SINGLE"

def _deserialize_bond_type(name: str) -> rdchem.BondType:
    u = name.upper()
    if u == "AROMATIC": return rdchem.BondType.AROMATIC
    if u == "TRIPLE": return rdchem.BondType.TRIPLE
    if u == "DOUBLE": return rdchem.BondType.DOUBLE
    return rdchem.BondType.SINGLE

def _serialize_chiral_tag(chiral: rdchem.ChiralType):
    if chiral == rdchem.ChiralType.CHI_TETRAHEDRAL_CW: return "CW"
    if chiral == rdchem.ChiralType.CHI_TETRAHEDRAL_CCW: return "CCW"
    return None

def _deserialize_chiral_tag(tag: str) -> rdchem.ChiralType:
    if tag == "CW": return rdchem.ChiralType.CHI_TETRAHEDRAL_CW
    if tag == "CCW": return rdchem.ChiralType.CHI_TETRAHEDRAL_CCW
    return rdchem.ChiralType.CHI_UNSPECIFIED

def _serialize_bond_stereo(st: rdchem.BondStereo):
    name = st.name.upper()
    if name == "STEREOE": return "E"
    if name == "STEREOZ": return "Z"
    if name == "STEREOCIS": return "CIS"
    if name == "STEREOTRANS": return "TRANS"
    return None

def _deserialize_bond_stereo(code: str) -> rdchem.BondStereo:
    stereo_map = {"E": "STEREOE", "Z": "STEREOZ", "CIS": "STEREOCIS", "TRANS": "STEREOTRANS"}
    name = stereo_map.get(code.upper())
    if name:
        return getattr(rdchem.BondStereo, name)
    return rdchem.BondStereo.STEREONONE


# ------------------------------ IterativeMCSExtractor ------------------------------

class IterativeMCSExtractor:
    """
    Iteratively find the Maximum Common Substructure (MCS) to generate a self-contained editing sequence,
    used to convert molecule A to molecule B.
    """
    def __init__(self, smiles_a: str, smiles_b: str):
        mol_a = Chem.MolFromSmiles(smiles_a)
        mol_b = Chem.MolFromSmiles(smiles_b)
        if not mol_a or not mol_b:
            raise ValueError("Invalid SMILES input")
        self.smiles_a, self.smiles_b = smiles_a, smiles_b

        a_map_nums = [atom.GetAtomMapNum() for atom in mol_a.GetAtoms()]
        use_map_a = all(n > 0 for n in a_map_nums) and len(set(a_map_nums)) == len(a_map_nums)
        logical_idx_a = a_map_nums if use_map_a else list(range(mol_a.GetNumAtoms()))

        b_map_nums = [atom.GetAtomMapNum() for atom in mol_b.GetAtoms()]
        use_map_b = all(n > 0 for n in b_map_nums) and len(set(b_map_nums)) == len(b_map_nums)
        logical_idx_b = b_map_nums if use_map_b else list(range(mol_b.GetNumAtoms()))

        self.mol_a_orig = Chem.Mol(mol_a)
        for atom, lid in zip(self.mol_a_orig.GetAtoms(), logical_idx_a):
            atom.SetProp('orig_idx_a', str(lid))

        self.mol_b_orig = Chem.Mol(mol_b)
        for atom, lid in zip(self.mol_b_orig.GetAtoms(), logical_idx_b):
            atom.SetProp('orig_idx_b', str(lid))

        # Fix: Previous RemoveHs result was not saved (overwritten by local variable in loop)
        self.mol_a_orig = Chem.RemoveHs(self.mol_a_orig, sanitize=True)
        self.mol_b_orig = Chem.RemoveHs(self.mol_b_orig, sanitize=True)
        Chem.AssignStereochemistry(self.mol_a_orig, cleanIt=True, force=True)
        Chem.AssignStereochemistry(self.mol_b_orig, cleanIt=True, force=True)

        self.source_index_origin = 'atom_map_num' if use_map_a else 'enumeration'
        self.target_index_origin = 'atom_map_num' if use_map_b else 'enumeration'

    def _get_iterative_mcs_mapping(self) -> dict[int, int]:
        total_atom_map = {}
        mol_a_rem = Chem.RWMol(self.mol_a_orig)
        mol_b_rem = Chem.RWMol(self.mol_b_orig)
        while mol_a_rem.GetNumAtoms() > 0 and mol_b_rem.GetNumAtoms() > 0:
            params = rdFMCS.MCSParameters()
            params.AtomCompare = rdFMCS.AtomCompare.CompareElements
            params.BondCompare = rdFMCS.BondCompare.CompareOrder
            params.RingMatchesRingOnly = True
            res = rdFMCS.FindMCS([mol_a_rem, mol_b_rem], params)
            if res.numAtoms < 3: break
            mcs_core = Chem.MolFromSmarts(res.smartsString)
            if not mcs_core: break
            match_a, match_b = mol_a_rem.GetSubstructMatch(mcs_core), mol_b_rem.GetSubstructMatch(mcs_core)
            if not match_a or not match_b: break
            cur_map_a = {atom.GetIdx(): int(atom.GetProp('orig_idx_a')) for atom in mol_a_rem.GetAtoms()}
            cur_map_b = {atom.GetIdx(): int(atom.GetProp('orig_idx_b')) for atom in mol_b_rem.GetAtoms()}
            new_mapping, rm_a, rm_b = {}, set(), set()
            for a_i, b_i in zip(match_a, match_b):
                oa, ob = cur_map_a[a_i], cur_map_b[b_i]
                if oa not in total_atom_map and ob not in total_atom_map.values():
                    new_mapping[oa], rm_a, rm_b = ob, rm_a | {a_i}, rm_b | {b_i}
            if not new_mapping: break
            total_atom_map.update(new_mapping)
            for idx in sorted(list(rm_a), reverse=True): mol_a_rem.RemoveAtom(idx)
            for idx in sorted(list(rm_b), reverse=True): mol_b_rem.RemoveAtom(idx)
        return total_atom_map

    def _build_self_contained_edit_sequence(self, mol_a: Chem.Mol, mol_b: Chem.Mol, atom_map: dict[int,int]) -> list:
        seq = []
        
        # --- 1. Atom operations (delete, mutate, add) ---
        logic_a_all = {int(at.GetProp('orig_idx_a')) for at in mol_a.GetAtoms()}
        kept_a_logic = set(atom_map.keys())
        for idx in sorted(list(logic_a_all - kept_a_logic)):
            seq.append(('DEL_ATOM', idx))

        rev_b_to_a = {b: a for a, b in atom_map.items()}
        b_logic_all = {int(at.GetProp('orig_idx_b')) for at in mol_b.GetAtoms()}
        new_b_logic = sorted(list(b_logic_all - set(atom_map.values())))
        b_logic_to_newidx = {blog: NEW_BASE_INDEX + i for i, blog in enumerate(new_b_logic)}
        
        b_logic_to_atom = {int(at.GetProp('orig_idx_b')): at for at in mol_b.GetAtoms()}
        a_logic_to_atom = {int(at.GetProp('orig_idx_a')): at for at in mol_a.GetAtoms()}
        
        for a_logic, b_logic in sorted(atom_map.items()):
            if a_logic_to_atom[a_logic].GetSymbol() != b_logic_to_atom[b_logic].GetSymbol():
                seq.append(('MUTATE_ATOM', a_logic, b_logic_to_atom[b_logic].GetSymbol()))

        for blog in new_b_logic:
            seq.append(('ADD_ATOM', b_logic_to_newidx[blog], b_logic_to_atom[blog].GetSymbol()))

        def logical_resolver(b_logic):
            # Fix: Cannot use 'or', because 0 is a valid index but evaluates to False
            if b_logic in rev_b_to_a:
                return rev_b_to_a[b_logic]
            if b_logic in b_logic_to_newidx:
                return b_logic_to_newidx[b_logic]
            return None

        # --- 2. Bond operations (smart comparison) ---
        a_bonds_kept = {
            tuple(sorted((int(b.GetBeginAtom().GetProp('orig_idx_a')), int(b.GetEndAtom().GetProp('orig_idx_a'))))): _serialize_bond_type(b.GetBondType())
            for b in mol_a.GetBonds() if int(b.GetBeginAtom().GetProp('orig_idx_a')) in kept_a_logic and int(b.GetEndAtom().GetProp('orig_idx_a')) in kept_a_logic
        }
        b_bonds_mapped = {}
        for b in mol_b.GetBonds():
            bl1, bl2 = int(b.GetBeginAtom().GetProp('orig_idx_b')), int(b.GetEndAtom().GetProp('orig_idx_b'))
            # Only process bonds in B connected to mapped atoms or new atoms
            l1, l2 = logical_resolver(bl1), logical_resolver(bl2)
            if l1 is not None and l2 is not None:
                b_bonds_mapped[tuple(sorted((l1, l2)))] = _serialize_bond_type(b.GetBondType())
        
        # Compare bond sets
        for bond_key, a_type in a_bonds_kept.items():
            if bond_key not in b_bonds_mapped:
                seq.append(('DEL_BOND', bond_key[0], bond_key[1]))
        
        for bond_key, b_type in b_bonds_mapped.items():
            if bond_key not in a_bonds_kept:
                seq.append(('ADD_BOND', bond_key[0], bond_key[1], b_type))
            elif a_bonds_kept[bond_key] != b_type:
                seq.append(('CHANGE_BOND', bond_key[0], bond_key[1], b_type))

        # --- 3. Stereochemistry operations ---
        for b_atom in mol_b.GetAtoms():
            if (chiral_tag := _serialize_chiral_tag(b_atom.GetChiralTag())):
                if (final_idx := logical_resolver(int(b_atom.GetProp('orig_idx_b')))) is not None:
                    seq.append(('SET_CHIRAL', final_idx, chiral_tag))

        for bond in mol_b.GetBonds():
            if not (stereo := _serialize_bond_stereo(bond.GetStereo())): 
                continue
            bl1, bl2 = int(bond.GetBeginAtom().GetProp('orig_idx_b')), int(bond.GetEndAtom().GetProp('orig_idx_b'))
            l1, l2 = logical_resolver(bl1), logical_resolver(bl2)
            if l1 is None or l2 is None: 
                continue
            sa = bond.GetStereoAtoms()
            lsa1, lsa2 = (
                logical_resolver(int(mol_b.GetAtomWithIdx(sa[0]).GetProp('orig_idx_b'))),
                logical_resolver(int(mol_b.GetAtomWithIdx(sa[1]).GetProp('orig_idx_b')))
            ) if len(sa) == 2 else (None, None)
            # Key modification: Do not sort (l1, l2), preserve target molecule direction to avoid losing geometric reference
            seq.append(('SET_BOND_STEREO', l1, l2, stereo, lsa1, lsa2))
        
        seq.append(('STOP',))
        return seq

    def generate_editing_data(self):
        atom_map = self._get_iterative_mcs_mapping()
        if not atom_map: return None
        editing_sequence = self._build_self_contained_edit_sequence(self.mol_a_orig, self.mol_b_orig, atom_map)
        all_src_indices = [int(atom.GetProp('orig_idx_a')) for atom in self.mol_a_orig.GetAtoms()]
        delete_indices = sorted([idx for idx in all_src_indices if idx not in atom_map])
        delete_mask = [1 if idx in delete_indices else 0 for idx in all_src_indices]
        return {
            "input_smiles_a": self.smiles_a, "target_smiles_b": self.smiles_b, "editing_sequence": editing_sequence,
            "atom_map": atom_map, "deletion_data": {"atom_mask": torch.tensor(delete_mask, dtype=torch.long), "delete_indices": delete_indices},
            "index_meta": {"new_base": NEW_BASE_INDEX, "source_index_origin": self.source_index_origin, "target_index_origin": self.target_index_origin}
        }

# ------------------------------ Molecule Reconstructor ------------------------------

def reconstruct_from_sequence(smiles_a: str, editing_sequence: list, sanitize: bool = True, assign_stereo: bool = True):
    """
    Reconstruct the target molecule using only source molecule A and a self-contained editing sequence.
    Supported operations: DEL_ATOM, MUTATE_ATOM, ADD_ATOM, ADD_BOND, DEL_BOND, CHANGE_BOND, SET_CHIRAL, SET_BOND_STEREO, STOP
    """
    mol_a = Chem.MolFromSmiles(smiles_a)
    if mol_a is None: raise ValueError("Invalid input SMILES A")

    a_map_nums = [at.GetAtomMapNum() for at in mol_a.GetAtoms()]
    use_map = all(n > 0 for n in a_map_nums) and len(set(a_map_nums)) == len(a_map_nums)
    logic_indices = a_map_nums if use_map else list(range(mol_a.GetNumAtoms()))
    logic_to_atomIdx = {lid: atom.GetIdx() for lid, atom in zip(logic_indices, mol_a.GetAtoms())}
    
    # --- Phase 1: Build initial skeleton (based on A, but excluding deleted atoms) ---
    dels = {step[1] for step in editing_sequence if step and step[0] == 'DEL_ATOM'}
    rw = Chem.RWMol()
    logic_to_rw = {}
    
    kept_logic = [l for l in logic_indices if l not in dels]
    for l in kept_logic:
        atom_src = mol_a.GetAtomWithIdx(logic_to_atomIdx[l])
        
        # [Fix Start]: Not just Chem.Atom(Symbol)
        new_atom = Chem.Atom(atom_src.GetSymbol())
        new_atom.SetFormalCharge(atom_src.GetFormalCharge())   # Preserve charge
        new_atom.SetNumExplicitHs(atom_src.GetNumExplicitHs()) # Preserve explicit hydrogens (Critical fix!)
        new_atom.SetIsAromatic(atom_src.GetIsAromatic())       # Preserve aromaticity flag
        # [Fix End]
        
        logic_to_rw[l] = rw.AddAtom(new_atom)
    
    for bond in mol_a.GetBonds():
        l1, l2 = logic_indices[bond.GetBeginAtomIdx()], logic_indices[bond.GetEndAtomIdx()]
        if l1 in kept_logic and l2 in kept_logic:
            rw.AddBond(logic_to_rw[l1], logic_to_rw[l2], bond.GetBondType())

    # --- Phase 2: Apply all structural edits ---
    stereo_ops = []
    for step in editing_sequence:
        if not step: continue
        kind = step[0]
        # Structural operations
        if kind == 'MUTATE_ATOM':
            rw_idx = logic_to_rw.get(step[1])
            if len(step[2]) > 1 and 'H' in step[2]:
                step = ('MUTATE_ATOM', step[1], step[2].split('H')[0])
            if len(step[2]) > 1 and ('+' in step[2] or '-' in step[2]):
                step = ('MUTATE_ATOM', step[1], step[2].replace('+', '').replace('-', ''))
            if len(step[2]) == 1 and step[2].islower(): 
                step = ('MUTATE_ATOM', step[1], step[2].upper())
            if rw_idx is not None: rw.GetAtomWithIdx(rw_idx).SetAtomicNum(Chem.Atom(step[2]).GetAtomicNum())
        elif kind == 'ADD_ATOM':
            if len(step[2]) > 1 and 'H' in step[2]:
                step = ('MUTATE_ATOM', step[1], step[2].split('H')[0])
            if len(step[2]) > 1 and ('+' in step[2] or '-' in step[2]):
                step = ('MUTATE_ATOM', step[1], step[2].replace('+', '').replace('-', ''))
            if len(step[2]) == 1 and step[2].islower(): 
                step = ('MUTATE_ATOM', step[1], step[2].upper())
            logic_to_rw[step[1]] = rw.AddAtom(Chem.Atom(step[2]))
        elif kind == 'DEL_BOND':
            r1, r2 = logic_to_rw.get(step[1]), logic_to_rw.get(step[2])
            if r1 is not None and r2 is not None and rw.GetBondBetweenAtoms(r1, r2):
                rw.RemoveBond(r1, r2)
        elif kind == 'ADD_BOND':
            r1, r2 = logic_to_rw.get(step[1]), logic_to_rw.get(step[2])
            if r1 is not None and r2 is not None and not rw.GetBondBetweenAtoms(r1, r2) and r1 != r2:
                rw.AddBond(r1, r2, _deserialize_bond_type(step[3]))
        elif kind == 'CHANGE_BOND':
            r1, r2 = logic_to_rw.get(step[1]), logic_to_rw.get(step[2])
            if r1 is not None and r2 is not None and (bond := rw.GetBondBetweenAtoms(r1, r2)) and r1 != r2:
                bond.SetBondType(_deserialize_bond_type(step[3]))
        # Collect stereochemistry operations
        elif kind in ('SET_CHIRAL', 'SET_BOND_STEREO'):
            stereo_ops.append(step)

    mol = rw.GetMol()
    def fix_aromatic_nitrogen_hs(mol):
        mol.UpdatePropertyCache(strict=False)
        for atom in mol.GetAtoms():
            # Find atoms with atomic number=7 (N), aromatic, and explicit valence=2
            if atom.GetAtomicNum() == 7 and atom.GetIsAromatic() and atom.IsInRingSize(5):
                # make sure O is not in the ring
                all_rings = atom.GetOwningMol().GetRingInfo().AtomRings()
                in_five_ring = False
                for ring in all_rings:
                    if atom.GetIdx() in ring and len(ring) == 5:
                        in_five_ring = True
                        current_ring = ring
                        break
                if not in_five_ring:
                    continue
                if any(atom.GetOwningMol().GetAtomWithIdx(idx).GetAtomicNum() == 8 for idx in current_ring):
                    continue
                if any(atom.GetOwningMol().GetAtomWithIdx(idx).GetAtomicNum() == 16 for idx in current_ring):
                    continue
                # if one of the nitrogen on the ring has explicit H, skip
                if any(atom.GetOwningMol().GetAtomWithIdx(idx).GetAtomicNum() == 7 and atom.GetOwningMol().GetAtomWithIdx(idx).GetNumExplicitHs() > 0 for idx in current_ring):
                    continue
                # Calculate current connectivity (degree)
                degree = atom.GetDegree()
                charge = atom.GetFormalCharge()
                # Typical pyrrole/indole nitrogen: connected to 2 atoms, charge 0 -> Must add H to satisfy valence 3
                if degree == 2 and charge == 0:
                    neighbors = [nbr for nbr in atom.GetNeighbors()]
                    if all(nbr.GetIsAromatic() for nbr in neighbors) and all(nbr.GetAtomicNum() == 6 for nbr in neighbors):
                        atom.SetNumExplicitHs(1)
                
        # Update properties again
        mol.UpdatePropertyCache(strict=False)
        return mol
    # mol = fix_aromatic_nitrogen_hs(mol)
    if sanitize:
        try: Chem.SanitizeMol(mol)
        except Exception: pass
            
    # --- Phase 3: Apply stereochemistry ---
    for op in stereo_ops:
        if op[0] == 'SET_CHIRAL':
            rw_idx = logic_to_rw.get(op[1])
            if rw_idx is not None: mol.GetAtomWithIdx(rw_idx).SetChiralTag(_deserialize_chiral_tag(op[2]))
        elif op[0] == 'SET_BOND_STEREO':
            r1, r2 = logic_to_rw.get(op[1]), logic_to_rw.get(op[2])
            if r1 is not None and r2 is not None and (bond := mol.GetBondBetweenAtoms(r1, r2)):
                # Set reference atoms first, then stereo type (order reversed to avoid loss)
                if op[4] is not None and op[5] is not None:
                    rsa1, rsa2 = logic_to_rw.get(op[4]), logic_to_rw.get(op[5])
                    if rsa1 is not None and rsa2 is not None:
                        try:
                            bond.SetStereoAtoms(rsa1, rsa2)
                        except RuntimeError:
                            pass
                bond.SetStereo(_deserialize_bond_stereo(op[3]))

    if assign_stereo:
        # Ensure cache update before perception
        try:
            mol.UpdatePropertyCache(strict=False)
        except Exception:
            pass
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        try:
            Chem.SetDoubleBondNeighborDirections(mol)
            Chem.AssignStereochemistry(mol, cleanIt=False, force=False)
        except Exception:
            pass

    # --- Phase 4: Generate output ---
    smiles_plain = Chem.MolToSmiles(mol, isomericSmiles=True)
    mol_with_maps = Chem.Mol(mol)
    for logic_idx, rw_idx in logic_to_rw.items():
        mol_with_maps.GetAtomWithIdx(rw_idx).SetAtomMapNum(int(logic_idx))
    smiles_maps = Chem.MolToSmiles(mol_with_maps, isomericSmiles=True)
    
    return {"mol": mol, "smiles": smiles_plain, "smiles_with_maps": smiles_maps}


# ------------------------------ Manual Test ------------------------------
if __name__ == '__main__':
    def run_test(name, a_smi, b_smi, use_atom_maps=False):
        print(f"--- {name} ---")
        if use_atom_maps:
            mol = Chem.MolFromSmiles(a_smi)
            for i, atom in enumerate(mol.GetAtoms()): atom.SetAtomMapNum(i + 1)
            a_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
        
        extractor = IterativeMCSExtractor(a_smi, b_smi)
        data = extractor.generate_editing_data()
        
        if not data:
            print("Failed to generate editing data.")
            return

        print(f"Source (A): {data['input_smiles_a']}")
        print(f"Target (B): {data['target_smiles_b']}")
        print("Generated Editing sequence:")
        for step in data['editing_sequence']: print(f"  {step}")
        
        result = reconstruct_from_sequence(data['input_smiles_a'], data['editing_sequence'])
        
        print(f"Reconstructed SMILES: {result['smiles']}")
        print(f"Edited SMILES with maps: {result['smiles_with_maps']}")
        # print(f"Reconstructed with maps: {result['smiles_with_maps']}")
        
        target_smiles = Chem.MolToSmiles(Chem.MolFromSmiles(data['target_smiles_b']), isomericSmiles=True)
        is_valid = (result['smiles'] == target_smiles)
        print(f"Validation against target: {'OK' if is_valid else 'FAILED'}\n")
        assert is_valid

    # Test 1: Your example, verify non-redundancy of bond edits
    run_test("Test 1: Bond Diffing (Your Example)", a_smi="CCCCCCN", b_smi="CCCCOCCN", use_atom_maps=True)

    # Test 2: Complex ring structure, with atom map numbers
    run_test("Test 2: Complex Rings", a_smi="CCCOc1cccc(CNCn2cnc3cncnc32)c1", b_smi="CCCOc1cccc(CNCc2cccnc2)c1", use_atom_maps=True)
    
    # Test 3: Stereochemistry preservation - Chiral center inversion
    # run_test("Test 3: Stereochemistry - Chiral Inversion", a_smi="C=CCN1CCN(C[C@H](O)[C@H](O)[C@@H](OCC(C)C(=C)C(C)C#N)[C@H](C)O)CC1=O", b_smi="CC1(NC(=O)c2ccccc2O)CCC(O)CC1", use_atom_maps=True)
    
    print(reconstruct_from_sequence("[CH2:1]=[CH:2][CH2:3][N:4]1[CH2:5][CH2:6][N:7]([CH2:8][C@H:9]([OH:10])[C@H:11]([OH:12])[C@@H:13]([O:14][CH2:15][CH:16]([CH3:17])[C:18](=[CH2:19])[CH:20]([CH3:21])[C:22]#[N:23])[C@H:24]([CH3:25])[OH:26])[CH2:27][C:28]1=[O:29]", eval(f"""  [
  [
    "DEL_ATOM",
    16
  ],
  [
    "DEL_ATOM",
    17
  ],
  [
    "DEL_ATOM",
    18
  ],
  [
    "DEL_ATOM",
    19
  ],
  [
    "DEL_ATOM",
    20
  ],
  [
    "DEL_ATOM",
    21
  ],
  [
    "DEL_ATOM",
    22
  ],
  [
    "DEL_ATOM",
    23
  ],
  [
    "ADD_ATOM",
    500,
    "C"
  ],
  [
    "ADD_ATOM",
    501,
    "C"
  ],
  [
    "ADD_ATOM",
    502,
    "C"
  ],
  [
    "ADD_ATOM",
    503,
    "C"
  ],
  [
    "ADD_ATOM",
    504,
    "C"
  ],
  [
    "ADD_ATOM",
    505,
    "C"
  ],
  [
    "ADD_ATOM",
    506,
    "C"
  ],
  [
    "ADD_ATOM",
    507,
    "N"
  ],
  [
    "ADD_BOND",
    15,
    500,
    "SINGLE"
  ],
  [
    "ADD_BOND",
    500,
    501,
    "AROMATIC"
  ],
  [
    "ADD_BOND",
    501,
    502,
    "AROMATIC"
  ],
  [
    "ADD_BOND",
    502,
    503,
    "AROMATIC"
  ],
  [
    "ADD_BOND",
    503,
    504,
    "AROMATIC"
  ],
  [
    "ADD_BOND",
    504,
    505,
    "AROMATIC"
  ],
  [
    "ADD_BOND",
    505,
    500,
    "AROMATIC"
  ],
  [
    "ADD_BOND",
    503,
    506,
    "SINGLE"
  ],
  [
    "ADD_BOND",
    506,
    507,
    "TRIPLE"
  ],
  [
    "STOP"
  ]
]""")))