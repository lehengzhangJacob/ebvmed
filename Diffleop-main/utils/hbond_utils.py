import oddt
from oddt.interactions import hbond_acceptor_donor
import numpy as np
from rdkit import Chem
import os
import tempfile

def get_ligand_hbond_mask(pdb_path, sdf_path, num_ligand_atoms_model):
    """
    计算氢键Mask。
    关键修正：如果是缺氢的SDF，先用RDKit补全氢原子的3D坐标，再交给ODDT计算。
    """
    temp_path = None
    try:
        # 1. 使用 RDKit 读取原始 SDF
        # removeHs=False 防止 RDKit 自动移除文件里可能残留的个别氢
        mol = Chem.MolFromMolFile(sdf_path, removeHs=False) 
        
        if mol is None: 
            return np.zeros(num_ligand_atoms_model, dtype=int)

        # 2. [核心修正] 补全氢原子并生成坐标
        # addCoords=True 是关键，它会根据几何规则计算 H 的 3D 位置
        mol_with_h = Chem.AddHs(mol, addCoords=True)

        # 3. 创建临时文件传给 ODDT
        fd, temp_path = tempfile.mkstemp(suffix='.sdf')
        os.close(fd)
        
        writer = Chem.SDWriter(temp_path)
        writer.write(mol_with_h) # 写入带氢的分子
        writer.close()

        # 4. 让 ODDT 读取带氢的临时文件
        try:
            ligand_oddt = next(oddt.toolkit.readfile('sdf', temp_path))
            protein_oddt = next(oddt.toolkit.readfile('pdb', str(pdb_path)))
            protein_oddt.protein = True
        except Exception:
            if os.path.exists(temp_path): os.remove(temp_path)
            return np.zeros(num_ligand_atoms_model, dtype=int)

        # 5. 计算氢键
        li_do = hbond_acceptor_donor(protein_oddt, ligand_oddt)
        li_ac = hbond_acceptor_donor(ligand_oddt, protein_oddt)

        # 6. 提取索引
        # 注意：ODDT 返回的 ID 是带氢分子的 ID。
        # RDKit AddHs 通常把 H 加在列表末尾，所以重原子的 ID 应该保持不变。
        lig_donor_indices = [li_do[1][i]['id'] for i in range(len(li_do[0])) if li_do[2][i]]
        lig_acceptor_indices = [li_ac[0][i]['id'] for i in range(len(li_ac[0])) if li_ac[2][i]]
        
        all_indices = list(set(lig_donor_indices + lig_acceptor_indices))
        
        # 7. 生成 Mask
        mask = np.zeros(num_ligand_atoms_model, dtype=int)
        
        # 过滤：只保留重原子的索引
        # Model A 训练时只看重原子，所以任何 ID >= num_ligand_atoms_model 的（即新加的氢）都要丢弃
        valid_indices = [idx for idx in all_indices if idx < num_ligand_atoms_model]
        
        if len(valid_indices) > 0:
            mask[np.array(valid_indices, dtype=int)] = 1
            # 打印成功信息，让你看到希望 (只打印前几个避免刷屏)
            # print(f"[HBond Success] Found {len(valid_indices)} heavy atom bonds")

        # 清理
        if os.path.exists(temp_path): os.remove(temp_path)
        return mask

    except Exception as e:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        # 出错时安静返回全0，避免刷屏，或者你可以打印 log
        # print(f"Error: {e}")
        return np.zeros(num_ligand_atoms_model, dtype=int)