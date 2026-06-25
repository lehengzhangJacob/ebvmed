#!/bin/bash

# 设置 GPU 设备 ID
DEVICE="cuda:0"
# 设置默认输出根目录 
OUT_DIR="./outputs"


for anchor in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34
do
    echo "========================================================"
    echo "Processing Anchor ID: $anchor (Updating to 5 samples)"
    echo "========================================================"
    
    # 获取格式化后的 ID (例如 0 变成 000, 5 变成 005)，用于匹配 Python 生成的目录名
    ANCHOR_STR=$(printf "%03d" $anchor)

    # ---------------------------------------------------------
    # 1. Case 3 (对应 Dec3 / A链)
    # ---------------------------------------------------------
    CONFIG_NAME="sampling_dec_for_case3"

    # Python 内部会检测已有的 sdf 文件
    python -W ignore scripts/sample_for_case.py configs/${CONFIG_NAME}.yml \
        -i $anchor \
        --device $DEVICE \
        --type dec \
        --protein_filename ./data/case/dec3/8dlf_1.pdb \
        --ligand_filename ./data/case/dec3/vk-1727-2.sdf \
        --anchor_id_given_1 $anchor

    # ---------------------------------------------------------
    # 2. Case 3_1 (对应 Dec3_1 / B链)
    # ---------------------------------------------------------
    CONFIG_NAME="sampling_dec_for_case3_1"

    python -W ignore scripts/sample_for_case.py configs/${CONFIG_NAME}.yml \
        -i $anchor \
        --device $DEVICE \
        --type dec \
        --protein_filename ./data/case/dec3_1/8dlf_1.pdb \
        --ligand_filename ./data/case/dec3_1/vk-1727-3.sdf \
        --anchor_id_given_1 $anchor

    # ---------------------------------------------------------
    # 3. Case 3_2 (对应 Dec3_2 / C链)
    # ---------------------------------------------------------
    CONFIG_NAME="sampling_dec_for_case3_2"
    python -W ignore scripts/sample_for_case.py configs/${CONFIG_NAME}.yml \
        -i $anchor \
        --device $DEVICE \
        --type dec \
        --protein_filename ./data/case/dec3_2/8dlf_1.pdb \
        --ligand_filename ./data/case/dec3_2/vk-1727-4.sdf \
        --anchor_id_given_1 $anchor

    # ---------------------------------------------------------
    # 4. Case 3_3 (对应 Dec3_3 / D链)
    # ---------------------------------------------------------
    CONFIG_NAME="sampling_dec_for_case3_3"

    python -W ignore scripts/sample_for_case.py configs/${CONFIG_NAME}.yml \
        -i $anchor \
        --device $DEVICE \
        --type dec \
        --protein_filename ./data/case/dec3_3/8dlf_1.pdb \
        --ligand_filename ./data/case/dec3_3/vk-1727-5.sdf \
        --anchor_id_given_1 $anchor

done

echo "所有锚点任务执行完毕！"

