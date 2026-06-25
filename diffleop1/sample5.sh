#!/bin/bash

# 设置 GPU 设备 ID
DEVICE="cuda:0"
# 设置输出根目录
OUT_ROOT="./outputs"

# 循环所有锚点
for anchor in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34
do
    echo "========================================================"
    echo "Processing Anchor ID: $anchor (Updating to 5 samples)"
    echo "========================================================"
    
    # 格式化锚点ID
    ANCHOR_STR=$(printf "%03d" $anchor)

    # -------------------------------------------------------
    # 1. Case 5
    # -------------------------------------------------------
    CONFIG_NAME="sampling_dec_for_case5"
    # 【注意】删除了 if [ -f ... ] 的判断，直接运行 Python
    # Python 内部会检测已有的 sdf 文件，自动从第 2 号开始生成第 3 个
    python -W ignore scripts/sample_for_case.py configs/${CONFIG_NAME}.yml \
        -i $anchor \
        --device $DEVICE \
        --type dec \
        --protein_filename ./data/case/dec5/8dlf_1.pdb \
        --ligand_filename ./data/case/dec5/vk-2019-2.sdf \
        --anchor_id_given_1 $anchor

    # -------------------------------------------------------
    # 2. Case 5_1
    # -------------------------------------------------------
    CONFIG_NAME="sampling_dec_for_case5_1"
    python -W ignore scripts/sample_for_case.py configs/${CONFIG_NAME}.yml \
        -i $anchor \
        --device $DEVICE \
        --type dec \
        --protein_filename ./data/case/dec5_1/8dlf_1.pdb \
        --ligand_filename ./data/case/dec5_1/vk-2019-3.sdf \
        --anchor_id_given_1 $anchor

    # -------------------------------------------------------
    # 3. Case 5_2
    # -------------------------------------------------------
    CONFIG_NAME="sampling_dec_for_case5_2"
    python -W ignore scripts/sample_for_case.py configs/${CONFIG_NAME}.yml \
        -i $anchor \
        --device $DEVICE \
        --type dec \
        --protein_filename ./data/case/dec5_2/8dlf_1.pdb \
        --ligand_filename ./data/case/dec5_2/vk-2019-4.sdf \
        --anchor_id_given_1 $anchor

    # -------------------------------------------------------
    # 4. Case 5_3
    # -------------------------------------------------------
    CONFIG_NAME="sampling_dec_for_case5_3"
    python -W ignore scripts/sample_for_case.py configs/${CONFIG_NAME}.yml \
        -i $anchor \
        --device $DEVICE \
        --type dec \
        --protein_filename ./data/case/dec5_3/8dlf_1.pdb \
        --ligand_filename ./data/case/dec5_3/vk-2019-5.sdf \
        --anchor_id_given_1 $anchor

done

echo "补充生成任务执行完毕！"