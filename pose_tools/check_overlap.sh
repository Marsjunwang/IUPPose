#!/bin/bash

# 检测 MegaDepth 训练集与测试集重合的脚本
# 
# 使用方法:
#   bash pose_tools/check_overlap.sh                    # 默认配置
#   bash pose_tools/check_overlap.sh 0.3 0.7            # 自定义 overlap
#   bash pose_tools/check_overlap.sh 0.3 1.0 no_train_list  # 禁用 train_list

# 设置 MegaDepth 根目录 (如果环境变量未设置)
if [ -z "$MEGADEPTH_ROOT" ]; then
    export MEGADEPTH_ROOT="/mnt/data/jun.wang03/xfeat_data"
fi

# 设置 overlap 过滤参数 (默认与训练保持一致)
MIN_OVERLAP=${1:-0.3}
MAX_OVERLAP=${2:-1.0}

# 设置 train_list 过滤参数
USE_TRAIN_LIST="--use_train_list"
if [ "$3" = "no_train_list" ]; then
    USE_TRAIN_LIST="--no_train_list"
fi

echo "使用 MEGADEPTH_ROOT: $MEGADEPTH_ROOT"
echo "Overlap 过滤范围: [$MIN_OVERLAP, $MAX_OVERLAP)"
if [ "$USE_TRAIN_LIST" = "--use_train_list" ]; then
    echo "Train List 过滤: 启用 (train_list.txt)"
else
    echo "Train List 过滤: 禁用 (使用所有场景)"
fi
echo ""

# 运行重合检测脚本
python pose_tools/check_megadepth_overlap.py \
    --megadepth_root "$MEGADEPTH_ROOT" \
    --output_file megadepth_overlap_report.txt \
    --min_overlap "$MIN_OVERLAP" \
    --max_overlap "$MAX_OVERLAP" \
    $USE_TRAIN_LIST

echo ""
echo "完成! 查看报告: megadepth_overlap_report.txt"
