#!/usr/bin/env python3
"""
检测 MegaDepth 训练集与 MegaDepth1500 测试集之间的图像对重合

支持 overlap score 过滤，与训练时的配置保持一致。

用法:
    # 使用默认 overlap 过滤 [0.3, 1.0)
    python pose_tools/check_megadepth_overlap.py \
        --megadepth_root $MEGADEPTH_ROOT \
        --output_file overlap_report.txt
    
    # 自定义 overlap 过滤范围
    python pose_tools/check_megadepth_overlap.py \
        --megadepth_root $MEGADEPTH_ROOT \
        --min_overlap 0.3 \
        --max_overlap 0.7
"""

import os
import sys
import json
import glob
import argparse
from pathlib import Path
from typing import Set, Tuple, Dict, List
import numpy as np
from collections import defaultdict
from tqdm import tqdm


def normalize_megadepth_path(path: str) -> str:
    """
    提取 MegaDepth 图像的标准化标识
    
    输入示例：
      - phoenix/S6/zl548/MegaDepth_v1/0015/dense0/imgs/8589340.jpg
      - Undistorted_SfM/0015/images/205993922_4ad25ed386_o.jpg
      - 0015/images/8589340.jpg
    
    输出：0015/8589340
    
    策略：查找4位数字场景ID + 图像文件名(无扩展名)
    """
    parts = Path(path).parts
    
    # 查找场景ID (4位数字)
    scene_id = None
    for part in parts:
        if len(part) == 4 and part.isdigit():
            scene_id = part
            break
    
    if scene_id is None:
        raise ValueError(f"无法从路径中提取场景ID: {path}")
    
    # 提取图像文件名（不含扩展名）
    image_name = Path(path).stem
    
    # 返回标准化标识
    return f"{scene_id}/{image_name}"


def load_train_pairs(
    megadepth_root: str,
    min_overlap_score: float = 0.3,
    max_overlap_score: float = 1.0,
    use_train_list: bool = True,
) -> Tuple[Set[frozenset], Dict]:
    """
    加载训练集的所有图像对 (支持 overlap 和 train_list 过滤)
    
    Args:
        megadepth_root: MegaDepth 数据集根目录
        min_overlap_score: 最小 overlap (默认 0.3, 与训练保持一致)
        max_overlap_score: 最大 overlap (默认 1.0)
        use_train_list: 是否使用 train_list.txt 过滤场景
                       (默认 True, 与训练保持一致)
    
    返回:
        - train_pairs: 训练集图像对集合 (使用frozenset实现无序匹配)
        - stats: 统计信息字典
    """
    train_base_path = os.path.join(
        megadepth_root, "train_data", "megadepth_indices"
    )
    npz_root = os.path.join(train_base_path, "scene_info_0.1_0.7")
    
    if not os.path.exists(npz_root):
        raise FileNotFoundError(
            f"训练集索引目录不存在: {npz_root}\n"
            f"请确保 MEGADEPTH_ROOT 设置正确"
        )
    
    npz_paths = sorted(glob.glob(os.path.join(npz_root, "*.npz")))
    
    if not npz_paths:
        raise FileNotFoundError(
            f"在 {npz_root} 中未找到 .npz 文件"
        )
    
    # 根据 train_list.txt 过滤场景
    all_npz_paths = npz_paths
    if use_train_list:
        train_list_path = os.path.join(
            train_base_path, "trainvaltest_list", "train_list.txt"
        )
        if os.path.exists(train_list_path):
            with open(train_list_path, "r") as f:
                train_scenes = set(
                    line.strip().split()[0] for line in f if line.strip()
                )
            
            # 过滤: 只保留在 train_list 中的场景
            npz_paths = [
                path for path in all_npz_paths
                if Path(path).stem in train_scenes
            ]
            
            print(
                f"找到 {len(all_npz_paths)} 个场景, "
                f"train_list 过滤后: {len(npz_paths)} 个"
            )
        else:
            print(
                f"警告: train_list.txt 不存在 ({train_list_path}), "
                f"使用所有场景"
            )
            npz_paths = all_npz_paths
    else:
        print(f"找到 {len(npz_paths)} 个训练场景 (未使用 train_list)")
    
    print(f"Overlap 过滤范围: [{min_overlap_score}, {max_overlap_score})")
    
    train_pairs = set()
    scene_count = 0
    total_pairs = 0
    filtered_pairs = 0  # 被过滤掉的图像对数量
    filtered_by_list = len(all_npz_paths) - len(npz_paths)  # 场景级过滤
    scene_pair_counts = defaultdict(int)
    
    # 收集 overlap 统计信息
    overlap_scores = []
    overlap_ranges = {
        '0.0-0.3': 0,
        '0.3-0.5': 0,
        '0.5-0.7': 0,
        '0.7-1.0': 0,
    }
    
    # 使用 tqdm 显示进度
    for npz_path in tqdm(
        npz_paths, desc="      处理训练场景", unit="scene"
    ):
        try:
            scene_info = np.load(npz_path, allow_pickle=True)
            image_paths = scene_info['image_paths']
            pair_infos = scene_info['pair_infos']
            
            scene_name = Path(npz_path).stem
            scene_count += 1
            
            # 提取每个图像对及其 overlap_score
            for pair_info in pair_infos:
                idx0, idx1 = pair_info[0]
                overlap_score = pair_info[1]  # 提取 overlap_score
                path0 = image_paths[idx0]
                path1 = image_paths[idx1]
                
                # 应用 overlap 过滤 (与 MegaDepthDataset 保持一致)
                if overlap_score <= min_overlap_score or \
                   overlap_score >= max_overlap_score:
                    filtered_pairs += 1
                    continue
                
                # 标准化路径
                try:
                    norm_path0 = normalize_megadepth_path(path0)
                    norm_path1 = normalize_megadepth_path(path1)
                    
                    # 使用frozenset实现无序匹配
                    pair = frozenset({norm_path0, norm_path1})
                    train_pairs.add(pair)
                    total_pairs += 1
                    scene_pair_counts[scene_name] += 1
                    
                    # 收集 overlap 统计
                    overlap_scores.append(overlap_score)
                    if overlap_score < 0.3:
                        overlap_ranges['0.0-0.3'] += 1
                    elif overlap_score < 0.5:
                        overlap_ranges['0.3-0.5'] += 1
                    elif overlap_score < 0.7:
                        overlap_ranges['0.5-0.7'] += 1
                    else:
                        overlap_ranges['0.7-1.0'] += 1
                        
                except ValueError as e:
                    tqdm.write(f"      警告: 跳过无效路径 - {e}")
                    continue
        
        except Exception as e:
            tqdm.write(f"      警告: 加载场景 {npz_path} 失败: {e}")
            continue
    
    stats = {
        "scene_count": scene_count,
        "total_pairs": total_pairs,
        "filtered_pairs": filtered_pairs,
        "filtered_by_list": filtered_by_list,
        "unique_pairs": len(train_pairs),
        "scene_pair_counts": dict(scene_pair_counts),
        "use_train_list": use_train_list,
        "min_overlap_score": min_overlap_score,
        "max_overlap_score": max_overlap_score,
        "overlap_mean": (
            float(np.mean(overlap_scores)) if overlap_scores else 0.0
        ),
        "overlap_median": (
            float(np.median(overlap_scores)) if overlap_scores else 0.0
        ),
        "overlap_min": (
            float(np.min(overlap_scores)) if overlap_scores else 0.0
        ),
        "overlap_max": (
            float(np.max(overlap_scores)) if overlap_scores else 0.0
        ),
        "overlap_ranges": overlap_ranges,
    }
    
    return train_pairs, stats


def load_test_pairs(
    json_path: str,
) -> Tuple[Set[frozenset], List[Tuple[str, str]]]:
    """
    加载 MegaDepth1500 测试集的图像对
    
    返回:
        - test_pairs: 测试集图像对集合
        - test_pair_list: 测试集图像对列表（用于报告）
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"测试集JSON文件不存在: {json_path}")
    
    with open(json_path, 'r') as f:
        test_data = json.load(f)
    
    print(f"测试集包含 {len(test_data)} 个图像对")
    
    test_pairs = set()
    test_pair_list = []
    
    # 使用 tqdm 显示进度
    for item in tqdm(test_data, desc="      处理测试集", unit="pair"):
        pair_names = item.get('pair_names', [])
        if len(pair_names) != 2:
            tqdm.write(f"      警告: pair_names 格式错误: {pair_names}")
            continue
        
        path0, path1 = pair_names
        
        try:
            norm_path0 = normalize_megadepth_path(path0)
            norm_path1 = normalize_megadepth_path(path1)
            
            # 使用frozenset实现无序匹配
            pair = frozenset({norm_path0, norm_path1})
            test_pairs.add(pair)
            test_pair_list.append((norm_path0, norm_path1))
        except ValueError as e:
            tqdm.write(f"      警告: 跳过无效路径 - {e}")
            continue
    
    return test_pairs, test_pair_list


def detect_overlap(
    train_pairs: Set[frozenset],
    test_pairs: Set[frozenset],
    test_pair_list: List[Tuple[str, str]],
) -> Tuple[Set[frozenset], List[Tuple[str, str]]]:
    """
    检测训练集和测试集之间的重合图像对
    
    返回:
        - overlap_pairs: 重合的图像对集合
        - overlap_list: 重合的图像对列表（用于报告）
    """
    overlap_pairs = train_pairs & test_pairs
    
    # 构建详细的重合列表
    overlap_list = []
    for pair in overlap_pairs:
        # frozenset转为list以便输出
        pair_items = list(pair)
        if len(pair_items) == 2:
            overlap_list.append((pair_items[0], pair_items[1]))
    
    # 按场景ID排序
    overlap_list.sort()
    
    return overlap_pairs, overlap_list


def generate_report(
    train_stats: Dict,
    test_pair_count: int,
    overlap_list: List[Tuple[str, str]],
    output_file: str,
):
    """
    生成重合检测报告
    """
    overlap_count = len(overlap_list)
    overlap_ratio = (
        (overlap_count / test_pair_count * 100)
        if test_pair_count > 0
        else 0.0
    )
    
    report_lines = [
        "=" * 70,
        "MegaDepth 训练集与测试集重合检测报告",
        "=" * 70,
        "",
        "训练集统计：",
        f"  - 场景数量: {train_stats['scene_count']}",
        f"  - 图像对总数 (含重复): {train_stats['total_pairs']}",
        f"  - 唯一图像对数量: {train_stats['unique_pairs']}",
    ]
    
    # 添加 train_list 过滤信息
    if train_stats.get('use_train_list', False):
        filtered_by_list = train_stats.get('filtered_by_list', 0)
        report_lines.extend([
            "",
            "Train List 过滤：",
            "  - 状态: 启用 (train_list.txt)",
            f"  - 已排除场景: {filtered_by_list} 个",
        ])
    else:
        report_lines.extend([
            "",
            "Train List 过滤：",
            "  - 状态: 禁用 (使用所有场景)",
        ])
    
    # 添加 overlap 过滤信息
    if 'filtered_pairs' in train_stats and train_stats['filtered_pairs'] > 0:
        report_lines.extend([
            "",
            "Overlap 过滤设置：",
            (
                f"  - 过滤范围: "
                f"[{train_stats.get('min_overlap_score', 0.3)}, "
                f"{train_stats.get('max_overlap_score', 1.0)})"
            ),
            (
                f"  - 已过滤图像对: "
                f"{train_stats['filtered_pairs']} 个 (不在范围内)"
            ),
        ])
    
    report_lines.extend([
        "",
        "训练集 Overlap Score 统计 (过滤后)：",
        f"  - 均值: {train_stats.get('overlap_mean', 0.0):.4f}",
        f"  - 中位数: {train_stats.get('overlap_median', 0.0):.4f}",
        f"  - 最小值: {train_stats.get('overlap_min', 0.0):.4f}",
        f"  - 最大值: {train_stats.get('overlap_max', 0.0):.4f}",
        "",
        "Overlap Score 分布 (过滤后)：",
    ])
    
    # 添加 overlap 分布
    if 'overlap_ranges' in train_stats:
        for range_name, count in sorted(
            train_stats['overlap_ranges'].items()
        ):
            percentage = (
                (count / train_stats['total_pairs'] * 100)
                if train_stats['total_pairs'] > 0
                else 0.0
            )
            report_lines.append(
                f"  - {range_name}: {count:5d} ({percentage:5.2f}%)"
            )
    
    report_lines.extend([
        "",
        "测试集统计：",
        f"  - 图像对总数: {test_pair_count}",
        "",
        "重合检测结果：",
        f"  - 重合图像对数量: {overlap_count}",
        f"  - 重合比例: {overlap_ratio:.2f}%",
        "",
    ])
    
    if overlap_count > 0:
        report_lines.append("⚠️  警告: 发现训练集与测试集重合!")
        report_lines.append("")
        report_lines.append("重合图像对列表：")
        for i, (path0, path1) in enumerate(overlap_list, 1):
            report_lines.append(f"{i:4d}. {path0} <-> {path1}")
    else:
        report_lines.append("✓ 未发现重合，数据集划分正确!")
    
    report_lines.append("")
    report_lines.append("=" * 70)
    
    report_text = "\n".join(report_lines)
    
    # 输出到终端
    print(report_text)
    
    # 保存到文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(f"\n报告已保存到: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="检测 MegaDepth 训练集与测试集之间的图像对重合"
    )
    parser.add_argument(
        "--megadepth_root",
        type=str,
        default=None,
        help="MegaDepth 数据根目录 (默认从环境变量 MEGADEPTH_ROOT 读取)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="megadepth_overlap_report.txt",
        help="输出报告文件路径",
    )
    parser.add_argument(
        "--min_overlap",
        type=float,
        default=0.3,
        help="训练集最小 overlap score (默认 0.3, 与训练保持一致)",
    )
    parser.add_argument(
        "--max_overlap",
        type=float,
        default=1.0,
        help="训练集最大 overlap score (默认 1.0)",
    )
    parser.add_argument(
        "--use_train_list",
        action="store_true",
        default=True,
        help=(
            "使用 train_list.txt 过滤场景 "
            "(默认 True, 与训练保持一致)"
        ),
    )
    parser.add_argument(
        "--no_train_list",
        action="store_false",
        dest="use_train_list",
        help="不使用 train_list.txt, 使用所有场景",
    )
    
    args = parser.parse_args()
    
    # 获取 MegaDepth 根目录
    megadepth_root = args.megadepth_root or os.environ.get(
        "MEGADEPTH_ROOT"
    )
    if megadepth_root is None:
        print(
            "错误: 未指定 MEGADEPTH_ROOT\n"
            "请通过 --megadepth_root 参数或环境变量 MEGADEPTH_ROOT 指定"
        )
        sys.exit(1)
    
    if not os.path.exists(megadepth_root):
        print(f"错误: MegaDepth 根目录不存在: {megadepth_root}")
        sys.exit(1)
    
    # 获取测试集JSON路径
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    json_path = (
        repo_root
        / "third_party"
        / "accelerated_features"
        / "assets"
        / "megadepth_1500.json"
    )
    
    print("=" * 70)
    print("开始检测 MegaDepth 训练集与测试集重合")
    print("=" * 70)
    print(f"训练集根目录: {megadepth_root}")
    print(f"测试集JSON: {json_path}")
    print(f"Overlap 过滤: [{args.min_overlap}, {args.max_overlap})")
    print(
        f"Train list 过滤: "
        f"{'启用 (train_list.txt)' if args.use_train_list else '禁用'}"
    )
    print()
    
    # 步骤1: 加载训练集图像对
    print("[1/4] 加载训练集图像对...")
    train_pairs, train_stats = load_train_pairs(
        megadepth_root,
        min_overlap_score=args.min_overlap,
        max_overlap_score=args.max_overlap,
        use_train_list=args.use_train_list,
    )
    print(
        f"      训练集: {train_stats['scene_count']} 个场景, "
        f"{train_stats['unique_pairs']} 个唯一图像对"
    )
    if train_stats.get('filtered_by_list', 0) > 0:
        print(
            f"      train_list 过滤: "
            f"{train_stats['filtered_by_list']} 个场景被排除"
        )
    if train_stats['filtered_pairs'] > 0:
        print(
            f"      overlap 过滤: {train_stats['filtered_pairs']} 个图像对 "
            f"(不在 [{args.min_overlap}, {args.max_overlap}) 范围内)"
        )
    print()
    
    # 步骤2: 加载测试集图像对
    print("[2/4] 加载测试集图像对...")
    test_pairs, test_pair_list = load_test_pairs(str(json_path))
    print(f"      测试集: {len(test_pairs)} 个图像对")
    print()
    
    # 步骤3: 检测重合
    print("[3/4] 检测重合...")
    overlap_pairs, overlap_list = detect_overlap(
        train_pairs, test_pairs, test_pair_list
    )
    print(f"      发现 {len(overlap_list)} 个重合图像对")
    print()
    
    # 步骤4: 生成报告
    print("[4/4] 生成报告...")
    generate_report(
        train_stats, len(test_pairs), overlap_list, args.output_file
    )


if __name__ == "__main__":
    main()

