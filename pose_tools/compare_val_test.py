#!/usr/bin/env python3
"""
比较 ScanNet 验证集和测试集的评测结果
"""
import json
import sys
from pathlib import Path


def load_results(path):
    """加载 JSON 结果文件"""
    with open(path, 'r') as f:
        return json.load(f)


def print_comparison(val_results, test_results):
    """打印对比结果"""
    # ScanNet1500 SOTA 基准
    SOTA_AUC5 = 35.0
    SOTA_MACC5 = 60.0  # 大约值
    
    print("=" * 70)
    print("ScanNet 验证集 vs 测试集性能对比")
    print("=" * 70)
    
    print(f"\n{'指标':<20} {'验证集':>15} {'测试集':>15} "
          f"{'SOTA':>10} {'差异':>10}")
    print("-" * 70)
    
    # 样本数量
    val_n = val_results.get("num_samples", 0)
    test_n = test_results.get("num_samples", 0)
    print(f"{'样本数量':<20} {val_n:>15} {test_n:>15} "
          f"{'-':>10} {'':<10}")
    print()
    
    # 旋转误差
    val_rot = val_results.get("rot_deg_mean")
    test_rot = test_results.get("rot_deg_mean")
    if val_rot is not None and test_rot is not None:
        diff = val_rot - test_rot
        print(f"{'旋转误差 (度)':<20} {val_rot:>15.2f} "
              f"{test_rot:>15.2f} {'-':>10} {diff:>+10.2f}")
    
    # 平移误差
    val_trans = val_results.get("trans_deg_mean")
    test_trans = test_results.get("trans_deg_mean")
    if val_trans is not None and test_trans is not None:
        diff = val_trans - test_trans
        print(f"{'平移误差 (度)':<20} {val_trans:>15.2f} "
              f"{test_trans:>15.2f} {'-':>10} {diff:>+10.2f}")
    
    # 平移 L2 距离
    val_trans_l2 = val_results.get("trans_l2_mean")
    test_trans_l2 = test_results.get("trans_l2_mean")
    if val_trans_l2 is not None and test_trans_l2 is not None:
        diff = val_trans_l2 - test_trans_l2
        print(f"{'平移 L2 距离':<20} {val_trans_l2:>15.4f} "
              f"{test_trans_l2:>15.4f} {'-':>10} {diff:>+10.4f}")
    
    print()
    
    # mAcc
    val_macc = val_results.get("macc", {})
    test_macc = test_results.get("macc", {})
    if val_macc and test_macc:
        for thr in [5, 10, 20]:
            key = f"mAcc@{thr}"
            val_v = val_macc.get(key, 0)
            test_v = test_macc.get(key, 0)
            diff = val_v - test_v
            sota_str = f"{SOTA_MACC5:.0f}%" if thr == 5 else "-"
            print(f"{key:<20} {val_v*100:>14.1f}% "
                  f"{test_v*100:>14.1f}% {sota_str:>10} "
                  f"{diff*100:>+9.1f}%")
    
    print()
    
    # AUC
    val_maa = val_results.get("maa_auc", {})
    test_maa = test_results.get("maa_auc", {})
    if val_maa and test_maa:
        for thr in [5, 10, 20]:
            key = f"auc@{thr}"
            val_v = val_maa.get(key, 0)
            test_v = test_maa.get(key, 0)
            diff = val_v - test_v
            sota_str = f"{SOTA_AUC5:.0f}" if thr == 5 else "-"
            print(f"{f'MAA AUC@{thr}':<20} {val_v*100:>14.1f} "
                  f"{test_v*100:>14.1f} {sota_str:>10} "
                  f"{diff*100:>+10.1f}")
    
    print("=" * 70)
    
    # 诊断
    print("\n诊断分析:")
    
    # 与 SOTA 对比
    test_auc5 = test_maa.get("auc@5", 0) * 100 if test_maa else 0
    gap_to_sota = SOTA_AUC5 - test_auc5
    print(f"  测试集 AUC@5: {test_auc5:.1f}")
    print(f"  SOTA AUC@5: {SOTA_AUC5:.1f}")
    print(f"  与 SOTA 差距: {gap_to_sota:+.1f} "
          f"({'落后' if gap_to_sota > 0 else '超越'})")
    
    if gap_to_sota > 10:
        print("  ⚠️  性能显著低于 SOTA，需要进一步调试")
    elif gap_to_sota > 5:
        print("  📊 性能接近 SOTA，还有优化空间")
    elif gap_to_sota > 0:
        print("  ✨ 性能接近 SOTA")
    else:
        print("  🎉 性能达到或超越 SOTA！")
    
    print()
    
    # 验证集 vs 测试集诊断
    if val_macc and test_macc:
        val_acc = val_macc.get("mAcc@5", 0) * 100
        test_acc = test_macc.get("mAcc@5", 0) * 100
        
        print("  训练泛化诊断:")
        if val_acc > 70 and test_acc < 50:
            print("    ❌ 泛化问题：验证集好但测试集差")
            print("       可能原因：过拟合、数据增强副作用、"
                  "训练集测试集分布差异")
        elif val_acc < 50 and test_acc < 50:
            print("    ❌ 模型/配置问题：验证集和测试集都差")
            print("       可能原因：enable_feature_warping、内参处理、"
                  "图像尺寸等")
        elif val_acc >= 50 and val_acc <= 70 and test_acc < 50:
            print("    ⚠️  轻度泛化问题：验证集中等但测试集差")
            print("       可能原因：需要更多正则化")
        else:
            print("    ✓ 性能一致")
    print()


def main():
    """主函数"""
    repo_root = Path(__file__).resolve().parents[1]
    
    # 默认路径
    val_path = (
        repo_root / "outputs" / "posenet_scannet_eval_val" /
        "posenet_eval_scannet_val.json"
    )
    test_path = (
        repo_root / "outputs" / "posenet_scannet_eval_v3" /
        "posenet_eval_scannet1500.json"
    )
    
    # 从命令行参数获取路径（如果提供）
    if len(sys.argv) >= 2:
        val_path = Path(sys.argv[1])
    if len(sys.argv) >= 3:
        test_path = Path(sys.argv[2])
    
    # 检查文件存在
    if not val_path.exists():
        print(f"错误：验证集结果文件不存在: {val_path}")
        print("\n使用方法:")
        print(f"  {sys.argv[0]} [val_json] [test_json]")
        return 1
    
    if not test_path.exists():
        print(f"错误：测试集结果文件不存在: {test_path}")
        return 1
    
    # 加载结果
    val_results = load_results(val_path)
    test_results = load_results(test_path)
    
    # 打印对比
    print_comparison(val_results, test_results)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())


