"""TensorBoard 指标日志工具

用于将评估指标写入 TensorBoard，支持嵌套字典展开
"""


def log_eval_metrics_to_tensorboard(
    writer, summary, global_step, prefix="eval"
):
    """将评估指标写入 TensorBoard
    
    Args:
        writer: TensorBoard SummaryWriter 实例
        summary: 包含评估指标的字典
        global_step: 当前全局步数
        prefix: 指标前缀，默认为 "eval"
    
    处理的指标类型：
        - 标量指标：rot_deg_mean, trans_l2_mean, trans_deg_mean
        - 嵌套字典 rot_auc：展开为 {prefix}/rot_auc_{key}
        - 嵌套字典 maa_auc：展开为 {prefix}/maa_{key}
        - 嵌套字典 macc：展开为 {prefix}/{key}
        - 嵌套字典 depth_metrics：展开为 {prefix}/depth_{key}
    """
    if writer is None or not isinstance(summary, dict):
        return
    
    # 标量指标：位姿误差
    if (v := summary.get("rot_deg_mean")) is not None:
        writer.add_scalar(f"{prefix}/rot_deg_mean", float(v), global_step)
    
    if (v := summary.get("trans_l2_mean")) is not None:
        writer.add_scalar(
            f"{prefix}/trans_l2_mean", float(v), global_step
        )
    
    if (v := summary.get("trans_deg_mean")) is not None:
        writer.add_scalar(
            f"{prefix}/trans_deg_mean", float(v), global_step
        )
    
    # 嵌套字典：rot_auc
    rot_auc = summary.get("rot_auc", {}) or {}
    for k, v in rot_auc.items():
        writer.add_scalar(f"{prefix}/rot_auc_{k}", float(v), global_step)
    
    # 嵌套字典：maa_auc
    maa = summary.get("maa_auc", {}) or {}
    for k, v in maa.items():
        writer.add_scalar(f"{prefix}/maa_{k}", float(v), global_step)
    
    # 嵌套字典：macc（直接使用原始 key）
    macc = summary.get("macc", {}) or {}
    for k, v in macc.items():
        writer.add_scalar(f"{prefix}/{k}", float(v), global_step)
    
    # 嵌套字典：depth_metrics
    depth_metrics = summary.get("depth_metrics", {}) or {}
    for k, v in depth_metrics.items():
        if k == "num_valid_samples":
            # 样本数量单独记录，不加 depth_ 前缀
            writer.add_scalar(
                f"{prefix}/depth_num_samples", float(v), global_step
            )
        else:
            writer.add_scalar(
                f"{prefix}/depth_{k}", float(v), global_step
            )

