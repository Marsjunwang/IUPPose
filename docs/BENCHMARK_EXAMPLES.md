# Benchmark 工具使用示例

## 示例 1: 快速性能分析

分析单个模型的性能：

```bash
# 使用快速 profile 脚本
./scripts/quick_profile.sh checkpoints/posenet_best.ckpt

# 查看结果
cat outputs/quick_profile_*/benchmark_results.json | jq '.fps, .mean_time_ms'

# 查看模块耗时
cat outputs/quick_profile_*/module_timings.json | jq
```

输出示例：
```
快速性能分析 (20 iters warmup + 50 iters benchmark)
Checkpoint: checkpoints/posenet_best.ckpt

[1/2] Evaluating accuracy...
100%|████████████████| 1500/1500 [02:15<00:00, 11.05it/s]

[2/2] Benchmarking speed with module profiling...
100%|████████████████| 50/50 [00:05<00:00, 9.21it/s]

============================================================
Benchmark Results
============================================================
Precision: FP32
Mean inference time: 45.23 ms
Throughput (FPS):    22.11

核心编码器:
  encoder                       :   12.34ms (27.3%)

旋转预测模块:
  decoder_rotation_coarse       :    8.76ms (19.4%)
  ...
```

## 示例 2: 对比不同精度

测试 FP32 vs FP16 性能：

```bash
# FP32 baseline
./scripts/run_benchmark_detailed.sh \
    checkpoints/model.ckpt \
    outputs/fp32_test \
    false

# FP16 测试
./scripts/run_benchmark_detailed.sh \
    checkpoints/model.ckpt \
    outputs/fp16_test \
    true \
    float16

# 对比结果
python pose_tools/compare_benchmarks.py \
    outputs/fp32_test \
    outputs/fp16_test \
    --baseline fp32_test
```

输出示例：
```
================================================================================
总体性能对比
================================================================================
配置                                FPS       延迟(ms)    mAcc@5   mAcc@10   mAcc@20
--------------------------------------------------------------------------------
fp32_test                          22.11        45.23      95.2%     97.1%     98.5%
fp16_test                          38.47        25.99      95.1%     97.0%     98.4%

================================================================================
加速比分析 (相对于 fp32_test)
================================================================================
配置                             FPS 加速比        延迟降低
--------------------------------------------------------------------------------
fp32_test                              1.00x          0.0% (baseline)
fp16_test                              1.74x         42.5% ✓
```

## 示例 3: 对比不同架构配置

测试有/无 depth_branch 的性能差异：

```bash
# 完整配置
python pose_tools/benchmark_posenet.py \
    +experiment=acid_enhancer \
    output_dir=outputs/with_depth \
    checkpointing.load=checkpoints/model.ckpt \
    model/enhancer=enhancer_hier_homo_ff \
    model.enhancer.pose_enhancer.depth_branch=true \
    benchmark.warmup_iters=10 \
    benchmark.benchmark_iters=50

# 禁用 depth_branch
python pose_tools/benchmark_posenet.py \
    +experiment=acid_enhancer \
    output_dir=outputs/no_depth \
    checkpointing.load=checkpoints/model.ckpt \
    model/enhancer=enhancer_hier_homo_ff \
    model.enhancer.pose_enhancer.depth_branch=false \
    benchmark.warmup_iters=10 \
    benchmark.benchmark_iters=50

# 对比
python pose_tools/compare_benchmarks.py \
    outputs/with_depth \
    outputs/no_depth
```

## 示例 4: 批量测试多个配置

创建测试脚本 `test_configs.sh`:

```bash
#!/bin/bash

CHECKPOINT="checkpoints/posenet_best.ckpt"
BASE_OUTPUT="outputs/ablation_$(date +%Y%m%d_%H%M%S)"

# 测试不同配置
configs=(
    "baseline:true:true:true"
    "no_depth:false:true:true"
    "no_ccl:true:false:true"
    "no_attn:true:true:false"
)

for config in "${configs[@]}"; do
    IFS=':' read -r name depth ccl attn <<< "$config"
    
    echo "Testing: ${name}"
    python pose_tools/benchmark_posenet.py \
        +experiment=acid_enhancer \
        output_dir="${BASE_OUTPUT}/${name}" \
        checkpointing.load="${CHECKPOINT}" \
        model/enhancer=enhancer_hier_homo_ff \
        model.enhancer.pose_enhancer.depth_branch="${depth}" \
        model.enhancer.pose_enhancer.enable_trans_ccl_enhance="${ccl}" \
        model.enhancer.pose_enhancer.feat_attn="${attn}" \
        benchmark.warmup_iters=20 \
        benchmark.benchmark_iters=50
done

# 对比所有结果
python pose_tools/compare_benchmarks.py \
    "${BASE_OUTPUT}"/*/  \
    --baseline baseline
```

## 示例 5: 分析优化效果

假设你做了某项优化，想验证效果：

```bash
# 优化前
./scripts/quick_profile.sh checkpoints/before_opt.ckpt
mv outputs/quick_profile_* outputs/before_optimization

# 优化后
./scripts/quick_profile.sh checkpoints/after_opt.ckpt
mv outputs/quick_profile_* outputs/after_optimization

# 详细对比
python pose_tools/compare_benchmarks.py \
    outputs/before_optimization \
    outputs/after_optimization \
    --baseline before_optimization \
    --top-n 15
```

查看哪些模块被优化了：

```bash
# 提取模块耗时差异
python3 << EOF
import json
from pathlib import Path

before = json.load(open('outputs/before_optimization/module_timings.json'))
after = json.load(open('outputs/after_optimization/module_timings.json'))

print("模块耗时变化:")
print("-" * 60)

for key in sorted(before.keys()):
    if key.endswith('_ms') and not key.endswith('_std_ms'):
        module = key.replace('module_', '').replace('_ms', '')
        t_before = before[key]
        t_after = after.get(key, 0)
        diff = t_after - t_before
        diff_pct = (diff / t_before * 100) if t_before > 0 else 0
        
        if abs(diff) > 0.1:  # 只显示有明显变化的
            marker = "✓" if diff < 0 else "✗"
            print(f"{module:30s}: {t_before:6.2f}ms -> {t_after:6.2f}ms "
                  f"({diff:+6.2f}ms, {diff_pct:+5.1f}%) {marker}")
EOF
```

## 示例 6: 生成性能报告

创建 HTML 报告脚本：

```bash
#!/bin/bash

OUTPUT_DIR="$1"

cat > "${OUTPUT_DIR}/report.html" << 'EOF'
<!DOCTYPE html>
<html>
<head>
    <title>Benchmark Report</title>
    <style>
        body { font-family: Arial; margin: 20px; }
        .metric { display: inline-block; margin: 10px; padding: 10px; 
                  background: #f0f0f0; border-radius: 5px; }
        img { max-width: 100%; }
    </style>
</head>
<body>
    <h1>PoseNet Performance Report</h1>
    <div id="metrics"></div>
    <h2>Module Timings</h2>
    <img src="module_timings.png" />
    <h2>Detailed Results</h2>
    <pre id="details"></pre>
    
    <script>
        fetch('benchmark_results.json')
            .then(r => r.json())
            .then(data => {
                document.getElementById('metrics').innerHTML = `
                    <div class="metric">FPS: ${data.fps.toFixed(2)}</div>
                    <div class="metric">Latency: ${data.mean_time_ms.toFixed(2)}ms</div>
                    <div class="metric">mAcc@5: ${(data.macc['mAcc@5']*100).toFixed(1)}%</div>
                `;
                document.getElementById('details').textContent = 
                    JSON.stringify(data, null, 2);
            });
    </script>
</body>
</html>
EOF

echo "Report generated: ${OUTPUT_DIR}/report.html"
```

使用方法：

```bash
./scripts/quick_profile.sh checkpoints/model.ckpt
./generate_report.sh outputs/quick_profile_*
firefox outputs/quick_profile_*/report.html
```

## 示例 7: 持续集成中的性能回归检测

在 CI/CD 中自动检测性能退化：

```bash
#!/bin/bash
# ci_perf_test.sh

BASELINE_FPS=22.0
THRESHOLD=0.9  # 允许性能下降 10%

# 运行 benchmark
./scripts/quick_profile.sh checkpoints/current.ckpt

# 提取 FPS
CURRENT_FPS=$(cat outputs/quick_profile_*/benchmark_results.json | 
              jq -r '.fps')

# 检查性能
MIN_FPS=$(echo "$BASELINE_FPS * $THRESHOLD" | bc)

if (( $(echo "$CURRENT_FPS < $MIN_FPS" | bc -l) )); then
    echo "❌ 性能回归检测失败！"
    echo "   Baseline FPS: $BASELINE_FPS"
    echo "   Current FPS:  $CURRENT_FPS"
    echo "   Threshold:    $MIN_FPS"
    exit 1
else
    echo "✅ 性能测试通过"
    echo "   Current FPS: $CURRENT_FPS (>= $MIN_FPS)"
fi
```

## 提示和技巧

### 1. 减少测试时间

对于快速迭代，使用更少的测试样本：

```bash
python pose_tools/benchmark_posenet.py \
    ... \
    benchmark.warmup_iters=5 \
    benchmark.benchmark_iters=20
```

### 2. 只测速度不测精度

如果只关心速度：

```bash
# 修改代码跳过精度评估
# 或使用自定义脚本只运行速度测试部分
```

### 3. 导出为 CSV

```bash
# 提取关键指标到 CSV
echo "name,fps,latency_ms,macc5,macc10" > results.csv

for dir in outputs/*/; do
    name=$(basename "$dir")
    python3 << EOF >> results.csv
import json
data = json.load(open('${dir}/benchmark_results.json'))
print(f"${name},{data['fps']:.2f},{data['mean_time_ms']:.2f},"
      f"{data['macc']['mAcc@5']*100:.1f},{data['macc']['mAcc@10']*100:.1f}")
EOF
done
```

### 4. 监控 GPU 使用率

结合 nvidia-smi 监控：

```bash
# 在另一个终端运行
watch -n 0.5 nvidia-smi

# 或者记录到文件
nvidia-smi dmon -s u -o T >> gpu_usage.log &
./scripts/quick_profile.sh checkpoints/model.ckpt
kill %1
```

































