# ERA5 强风重建中的递归自我改进

本仓库对应《深度学习》期末最小闭环实验。D2 重建单时次气象场，每 10 轮从同一检查点短训三个损失候选与一个保持分支。主线采用胜出的损失代码继续学习。

## 主要结果

| 方法 | 三模式验证 MSE | 空间遮挡强风 RMSE (m/s) | 变量遮挡强风 RMSE (m/s) |
|---|---:|---:|---:|
| Exp0 普通 D2 | 0.01248764 | 1.32896 | 1.20726 |
| Exp1 固定加权 | 0.01256289 | 1.31456 | 1.21217 |
| Exp2 一阶搜索 | 0.01251793 | 1.27564 | 1.18347 |
| Exp3 元策略搜索 | 0.01251608 | 1.29045 | 1.20098 |
| Exp4 改变奖励并关闭保护 | 0.01251463 | 1.28205 | 1.18674 |

结果来自单种子连续留出验证，未设置独立测试集。Exp3 更换三次损失，搜索倍率从 1.60 降到 1.12，未触发新增验证规则。Exp2 的强风矢量误差最低。

![各代策略采纳](图表/采纳轨迹.png)

- [统一复评数据](records/unified_comparison/comparison_all.json)
- [Exp3 决策回放](records/exp3_pure_rsi_3layer/replay_table.md)
- [第 12 代采纳的损失函数](records/exp3_pure_rsi_3layer/harnesses_archive/gen12_cand_2.py)
- [135 个候选的审计表](图表/候选审计.csv)
- [训练入口](ERA5_D2_PureRSI_v3/run_formal.sh)

records 目录保存云端正式结果。先解压再在项目根目录操作。中文图表需要安装 Noto Sans CJK SC 或 macOS 中文字体。

## 无 GPU 的结果复核
使用 Python 3.10+，numpy、torch、matplotlib。直接运行以下命令。analyze.py 仅解析归档源码，不执行模型生成代码。候选 CSV 的综合收益为小数，乘 100 得到百分数。以 selected_branch_id 为采纳依据。
```bash
python analyze.py
for d in records/exp*; do
  python ERA5_D2_PureRSI_v3/replay_rsi.py --run-dir "$d" --markdown-out "$d/replay_table.md"
done
```
查看图表目录，及各组 history.json、rsi_decisions.jsonl 和 harnesses_archive。脚本可复核线上指标汇总与选优逻辑，重新推理需原数据和权重。

## 完整训练
使用原平台 PyTorch 2.8.0、CUDA 12.6、Python 3.11、4 张 RTX 4090 及支持 Qwen3VLForConditionalGeneration 的 transformers。仅在隔离训练环境运行生成代码。模型 Qwen3-VL-8B-Instruct 挂载至 /mnt/qwen3-vl。将原 ERA5 项目读写挂载到 /mnt/era5-project，下设 ERA5_axial_cache_v1 与 ERA5_axial_runs。缓存包含 2018—2021 年物理量 train、val、test 的 .npy、对应 _time.npy 及 manifest.json。split_data.py 重新按连续区间划分。两份原 best.pt 及固定 split 目录必须匹配 run_formal.sh 开头的路径和 SHA256。仓库未分发 ERA5 数据、模型权重和平台环境。另附两个基线的源码以便核查。
```bash
export RSI_BACKEND=local_hf RSI_HF_MODEL_PATH=/mnt/qwen3-vl
export RSI_LLM_DEVICE=cuda:3 RSI_ARENA_GPUS=0,1,2,3 TRIAL_STEPS=250
bash ERA5_D2_PureRSI_v3/run_formal.sh
```
正式入口为 run_formal.sh，忽略目录内历史测试说明。依次执行 Exp3、Exp2、Exp4。原轨迹以 records 中的归档为准。对外发布前请核对云端路径及课程共享权限。
