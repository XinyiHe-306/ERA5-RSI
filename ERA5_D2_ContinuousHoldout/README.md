# D模块2单元：四年数据连续20%验证

使用完整2018—2021逐小时物理量缓存，共35064小时。固定seed42，一次随机抽取连续7013小时验证（2018-04-15 07:00—2019-02-01 11:00，使用缓存原始时间，ERA5通常为UTC）；其余28051小时训练。近似80/20，不单设测试集，不人为删除验证段边界附近训练样本。连续留出不保证独立天气过程，验证结果也不是未来年份预报能力。

D模块2单元结构与旧最终版model.py字节一致，588953参数。随机初始化，不读取旧权重。普通面积加权逐通道MSE、原三类遮挡及10%完整场任务保持不变。seed42；双RTX4090每卡batch4，总batch8；AdamW初始lr3e-4；最多200轮，最少60轮；沿用原验证平台降学习率和早停规则。没有加入重加权、极端采样或其他新方法。

split_data.py复用原train/val/test物理缓存，仅将其作为三段源数据文件。它们旧的名称不再代表本实验的用途。保存新训练/验证索引，只遍历新训练行拟合归一化；不读取旧normalization.npz。不会复制整套大缓存。正式运行要求四年逐小时完整覆盖。原数据、代码及结果均不覆盖。

新输出：`/mnt/era5-project/ERA5_axial_runs/ERA5_D2_ContinuousHoldout_20261209_s42`
划分/统计：上述目录加`_split`。split_manifest.json固定起止时间、样本量、统计来源及SHA256；源字段文件使用大小、mtime、shape、dtype和时间文件SHA256校验（不声称是完整字段内容哈希）。训练结束输出validation指标，不生成独立测试成绩。

## 云端启动

将ZIP上传到独立目录并挂载为`/mnt/era5-code`，原数据项目保持读写挂载`/mnt/era5-project`，使用旧成功任务相同PyTorch镜像和单节点双RTX4090。

```bash
set -euo pipefail
mkdir -p /tmp/era5-d2-holdout
python -m zipfile -e /mnt/era5-code/ERA5_D2_ContinuousHoldout_20261209.zip /tmp/era5-d2-holdout
exec bash /tmp/era5-d2-holdout/ERA5_D2_ContinuousHoldout/start.sh
```

首次先扫描训练部分计算统计量，再从第1轮训练；CPU扫描期间没有Epoch日志是正常的，应有Normalization进度。best.pt最佳验证权重，last.pt包含优化器、各rank随机状态和早停控制器，history.json和training_status.json记录进度。输出目录已存在时拒绝重新覆盖。

中断后用同一ZIP、相同GPU/batch设置，启动命令中加：
```bash
export RESUME_PATH=/mnt/era5-project/ERA5_axial_runs/ERA5_D2_ContinuousHoldout_20261209_s42/last.pt
```
仅允许本新实验权重接续；源数据、划分、统计量或架构变化会拒绝续训。达到早停判据后不重复训练。

## 本地检查

`python tests/verify.py`：合成数据验证连续划分、覆盖且无交集、训练统计量、仅修改验证数据时统计量不变、跨源文件读取、源变更拒绝、实际D2 CPU训练及逐参数完全一致续训、拒绝旧权重、只输出验证指标。合成结果不代表真实实验效果。
