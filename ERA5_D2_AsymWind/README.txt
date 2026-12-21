ERA5 普通 D2 + 10 米强风低估惩罚

固定条件：新普通 D2 架构，参数 588,953；seed 42；随机初始化；均匀采样；双 RTX 4090，每卡 batch 4。训练 28,051 小时，连续验证 7,013 小时。只使用当前固定划分及训练集统计量。

目标：原始纬度加权、按通道标准化的遮挡 MSE + 0.01 × 风速低估辅助项。辅助项仅在两个 10 米风通道均有效且同时被遮挡的格点生效。气压层遮挡及完整输入重建不加该项。风速由反归一化的两个分量求模。门控为 sigmoid((真值风速 - 训练集逐月逐格 P95) / 0.5 m/s)，速度低估用正部平方，尺度为训练集两个风分量标准差的平方和开根号。分母为该批所有合格隐藏风格点的纬度权重之和。DDP 跨卡归并分母，无合格格点时辅助项为零。阈值文件来自同一划分，代码不使用其中的事件采样索引。

文献来源：受 Damiani 等（2026，doi:10.1038/s41598-026-63299-0）启发。原文采用 P90、Charbonnier 和 softplus。本版采用训练集 P95、原 D2 MSE 和单边平方，以便比较损失变化。默认 0.01 和 0.5 m/s 是本次初始设置。

云端启动：将 ZIP 挂载到 /mnt/era5-code，ERA5_Axial_Training 挂载到 /mnt/era5-project，然后解压并运行：
  work=$(mktemp -d)
  python -m zipfile -e /mnt/era5-code/ERA5_D2_AsymWind_20261214.zip "$work"
  bash "$work/ERA5_D2_AsymWind/start.sh"

输出：/mnt/era5-project/ERA5_axial_runs/ERA5_D2_AsymWind_20261214_s42
history.json 分别记录 train_mse、train_wind_loss、train_objective。仍按三种遮挡验证 MSE 的均值选模、调整学习率及早停。出错后如有本任务的 last.pt，可设置 RESUME_PATH 为该文件，并沿用同一配置。评估结果保存在 metrics.json。

与基线统一复评：在相同挂载的单卡容器中解压后执行：
  python -u "$work/ERA5_D2_AsymWind/compare_runs.py" --output /mnt/era5-project/ERA5_axial_runs/ERA5_D2_AsymWindComparison_20261214
比较目录要求首次创建。检查风矢量 RMSE（强风与普通区域）、峰值 MAE、峰值偏差及三模式总体 MSE。峰值偏差绝对值变化为负表示更接近零。
