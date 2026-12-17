# 订书机展示片段的 V3 β 与注意力诊断

日期：2026-11-14。

## 数据与使用方法

lh 数据集：`/home/lh/.cache/huggingface/lerobot/stapler/press_the_stapler_paper_show`。

本数据集 Ep 0 来自 `press_the_stapler_paper` 的 Ep 2，共 323 帧、30Hz。
在可视化编辑器加载本目录、打开 Ep 0 后，可选择三个新增图表：

- **βᴵ / βᴿ / βᶠ**：默认显示最近有效历史时刻，也可切换到历史窗口均值。
- **三支路注意力占比**：沿轨迹显示 I/R/F 三支路的注意力质量。
- **注意力热力图**：I/R/F 三个面板，横轴轨迹帧，纵轴 100 个历史槽；点击同步视频，支持全屏和 PNG 导出。

已经打开的页面需要 Ctrl+F5 刷新并重新打开片段；本次无需重启服务器。

独立演示页面位于数据集的 `presentation/model_diagnostics/beta_attention_demo.html`，
包含上述图表、展示版 Fy 对照曲线和随帧滑块变化的 action-query × history 热力图。
HTML 已内嵌 Chart.js 和数据，可离线打开。每张图可导出 PNG。

## 真实输出来源

使用 zcj 上订书机任务的最终训练权重：

`/home/zcj/pi05_force_v3/openpi/checkpoints/pi05_piper_proprio_v3_stapler_20261101/press_stapler_74ep_v3_jax_gpu1_20261101/29999`。

配置为 `pi05_piper_proprio_v3_stapler_20261101`，语言指令为 `press the stapler`。
使用两路原始图像、关节状态、原始双频物理记录重建因果历史，采用 checkpoint 自带的冻结归一化与前端配置。
Fy 的人工展示修订未作为模型输入。没有连接机械臂，也没有执行预测动作。

逐帧离线推理使用固定初始高斯噪声（seed 42，每帧使用相同噪声）、10 次去噪，不启用 RTC。
因此这些曲线表示本次可复现的离线重放，不是当时在线推理的历史日志。
附加诊断计算图与原生 BF16 采样在抽查帧的归一化动作最大差异为 0.00163298845、RMS 为 0.00033990442；
物理动作通道最大差异约 0.03953 度。不是逐位一致，完整比较写在 `metadata.json`。
模型本身及其训练权重未修改。

## 口径

I=滤波电流，R=电流残差，F=名义末端力（模型使用基座坐标系、link6 原点的力特征）。
β 是模型生成的可靠性先验；注意力是动作专家对物理历史的权重分配，都不等同于任务贡献率或因果影响。

- β 最近时刻：取当前历史中最近一个可用 token 时刻的三支路 β；缺失支路为 0。
- β 历史均值：对至少一个支路可用的共同历史槽求均值，三支路使用同一个分母。
- 注意力质量：对 4 个 head、10 次去噪、50 个 action query 求均值，再对每支路的 100 个历史 token 求和。
- 历史热力图：上述注意力保留每个历史槽；三个面板共用全段色标。
- 当前帧 query 热力图：完整 50×300 矩阵按每 5 个 action query 求均值、每 5 个历史 token 求和，显示为 10×60；未分箱矩阵保存在 NPZ。
- 对数增强色标：`log1p(1000*w/w_max)/log1p(1000)`，只改变颜色映射，可切换线性；悬停数值仍是原权重。

前两帧没有可用物理历史，曲线留空，其他 321 帧有效。有效帧 β 之和及三支路注意力质量之和均为 1。
无效 token 显示灰色。当前帧力估计无效时，历史窗口仍可能含有有效力 token，F 注意力不会必然立即归零。

全段平均注意力质量：I 约 53.23%，R 约 32.43%，F 约 14.34%。
这是权重分配统计，不能据此断言任务成功分别由各支路贡献这些比例。

## 新增字段与文件

Parquet 新增以下 float32 字段，原有列保持逐值一致：

| 字段 | 形状 | 含义 |
|---|---|---|
| `observation.model.beta_latest` | 3 | 最近有效时刻 β |
| `observation.model.beta_window_mean` | 3 | 共同历史窗口均值 β |
| `observation.model.attention_mass` | 3 | 三支路注意力质量 |
| `observation.model.attention_history` | 300 | I/R/F 各 100 槽，支路优先排列 |
| `observation.model.attention_token_valid` | 300 | 同顺序的 0/1 有效性 |
| `observation.model.history_relative_time_s` | 100 | 历史相对时间 |
| `observation.model.diag_valid` | 1 | 当前帧是否有可用物理记忆 |
| `observation.model.checkpoint_step` | 1 | 29999 |

数据集 `presentation/model_diagnostics/` 包含：

- `model_diagnostics.npz`：β 全历史、完整均值注意力、最后去噪步注意力、每步质量、有效性、预测动作。
- `metadata.json`：checkpoint、输入校验和、采样参数、归一化资产校验和、数值检查与导出源码校验和。
- `source_snapshot/`：实际使用的模型内核及导出脚本快照。
- `beta_attention_curves.csv`：可另行制图的逐帧曲线。
- `plot_data.json`、`beta_attention_demo.html`：独立交互页面及其数据。
- `attachment_receipt.json`：原数据列、视频和双频文件保留情况及完整性检查结果。

展示版 Fy 的原值与修订记录仍由原有 `presentation/force_original.json`、`force_show.json`、
`meta/presentation_edit.json` 保存。模型诊断没有覆盖这些文件。此目录为展示衍生数据，应保留其展示标记。

## 实现与回退记录

- `static/app.js`：新增三类模型图表、β 模式选择、热力图交互和色标切换。
- `tools/attach_v3_model_diagnostics.py`：将经核验的输出附加到展示数据集，保留原列并更新新增字段统计。
- `tools/build_v3_diagnostics_page.py`：生成独立 HTML 与 CSV。
- openpi 的 `scripts/export_v3_presentation_diagnostics.py`：独立模型诊断导出器，不修改生产采样内核。

lh 操作记录与原文件备份位于 `/home/lh/stapler_show_20261114/`，其中
`app.js.before_model_diagnostics` 为前端备份，`before_model_fields/` 为附加模型字段之前的数据与元数据备份。
检查结果：323 帧、321 个诊断有效帧；有限值、归一化和 mask 检查通过；原有列及视频、双频记录保持一致；
数据集完整性检查 0 errors、0 warnings。
