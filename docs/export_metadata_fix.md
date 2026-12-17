# 通用导出元数据修复与高频质量检查建议

日期：2026-10-17。

## 通用导出修复

问题根因位于 `DatasetEditor.save_as()`：它复制输入 `info.json`，只重算部分字段，导致裁剪后 `total_videos`、`total_chunks` 和 `splits` 可能仍是裁剪前的值。这个问题与电流裁剪选项无关。

本次修复在通用保存入口生效，覆盖可视化编辑器普通另存、批量数据裁剪（勾选和不勾选电流选项均覆盖）、追加拼接、字段编辑、力值归零以及调用此保存入口的命令行裁剪。没有改动独立格式转换器和 ROS2 转换器的实现。

- `total_videos`：完成视频导出后，按实际输出的视频映射数量计算，而不是简单使用片段数乘声明相机数。因此缺失的相机文件不会被计成已经输出的视频。本修复本身不补造缺失视频。
- `total_chunks`：按实际导出的 episode 编号和 `chunks_size` 计算；空输出为 0。
- `splits`：使用每条保留 episode 的原始编号和新编号重建区间。例如从原始 80 段中保留 78 段，且全部原属训练集，则输出 `train: "0:78"`。
- 已有训练/验证/测试归属保持不变；某个 split 被删空时写为 `"0:0"`。输入缺少 split 定义时默认将导出片段归入 train。
- 仅支持 LeRobot v2.1 的单个非负 `起点:终点` 区间。某个 split 在追加拼接后变为多个不连续区间时拒绝导出，要求按 split 分别处理，不能取最小/最大编号把中间的验证数据一起划进训练集。
- 构建和校验导出计划在创建/清理输出目录之前进行，错误 split 不会先清空已有输出目录。

代码位置：`app.py`（通用保存流程）、`dataset_export_metadata.py`（纯 split 重映射）；测试位于 `tests/test_dataset_export_metadata.py`、`tests/test_export_metadata_api.py`。

回归测试覆盖：普通另存、普通裁剪、电流同步裁剪、追加拼接、跨 chunk、相机文件缺失、空输出、训练/验证归属保持、非法 split 和不连续 split 拒绝，以及计划失败时已有目录保护。按 dignified-python 规范将纯映射逻辑与文件写出分离，便于独立验证，未整体重构旧编辑器。

## 已转换数据集的定点修复状态

对象：`/home/lh/.cache/huggingface/lerobot/force/data_bottle2box_261016_1_forceafter/meta/info.json`。

用户已删除错误转换的数据集并决定重新转换，因此本轮只修改程序，不再对数据集做定点修复。原问题中的两项值如下，新版工具在重新导出时会自动生成正确值：

| 字段 | 修复前 | 修复后 |
| --- | --- | --- |
| `total_videos` | 160 | 156 |
| `splits.train` | `0:80` | `0:78` |

**本轮没有对现有数据集执行定点修复**，没有重建已删除目录或改动其他数据集。本机留存了此前检查时下载的原始 `info.json`：`C:/Users/17365/Desktop/lerobot_xiazhi/.codex-staging/metadata_fix_20261017/data_bottle2box_info_before.json`。修复候选文件未替换到任何实际数据集。

用户重新转换后再进行新输出检查；程序回归测试只使用临时合成数据。

## 验证和部署

通用元数据修复与高频质量检查合计包含 51 项 Python 单元/集成测试，其中 34 项不依赖 Flask/Parquet，可在本机运行；另有 JavaScript 警告面板最小 DOM 测试。完整测试在服务器上执行，三端同步后核对文件哈希。所有测试均使用临时合成数据，不依赖真机。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python -m unittest discover -s tests -v
node --check static/batch_tools.js
node tests/test_batch_tools_quality.cjs
```

原工具代码备份分别为本机 `.codex-staging/metadata_fix_20261017/before/`、lh 和 zcj 的 `lerobot_visualize-main/visualize_before_metadata_fix_20261017.tar.gz`。运行中的旧服务需重启才会加载修复。

## 高频异常检查：已接入程序

勾选“是否裁剪电流力控（李豪课题用）”后，预览和导出均对最终保留区间进行质量检查，与编号/时间映射的硬校验分开：

1. 统计相邻高频采样的实际间隔，报告异常次数、最大间隔以及所在 episode、样本编号和相对时间。
2. 根据每个关节的反馈时间戳检查电流、角度和夹爪反馈年龄，不只信任原始 `all_feedback_fresh` 标志。
3. 在约 100Hz 的数据中，将超过 30ms 的采样间隔/反馈年龄作为固定警告阈值；这是质量预警，不是电机故障判据，也不是自动删帧规则。最终训练有效性门限仍由 v3 特征前端决定。
4. 局部异常在页面显示警告，并保存到 `meta/force_control_quality.json`，包括原/新 episode 编号、样本编号、相对时间、异常幅度；不自动删除整个 episode、不插值伪造电流、不修改原始样本。每类最多保留 50 个示例，完整计数和截断标志始终保存。非有限值、时间倒序或不能确认对齐关系等结构错误仍阻止导出。
5. 后续训练特征生成阶段，依据异常时刻和滤波/导数/短时历史的实际影响范围屏蔽窗口，避免只删两条原始行却留下受污染的历史。

检查用完整来源补足裁剪起点前的一条采样关系，避免漏掉跨起点间隔。反馈年龄只在接收时钟内计算；时间戳缺失意味着无法验证新鲜度，会明确警告而不是默认为正常。单调采样时钟不会与系统接收时钟直接相减。

代码位于 `force_control_quality.py`、`force_control_crop.py`、`static/batch_tools.js` 和 `templates/batch_tools.html`，不导入机器人后端。原始数据中的 84ms 间隔不会被“修平”；本次只改工具程序，不改变用户的片段筛选或信号处理策略。
