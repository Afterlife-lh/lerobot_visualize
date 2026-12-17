# PiPER 电流与末端力图表（2026-10-26）

在「可视化编辑器」加载数据集并打开一个 Episode，点击数据图表中的「滤波电流」「电流残差」「末端三维力」。首次点击按需计算当前片段，结果在内存缓存，最多保留8段；原有 State/Action、六维 Force/Torque 图表继续使用原入口。

## 图表定义

| 图表 | 通道 | 定义 |
| --- | --- | --- |
| 滤波电流 | J1～J6，A | 因果中值5点，再 EMA α=0.2，首样本初始化 |
| 电流残差 | J1～J6，A | 滤波电流 − 冻结的滤波目标动态无接触电流模型预测 |
| 末端三维力 | Fx/Fy/Fz，名义N | V3 `piper_nominal_wrench_v1` 解算结果；下拉框选择基座系或末端link6系 |

末端力参考点为 **link6原点**，不是另行标定过的夹爪TCP。名义电流换算系数为 `(1.18125,1.18125,1.18125,0.95844,0.95844,0.95844)` N·m/A，遵循 `Jᵀ wrench = −额外电机驱动力矩`；特征长度0.1m、条件数上限100、最小归一化奇异值0.001，与V3训练前端相同。末端系结果由同一参考点的基座系力乘 `R_base_link6ᵀ` 得到。它用于观察趋势，不能解释为经测力计标定的绝对力。

## 时间与编辑映射

- 数据集需要有完整 `dual_rate/` 高频侧录。30Hz单频数据集仍可使用原有编辑功能；新图表明确提示缺少高频记录，不把30Hz电流当作100Hz模型输入。
- 已裁剪数据使用 `meta/force_control_crop.json` 和 `force_control_source/` 完整前缀回放，并校验当前片段来源文件哈希。兼容合并后的来源命名空间。
- 模型按100Hz反馈逐样本更新，导数使用与既有在线预测器相同的5点延迟中心差分，约20ms可用延迟；不补造前后端导数。
- 页面按每个30Hz `decision_monotonic_s` 选取 **available时间不晚于该决策** 的最近预测结果，参考样本年龄上限50ms。图表展示的是与视频对齐的30Hz点，不代表显示全部100Hz点；没有未来数据插值。
- 高频间隔超过30ms、segment变化、反馈时间缺失、反馈年龄超过30ms或故障/新鲜度标记无效时，重置滤波器并中断旧结果沿用。当前片段之前的上下文异常也参与检查。
- 删除帧和重排 Episode 后，通过 `_orig_indices` 与 `_orig_frame_idx` 映射回原始侧录。新增桥接帧、过期/未就绪数据、奇异姿态的力均显示为 `null` 空缺，不画成0、不跨缺口连线。
- 图表沿用原有缩放、平移、视频定位和两次点击选帧；当前帧表新增电流、残差和力的数值。所有计算只读，不写入数据集、不进入另存/归一化/裁剪流程，也不连接机械臂。

## 单片段展示修订（2026-11-13）

对用户明确要求另存的展示数据集，可增加 `observation.presentation.tool_fy_N` 和 `observation.presentation.tool_fy_edited` 单通道字段。仅修订标记为1且原力估计有效的帧，覆盖末端link6坐标系的Fy；基座系、Fx/Fz、电流和残差继续使用原始回放结果。无效力区间保持空缺。原始Fy、原有效性标记、源文件哈希和具体方法保存在数据集内。

后端API和页面均显示 `metadata.presentation` / 展示修订提示；页面对尚未重启的旧后端提供同口径的显式字段读取，因此无需中断正在使用的编辑器。没有上述字段的数据集沿用原始回放。展示处理不能被解释为新增的测力计标定或真实零外力测量。

`tools/create_stapler_show.py` 为此次指定数据的可复现导出程序：读取 `stapler/press_the_stapler_paper` 的Ep 2，输出 `stapler/press_the_stapler_paper_show` 的Ep 0，323帧。104–137与236–255帧的末端Fy经展示处理，中间区间和无效区间保留。使用原有单片段导出、电流侧录裁剪及完整上下文归档流程，视频逐字节复制。

## 代码位置与冻结资源

- `force_plot_service.py`：完整上下文校验、回放、因果对齐、编辑帧映射、缓存。
- `piper_force_runtime/`：只含NumPy的离线计算快照，编辑器无需安装 LeRobot SDK、Torch 或 JAX。
- `app.py`：每个编辑器独立服务，增加 `GET /api/episode/<index>/force-plots`。
- `static/app.js`、`templates/index.html`：三张选项卡、末端坐标选择、状态提示和空值绘制。
- `tests/test_force_plots.py`：因果性、上下文校验、反馈断线、编辑映射、数值符号与坐标转换测试。

冻结模型来自 `lerobot_force/outputs/piper_dynamic_current_baseline_filtered_three_segments/model.json`，SHA-256为 `abfd6171aa5baadd42837eb763d4b7a2ba8a3ebfa626a097fdf4e0c0f1367bb1`。运行时核对该值。

`current.py`保留原 `piper_filtered_current_core.py` 的计算主体，仅改为本地离线模块导入；`dynamic.py`抽取原动态模型的特征和预测函数；`gravity.py`原样复制已审计的标准PiPER模型（包含0.6kg/0.04m末端负载）；`nominal.py`保留 `openpi/contact/nominal_force.py` 的计算主体，仅把配置导入改为独立数据类。未复制训练或机械臂控制代码。冻结快照避免图表因外部训练仓库、Python环境或模型文件移动而改变。

验证：项目全部81项回归测试通过（含首批新增与相关裁剪API/质量测试28项）；在合并插头数据集第0、39、77段完成只读计算，并与原预测器连续100个样本逐项对照，电流及残差绝对差≤1e-12。浏览器检查三张曲线及坐标切换。
