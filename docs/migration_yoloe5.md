# 五类 YOLOE 数据池迁移清单

2026-12-14，Windows 工作树 `D:\YOLOv8_yoloe5_data_pool`，分支 `yoloe5-data-pool`。

## 来源

- GitHub `https://github.com/myzhao46-sudo/YOLOv8.git` 的 `distill_pipeline_clean`、本地 `bridge-plugin-proto` 与新分支初始提交均为 `ffb14dbf8d6b039554274dc4609248681579ed94`。建树时状态干净。原主工作区在 `harbor_expert_poc` 的 `c1833ac396b6002afee5a2257c93c64731c2a0f6`。
- 远端 heads 没有桥梁原型分支。本地引用、reflog 和 stash 未找到提交过的原型代码。完整原型在 `D:\YOLOv8_bridge_plugin_proto` 的未跟踪文件中。原始提交可还原旧双模型流程，无法单靠该 SHA 还原正式数据池实验。当前文件与实验记录的路径、哈希见 [来源清单](legacy_sources.json)，无法从这些信息证明每个源码文件自正式训练以来都没变过。
- 已对读 `D:\bridge_proto\step3\rgb_20261123_replayfix_mixed_replay` 的 report.md、resolved_config.yaml，主工作区 analysis 下的 upstream_models_1209 与 dataset_open_final_val_test_audit 两份报告。以第三步正式版为研究参考，早期第二步的特征与目标函数有差异。

## 迁移决策

| 原型位置 | 已核对的做法 | 新版决策 |
|---|---|---|
| tools/bridge_plugin_proto/step3_rgb/data.py | 目标 50，开发 40/10，正式重选 200，回放 100。文件、像素、来源、pHash 连通分组，回放冲突按同模态替补 | 保留划分隔离原则，重写五类映射和原图读取。后续需要授权历史训练池及场景组，禁止拿本次 val 冒烟生成正式训练池 |
| retrieval.py | 9 层整图 GAP，15/18/21 层各做 3×3 RoIAlign，分层归一化后拼接。全图余弦与双向实例最大余弦均值各半 | 新底模重新探测通道，缓存绑定权重、预处理和标签。五类实例只对同类匹配，避免异类高相似 |
| retrieval.py / checks.py | 正式版 FL1MI 为 Σᵢ min(maxⱼ∈A Sᵢⱼ, η max_q Sᵢq)，曾做 top100 粗筛、独立增益复算和随机对照 | 小池验证保留直接贪心。暂缓大池粗筛、FL2MI、复杂门控和正式效果对照 |
| plugin.py / engine.py | 六层残差、Up 零初始化、底模和 BN 锁定、原生检测损失与独立插件 | 用五类 YOLOE 实测路由重建。原 518,976 参数插件、旧特征缓存、旧 α 选择值均不迁移 |
| main.py / checks.py | 分开开发、正式和末态评价，核对原始输出、重载、有效梯度与参数变动 | 保留可验证的开关、身份和冻结检查，改为四个单用途入口。正式评估另行按目标类恢复和其余四类退化量设计 |
| tools/clean_pipeline、旧两类数据制作、专家、后融合和验收脚本 | 旧三类分割教师 + 单类桥梁专家 | 清理新工作树中的专用文件。保留原生 Ultralytics 及独立通用工具。历史源和结果仍在原处 |

旧报告的 target_test AP50 在 A、D 原始插件、D 开发选 α 时分别为 0.76395、0.76185、0.78422。后两者方向不同。单种子同源结果只能支持继续检查适配强度，不能预先断言新版五类恢复有效。旧 D 正式阶段 1,890 步 542.47 秒也不能用于证明新模型的 5070 Ti 现场耗时。
