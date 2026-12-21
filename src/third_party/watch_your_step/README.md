# Watch Your Step 官方源码

上游项目为 ETH Zürich 的 [foothold-prediction-model](https://github.com/leggedrobotics/foothold-prediction-model/tree/284555bddc9ef4817d82be0a3f6491fbe7a32af4)，固定提交为 `284555bddc9ef4817d82be0a3f6491fbe7a32af4`。本目录的 `model.py`、`labels.py` 分别是上游 `fpm/foot_pred/model.py`、`fpm/foot_pred/labels.py` 的逐字副本。版权与 MIT 许可见 [LICENSE](LICENSE)。

A2 调用上游的 FootPredictor、NormalizedFootPredictor 和 compute_strictly_future_contact_positions，后者内部调用 world_to_root。A2 适配位于 `src/tasks/locomotion/go2_supermimic/mdp/a2_perception.py`。适配层将实际接触的承重历史转换为四足连续支撑状态，构造航向坐标姿态，并对重置和时间窗末端缺失标签进行掩码。局部高度采样沿用上游在最近栅格中心叠加整数偏移的做法，加上 A2 雷达未知单元与图龄。
