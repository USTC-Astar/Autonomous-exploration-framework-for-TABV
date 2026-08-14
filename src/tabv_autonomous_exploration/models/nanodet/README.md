# NanoDet runtime model

该目录只保留 TABV 自主探索运行所需的部署文件，不包含训练数据、训练代码或检查点。

- `nanodet-plus-m_320_stair-v21-priority.onnx`：`320×320` NanoDet-Plus ONNX 模型；
- `nanodet-plus-m_320_stair-v21-priority.onnx.sha256`：启动前完整性校验；
- `stair_model_v21_deployment.json`：类别顺序、推荐阈值和验证指标。

默认类别顺序是：

```text
person, cat, dog, stair
```

如果要使用自己的模型：

```bash
NANODET_ONNX_MODEL=/absolute/path/to/model.onnx \
NANODET_CLASS_NAMES=person,cat,dog,stair \
./run_simulation.sh
```

兼容模型需使用 NanoDet-Plus 原始 ONNX 输出、`reg_max=7`、特征步长 `8,16,32,64`。楼梯视觉结果只生成候选和方向，不会跳过 ToF 几何支撑、自由走廊、上下平台和净空检查。

