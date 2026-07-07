# Third-party Baseline Code

This folder keeps minimal upstream code needed for baseline implementation or reference.

- `tcn/`: Temporal Convolutional Network implementation from `locuslab/TCN`.
- `set_transformer/`: official Set Transformer modules from `juho-lee/set_transformer`.
- `iTransformer/`: minimal iTransformer model/layer files from `thuml/iTransformer`.

`XGBoost` is intentionally not vendored here because it is best installed as a Python package:

```bash
pip install xgboost
```

Please keep the upstream license files when redistributing this folder.
