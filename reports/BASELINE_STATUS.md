# Baseline 状态

| 方法 | 本地资源 | 当前状态 |
| --- | --- | --- |
| MDGen | `/liuyutian/mdgen_src/mdgen-master`、official split CSV、`/liuyutian/mdgen_run/weights/atlas.ckpt` | 资源已定位，PRISM 推理待运行 |
| BioEmu2 | `/liuyutian/protein_jepa_frame/ipa_gle_clean/experiments/bioemu2_upstream_python.sh` 指向独立环境与 upstream 源码 | 资源已定位，权重、本地 MSA 与 PRISM 推理待核验 |
| SPIB | 相邻项目 `baselines/spib.py` | 本地适配代码已定位，原生包和复现待核验 |
| VAMP | 相邻项目 `baselines/run_v4d_vamp2*.py` | 本地代码已定位，线性 VAMP 和物理 VAMP-CG 需分别验证 |
| ConfRover | 待定位本地代码和 checkpoint | 待核验 |
| ASCG | 待定位本地代码和作者示例 | 待核验 |
