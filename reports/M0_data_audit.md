# M0 数据调查

- ATLAS 原始目录为 `/liuyutian/protein_jepa/datasets/ATLAS`。已有解包目录，首选直接读取。另有约 719 GB 的压缩包和预处理缓存。
- 在 `1bx7_A` 的第一条 XTC 中实际读到 783 个原子和 10,001 帧。XTC 时间为 0、10、20 ps 至 100,000 ps。提供方 README 声明 _fit.xtc 已去 PBC 并作配准。README 省略了 0 时刻导致的帧数差异。
- mdCATH 原始目录为 `/liuyutian/protein_jepa/datasets/mdCATH/repo/data`。HDF5 layout 为 `mdcath-only-protein-v1.0`。实测 HDF5 存有 320、348、379、413、450 K 分组。示例 `1vsaT01/320/0` 有 440 帧和 1,570 个原子的同形坐标及力数组，单位分别为 Å 和 kcal/mol/Å。HDF5 无逐帧时间字段，1 ns 来自本地数据说明和研究计划。PBC 状态须逐样本核查。
- 主 Python 为 `/opt/conda/bin/python` 3.13.5，NumPy 2.3.3、SciPy 1.18.1、MDTraj 1.11.2、h5py 3.16.0、PyTorch 2.8.0+cu129。CUDA toolkit 12.9，驱动 570.172.08，两张 A800-SXM4-80GB。另有 protein Conda 环境和独立 BioEmu2 venv。
- M0 落地顺序为读取器及物理契约、按拓扑选样及分组、实测 inventory、固定映射端到端 E0。先记录可复现的采样检查，再扩大全库审计。
