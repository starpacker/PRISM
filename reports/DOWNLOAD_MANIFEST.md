# 外部资源流量

| 事项 | 网络字节 | 说明 |
| --- | ---: | --- |
| 本地数据、代码、权重及环境调查 | 0 | 在现有文件系统中读取 |


| 日期 | 资源 | 下载前确认的字节 | 实际内容字节 | 用途 |
| --- | --- | ---: | ---: | --- |
| 2026-11-25 | PyPI SPIB metadata | 8,956（HTTP HEAD） | 8,956 | 核对作者、版本、依赖和 wheel 大小 |
| 2026-11-25 | PyPI `spib-1.1.0-py2.py3-none-any.whl` | 12,112（PyPI metadata） | 12,112 | 作者发布版基线。SHA-256 `23c2d65b040e5f8890b36fc9696c7f972292cd1ca050f2c3927d4c4df2f1e0b9` |

累计下载内容 21,068 字节，约 0.021 MB。估计含 HTTP/TLS 开销低于 0.1 MB。wheel 保存在本地 `runs/offline_assets/`，安装使用 `--no-index --no-deps --target`。无权重或数据下载。
