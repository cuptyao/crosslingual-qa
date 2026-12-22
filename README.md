# 基于证据搜索的跨语问答引用纠错研究

## 启动与演示

在 Windows 上把整个压缩包解压到普通文件夹。安装 Python 3.9 或更高版本后，双击“启动系统.cmd”。也可以在本目录打开终端，运行以下命令。

```powershell
python -X utf8 -B app.py
```

程序在本机 127.0.0.1 选择空闲端口，自动打开浏览器。如果窗口没有弹出，把终端打印的地址复制到浏览器。按 Ctrl+C 停止。主程序和评测只依赖 Python 标准库，运行时无需网络、模型权重或密钥。HTML 需要 Python 服务提供数据。

1. 在第 13 题点击“运行 A* 搜索”，对照原引用和拳击报道。展开“对照标注原文”，可查整篇文章。
2. 选择“地球起源”，先用等权对照运行，再切到验证集校准后运行。第 47 题的选项保持为 D，所引文章从第 1 名变为第 7 名。展开搜索顺序可查看实际访问的文章。
3. 选择“新加坡”观察误选同主题文章的情况。切到“消息来源”观察命中原文但选项仍错的情况。
4. “48 题对比”读取上次完整评测的结果。单题页的选项为已保存的模型回答，搜索由后端重新计算。题目下拉框可切换全部 48 题。

## 复核论文

在本目录依次运行。要保留随包的原始计时，可以先复制目录，在副本中运行。

```powershell
python -X utf8 -B evaluate.py
python -X utf8 -B audit.py
```

- `evaluate.py` 用 40 道验证题选权重，再在测试题上对比 A*、统一代价搜索与穷举。结果写入 `results/summary.json` 和 `results/cases.csv`。重新计时受硬件、负载和 Python 版本影响，网页重启后读取更新的表格。
- `audit.py` 检查各题的原始可见文章，计算同一候选范围下的对照，并核对四个选项对应的 192 条路径。输出 `results/paired.json`。变化列表中的正数是新命中的题号，负数是失去命中的题号。
- `results/cases.csv` 中 correct 表示选项正确。model、first、equal、calibrated 分别表示原引用、首篇、等权和校准策略的文章命中标记。gold_rank 为 0 表示原文未进前 20 名。selected 与 segment 从 1 开始。expanded 统计展开的文章，exact 统计补齐全部向量维度的片段，full 是候选片段总数。
- `results/human.csv` 保存一名评阅者对三个定向案例的原判和后续说明。可用文本编辑器以 UTF-8 打开。案例不用于参数选择。
- `data/index.json` 和 `data/vectors.bin` 保存候选排名、文章、题目和预编码的 384 维向量。向量以小端 float32 顺序写入。搜索函数的输入为候选表、查询向量序号和两个权重。标准答案和标注文章只用于事后核查或验证集调参。
- `data/qwen.json` 是前期本地生成记录，`data/context.json` 按题号保存跨语模型实际看到的文章编号。保留原始记录是为了控制生成的随机性。文章命中只核对编号，不能证明片段支持结论。

## 可选的特征与生成复现

上述演示和搜索实验可直接使用随包数据。若要从原文重新编码，在另一份项目副本中操作。原实验使用 Windows x64、Python 3.9.13。安装 `requirements.txt` 中的依赖，下载 [Belebele.zip](https://dl.fbaipublicfiles.com/belebele/Belebele.zip) 与 [Xenova 多语言 E5 模型](https://huggingface.co/Xenova/multilingual-e5-small/tree/main)。把 tokenizer.json 和 onnx/model_quantized.onnx 放在同一个 e5 目录。数据压缩包 SHA-256 为 `c645e750e111404806751509b5aa3f808a01e6029cd225d37e966dc694aca9e4`。

```powershell
python -m pip install -r requirements.txt
python -X utf8 prepare.py --data Belebele.zip --encoder e5 --answers data/qwen.json --output data
python -X utf8 evaluate.py
python -X utf8 audit.py
```

需要重跑生成时，使用 [llama.cpp b7400](https://github.com/ggml-org/llama.cpp/releases/tag/b7400) 和 [Qwen2.5 1.5B Instruct Q4_K_M](https://ollama.com/library/qwen2.5:1.5b-instruct-q4_K_M)，将 GGUF 保存为 qwen.gguf。原模型文件的 SHA-256 为 `183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4`。在一个终端启动服务。

```powershell
.\llama-server.exe --model .\qwen.gguf --host 127.0.0.1 --port 18765 --threads 6 --threads-batch 8 --ctx-size 3072 --parallel 2
```

在第二个终端运行以下命令。检索、生成和特征准备共用种子 42 和默认的 48 题。生成器重新作答可能产生不同的选项或拒答。固定选项评测要求所有跨语初答都有选项，出现拒答时程序会明确提示。

```powershell
python -X utf8 retrieval.py --data Belebele.zip --encoder e5 --output rerun/retrieval.json
python -X utf8 experiment.py --retrieval rerun/retrieval.json --output rerun/evaluation.json
python -X utf8 prepare.py --data Belebele.zip --encoder e5 --answers rerun/evaluation.json --output data
python -X utf8 evaluate.py
python -X utf8 audit.py --retrieval rerun/retrieval.json
```

## 数据署名

问题、选项、文章及其来源链接来自 Bandarkar 等的 [Belebele 数据集](https://github.com/facebookresearch/belebele) 和 [ACL 2024 论文](https://aclanthology.org/2024.acl-long.44/)。本文进行了子集抽取、双语对齐、窗口划分、编码和结果标注。数据内容及其改编部分按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 许可分享，文章来源见 index.json 的 source 字段。压缩包内含测试和验证所需数据，不含模型权重。
