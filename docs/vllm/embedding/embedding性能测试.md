# Embedding 性能测试

## 概述
- 基于 vLLM 部署的 Qwen3-Embedding-0.6B，使用 vllm bench serve 进行压测。
- 目标：评估在“多人并发上传”和“大文件上传”场景下，调参前后吞吐量与可处理文本长度的变化。

## 测试环境与配置
### vLLM 中配置的参数
```bash
python3 -m vllm.entrypoints.openai.api_server \
  --model /model \
  --block-size 128 \#vLLM 的 KV 缓存块大小（单位：tokens），块越大，缓存效率越高，但显存占用越多
  --gpu_memory_utilization 0.9 \
  --max_num_batched_tokens 16384 \#	单个批次最大处理的 token 数（批处理上限，越大吞吐量越高，但显存占用越多）
  --max-model-len 4096 \#模型支持的最大输入 token 长度（Embedding 模型的输入文本最长可到 4096 个 token）
  --served-model-name Qwen3-Embedding-0.6B \
  --port 8001 \
  --host 0.0.0.0 \
  --tensor-parallel-size 4 \
  --max-num-seqs 512 \#最大并发序列数（同时处理的请求数上限，越大并发越高，显存占用越多）
  --runner pooling \ #指定 embedding 模型的运行器类型为pooling（池化）
  --convert embed \#指定模型类型为 embedding（嵌入模型）
  --no-enable-chunked-prefill \ #关闭分块预填充（Chunked Prefill），该优化对文本生成有用，对 Embedding 模型无意义，关闭可减少开销  
  --no-enable-prefix-caching \    # 关闭前缀缓存（Prefix Caching
  --disable-log-stats     #关闭 vLLM 的性能统计日志


```

### 压测命令
```bash
vllm bench serve \
  --base-url http://127.0.0.1:8001 \
  --model Qwen3-Embedding-0.6B \
  --tokenizer /model \   #指定了 Tokenizer 的路径-嵌入模型需要明确指定tokenizer
  --trust-remote-code \
  --backend openai-embeddings \ #指定测试的 API 端点路径，对应 OpenAI Embedding 的标准接口路径
  --endpoint /v1/embeddings \
  --dataset-name sharegpt \  #指定测试数据集的类型为「ShareGPT 格式」
  --num-prompt 50000 \
  --dataset-path ./ShareGPT_V3_unfiltered_cleaned_split.json \
  --save-detailed \
  --save-result \
  --result-dir ./log/
```

### 数据集下载
```bash
wget https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
```

## 调参项
- max-num-seqs：512 → 1024  低并发文本推荐值(128~256) 高并发文本：512~1024
- max_num_batched_tokens：16384 → 32768
- max-model-len：4096 → 8192

## 数据与结果
### 40,000 请求的整体验证
| 项目 | 调整前 (40k) | 调整后 (40k) | 提升 |
| --- | ---: | ---: | --- |
| 总 Token | 281,571 | 6,291,281 | 单请求 token ≈22.35x |
| 耗时 (s) | 275.69 | 289.88 | +5% |
| 吞吐量 (Token/s) | 1,021 | 21,703 | ≈21.27x |
| 单请求平均 Token | 7.04 | 157.28 | ≈22.35x |

计算说明：
- 281,571 / 40,000 ≈ 7.04 token/请求
- 6,291,281 / 40,000 ≈ 157.28 token/请求
- 21,703 / 1,021 ≈ 21.27 倍吞吐量提升

### 20,000/30,000/40,000 请求的吞吐量对比
| 请求数 | 调整前吞吐量 (Token/s) | 调整后吞吐量 (Token/s) | 提升倍数 |
| --- | ---: | ---: | ---: |
| 10,000 | 2,179 | — | — |
| 20,000 | 1,776 | 37,593 | ≈21.17x |
| 30,000 | 1,437 | — | — |
| 40,000 | 1,021 | 21,703 | ≈21.27x |

### 20,000 请求的 Token 明细
| 请求数 | 总 Token | 平均 Token/请求 |
| --- | ---: | ---: |
| 20,000（前） | 199,842 | 9.99 |
| 20,000（后） | 4,441,373 | 222.07 |

说明：
- 提升 max-model-len 后，单请求可容纳的 token 数显著提高（≈22x），长文本处理能力增强。
- 提升 max_num_batched_tokens 与 max-num-seqs，使批处理与并发能力提升，带来整体吞吐量 ≈21x 的增长。

## 结论
- 长文本吞吐量提升巨大；短文本场景下并发提升不明显。
- 在 20k/40k 请求下，吞吐量提升约 21 倍；单请求可处理 token 数提升约 22 倍。
- 调参组合（更长 max-model-len、更大批次上限、更高并发上限）对大文件 embedding 性能显著改善。

![alt text](image.png)