## 进入容器-执行serve
```
  vllm bench serve \
    --base-url http://127.0.0.1:8000 \  #测试脚本和vLLM服务在同一台机器上
    --endpoint /v1/chat/completions \   #调用的API端点_聊天模型
    --backend openai-chat \             #指定API的兼容后端(定义了性能测试客户端与 vLLM API 服务器通信时所使用api和数据格式所使用openai-chat)
    --model Qwen3-32B-W8A8 \            
    --tokenizer /model \                # 指定本地的 Tokenizer 路径
    --dataset-name random \
    --random-input-len 2048 \         #生成的 Prompt 的长度为 2048 个 Token
    --random-output-len 128 \         #生成的输出长度为 128 个 Token
    --num-prompts 10 \                #共发送10个请求
    --max-concurrency 1 \             #只发送一个请求
    --ready-check-timeout-sec 0 \     #0 表示不进行就绪检查，立即开始发送测试请求。
    --save-detailed  \                #保存详细每个请求的延迟数据，json文件
    --save-result \                   #汇总结果数据，csv或json
    --result-dir "./log/"             #保存结果文件的目录
```
### serve遇到问题
当--dataset-name custom 自定义数据的时候，遇到pandas库找不到等问题。
解决：```pip install "vllm[bench]"```: 在核心功能的基础上，额外安装所有与性能基准测试相关的依赖库，其中就包括 pandas。

## serve性能测试—基本原理

### 1.准备数据
1.根据你的参数（如 --dataset-name 或 --random-input-len），在本地生成一批测试用的 prompt（提示词）。
它会先进行一个 “就绪检查”（ready-check），向 http://127.0.0.1:8000/v1/models 发送请求，确保 vLLM 服务器已经成功启动并加载了模型。
### 2.并发请求模拟:
它会启动一个客户端池（Client Pool），池中的客户端数量由 --max-concurrency 参数决定（在你的命令中是 16）。
这 16 个客户端会同时、独立地向 vLLM 服务器发送推理请求。
为了模拟持续的负载，当一个客户端完成一个请求后，它会立刻发送下一个请求，直到所有 --num-prompts (100 个) 都发送完毕。
### 3.性能数据收集:
每个客户端在发送请求时会记录一个开始时间戳。
当客户端收到服务器的完整响应时，会记录一个结束时间戳。
它还会解析响应内容，记录下生成的 Token 数量。
### 4.结果计算:
总吞吐量 (Total Throughput): (所有请求生成的 Token 总数) / (从第一个请求开始到最后一个请求结束的总时间)。
延迟 (Latency):
TTFT (Time to First Token): 从请求发出到收到第一个 Token 的时间。
ITL (Inter-Token Latency): 收到第一个 Token 后，后续每个 Token 之间的平均间隔时间。
成功率: 成功收到响应的请求数 / 总请求数。

## vllm bench serve和vllm bench throughput的区别
```
VLLM_USE_MODELSCOPE=True
vllm bench throughput \
  --model Qwen/Qwen3-8B \
  --dataset-name random \
  --input-len 128 \
  --output-len 128
```
serve通过HTTP API的方法和端到端延迟 和吞吐量，包含网络开销。
throughput通过直接函数调用，纯计算延迟和吞吐量，相当于不包含网络开销（不包含将输出结果返回给客户端的网络或 I/O 时间），相当于 测试的是 vLLM 引擎完整的推理计算时间，属于一个理论性测试

## 配置在 docker-compose.yml 文件中的参数-可修改的参数
```
python3 -m vllm.entrypoints.openai.api_server
      --model /model
      --quantization ascend   #量化格式
      --block-size 128        #拆分成大小为 128 Token 的块(对于长序列或高并发场景，调大 block-size 可以减少内存碎片和元数据管理开销。)
      --gpu_memory_utilization 0.9    #90%的显存
      --max_num_batched_tokens 65536  #设置调度器在一个批次（Batch）中处理的最大 Token 总数
      --max-model-len 40960       #支持输入输出不超过40960
      --served-model-name Qwen3-32B-W8A8   #设置在 API 请求中使用的模型名称。
      --tensor-parallel-size 4    #4张显卡
      --max-num-seqs 512   #单次迭代的最大序列数(请求堆积的缓冲区大小)
```

## 根据性能结果-调整参数-提供吞吐量-降低延迟-单变量实验

### 调整max_num_batched_tokens 参数（ (最大批处理 Token 数) 是 vLLM 调度器的一个核心配置）
将 --max_num_batched_tokens 从 65536 调整到 32768，目的是降低延迟，但却引发错误，```Value error, Ascend scheduler is enabled without chunked prefill feature.
Argument max_num_batched_tokens (32768) is smaller than max_model_len (40960).```
这个减小操作，使得 max_num_batched_tokens 的值首次低于了模型固有的 max_model_len，从而触发了这个保护性的 ValueError。
### 结论：
以目前性能结果来看，若增大此值，会增加吞吐量，但同时也会添加延迟，所以为了保证Mean TTFT (ms)，首字延迟的值可实用性，此值大小不改变。

### 调整max-num-seqs 参数，从 512 增加到 768，观察吞吐量和延迟的变化。
1.低请求量低并发（16 并发 100 请求）：调大参数后，吞吐量直接下降 33%，延迟暴增 4 倍，性能严重劣化。
2.高请求量低并发（16 并发 1000 请求）：调大参数后延迟略有下降，吞吐量小幅提升，此时大参数的调度优势才开始体现。
### 结论：
目前这个场景是20人左右使用，属于低并发，将其此参数增大，不会增大吞吐量和降低延迟。

### 调整max-num-seqs 参数，从 512 降低到 384，观察吞吐量和延迟的变化。
max-num-seqs参数是384，吞吐量和延迟都优于512的情况，真实数据见附表格excel。

### 调参最终结论：
调小参数（到 348）性能优于中间值（512）——  max-num-seqs 这个参数，以目前性能测试数据分析，348是最佳的值。

## 性能测试结论：

### 延迟多久
*以目前场景20人，当系统最佳支持 20 个并发用户时，估算的平均首字延迟大约在 730 ms 左右。*

### 以目前数据来看最多支持多少个人使用

*1.如果尽可能多的 token，那么数据显示在 64 并发时，每秒输出 token 数达到峰值 857.42 tok/s。此时，系统的硬件资源（GPU）被利用得最充分。从纯吞吐量角度看，系统在 64 并发时达到性能极限。*

*2.考虑1秒延迟和吞吐量的情况-如果你能接受约 1.1 秒的首字延迟，那么 32 个并发用户是一个在吞吐量和延迟之间取得良好平衡的选择。*

*3.-如果你的延迟要求非常严格（例如，必须低于 1 秒），那么 16 个并发用户是更安全的上限。*

