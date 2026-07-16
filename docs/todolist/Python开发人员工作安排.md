# Python 开发人员工作安排

## 1. 熟悉与了解comfyui

### 1.1 背景信息

`comfyui`我们暂时使用范围是生成案件素材，包括

* 图片
	* 证件照
	* 酒店照
	* 交通监控照（该模型是微调过的`lora`， 使用真实交通监控生成）
	* 社会监控
	* 闸机口照片
* 视频
	* 数字人
* 音频
	* 文字生成音频

### 1.2 服务器登录信息

暂时登录远程服务器`8.140.17.20`, 开发和调试，上面有一块`4090`显卡。

登录方式为

* 需要在本机装一个`xshell`或同类工具
* 登录服务器`ssh chloroplast@8.140.17.203 -p6191`, 该服务器的公网IP是通过`frpc`端口映射的，不是直接公网`ip`
* 密码私发

### 1.3 调试信息

#### 1.3.1 访问`comfyui`

**启动`conda`**

```
[chloroplast@localhost ~]$ conda activate comfyui
(comfyui) [chloroplast@localhost ~]$
```

**进入`comfyui`目录**

```
(comfyui) [chloroplast@localhost ~]$ cd /data/ComfyUI
(comfyui) [chloroplast@localhost ComfyUI]$ ls
```

**启动**

命令为`python main.py --listen --port 8188`

```
(comfyui) [chloroplast@localhost ComfyUI]$ python main.py --listen --port 8188

Prestartup times for custom nodes:
   0.0 seconds: /data/ComfyUI/custom_nodes/ComfyUI-Easy-Use
   0.0 seconds: /data/ComfyUI/custom_nodes/rgthree-comfy

Checkpoint files will always be loaded safely.
Total VRAM 24079 MB, total RAM 128203 MB
pytorch version: 2.7.1+cu128
Set vram state to: NORMAL_VRAM
Device: cuda:0 NVIDIA GeForce RTX 4090 : cudaMallocAsync
Using pytorch attention
Python version: 3.12.8 | packaged by Anaconda, Inc. | (main, Dec 11 2024, 16:31:09) [GCC 11.2.0]
ComfyUI version: 0.3.63
________________________________________________________________________
WARNING WARNING WARNING WARNING WARNING

Installed frontend version 1.25.11 is lower than the recommended version 1.27.7.

Please install the updated requirements.txt file by running:
/data/miniconda3/envs/comfyui/bin/python -m pip install -r /data/ComfyUI/requirements.txt
If you are on the portable package you can run: update\update_comfyui.bat to solve this problem.

This error is happening because the ComfyUI frontend is no longer shipped as part of the main repo but as a pip package instead.
________________________________________________________________________
[Prompt Server] web root: /home/chloroplast/.local/lib/python3.12/site-packages/comfyui_frontend_package/static
ComfyUI found: /data/ComfyUI
'/data/ComfyUI' added to sys.path
[Crystools INFO] Crystools version: 1.21.0
[Crystools INFO] CPU: Intel(R) Core(TM) i9-14900K - Arch: x86_64 - OS: Linux 4.18.0-553.el8_10.x86_64
[Crystools INFO] Pynvml (Nvidia) initialized.
[Crystools INFO] GPU/s:
[Crystools INFO] 0) NVIDIA GeForce RTX 4090
[Crystools INFO] NVIDIA Driver: 580.82.09
theUpsiders Logic Nodes: Loaded
```

**调试**

访问`http://8.140.17.203:6188/`, 暂时比较慢，后续搬家后再局域网调试速度回正常

#### 1.3.2 `grpc`调试方式

**启动`conda`**

```
[chloroplast@localhost ~]$ conda activate comfyui
(comfyui) [chloroplast@localhost ~]$
```

**进入代码目录**

```
(comfyui) [chloroplast@localhost marmot]$ cd /data/ComfyUI/marmot/
(comfyui) [chloroplast@localhost marmot]$
```

**启动**

```
(comfyui) [chloroplast@localhost marmot]$ ./start_services.sh
ComfyUI found: /data/ComfyUI
'/data/ComfyUI' added to sys.path

Prestartup times for custom nodes:
   0.0 seconds: /data/ComfyUI/custom_nodes/rgthree-comfy
   0.0 seconds: /data/ComfyUI/custom_nodes/ComfyUI-Easy-Use

Checkpoint files will always be loaded safely.
Total VRAM 24079 MB, total RAM 128203 MB
pytorch version: 2.7.1+cu128
Set vram state to: NORMAL_VRAM
```

**调试**

* `8.140.17.203:6192`: GPU端口号，串行, 一次处理一个请求，涉及调用下显卡资源的代码在此端口下
* `8.140.17.203:6193`: CPU端口号，并行，一次可以处理多个请求，在CPU调用下使用

可以在`grpc`服务注册内看见哪些服务属于`gpu`还是`cpu`

### 1.4 环境信息

最小环境在`/data/build/`, 该环境为编译的`docker`镜像环境

```
(comfyui) [chloroplast@localhost marmot]$ cd /data/build/
(comfyui) [chloroplast@localhost build]$ ls
comfyui  comfyui-env  comfyui-nodes  go-env
```

1. `comfyui`: 基础镜像，既启动`comfyui`框架的环境
2. `comfyui-nodes`: 在基础镜像之上，添加`custom_nodes`节点，并编译支持的环境
3. `comfyui-env`: 开发环境镜像, 业务代码开发所需要的依赖

上述3个镜像是逐级依赖, `3->2->1`

### 1.5 组织过程资产

#### 1.5.1 目前工作流

```
https://gitee.com/chloroplast/jaq-ai-image/tree/master/docs/comfyui
```

有所有在使用的工作流, 同时有3个文档**需要更新**

* 概念说明.md, 整理中一些需要额外记录的概念再此更新
* 模型说明.md, 用到的模型再此更新和记录
* 节点说明.md, 用到的节点再此更新和记录

[更新说明](https://gitee.com/chloroplast/jaq-ai-image/tree/master/docs/version)

#### 1.5.2 安装和调试

查看`JAQ-ops/doc/组织过程资产`(私有仓库)

* [comfyui](http://192.168.1.95:9092/jaq-oa-group/JAQ-ops/-/tree/main/doc/%E7%BB%84%E7%BB%87%E8%BF%87%E7%A8%8B%E8%B5%84%E4%BA%A7/comfyui)
* [qwen模型生图](http://192.168.1.95:9092/jaq-oa-group/JAQ-ops/-/tree/main/doc/%E7%BB%84%E7%BB%87%E8%BF%87%E7%A8%8B%E8%B5%84%E4%BA%A7/qwen%E7%94%9F%E5%9B%BE)
	* 对应代码为`/data/ComfyUI/marmot/mapp/railway/model/gateway_photo.py`
* [向量数据库](http://192.168.1.95:9092/jaq-oa-group/JAQ-ops/-/tree/main/doc/%E7%BB%84%E7%BB%87%E8%BF%87%E7%A8%8B%E8%B5%84%E4%BA%A7/%E5%90%91%E9%87%8F%E6%95%B0%E6%8D%AE%E5%BA%93)
	* 用于`RAG`
* [图数据库](http://192.168.1.95:9092/jaq-oa-group/JAQ-ops/-/tree/main/doc/%E7%BB%84%E7%BB%87%E8%BF%87%E7%A8%8B%E8%B5%84%E4%BA%A7/%E5%9B%BE%E6%95%B0%E6%8D%AE%E5%BA%93)

### 1.6 代码说明

| 代码 | CPU | GPU | 备注 |
| ---- | ---- | --- | --- |
|  `avatar/model/avatar.py` | - | 支持 | 生成证件照 |
| `avatar/model/compare_face.py` | 支持 | 支持 | 人脸比对, 暂时使用CPU |
| `education/model/courseware.py` | 支持 | - | PPT解析 |
| `education/model/document.py` | 支持 | - | 文档解析相关(拆分文档, 后续存储向量) |
| `education/model/vector.py` | - | 支持 | 向量存储和查询 |
| `education/model/voice.py` | - | 支持 | 音频解析 |
| `education/model/videopy` | - | 支持 | 视频解析 |
| `hotel/model/photo.py` | - | 支持 | 酒店照片 | 
| `railway/model/railway.py` | - | 支持 | 火车闸机口照片 |
| `traffic_monitor/model/traffic_monitor.py` | - | 支持 | 交通监控 |
| `vehicle/model/change_plate.py` | 支持 | - | 替换车牌 | 
| `vehicle/model/vehicle.py` | - | 支持 | 生成车辆照片 |

### 1.7 工作安排以及后续要开发事项

#### 1.7.1 待处理工作

* 阅读所有代码
	* **为所有代码添加注释**，了解所有工作流的节点以及参数
* 准备`pytest`, 整理所有可以编写`pytest`的代码
	* 整理函数
	* 整理编写的伪代码
	* 整理完成以后和@丁克斌碰下在开发
* 为`GPU`相关代码编写冒烟测试, 既运行后可以完整运行一遍，并且识别输出检测所有组件是否正常

#### 1.7.2 问题

* `education/model/document.py`目前文档拆分解析就是把一个大的文档拆分为小的段落以及`overlap`内容，其中如`PPT`一段内容过长，无法有效拆分，后续需要处理
* `vehicle/model/change_plate.py`不分照片替换车牌无法有效识别

