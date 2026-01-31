# classroom-vlm-segment-analyzer

课堂视频片段分析工具：按指定分段/时段裁剪视频，调用多种国内 VLM 接口生成结构化 JSON 结果，执行校验并产出汇总报告；支持批量边界测试与多智能体分析流程。

## 功能概览
- 分段裁剪：按中心时间或显式起止时间切出片段
- 多模型并行：一次运行可覆盖多个模型与多种输入模式
- 结构化输出：统一 JSON schema 校验与可读报告
- 失败回退：视频模式失败时自动抽帧切换多图模式
- 批量 sweep：多时长组合的边界测试
- 多智能体流程：问题 → 规划 → 汇总 → 扩写

## 目录结构（关键）
- config.yaml：模型与上传配置
- data/segments.json：待分析片段定义
- data/raw_videos/：原始视频存放目录
- clips/：裁剪后的片段缓存
- outputs/：运行输出（报告与结果）
- prompts/：提示词模板
- src/：核心逻辑

## 环境要求
- Windows / Linux / macOS
- Python 3.10+
- FFmpeg（可通过 PATH 调用，或在 config.yaml 中指定二进制路径）

## 安装
1. 创建虚拟环境
2. 安装依赖
3. 配置 API Key 与服务地址

## 配置说明（config.yaml）
### providers
用于配置模型服务端点、密钥与模型名称。
- base_url：服务地址
- api_key：密钥，支持 ENV 表示从环境变量读取
- model：具体模型名
- timeout / max_retries：请求超时与重试
- video_fps：视频抽帧帧率（可选）

### uploader
用于视频与帧图的上传方式。
- local_path：直接传本地路径
- base64：Base64 方式
- presigned_url：预签名 URL
- oss：阿里云 OSS

### ffmpeg
- binary：FFmpeg 可执行文件

### processing
- max_duration_sec：超过该时长可避免裁剪或降低 fps
- max_video_fps：最大帧率上限

### paths
- raw_videos_dir：原始视频目录
- clips_dir：裁剪片段目录
- outputs_dir：输出目录

## 数据准备
### 1) 原始视频
将视频放入 data/raw_videos/，或在 segments.json 中使用绝对路径。

### 2) segments.json 格式
必填字段：video_id、video_path、segments。

字段说明：
- segment_id：片段标识
- start_time/end_time：显式起止时间（优先级最高）
- center_time：中心时间（若未显式起止则由窗口计算）
- window_before_sec/window_after_sec：中心时间前后窗口
- report_claim：可选，用于注入提示词

示例：
{
	"video_id": "teacher",
	"video_path": "teacher.mp4",
	"segments": [
		{
			"segment_id": "seg-001",
			"center_time": "00:22:24",
			"window_before_sec": 30,
			"window_after_sec": 30,
			"report_claim": "老师讲解题目并进行板书"
		}
	]
}

## 提示词模板（prompts/）
提示词中可使用 {REPORT_CLAIM} 占位符，运行时会替换为 segments.json 中的 report_claim。

## 运行方式
### 1) 单次运行
python -m src.main run \
	--segments data/segments.json \
	--models qwen \
	--input-modes video \
	--durations 60

### 2) Sweep 边界测试
python -m src.main sweep \
	--segments data/segments.json \
	--models qwen,ernie,glm,yi \
	--input-modes video,multiframe \
	--durations 30,60,120

### 3) 多智能体流程
python -m src.agent_main \
	--question "本节课的教学流程与学生参与度如何" \
	--segments data/segments.json \
	--models qwen \
	--input-modes video \
	--durations 60

## 输出说明
输出目录结构：
outputs/{video_id}/{run_id}/{model}/

每个片段输出：
- {segment_id}_{duration}s.json：结构化 JSON
- {segment_id}_{duration}s.raw.txt：原始响应
- {segment_id}_{duration}s.readable.txt：可读文本

汇总文件：
- summary.csv：每次运行的明细结果
- report.md：汇总报告

## JSON 校验
结构化输出需满足 schema.json 与 Pydantic 校验：
- 必填 summary
- evidence 支持 fuzzy_time
- model_meta 记录模型与耗时

## 回退机制
优先尝试 video 模式；若输出不合法或失败，自动抽帧并调用多图模式（需在 input-modes 中提供）。

## 常见问题
1) 找不到 ffmpeg
在系统 PATH 中添加 ffmpeg，或在 config.yaml 中指定 ffmpeg.binary。

2) API Key 无效
将 api_key 填入 config.yaml，或使用 ENV 并配置对应环境变量。

3) 视频过大/超时
降低 durations，或在 processing 中调低 max_video_fps。

4) 结果为空或 schema 失败
检查提示词是否要求输出 JSON；查看 raw.txt 排查。

## 交付建议
- 固定版本依赖与配置备份
- 在 outputs/ 中保留最终报告与 JSON 结果
- 提供 segments.json 与 prompt 版本号记录
