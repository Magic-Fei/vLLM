#!/bin/bash

# vllm serve /data/model/Tencent-Hunyuan/HunyuanOCR \
#   --trust-remote-code \
#   --served-model-name HunyuanOCR \
#   --max-num-batched-tokens 5120 \
#   --no-enable-prefix-caching \
#   --mm-processor-cache-gb 0 \
#   --gpu-memory-utilization 0.5 \
#   --port 8210



vllm serve PaddlePaddle/PaddleOCR-VL \
    --trust-remote-code \
    --max-num-batched-tokens 16384 \
    --no-enable-prefix-caching \
    --mm-processor-cache-gb 0 \
    --port 8210
  
 