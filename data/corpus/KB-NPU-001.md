---
id: KB-NPU-001
title: NPU inference accuracy and timeout issues
component: NPU
doc_type: known_issue
---
# NPU inference accuracy and timeout issues

## Known issue KI-7015: INT8 accuracy drop on npu_rt 2.0

Quantized INT8 models lose 3 to 8 points of top-1 accuracy on `npu_rt` 2.0 because per-channel scales are
rounded to per-tensor. Fixed in `npu_rt` 2.1. FP16 models are not affected. Workaround: run the model in FP16.

## NPU_TIMEOUT

`NPU_TIMEOUT` is raised when an inference job exceeds 5 seconds. It usually means the model has an operator that
falls back to the CPU in a loop. Ask for the model file and the operator coverage report.
