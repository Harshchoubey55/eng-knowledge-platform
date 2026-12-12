---
id: KB-GFX-001
title: GPU hang and page-fault triage guide
component: GPU
doc_type: runbook
---
# GPU hang and page-fault triage guide

## Recognising a GPU hang

A GPU hang is reported as `GFX_HANG_DETECTED` after the hardware watchdog fires (default 2 seconds of no progress).
The driver attempts soft recovery; if recovery fails you will see `GFX_RECOVERY_FAILED` and the display freezes.
Games and Vulkan apps are the most common triggers.

## Page faults

`GFX_PAGE_FAULT` with a faulting address means a shader or command buffer touched unmapped memory. Collect the
fault address, the context name and the `gfx_kmd` version. Page faults are usually application bugs unless they
reproduce across several unrelated apps.

## Known issue KI-3302: Vulkan pipeline compile hang

Compiling large Vulkan pipelines with subgroup operations can hang the shader compiler in `gfx_kmd` 12.0 and 12.1.
Symptom: the app freezes on a loading screen and logs `GFX_HANG_DETECTED`. Fixed in `gfx_kmd` 12.2.
Workaround: disable pipeline caching in the app.
