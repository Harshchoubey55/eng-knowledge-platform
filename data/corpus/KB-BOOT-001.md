---
id: KB-BOOT-001
title: Boot loops after OTA update
component: Boot
doc_type: runbook
---
# Boot loops after OTA update

## Verification failures

`ABL_VERIFY_FAIL` means the bootloader rejected the boot image signature. After an OTA this usually indicates an
anti-rollback index mismatch: the new image has a lower rollback index than the fused value. These devices cannot
be recovered in the field, so the issue is S1.

## DDR training at boot

If the boot log stops at `BOOT_DDR_TRAIN`, the memory training step failed. That is owned by team-memory, not
team-boot. See KB-DDR-001.
