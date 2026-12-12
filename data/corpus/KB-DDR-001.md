---
id: KB-DDR-001
title: Memory training failures and ECC events
component: DDR
doc_type: runbook
---
# Memory training failures and ECC events

## Training failures

`BOOT_DDR_TRAIN` or `DDR_TRAIN_FAIL` at boot is a memory training failure. Common causes are marginal LPDDR5X parts
and an outdated `ddr_ctl` training table. Capture the training log and the DRAM vendor ID.

## ECC events

`DDR_ECC_CORRECTABLE` events are logged and counted; more than 100 per hour should be reported as S3.
`DDR_ECC_UNCORRECTABLE` means data was corrupted in memory. Treat it as S1 data corruption and request the
physical address and temperature at the time of the event.
