---
id: KB-THM-001
title: Thermal throttling and shutdown thresholds
component: Thermal
doc_type: reference
---
# Thermal throttling and shutdown thresholds

## Thresholds

The thermal governor starts throttling CPU and GPU clocks at 95 C junction temperature. At 105 C it throttles the
camera ISP. `THERM_TRIP` and an emergency shutdown happen at 115 C. Skin temperature limit is 45 C.

## Sensor calibration

`TSENS_CAL_INVALID` at boot means the temperature sensor fuses were not read, and the governor falls back to
conservative limits. Devices then throttle early and feel slow. This is a manufacturing-data issue: route to
team-thermal with the device serial number.
