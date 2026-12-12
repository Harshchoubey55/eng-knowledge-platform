---
id: KB-USB-001
title: USB-C power delivery and adb issues
component: USB
doc_type: runbook
---
# USB-C power delivery and adb issues

## PD negotiation failures

`USB_PD_TIMEOUT` means the power delivery contract was not negotiated within 500 ms, so the device falls back to
5 V / 500 mA and charges slowly. Record the charger model and cable. Owner is team-usb even though the symptom is
slow charging.

## adb disconnects

adb dropping every few minutes with `USB_LINK_RESET` is usually a cable or hub issue; ask for a direct port test
before filing.
