---
title: Modem logging guide
doc_type: runbook
---
# Modem logging guide

## Enabling logs

Enable modem logging from the engineering menu before reproducing. Logs are written to `/data/vendor/modem/`.
`RIL_` lines come from the radio interface layer, `MDM_` lines from the modem firmware.

## Sharing logs

Modem logs can contain the subscriber identity. Share them only through the internal tracker, never by e-mail.
