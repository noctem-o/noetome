# Prospective replication | v1 unchanged

13 December 2026, after the first 65 cases and before generating the next 32.
The first suite exposed a mandatory FP64 comparison failure on boundary-511-0.
The existing 65 cases remain part of the decision. No new result can remove it.

An independent extreme input check showed that adding 1e25 on all channels could
overflow the RMS sum, silently yielding finite logits. The host now records and
rejects new invalid, divide-by-zero or overflow exceptions and restores the entering
environment. No model arithmetic has been changed. Also use Linux VmHWM for
process-local peak RSS. Preserve the original comparison and timing logs.

To retest after this correction, repeat all 65 cases and compare every digest to
the first run. Add 32 unseen cases from NumPy PCG64 seed 260032002, four successive
uniform draws at each length in the original order. Call these replication-N-I.
Use the same thresholds, same checks and same ten fresh process rule. Retain new
failures and long-context diagnostic alarms. Report the first confirmation split
and this replication separately. The additional cases are a check against tuning
to already visible inputs. The eight length-1 rows across these two splits do not
promise distinct starting IDs. No BOS insertion or resampling.

Supplementary coordinate study uses seed 260032007 for 31 new QR grids,
seed 260032008 for norm-matched directions, and the identity. Use the last row's
L2 change, its centred analogue and the absolute fixed-margin change. Record rank
agreement with the identity and transport controls. These are exploratory with no
new release threshold. The original rotations and implementation are missing.
