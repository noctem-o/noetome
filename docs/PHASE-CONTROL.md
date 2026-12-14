# Prospective phase control

Frozen after the two 511-token threshold breaches, before generating this split.
The original acceptance decision is already FAIL. No condition here changes that
decision. The unit of analysis is an entire 512-token string, including its prefix.

On the 97 observed inputs, a four-line change to the trigonometric fixture removed
both mandatory distance breaches. This could reflect selection on two noisy failures.
Test a directional prediction with 16 fresh length-512 discrete uniform strings,
NumPy PCG64 seeded 260032003. No initial token insertion, no exclusion or rerolling.
The primary quantity is RMS logit error against the mathematical FP64 evaluator,
over all 512 × 512 entries per string. Predict lower error on at least 12 of the 16
strings for pre-rounding the phase computation in FP64. This is a descriptive
replication criterion and does not establish population prevalence.

Compare three additional conditions to isolate the factor. R3 retains upstream
powf, FP32 multiplication with the position and cosf/sinf. Phase64, for research
only, uses double-precision frequency, angle and trigonometry and rounds the
cosine and sine to FP32 before the usual FP32 rotations. R2 with R3 phases feeds
the measured FP32 phase pairs into otherwise unchanged R2. Record each path's
RMS error, maxima and the number of original mandatory distance breaches. Check
R1 versus R3 for all entries. Recapture all failed strict cases. Report separately
from the 97-case suite. No assumption that improving one readout improves another.
