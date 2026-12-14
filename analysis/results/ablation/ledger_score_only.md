# Ledger from `log_score_only.dat`

2418 candidates, operating point 625, expected best 0.6971, pool maximum 0.7110.

| Row | Lever | Multiplier | Gain at 625 |
|---|---|---|---|
| T4 | headroom, fitted tail | -- | +0.0244 |

## Rows this log cannot fill

- **T1**: --valid-before and --valid-after not given: a yield gain cannot become an accuracy without them
- **T2**: neither a repeat key nor a file of trusted scores: the largest row of most ledgers cannot be filled, and the loop is then credited with what its score could not see
- **T3**: no --lever given: this tool prices a measured multiplier and does not measure one, so the proposal row needs the user's own measurement
- **T4_counted**: no repeat key column: add one of key, params, parameter_count, repeat_key, arch to get the counted ceiling, the effective budget and the worth of removing the repeats

## The five conditions

- I1 (T1): not met --- a valid share before and after the intervention being credited
- I2 (T2): not met --- either trusted scores for some candidates or a repeat key
- I3 (T3): not met --- supplied by the user as a measured multiplier (--lever); this tool prices a multiplier and does not measure one
- I4 (T4): not met --- a repeat key, without which only the fitted tail is available
- I0 (T1/T3): not met --- the frozen control's valid share, as --valid-before
