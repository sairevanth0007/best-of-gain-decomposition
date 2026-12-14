# Ledger from `log_no_frozen_control.dat`

2418 candidates, operating point 625, expected best 0.6971, pool maximum 0.7110.

| Row | Lever | Multiplier | Gain at 625 |
|---|---|---|---|
| T3 | generating only in 1e6.5-1e7 | 3.26x | +0.0083 |
| T2 | the score's own resolution | -- | +0.0184 to +0.0184 |
| T4 | headroom, counted | -- | +0.0124 |
| T4 | headroom, fitted tail | -- | +0.0244 |
| T1/T2 | removing the repeats | 2.49x | +0.0093 |

Smallest first: T3 generating only in 1e6.5-1e7, T2 resolution (low end).

## Rows this log cannot fill

- **T1**: --valid-before and --valid-after not given: a yield gain cannot become an accuracy without them

## The five conditions

- I1 (T1): not met --- a valid share before and after the intervention being credited
- I2 (T2): met
- I3 (T3): not met --- supplied by the user as a measured multiplier (--lever); this tool prices a multiplier and does not measure one
- I4 (T4): met
- I0 (T1/T3): not met --- the frozen control's valid share, as --valid-before
