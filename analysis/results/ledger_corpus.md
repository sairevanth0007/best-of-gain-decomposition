# Ledger from `params_onepoch.dat`

3630 candidates, operating point 625, expected best 0.6834, pool maximum 0.6903.

| Row | Lever | Multiplier | Gain at 625 |
|---|---|---|---|
| T2 | the score's own resolution | -- | +0.0131 to +0.0131 |
| T4 | headroom, counted | -- | +0.0068 |
| T4 | headroom, fitted tail | -- | +0.0096 |
| T1/T2 | removing the repeats | 1.16x | +0.0006 |

Smallest first: T2 resolution (low end).

## Rows this log cannot fill

- **T1**: --valid-before and --valid-after not given: a yield gain cannot become an accuracy without them
- **T3**: no --lever given: this tool prices a measured multiplier and does not measure one, so the proposal row needs the user's own measurement

## The five conditions

- I1 (T1): not met --- a valid share before and after the intervention being credited
- I2 (T2): met
- I3 (T3): not met --- supplied by the user as a measured multiplier (--lever); this tool prices a multiplier and does not measure one
- I4 (T4): met
- I0 (T1/T3): not met --- the frozen control's valid share, as --valid-before
