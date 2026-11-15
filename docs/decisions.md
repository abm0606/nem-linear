# Decision log

The brief requires every method to state how it handles regime breaks and the information set.
Log every choice that could change a number in the report: date, decision, alternatives, reason.
Short entries are fine. The point is that the methods section can be written from this file.

| Date | Decision | Alternatives considered | Reason / evidence |
|------|----------|-------------------------|-------------------|
| 2026-11-15 | June 2022 regime window: **12–24 Jun 2022, all regions** (`suspension_start/end`) | per-region windows (QLD from 12 Jun, NSW/VIC/SA from 13 Jun; SA AP ended 22 Jun) | AEMO: administered pricing from 12 Jun (QLD) / 13 Jun (NSW, VIC, SA); market suspension 15 Jun 14:05 – 24 Jun. One window covering every affected day is simplest. |
| YYYY-MM-DD | June 2022 suspension: **dummy** (`regime.handling: dummy`) | exclude rows | TODO |
| YYYY-MM-DD | Temperature: realised value of the target half-hour used as a proxy for a day-ahead forecast | lagged temperature only | TODO: quantify how much it helps on val |
| YYYY-MM-DD | 5-min → 30-min: mean of six 5-min RRPs; intervals with n_obs < 6 are … | drop / keep | Data check 2026-11-15: 0 incomplete and 0 missing intervals in all 5 regions (Oct 2021 – Sep 2026), so the choice has no effect on this sample. TODO: state the rule anyway |
| YYYY-MM-DD | Refit frequency: every 7 days | daily | runtime; check on val that daily refit changes MAE by < x% |
| YYYY-MM-DD | Training window: expanding | rolling 730 days | TODO |
| YYYY-MM-DD | ARX features: … | | |
| YYYY-MM-DD | LEAR candidate set: … ; lambda by LassoCV + TimeSeriesSplit(5) | LassoLarsIC (AIC), as in Lago et al. | TODO |
| YYYY-MM-DD | Spike logit: class_weight = … | balanced / none | compare Brier and PR-AUC on val |
