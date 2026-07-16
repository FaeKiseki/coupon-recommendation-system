# In-Vehicle Coupon Recommendation System
### Executive Summary

**Client context:** Retail/restaurant marketing director seeking to reduce
cost per conversion on mobile promotional campaigns.

---

**The Problem**

Coupons are currently distributed without regard to context, diluting
conversion rates and inflating promotional spend. This analysis of 12,684
real driving scenarios identifies which conditions — coupon type, passenger
presence, time of day — drive acceptance, to inform a targeted delivery rule.

**Key Findings**

| Finding | Impact |
|---|---|
| Coupon type is the strongest driver | 73.5% (Carry out) vs. 41.0% (Bar) acceptance — a 32.5-point spread |
| Passenger context shifts acceptance sharply | 67.3% (with friends) vs. 50.5% (with kids) |
| Optimal send time depends on coupon category | No single "best time" — Carry out peaks at 2PM (86.7%), Bar stays weak all day |
| Best-performing combination | Restaurant(<20), with friends, at 2PM–6PM: up to 82.8% |
| Worst-performing combination | Bar coupon, with kids present: 20.9% |

**Recommendation**

Shift from blanket coupon distribution to a **context-aware targeting rule**:

1. Default to low-commitment coupons (Carry out, Restaurant<20) — they convert well across nearly all contexts
2. Reserve Bar and mid-range restaurant coupons for favorable contexts only (partner or friends present)
3. Suppress Bar coupons entirely when children are present
4. Time each campaign by coupon category rather than a single company-wide schedule

**Model**

A tuned Random Forest classifier (73.6% accuracy, F1: 0.771) validates these
patterns statistically and could power a real-time scoring engine, pending
further validation on live conversion data rather than survey responses.

**Limitations**

Model accuracy is moderate (~1 in 4 predictions incorrect) and based on
hypothetical survey responses rather than observed purchase behavior. Any
production use should exclude demographic fields (age, income, gender) from
targeting decisions to avoid discriminatory pricing risk, relying instead on
contextual variables (coupon type, time, passenger, weather).