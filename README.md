# In-Vehicle Coupon Recommendation System

![Python](https://img.shields.io/badge/Python-3.13-blue)
![RandomForest](https://img.shields.io/badge/Model-Random%20Forest-green)
![Streamlit](https://img.shields.io/badge/App-Streamlit-red)
![Dataset](https://img.shields.io/badge/Data-UCI%20ML%20Repository-orange)

![App Screenshot](outputs/figures/App.png)

---

## Business Problem

Untargeted promotional campaigns dilute conversion rates and inflate cost per
acquisition. This project analyzes real-world driving scenario data —
destination, weather, time of day, passenger context, and coupon type — to
predict whether a driver will accept a mobile coupon in a given moment. The
goal is to identify the contextual conditions under which coupon delivery
converts best, enabling a targeting rule that increases acceptance rate while
reducing wasted promotional spend.

---

## Key Findings

- **56.84%** baseline acceptance rate across 12,684 real driving scenarios
- **Coupon type is the strongest lever** — acceptance ranges from 73.5% (Carry out & Take away) down to 41.0% (Bar), a 32.5-point spread
- **Passenger context shifts acceptance by up to 17 points** — Friends present: 67.3% vs. Kids present: 50.5%
- **The best send time depends on coupon type** — Carry out & Restaurant(<20) peak at 2PM–6PM (82–87%), while Bar coupons stay weak (34–46%) across the entire day
- **Best single combination found:** Restaurant(<20) coupon, with friends, at 2PM/6PM — up to 82.8% acceptance
- **Worst single combination found:** Bar coupon, with kids present — 20.9% acceptance

---

## Model Performance

A Random Forest classifier was tuned via GridSearchCV (5-fold CV, optimized for F1-score).

| Model | Accuracy | F1-score |
|---|---|---|
| Random Forest (baseline) | 0.731 | 0.774 |
| **Random Forest (tuned, balanced)** | **0.736** | **0.771** |

Tuning traded a small amount of raw F1 for meaningfully better class balance:
recall on rejections improved from 0.62 to 0.67, while recall on acceptances
stayed strong at 0.78. Grouped feature importance (accounting for one-hot
encoding) confirms `coupon` type as the strongest reliable predictor (0.104),
consistent with the EDA findings.

---

## Business Recommendations

1. **Reallocate promotional budget toward low-commitment coupon types** — Carry out & Take away and Restaurant(<20) convert well above average across nearly every context, making them the safest default targeting choice
2. **Apply contextual filtering to Bar and mid-range restaurant coupons** — these convert well only in specific conditions (with a partner or friends present); sending them broadly wastes spend
3. **Avoid sending Bar coupons when children are present in the vehicle** — this is the single weakest segment identified (20.9% acceptance)
4. **Time campaigns by coupon category, not a blanket schedule** — the optimal send window varies by merchant type; a single "best time" rule would underperform a category-specific one

---

## Limitations & Ethical Considerations

- **Model accuracy is moderate, not production-grade.** 73.6% accuracy means roughly 1 in 4 predictions is wrong — sufficient to demonstrate the approach, but requiring further iteration (richer features, alternative models, more data) before real deployment.
- **Survey-based data, not observed behavior.** Responses reflect what participants said they would do in a hypothetical scenario, not verified real-world coupon usage — a known gap between stated and actual behavior in marketing research.
- **`occupation` ranks highest in raw feature importance but is a lower-confidence signal.** Random Forest importance is biased toward high-cardinality features (25 categories vs. `coupon`'s 5), and several occupation categories have small sample sizes. It is treated here as a secondary, exploratory finding rather than a primary business driver.
- **Demographic targeting risk.** The model uses `age`, `income`, `gender`, `education`, and `occupation` as predictors. Using these to decide who receives a promotional offer — rather than only contextual variables like coupon type, time, or weather — risks discriminatory targeting or pricing on protected attributes. Any real deployment would need a fairness review before using demographic fields as targeting inputs, not just predictive ones.

---

## Model

Random Forest Classifier | Accuracy: 0.736 | F1-score: 0.771 | Trained on 10,147 records | Tested on 2,537 records

*A shift toward category-specific, context-aware targeting could meaningfully reduce wasted coupon spend on low-converting segments like Bar coupons sent without a compatible passenger context.*

---

## How to Run

```bash
git clone https://github.com/FaeKiseki/coupon-recommendation-system.git
cd coupon-recommendation-system
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

---

## Author

**Esméralda Nguetse** (Fae Kiseki) — Data Analyst
[Portfolio](https://en.nguetse-esmeralda.workers.dev/) · [LinkedIn](https://www.linkedin.com/in/marie-rose-esméralda-nguetse-anamba-6248b2241)
