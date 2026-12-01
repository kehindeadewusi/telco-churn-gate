## Table of Contents

- [Introduction](#introduction)
- [Business Objectives](#business-objectives)
- [Problem Framing](#problem-framing)
- [Model Results](#model-results)
- [High-Risk Retention Personas](#high-risk-retention-personas)
- [Final Takeaway & Recommendations](#final-takeaway--recommendations)

## Introduction

| Name | Student number | Email |
|---|---|---|
| Kehinde Adewusi | 20251105  | 20251105@novaims.unl.pt |
| Pedro Fonseca | xxx  | xxx@novaims.unl.pt |
| Nuno Pinto | 20251906  | 20251906@novaims.unl.pt |
| Alice Vieitas | yyy  | yyy@novaims.unl.pt |


## Business Objectives

The business objectives of this solution is to predict Telco churn of customers given data gathered in the previous quarter. The cost of new acquisitions is significantly higher than retaining existing customers and the goal is to prevent churn. Given customer data, it is beneficial to identify churn.

Additionally, understanding churn characteristics will help to know where to invest marketing spend to retain the identified classes of customers with high probabilities of churning.

## Assumptions
- Output that matters is a Yes/No churn prediction plus a risk probability used to prioritize limited retention outreach capacity.
- Core modeling population: **6,589 existing customers** (`Customer Status` = `Churned` or `Stayed`), excluding `Joined` customers (454) per the project scope.

## Problem Framing
- Supervised learning: We have a labelled dataset.
- Classification problem: with a target i.e. churn or no-churn (`1,869` churned = **28.4%**, `4,720` stayed = **71.6%**).
- We do not have a continuous flow of data and the data is small enough to fit in memory, so plain batch learning is employed.

### Performance measure

Because the dataset is imbalanced (**28.4% churn**), accuracy alone is misleading. We selected:
- **PR-AUC (Average Precision)** as the primary model-selection metric (focuses directly on how well the model identifies the minority churn class).
- **Recall** (share of real churners caught) and **Precision** (share of flagged customers who actually churned, protecting retention budget), balanced via **F1-Score** using a cross-validated decision threshold.
- **ROC-AUC** to evaluate overall risk-ranking quality across all thresholds.

---

## Model Results

We benchmarked 8 candidate models via 5-fold stratified cross-validation on the 80% training split (including an unrestricted Decision Tree to quantify overfitting), tuned the top 3 models via cross-fold search optimizing PR-AUC, compared a soft-voting ensemble against the best single tuned model, and evaluated the winner **once** on the untouched 20% held-out test set.

- **Selected model**: Tuned `GradientBoostingClassifier` (CV-tuned decision threshold = `0.373`)
- **Held-out test performance**:
  - **PR-AUC**: **0.8792**
  - **ROC-AUC**: **0.9342**
  - **Recall**: **78.3%** (catches nearly 8 out of 10 real churners)
  - **Precision**: **75.1%** (3 out of 4 flagged customers actually churned)
  - **F1-Score**: **0.7670**

---

## High-Risk Retention Personas

To turn churn probabilities into concrete retention actions, we clustered the **1,966 high-risk customers** flagged by the model (`29.8%` of existing customers) using **pre-churn features only** (`telco/scripts/churn_clustering.py`), then checked retrospective `Churn Category` afterward to validate why each group leaves:

| Persona | Customers | Actual Churn | Avg Tenure | Avg Monthly Bill | Monthly $ at Risk | Share of $ at Risk | Recommended Action |
|---|---:|---:|---:|---:|---:|---:|---|
| **New Unprotected Fiber** | 878 | 80.1% | 10.1 mo | $80.2 | **$70,402** | **46.4%** | **Priority calls:** free Tech Support / Online Security trial + 1-year contract incentive |
| **High-Value Power Users** | 624 | 69.4% | 32.9 mo | **$97.6** | **$60,890** | **40.1%** | **VIP retention:** loyalty discount or price-lock to transition off Month-to-Month |
| **Early Low-Spend Non-Fiber** | 464 | **86.0%** | 7.3 mo | $44.0 | $20,426 | 13.5% | **Low-cost digital outreach** (email/SMS or Fiber upgrade) — reserve agent calls for Fiber groups |

*(Across all three personas, **Competitor** is the #1 retrospective churn reason at 41%–49%, followed by Attitude at 16%–19% and Dissatisfaction at 15%–16%.)*

---

## Final Takeaway & Recommendations

**The churn model catches 78.3% of churning customers with 75.1% precision, and combining its risk ranking with 3 customer personas shows that 86.5% of monthly revenue at risk ($131k of $152k) is concentrated in two Fiber Optic groups.**

### Recommended Next Steps for the Head of Customer Retention
1. **Prioritize outreach by the model's risk score + monthly revenue** rather than calling all Month-to-Month customers equally.
2. **Focus live retention-agent calls on the two Fiber Optic personas** (*New Unprotected Fiber* and *High-Value Power Users*), pairing early-tenure customers with Tech Support/Security trials and long-tenure high-bill users with annual contract loyalty locks.
3. **Handle Early Low-Spend Non-Fiber customers through low-cost automated campaigns** (email/SMS or upgrade offers), preserving agent capacity where the revenue impact is highest.
4. **Address competitive pressure directly**: because 41%–49% of churners leave for competitors, retention offers must match competitive pricing and service quality.

### Limitations
- **Single Q3 snapshot**: the dataset has no multi-quarter history, so observed patterns show associations rather than proven causality and should be monitored for drift once new quarters arrive.
- **Reaching a likely churner is not keeping one**: the model estimates which customers are most likely to leave and maximizes churners *reached* within limited capacity, not guaranteed churners *retained*. Retention lift must be validated through a controlled A/B campaign.
