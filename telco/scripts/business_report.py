"""Generate a standalone Business EDA HTML report from existing EDA outputs.

Run from the repository root: uv run python scripts/business_report.py
No changes to the EDA, raw data or CSV/PNG outputs are made.
"""

import argparse
from base64 import b64encode
from html import escape
from pathlib import Path

import pandas as pd

TABLES = {
    "data_quality": "Integrated dataset quality",
    "categorical_validation": "Original category validation",
    "demographic_analysis": "Demographic segments",
    "geographic_analysis": "Cities with at least 50 customers",
    "behavior_analysis": "Behaviour and contract segments",
    "internet_services_analysis": "Internet service adoption",
    "financial_profile": "Financial profile by customer status",
    "price_analysis": "Monthly charge bands",
    "financial_exposure": "Financial exposure by feature",
    "numerical_associations": "Numerical associations with churn",
    "categorical_associations": "Chi-square tests and Cramér's V",
    "statistical_tests": "Mann–Whitney U and rank-biserial effect size",
    "interaction_analysis": "Feature interactions",
    "retention_segments": "Rule-based retention segments",
    "churn_category": "Reported churn categories",
    "churn_reason": "Reported churn reasons",
    "segment_churn_reasons": "Reported categories within retention segments",
}

CHARTS = {
    1: ["01_missing_values"],
    2: ["02_target_distribution"],
    3: ["03_age_group", "03_dependents", "03_geographic_churn"],
    4: [
        "04_tenure_group",
        "04_contract",
        "04_offer",
        "04_internet_type",
        "04_premium_tech_support",
        "04_online_security",
    ],
    5: [
        "05_financial_distributions",
        "05_price_group",
        "05_exposure_contract",
        "05_exposure_internet_type",
    ],
    6: [
        "06_correlation_matrix",
        "06_categorical_associations",
        "06_contract_tenure_group",
        "06_offer_tenure_group",
        "06_offer_contract",
        "06_internet_type_price_group",
        "06_contract_internet_type",
    ],
    7: [
        "07_segment_churn",
        "07_segment_exposure",
        "07_retention_priority",
        "07_churn_category",
        "07_churn_reason",
    ],
}

CHAPTERS = [
    "Configuration",
    "Data Understanding & Quality",
    "Target Variable Analysis",
    "Customer Demographics & Geography",
    "Customer Behaviour & Services",
    "Financial Analysis",
    "Statistical & Multivariate Analysis",
    "Customer Segmentation & Retention Insights",
    "Conclusions & Key Findings",
]

CSS = """
:root {--ink:#222a32;--muted:#586471;--line:#dce1e5;--paper:#fff;--bg:#f3f5f6;--accent:#9d2929;}
*{box-sizing:border-box} html{scroll-behavior:smooth;scroll-padding-top:20px}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.65 system-ui,-apple-system,'Segoe UI',sans-serif}
a{color:inherit} .layout{max-width:1540px;margin:auto;display:grid;grid-template-columns:245px minmax(0,1fr);gap:30px;padding:24px}
nav{position:sticky;top:24px;align-self:start;padding:22px 16px;background:white;border:1px solid var(--line);border-radius:8px;max-height:calc(100vh - 48px);overflow:auto}
.brand{font-weight:750;letter-spacing:.08em;font-size:12px;margin:0 0 15px;color:var(--muted)}
nav a{display:block;text-decoration:none;padding:9px 10px;font-size:13px;border-radius:4px;line-height:1.35}nav a:hover,nav a:focus-visible{background:#e8edf0}nav a span{color:var(--muted);font-variant-numeric:tabular-nums;margin-right:6px}
main{min-width:0} header{background:#242d35;color:white;border-radius:8px;padding:35px 36px;margin-bottom:20px}
.eyebrow{font-size:11px;letter-spacing:.13em;text-transform:uppercase;font-weight:700;color:var(--muted)}header .eyebrow{color:#c6d0d8}h1{font-size:clamp(28px,4vw,48px);line-height:1.12;letter-spacing:-.035em;margin:12px 0}header p{max-width:760px;color:#dce3e8;margin:10px 0 0}header .meta{font-size:12px;margin-top:22px}
section{background:white;border:1px solid var(--line);border-radius:8px;padding:26px 30px;margin:0 0 20px;scroll-margin-top:20px}h2{font-size:25px;line-height:1.25;letter-spacing:-.02em;margin:0 0 14px}h3{font-size:17px;margin:22px 0 8px}p{margin:8px 0 14px} .kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:18px 0}.kpi{border:1px solid var(--line);border-top:3px solid #49545e;padding:15px 13px;border-radius:5px}.kpi .value{font-size:clamp(20px,2.4vw,31px);font-weight:750;letter-spacing:-.045em;line-height:1.2;font-variant-numeric:tabular-nums}.kpi .label{font-size:12px;color:var(--muted);margin-top:5px}.kpi.risk{border-top-color:var(--accent)}
.insight{border-left:3px solid #53616d;padding:10px 15px;background:#f4f6f7;margin:16px 0}.insight p{margin:0}.note{font-size:13px;color:var(--muted)}.chart-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:18px 0}figure{border:1px solid var(--line);border-radius:5px;margin:0;padding:10px;min-width:0;background:#fff}figure.wide{grid-column:1/-1}figure img{display:block;width:100%;height:auto}figcaption{font-size:12px;color:var(--muted);padding:7px 4px 0}
details{margin:12px 0;border:1px solid var(--line);border-radius:5px}summary{cursor:pointer;padding:12px 14px;font-weight:650;font-size:14px;background:#f5f7f8}summary:hover{background:#e9edf0}.table-wrap{overflow-x:auto;padding:0 10px 10px}table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}th,td{padding:8px 10px;border-bottom:1px solid #e6eaed;text-align:right;white-space:nowrap}th{background:#e9edf0;font-weight:650}td:first-child,th:first-child{text-align:left}td.text,th.text{text-align:left}tbody tr:nth-child(even){background:#f8f9fa}tbody tr:hover{background:#edf1f3}ul{padding-left:22px}li{margin:5px 0}.methods{display:grid;grid-template-columns:1fr 1fr;gap:8px 20px}.methods div{border-top:1px solid var(--line);padding:10px 0}.methods strong{display:block}.footer{color:var(--muted);font-size:12px;text-align:center;padding:10px 0 25px}.print{border:1px solid var(--line);background:white;padding:8px 12px;border-radius:4px;cursor:pointer;margin-top:18px;font:inherit;font-size:12px}.summary-row{display:flex;justify-content:space-between;align-items:center;gap:8px}.pill{font-size:12px;color:var(--muted)}
@media(max-width:1050px){.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.layout{grid-template-columns:200px minmax(0,1fr);gap:16px;padding:16px}section{padding:22px}.chart-grid{grid-template-columns:1fr}}
@media(max-width:700px){.layout{display:block;padding:10px}nav{position:static;max-height:none;margin-bottom:14px}nav a{display:inline-block}header{padding:24px}section{padding:18px}.methods{grid-template-columns:1fr}}
@media print{body{background:white;font-size:10pt}.layout{display:block;padding:0}nav,.print{display:none}header,section{border:0;padding:12px 0;margin:0 0 12px}header{background:white;color:#222}header p,header .eyebrow{color:#444}.chart-grid{grid-template-columns:1fr 1fr}figure,.kpi{break-inside:avoid}h2,h3{break-after:avoid}.table-wrap{overflow:visible}table{font-size:8pt}th,td{white-space:normal;padding:4px}details{break-inside:auto}tr{break-inside:avoid}thead{display:table-header-group}.kpis{grid-template-columns:repeat(4,1fr)} }
"""


def pct(value):
    return f"{value:.2f}%"


def money(value):
    return f"${value:,.2f}"


def integer(value):
    return f"{int(value):,}"


def read_outputs(directory):
    """Require every expected source; preserve literal 'None' categories."""
    required = [directory / f"{name}.csv" for name in TABLES]
    required += [
        directory / "figures" / f"{name}.png"
        for names in CHARTS.values()
        for name in names
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit(
            "Missing EDA outputs. Run business_eda.py first:\n" + "\n".join(missing)
        )
    frames = {
        name: pd.read_csv(directory / f"{name}.csv", keep_default_na=False).rename(
            columns={"Unnamed: 0": "Feature"}
        )
        for name in TABLES
    }
    return frames


def format_value(value, column):
    if isinstance(value, str):
        return escape(value) if value else "—"
    if pd.isna(value):
        return "—"
    if column in {"P_Value", "Holm_P"}:
        return "Underflow (0 in CSV)" if value == 0 else f"{value:.3e}"
    if column in {"Pearson", "Spearman", "Abs_Pearson", "Cramers_V", "Rank_Biserial"}:
        return f"{value:.4f}"
    if column in {
        "Churn_Rate",
        "Churn_Share",
        "Customer_Share",
        "Exposure_Share",
        "Share (%)",
        "Missing (%)",
    }:
        return pct(value)
    if column == "Monthly_Exposure" or "Revenue" in column or "Charge" in column:
        return money(value)
    if column in {
        "Customers",
        "Churned",
        "Unique",
        "Missing",
        "Integrated Missing",
        "Original None",
        "Original Empty",
        "Sample_Size",
    }:
        return integer(value)
    return f"{value:,.2f}"


def html_table(frame):
    def cell(value, column):
        cls = ' class="text"' if isinstance(value, str) else ""
        return f"<td{cls}>{format_value(value, column)}</td>"

    headers = "".join(
        f'<th scope="col">{escape(str(c).replace("_", " "))}</th>'
        for c in frame.columns
    )
    rows = "".join(
        "<tr>" + "".join(cell(v, c) for v, c in zip(row, frame.columns)) + "</tr>"
        for row in frame.itertuples(index=False, name=None)
    )
    return f'<div class="table-wrap"><table><thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table></div>'


def table_block(frame, title, opened=False):
    return f'<details{" open" if opened else ""}><summary>{escape(title)} <span class="pill">· {len(frame)} rows</span></summary>{html_table(frame)}</details>'


def figures(directory, chapter):
    blocks = []
    wide = {
        "06_correlation_matrix",
        "07_retention_priority",
        "07_churn_reason",
        "03_geographic_churn",
    }
    for name in CHARTS.get(chapter, []):
        encoded = b64encode(
            (directory / "figures" / f"{name}.png").read_bytes()
        ).decode("ascii")
        label = name[3:].replace("_", " ").capitalize()
        cls = ' class="wide"' if name in wide or len(CHARTS[chapter]) == 1 else ""
        blocks.append(
            f'<figure{cls}><img loading="lazy" src="data:image/png;base64,{encoded}" alt="{escape(label)}"><figcaption>{escape(label)} · Original EDA figure</figcaption></figure>'
        )
    return '<div class="chart-grid">' + "".join(blocks) + "</div>"


def insight(text):
    return f'<div class="insight"><p><strong>Key finding.</strong> {text}</p></div>'


def section(number, content):
    return f'<section id="ch{number:02}"><div class="eyebrow">Chapter {number:02}</div><h2>{escape(CHAPTERS[number])}</h2>{content}</section>'


def build_report(directory):
    data = read_outputs(directory)
    profile = data["financial_profile"].set_index("Customer Status")
    quality = data["data_quality"].set_index("Feature")
    population = int(quality.loc["Customer ID", "Unique"])
    eligible = int(profile["Customers"].sum())
    churned = int(profile.loc["Churned", "Customers"])
    stayed = int(profile.loc["Stayed", "Customers"])
    baseline = 100 * churned / eligible
    exposure_data = data["financial_exposure"]
    exposure = exposure_data.loc[
        exposure_data["Feature"].eq("Contract"), "Monthly_Exposure"
    ].sum()
    monthly_total = (profile["Customers"] * profile["Avg_Monthly_Charge"]).sum()
    exposure_share = 100 * exposure / monthly_total
    increase = 100 * (
        profile.loc["Churned", "Avg_Monthly_Charge"]
        / profile.loc["Stayed", "Avg_Monthly_Charge"]
        - 1
    )
    cat = data["categorical_associations"]
    tests = data["statistical_tests"]
    significant = int(cat["Holm_P"].lt(0.05).sum() + tests["Holm_P"].lt(0.05).sum())
    test_count = len(cat) + len(tests)
    behavior = data["behavior_analysis"]
    demo = data["demographic_analysis"]
    internet = data["internet_services_analysis"]
    segments = data["retention_segments"].set_index("Segment")
    reasons = data["churn_category"].set_index("Churn Category")
    interactions = data["interaction_analysis"]

    def metric(frame, feature, segment, column="Churn_Rate"):
        return frame.loc[
            frame["Feature"].eq(feature) & frame["Segment"].eq(segment), column
        ].iloc[0]

    def table(name, opened=False):
        return table_block(data[name], TABLES[name], opened)

    def chart(number):
        return figures(directory, number)

    monthly_share = metric(behavior, "Contract", "Month-to-Month", "Churn_Share")
    early = metric(behavior, "Tenure Group", "1-6m")
    monthly_early = segments.loc["Monthly + Early Tenure", "Churn_Rate"]
    monthly_fiber = segments.loc["Monthly + Fiber Optic", "Churn_Share"]
    no_support = segments.loc["Internet + No Tech Support", "Exposure_Share"]
    competitor = reasons.loc["Competitor", "Share (%)"]
    kpis = [
        (integer(eligible), "Eligible customers", False),
        (pct(baseline), "Observed churn rate", True),
        (money(exposure), "Observed monthly charge exposure", True),
        (pct(exposure_share), "Share of monthly charges", False),
    ]
    cards = "".join(
        f'<div class="kpi{" risk" if risk else ""}"><div class="value">{value}</div><div class="label">{label}</div></div>'
        for value, label, risk in kpis
    )
    parts = [
        (
            f'<section id="summary"><div class="eyebrow">Executive summary</div><h2>Churn concentrates around early tenure and monthly contracts</h2><div class="kpis">{cards}</div>'
            f"<p>Monthly contracts account for <strong>{pct(monthly_share)}</strong> of observed churn; monthly fiber optic customers alone account for <strong>{pct(monthly_fiber)}</strong>. Competition is the leading reported reason category ({pct(competitor)}).</p>"
            '<p class="note">Historical snapshot, not a forecast or causal evaluation. Currency: USD. Segments may overlap.</p></section>'
        )
    ]
    parts.append(
        section(
            0,
            '<p>Reproducible business analysis using Pandas, NumPy, SciPy, Matplotlib and Seaborn. The EDA uses reusable segment summaries and IBCS-oriented visual notation. This report embeds the existing PNG figures and reads the CSV outputs without changing them.</p><p><strong>Metrics:</strong> churn rate = churned / customers in segment; churn share = segment churned / all churned in the relevant population; lift = segment rate / relevant baseline; exposure share = segment observed monthly charges of churned customers / total observed exposure.</p><p class="note">Internet-service summaries use the internet-only population; retention segments use the full eligible population.</p>',
        )
    )
    insight_1 = insight(
        f"The integrated dataset contains {integer(population)} unique customer IDs and {len(quality)} variables. Missing Offer and Internet Type values match literal None counts in the original service data."
    )
    parts.append(
        section(
            1,
            f"<p>Validate customer-level integrity and reconcile categories with the original source.</p>{insight_1}{chart(1)}{table('categorical_validation', True)}{table('data_quality')}",
        )
    )
    target = pd.DataFrame(
        {
            "Status": ["Stayed", "Churned"],
            "Customers": [stayed, churned],
            "Share (%)": [100 * stayed / eligible, baseline],
        }
    )
    insight_2 = insight(
        f"{integer(churned)} of {integer(eligible)} eligible customers churned ({pct(baseline)}); majority-class accuracy is {pct(100 - baseline)}."
    )
    parts.append(
        section(
            2,
            f"<p>Exclude {integer(population - eligible)} newly joined customers from the eligible population and encode churn as a binary target. This is the EDA population definition, subject to team agreement.</p>{insight_2}{chart(2)}{table_block(target, 'Eligible customer distribution', True)}",
        )
    )
    city = data["geographic_analysis"].iloc[0]
    insight_3 = insight(
        f"Customers aged 65+ show {pct(metric(demo, 'Age Group', '65+'))} churn; customers without dependents show {pct(metric(demo, 'Dependents', 'No'))}. {escape(str(city['City']))} has {pct(city['Churn_Rate'])} churn. Gender differences are small."
    )
    parts.append(
        section(
            3,
            f"<p>Compare demographic groups and cities with at least 50 customers.</p>{insight_3}{chart(3)}{table('demographic_analysis')}{table('geographic_analysis')}",
        )
    )
    insight_4 = insight(
        f"Customers with 1–6 months of tenure show {pct(early)} churn. Among internet customers, churn is {pct(metric(internet, 'Premium Tech Support', 'No'))} without premium support versus {pct(metric(internet, 'Premium Tech Support', 'Yes'))} with it. These are associations, not intervention effects."
    )
    parts.append(
        section(
            4,
            f"<p>Examine tenure, contract type, offers, payment and referrals; restrict complementary internet service analysis to customers with internet access.</p>{insight_4}{chart(4)}{table('behavior_analysis')}{table('internet_services_analysis')}",
        )
    )
    insight_5 = insight(
        f"Churned customers pay {increase:.1f}% more per month on average. Monthly contracts concentrate {pct(metric(exposure_data, 'Contract', 'Month-to-Month', 'Exposure_Share'))} of exposure and fiber optic customers concentrate {pct(metric(exposure_data, 'Internet Type', 'Fiber Optic', 'Exposure_Share'))}."
    )
    parts.append(
        section(
            5,
            f'<p>Compare monthly charges, lifetime revenue and observed monthly charge exposure across segments.</p>{insight_5}<p class="note">Exposure is the sum of monthly charges of historically churned customers, not realized revenue loss, margin or expected future losses. Total eligible monthly charges: {money(monthly_total)}.</p>{chart(5)}{table("financial_profile", True)}{table("price_analysis")}{table("financial_exposure")}',
        )
    )
    methods = [
        ("Pearson / Spearman", "Linear and monotonic associations with churn."),
        ("Correlation matrix", "Potential redundancy among numeric features."),
        (
            "Chi-square / Cramér's V",
            "Test categorical independence and quantify association strength.",
        ),
        (
            "Mann–Whitney U",
            "Compare numerical distributions of stayed and churned customers without assuming normality.",
        ),
        ("Rank-biserial", "Quantify the direction and magnitude of group differences."),
        (
            "Holm correction",
            f"Control family-wise error across the {test_count} tests.",
        ),
        (
            "Feature interactions",
            "Describe joint segments and potential confounding; heatmaps mask cells with fewer than 30 customers.",
        ),
    ]
    method_html = (
        '<div class="methods">'
        + "".join(
            f"<div><strong>{escape(name)}</strong>{escape(desc)}</div>"
            for name, desc in methods
        )
        + "</div>"
    )
    cv = cat.set_index("Feature")["Cramers_V"]
    nonsig = ", ".join(
        cat.loc[cat["Holm_P"].ge(0.05), "Feature"].tolist()
        + tests.loc[tests["Holm_P"].ge(0.05), "Feature"].tolist()
    )
    interaction_tables = "".join(
        table_block(
            group.drop(columns="Interaction").loc[:, lambda d: d.ne("").any()],
            str(name),
        )
        for name, group in interactions.groupby("Interaction", sort=False)
    )
    insight_6 = insight(
        f"{significant}/{test_count} tests remain significant after Holm correction at α = 0.05. Contract (V = {cv['Contract']:.3f}) and Tenure Group (V = {cv['Tenure Group']:.3f}) show the strongest categorical associations. Non-significant: {escape(nonsig)}."
    )
    parts.append(
        section(
            6,
            f'<p>Quantify associations, test hypotheses and investigate relationships within customer strata. These are exploratory methods, not predictive models.</p>{method_html}{insight_6}<p class="note">A p-value exported as zero indicates numerical underflow, not an exact probability of zero. Statistical significance is not predictive importance.</p>{chart(6)}<h3>Interpretation of interactions</h3><p>Offer A is concentrated among long-tenure customers, while Offer E is limited to the first 12 months in the observed dataset. Pricing patterns also change when internet technology is considered separately. These comparisons suggest potential confounding rather than causal effects.</p>{table("numerical_associations")}{table("categorical_associations")}{table("statistical_tests")}{interaction_tables}',
        )
    )
    insight_7 = insight(
        f"Monthly contracts with early tenure show {pct(monthly_early)} churn; internet customers without premium support account for {pct(no_support)} of observed exposure. Competition accounts for {pct(competitor)} of reported churn cases."
    )
    parts.append(
        section(
            7,
            f'<p>Combine segment size, churn rate, lift and financial exposure to identify potential retention priorities. Reported reasons are used only retrospectively.</p>{insight_7}<p class="note">The six segments are overlapping, rule-based groups, not clusters or validated future-risk predictions. Do not sum their exposure shares.</p>{chart(7)}{table("retention_segments", True)}{table("churn_category")}{table("churn_reason")}{table("segment_churn_reasons")}',
        )
    )
    parts.append(
        section(
            8,
            "<p>Churn is associated with customer lifecycle, contractual structure, service adoption and competitive positioning. The EDA combines descriptive, financial and statistical evidence to support retention hypotheses.</p><h3>Data preparation</h3><ul><li>Preserve meaningful None categories and distinguish absence of internet service from non-adoption.</li><li>Agree on eligibility, assess redundant financial features and exclude customer identifiers, target-derived and post-churn variables from prediction.</li></ul><h3>Modeling</h3><ul><li>Reassess EDA-driven feature selection on training data; the EDA has already examined the entire eligible population.</li><li>Use stratified validation and metrics beyond accuracy, including precision, recall, F1 and PR-AUC. Verify temporal availability of predictors and validate future performance with independent data when possible.</li></ul><h3>Business hypotheses</h3><ul><li>Investigate early onboarding, month-to-month fiber optic retention, technical support and competitive service quality.</li><li>Use validated probabilities and customer value, intervention cost and effectiveness to design retention priorities; test interventions before inferring causal effects.</li></ul><h3>Limitations</h3><p>Single-period snapshot; associations do not establish causality. Financial exposure is historical and segments may overlap. No future revenue forecast, predictive model or intervention experiment is produced by this EDA.</p>",
        )
    )
    nav = '<a href="#summary">Executive summary</a>' + "".join(
        f'<a href="#ch{i:02}"><span>{i:02}</span>{escape(title)}</a>'
        for i, title in enumerate(CHAPTERS)
    )
    title = "Telco Customer Churn | Business EDA Report"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title><style>{CSS}</style></head>
<body><div class="layout"><nav aria-label="Report chapters"><div class="brand">TELCO / BUSINESS EDA</div>{nav}<button class="print" onclick="window.print()">Print / Save as PDF</button></nav><main>
<header><div class="eyebrow">NOVA IMS · EDSB 2026–2027</div><h1>Telco Customer Churn</h1><p>Business EDA &amp; Retention Management</p><p class="meta">Group project · Q3 actuals · 9 chapters · {sum(map(len, CHARTS.values()))} figures · {len(TABLES)} source tables</p></header>
{"".join(parts)}<footer class="footer">Source: Telco Customer Churn dataset · business_eda.py outputs · Descriptive and exploratory analysis</footer></main></div>
<script>let opened=[];window.addEventListener('beforeprint',()=>{{opened=[...document.querySelectorAll('details:not([open])')];opened.forEach(d=>d.open=true);}});window.addEventListener('afterprint',()=>{{opened.forEach(d=>d.open=false);opened=[];}});</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/out/business_eda"))
    parser.add_argument(
        "--output",
        type=Path,
        help="HTML output path (default: input-dir/business_report.html)",
    )
    args = parser.parse_args()
    output = args.output or args.input_dir / "business_report.html"
    report = build_report(args.input_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(f"Business EDA report created: {output.resolve()}")
    print(
        f"Embedded {sum(map(len, CHARTS.values()))} figures and {len(TABLES)} source CSV files."
    )


if __name__ == "__main__":
    main()
