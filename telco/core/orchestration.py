import pandas as pd

ELIGIBLE_STATUSES = ("Churned", "Stayed")

STATUS_DROP_COLUMNS = [
    "Count",
    "Quarter",
    "Satisfaction Score",
    "Customer Status",
    "Churn Value",
    "Churn Score",
    "CLTV",
    "Churn Category",
    "Churn Reason",
]


def read_file(file_path, keep_default_na: bool = True) -> pd.DataFrame:
    return pd.read_excel(file_path, keep_default_na=keep_default_na)


def merge(demographics, services, status, locations, population) -> pd.DataFrame:
    """Join the five Telco datasets into one DataFrame of existing customers.

    Per the Project Guide (Page 1):
    - Keeps only customers with ``Customer Status`` in ``("Churned", "Stayed")``
      (excludes ``Joined`` from the core modeling population).
    - Preserves literal ``"None"`` in ``Offer`` and ``Internet Type``.
    - Drops leaky post-churn and constant columns.
    - Does not modify the input DataFrames.
    """
    status = status[status["Customer Status"].isin(ELIGIBLE_STATUSES)]

    demographics = demographics.drop(columns=["Count"]).set_index("Customer ID")
    services = services.drop(columns=["Count", "Quarter"]).set_index("Customer ID")
    for col in ("Offer", "Internet Type"):
        if col in services.columns:
            services[col] = services[col].fillna("None")
    status = status.drop(columns=STATUS_DROP_COLUMNS).set_index("Customer ID")
    locations = locations.drop(
        columns=["Count", "Country", "State", "Lat Long"]
    ).set_index("Customer ID")
    population = population.drop(columns=["ID"]).set_index("Zip Code")

    df = pd.concat([demographics, status, services, locations], axis=1, join="inner")
    return pd.merge(df.reset_index(), population, on="Zip Code")
