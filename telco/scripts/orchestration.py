# %%
from telco.core.orchestration import merge, read_file
from telco.core.paths import get_data_paths
from telco.core.utils import print_centered_header

paths = get_data_paths()

# %%
demographics = read_file(paths["demographics"])
demographics.head()
demographics.info()
demographics.describe()

print_centered_header("Demographics")
print(f"shape: {demographics.shape}")
print(f"unique customer ids: {demographics['Customer ID'].nunique()}")

# %%
locations = read_file(paths["locations"])
locations.head()
locations.info()
locations.describe()

print_centered_header("Locations")
print(f"shape: {locations.shape}")
print(f"unique customer ids: {locations['Customer ID'].nunique()}")

# %%
population = read_file(paths["population"])
population.head()
population.info()
population.describe()

print_centered_header("Population")
print(f"shape: {population.shape}")
print(f"unique zip codes: {population['Zip Code'].nunique()}")

# %%
services = read_file(paths["services"], keep_default_na=False)
services.head()
services.info()
services.describe()

print_centered_header("Services")
print(f"shape: {services.shape}")
print(f"unique customer ids: {services['Customer ID'].nunique()}")

# %%
status = read_file(paths["status"])
status.head()
status.info()
status.describe()

print_centered_header("Status")
print(f"shape: {status.shape}")
print(f"unique customer ids: {status['Customer ID'].nunique()}")

# %% [markdown]
# ## Highlights:
#
# 1. Demographics is unique, one row for every customer identified by Customer ID
# 1. Locations include the physical locations of the customer, identified by one unique Customer ID per record.
# 1. Population holds population count per Zip Code. It is linked to customer degraphics by the Zip Code.
# 1. Services hold the plans a customer is subscribed to, one unique record per customer.
# 1. Status contain the target of the prediction. The other features are leaky and the training would fit to them.
#
# ```
# We will presume Demographics all the records must be present for the customer i.e. every customer will have an entry in Demographics, Location, Services and Status. We will also presume that every customer has a location which is joined to the Population dataset by the Zip Code
# ```


# %% [markdown]
# ## Status
# Includes the target `Churn Label`, but also contains features that are leakages i.e.
#
# 1. Correlated to Churn
# 1. Known after a churn
# 1. A prediction of churn by some other means
#
# We drop the following:
# 1. Count: The same for all customers
# 1. Quarter: The same for all customers
# 1. Satisfaction Score: Correlated with churn
# 1. Customer Status: Post Churn
# 1. Churn Value: Similar to the Churn label
# 1. Churn Score: A prediction by another model
# 1. CLTV: Some prediction by an internal system, a `model`
# 1. Churn Category: Known after a churn
# 1. Churn Reason: Known after a churn

# %% [markdown]
# ## Locations
#
# We drop the following columns:
#
# 1. Count: The same for all customers
# 1. State: The same for all customers
# 1. Country: The same for all customers
# 1. Lat Long: The same as the latitude and longitude joined together. (Should be easier to manipulate them separately if necessary)

# %% [markdown]
# ## Merge
#
# `merge` drops the leaky and constant columns (see above), indexes each dataset
# and joins them into one simple dataframe for further exploration. The inputs
# are left untouched.

# %%
df = merge(
    demographics=demographics,
    services=services,
    status=status,
    locations=locations,
    population=population,
)
print(len(df))
df.head(3)

# %%
paths["merged_file"].parent.mkdir(parents=True, exist_ok=True)
df.to_excel(paths["merged_file"], index=False)
