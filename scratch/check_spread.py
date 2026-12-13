import pandas as pd

df = pd.read_csv("data/metadata/nhtsa_catalogue.csv")
df["report_year"] = df["report_date"].str[:4]
print(pd.crosstab(df["make"], df["report_year"]))