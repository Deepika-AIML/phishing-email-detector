import pandas as pd

df = pd.read_csv("data/phishing_email.csv")

print(df.head())
print(df.columns)
print("Total rows:", len(df))
