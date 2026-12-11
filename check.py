import pandas as pd
df = pd.read_csv("Crop_recommendation.csv")
subset=df[df["label"].isin(["blackgram", "lentil", "rice", "jute"])]
table=subset.groupby("label").mean().round(1).T
print(table.to_string())