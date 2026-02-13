import pandas as pd
import numpy as np

# Load merged dataset
df = pd.read_csv("merged_bollywood_movies.csv")

print("Movies loaded:", len(df))

# Split multiple genres
df["genre"] = df["genre"].str.split(",")

# Explode genres
df = df.explode("genre")

# Clean genre text
df["genre"] = df["genre"].str.strip()

# Create hit indicator
df["is_hit"] = df["success_label"].apply(lambda x: 1 if x == "Hit" else 0)

# Calculate ROI volatility (std)
genre_stats = df.groupby(["year", "genre"]).agg(
    total_movies=("title", "count"),
    avg_rating=("imdb_rating", "mean"),
    avg_budget=("budget", "mean"),
    total_box_office=("box_office", "sum"),
    success_rate=("is_hit", "mean"),
    avg_roi=("roi", "mean"),
    roi_volatility=("roi", "std")
).reset_index()

# Convert success rate to %
genre_stats["success_rate"] = genre_stats["success_rate"] * 100

# Fill NaN volatility with 0
genre_stats["roi_volatility"] = genre_stats["roi_volatility"].fillna(0)

genre_stats.to_csv("genre_year_statistics.csv", index=False)

print("Genre statistics file created!")
print("Rows:", len(genre_stats))
overall_stats = df.groupby("genre").agg(
    total_movies=("title", "count"),
    avg_budget=("budget", "mean"),
    success_rate=("is_hit", "mean"),
    avg_roi=("roi", "mean"),
    roi_volatility=("roi", "std")
).reset_index()

overall_stats["success_rate"] = overall_stats["success_rate"] * 100
overall_stats["roi_volatility"] = overall_stats["roi_volatility"].fillna(0)

overall_stats.to_csv("genre_overall_statistics.csv", index=False)

print("Overall genre statistics created!")