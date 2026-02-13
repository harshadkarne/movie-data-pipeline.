import pandas as pd
import requests
import time
from tqdm import tqdm


df = pd.read_csv("kaggle_movies.csv")

print("Original rows:", len(df))

# Rename important columns
df = df.rename(columns={
    "title_x": "title",
    "year_of_release": "year",
    "genres": "genre"
})

# Keep required columns
df = df[["title", "year", "genre", "imdb_rating", "imdb_votes", "runtime", "release_date"]]

# Clean title
df["title"] = df["title"].str.lower().str.strip()

print("After cleaning:", len(df))

TMDB_API_KEY = "fe2845fa395f985ded1d453cbcf4cad3"

def fetch_tmdb_data(title, year):
    search_url = "https://api.themoviedb.org/3/search/movie"

    search_params = {
        "api_key": TMDB_API_KEY,
        "query": title,
        "year": year
    }

    search_response = requests.get(search_url, params=search_params)
    search_data = search_response.json()

    if search_data.get("results"):
        movie_id = search_data["results"][0]["id"]

        details_url = f"https://api.themoviedb.org/3/movie/{movie_id}"
        details_params = {"api_key": TMDB_API_KEY}

        details_response = requests.get(details_url, params=details_params)
        details_data = details_response.json()

        return {
            "budget": details_data.get("budget"),
            "box_office": details_data.get("revenue"),
            "language": details_data.get("original_language")
        }

    return None
tmdb_results = []

for _, row in tqdm(df.iterrows(), total=len(df)):
    result = fetch_tmdb_data(row["title"], row["year"])

    if result:
        tmdb_results.append(result)
    else:
        tmdb_results.append({
            "budget": None,
            "box_office": None,
            "language": None
        })

    time.sleep(0.25)

tmdb_df = pd.DataFrame(tmdb_results)

final_df = pd.concat([df.reset_index(drop=True), tmdb_df], axis=1)
final_df = final_df.dropna(subset=["budget", "box_office"])
final_df = final_df[(final_df["budget"] > 0) & (final_df["box_office"] > 0)]
final_df = final_df[final_df["language"] == "hi"]

print("After TMDb merge:", len(final_df))
# ROI
final_df["roi"] = final_df["box_office"] / final_df["budget"]

# Success label
def label_success(row):
    if row["box_office"] >= 2 * row["budget"]:
        return "Hit"
    elif row["box_office"] >= row["budget"]:
        return "Average"
    else:
        return "Flop"

final_df["success_label"] = final_df.apply(label_success, axis=1)
final_df.to_csv("merged_bollywood_movies.csv", index=False)

print("Final dataset saved!")