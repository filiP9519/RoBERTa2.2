import os
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import zscore

INPUT_DIR = "evaluated"
OUTPUT_FILE = "regression_results_summary_bugs.txt"

# Initialize the output file
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write("=== MULTIPLE REGRESSION ANALYSIS REPORTS ===\n\n")

print(f"Scanning directory: {INPUT_DIR}")

for filename in os.listdir(INPUT_DIR):
    if filename.endswith(".jsonl"):
        filepath = os.path.join(INPUT_DIR, filename)
        print(f"Processing {filename}...")

        # 1. Load the dataset
        df = pd.read_json(filepath, lines=True)

        # 2. Calculate Resolution Time in Hours
        df['created_at'] = pd.to_datetime(df['created_at'])
        df['closed_at'] = pd.to_datetime(df['closed_at'])
        df['resolution_hours'] = (df['closed_at'] - df['created_at']).dt.total_seconds() / 3600

        # 3. Create the binary "is_bug" variable (Expanded to catch variations)
        df['is_bug'] = df['labels'].apply(
            lambda x: 1 if isinstance(x, list) and any('bug' in str(label).lower() for label in x) else 0)

        # Drop missing data
        df = df.dropna(subset=['resolution_hours', 'sentiment_score', 'comments', 'body_length'])

        # STRATIFICATION: Filter the dataset to ONLY include bugs
        bug_df = df[df['is_bug'] == 1].copy()

        # Ensure we have a statistically significant sample size of bugs
        if len(bug_df) < 30:
            print(f"Skipping {filename}: Not enough bugs ({len(bug_df)}) for valid regression.")
            continue

        # 4. Standardize continuous variables based on the bug-only subset
        bug_df['sentiment_z'] = zscore(bug_df['sentiment_score'])
        bug_df['comments_z'] = zscore(bug_df['comments'])
        bug_df['body_length_z'] = zscore(bug_df['body_length'])

        # 5. Run the MRA (Notice 'is_bug' is removed from the formula)
        model = smf.ols('resolution_hours ~ sentiment_z + comments_z + body_length_z', data=bug_df)
        results = model.fit()

        # Append to file...

        # 6. Append the academic summary table to the text file
        with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
            f.write(f"Repository: {filename}\n")
            f.write(f"Total Valid Observations: {len(df)}\n")
            f.write(results.summary().as_text())
            f.write("\n\n" + "=" * 80 + "\n\n")

print(f"\nAll files processed successfully.")
print(f"Full academic reports saved to: {OUTPUT_FILE}")