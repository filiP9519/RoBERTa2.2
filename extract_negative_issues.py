import pandas as pd
import os

# 1. Define your specific evaluated file
input_file = "evaluated/evaluated_outline_outline_issues_V2.jsonl"
output_jsonl = "negative_issues_only.jsonl"
output_csv = "negative_issues_only.csv"

print(f"Loading {input_file}...")
df = pd.read_json(input_file, lines=True)

# 2. Filter for strictly negative sentiment
# Using str.lower() ensures it catches 'Negative' or 'negative'
negative_df = df[df['sentiment_label'].str.lower() == 'negative'].copy()

print(f"Found {len(negative_df)} negative issues out of {len(df)} total.")

# 3. Export as JSONL (to preserve your programmatic structure)
negative_df.to_json(output_jsonl, orient="records", lines=True, date_format="iso")

# 4. Export as CSV (Optimized for human reading in Excel)
# Convert the 'labels' array to a string so it doesn't break the CSV format
negative_df['labels'] = negative_df['labels'].astype(str)

# Select only the columns a human needs to read
columns_to_keep = ['url', 'title', 'body', 'sentiment_score', 'resolution_hours']
# If resolution_hours isn't in your JSONL yet, you can remove it from this list
existing_columns = [col for col in columns_to_keep if col in negative_df.columns]

negative_df.to_csv(output_csv, index=False, columns=existing_columns)

print(f"Exports complete:\n- {output_jsonl}\n- {output_csv}")