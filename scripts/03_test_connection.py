from google.cloud import bigquery

PROJECT_ID = "credit-risk-data-governance"

# Initialize BigQuery client
client = bigquery.Client(
    project=PROJECT_ID,
    location="US"
)

print("Connected to project:", client.project)

# Test SQL query
query = """
SELECT
    CURRENT_DATE() AS execution_date,
    'Connection successful' AS status
"""

results = client.query(query).result()

for row in results:
    print("Date:", row.execution_date)
    print("Status:", row.status)

# List existing datasets
print("\nAvailable datasets:")

for dataset in client.list_datasets():
    print(dataset.dataset_id)