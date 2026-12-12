from pathlib import Path
from google.cloud import bigquery

PROJECT_ID = "credit-risk-data-governance"

TABLE_ID = (
    f"{PROJECT_ID}.curated.credit_risk_validated"
)

OUTPUT_DIR = Path("outputs/modelling")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

client = bigquery.Client(project=PROJECT_ID)

table = client.get_table(TABLE_ID)

columns = [
    field.name
    for field in table.schema
]

print(f"Curated attributes: {len(columns)}")

feature_queries = []

for column in columns:

    missing_condition = (
        f"`{column}` IS NULL OR "
        f"TRIM(CAST(`{column}` AS STRING)) = ''"
    )

    feature_queries.append(
        f"""
        STRUCT(
            '{column}' AS feature_name,
            COUNTIF(
                {missing_condition}
            ) AS missing_count,
            APPROX_COUNT_DISTINCT(
                `{column}`
            ) AS distinct_values
        )
        """
    )

feature_structs = ",\n".join(feature_queries)

query = f"""
WITH modelling_population AS (

    SELECT
        *,

        CASE
            WHEN issue_year BETWEEN 2011 AND 2013
                THEN 'TRAIN'
            WHEN issue_year = 2014
                THEN 'VALIDATION'
            WHEN issue_year = 2015
                THEN 'TEST'
        END AS dataset_split

    FROM `{TABLE_ID}`

    WHERE
        term_months = 36
        AND issue_year BETWEEN 2011 AND 2015
        AND charge_off_label IN (0, 1)

),

aggregated AS (

    SELECT
        dataset_split,
        COUNT(*) AS total_records,

        [
            {feature_structs}
        ] AS feature_profiles

    FROM modelling_population

    GROUP BY dataset_split

)

SELECT
    dataset_split,
    feature.feature_name,
    total_records,
    feature.missing_count,

    ROUND(
        100 * SAFE_DIVIDE(
            feature.missing_count,
            total_records
        ),
        4
    ) AS missing_pct,

    feature.distinct_values

FROM aggregated

CROSS JOIN UNNEST(
    feature_profiles
) AS feature

ORDER BY
    feature.feature_name,
    CASE dataset_split
        WHEN 'TRAIN' THEN 1
        WHEN 'VALIDATION' THEN 2
        WHEN 'TEST' THEN 3
    END
"""

dry_run_config = bigquery.QueryJobConfig(
    dry_run=True,
    use_query_cache=False
)

dry_run = client.query(
    query,
    job_config=dry_run_config
)

estimated_gib = (
    dry_run.total_bytes_processed / 1024**3
)

print(
    f"Estimated query processing: "
    f"{estimated_gib:.3f} GiB"
)

job_config = bigquery.QueryJobConfig(
    maximum_bytes_billed=5 * 1024**3
)

df = client.query(
    query,
    job_config=job_config
).to_dataframe()

output_path = (
    OUTPUT_DIR / "modelling_feature_profile.csv"
)

df.to_csv(
    output_path,
    index=False
)

print("\nFeature profiling completed.")

print(f"Profile rows: {len(df):,}")

print("\nPopulation by split:")

print(
    df[
        ["dataset_split", "total_records"]
    ]
    .drop_duplicates()
    .to_string(index=False)
)

print("\nFeatures with over 50% missing values:")

print(
    df.loc[
        df["missing_pct"] > 50,
        [
            "dataset_split",
            "feature_name",
            "missing_pct"
        ]
    ].to_string(index=False)
)

print(f"\nOutput saved to: {output_path}")