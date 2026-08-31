# Databricks notebook source
# MAGIC %pip install app_store_scraper

# COMMAND ----------

!pip install requests

# COMMAND ----------

from app_store_scraper import AppStore
import pandas as pd
import numpy as np
import json, os, uuid
import pyspark.sql.functions as F
import requests

# COMMAND ----------

app_id = "612261027" # WISE App Store ID
country = "us"

# Create an empty list ONCE
all_reviews = []

# COMMAND ----------

start_page = 1
end_page = 11

for page in range(start_page, end_page + 1):

    url = f"https://itunes.apple.com/{country}/rss/customerreviews/page={page}/id={app_id}/sortby=mostrecent/json"

    response = requests.get(url)

    if response.status_code != 200:
        print(f"Page {page}: Error {response.status_code}")
        continue

    data = response.json()
    reviews = data.get("feed", {}).get("entry", [])

    print(f"Page {page}: {len(reviews)} reviews")

    all_reviews.extend(reviews)

print("Total reviews collected so far:", len(all_reviews))

# COMMAND ----------

a_df = pd.DataFrame([
    {
        "review_id": r.get("id", {}).get("label"),
        "user_name": r.get("author", {}).get("name", {}).get("label"),
        "rating": r.get("im:rating", {}).get("label"),
        "review_title": r.get("title", {}).get("label"),
        "review_description": r.get("content", {}).get("label"),
        "review_date": r.get("updated", {}).get("label")
    }
    for r in all_reviews
])

a_df["platform"] = "App Store"
a_df["language_code"] = "en"
a_df["country"] = "us"

a_df.shape

# COMMAND ----------

a_df = a_df.drop_duplicates(
    subset=["review_id"]
).reset_index(drop=True)

print("Unique reviews:", len(a_df))

# COMMAND ----------

a_df["review_date"] = pd.to_datetime(
    a_df["review_date"],
    errors="coerce"
)

print("Earliest review:", a_df["review_date"].min())
print("Latest review:", a_df["review_date"].max())

# COMMAND ----------

display(a_df)

# COMMAND ----------


import matplotlib.pyplot as plt

# Calculate value counts sorted by rating
rating_counts = a_df['rating'].value_counts().sort_index()

plt.figure(figsize=(6, 6))
rating_counts.plot(
    kind='pie', 
    autopct='%1.1f%%', 
    startangle=90, 
    cmap='Blues',
    wedgeprops={'edgecolor': 'black'}
)

plt.title('Rating Segregation', fontsize=14, fontweight='bold')
plt.ylabel('')  # Remove the default index label on the y-axis
plt.show()

# COMMAND ----------

spark_df = spark.createDataFrame(a_df)

spark_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("workspace.default.Raw_Reviews_US_AppStore")

# COMMAND ----------

a_spark_df = spark.table("raw_reviews_us_appstore")

# COMMAND ----------

display(a_spark_df.limit(10))

# COMMAND ----------

from pyspark.sql import functions as F

a_spark_df = a_spark_df.withColumn(
    "review_text",
    F.concat_ws(
        " ",
        F.col("review_title"),
        F.col("review_description")
    )
)

# COMMAND ----------

# DBTITLE 1,Creating Funnel Flags
a_spark_df = (
    a_spark_df

    # 1. Acquisition
    .withColumn(
        "acquisition_flag",
        F.when(
            F.expr("""
                ai_classify(
                    CONCAT(
                        'Does this review relate to customer ACQUISITION, '
                        'such as discovering Wise, deciding to use Wise, '
                        'or downloading the app? Review: ',
                        review_text
                    ),
                    ARRAY('Yes', 'No')
                )
            """) == "Yes",
            1
        ).otherwise(0)
    )

    # 2. Onboarding
    .withColumn(
        "onboarding_flag",
        F.when(
            F.expr("""
                ai_classify(
                    CONCAT(
                        'Does this review relate to SIGN-UP or ONBOARDING, '
                        'such as creating an account or setting up Wise? Review: ',
                        review_text
                    ),
                    ARRAY('Yes', 'No')
                )
            """) == "Yes",
            1
        ).otherwise(0)
    )

    # 3. Verification
    .withColumn(
        "verification_flag",
        F.when(
            F.expr("""
                ai_classify(
                    CONCAT(
                        'Does this review relate to VERIFICATION, '
                        'identity verification, document verification, '
                        'proof of address, or account verification? Review: ',
                        review_text
                    ),
                    ARRAY('Yes', 'No')
                )
            """) == "Yes",
            1
        ).otherwise(0)
    )

    # 4. First Transaction
    .withColumn(
        "first_transaction_flag",
        F.when(
            F.expr("""
                ai_classify(
                    CONCAT(
                        'Does this review relate to the FIRST TRANSACTION '
                        'or first attempt to send, receive, or transfer money '
                        'using Wise? Review: ',
                        review_text
                    ),
                    ARRAY('Yes', 'No')
                )
            """) == "Yes",
            1
        ).otherwise(0)
    )

    # 5. Repeat Usage
    .withColumn(
        "repeat_usage_flag",
        F.when(
            F.expr("""
                ai_classify(
                    CONCAT(
                        'Does this review indicate REPEAT USAGE of Wise, '
                        'such as using Wise repeatedly or making multiple '
                        'transactions over time? Review: ',
                        review_text
                    ),
                    ARRAY('Yes', 'No')
                )
            """) == "Yes",
            1
        ).otherwise(0)
    )

    # 6. Product Expansion
    .withColumn(
        "product_expansion_flag",
        F.when(
            F.expr("""
                ai_classify(
                    CONCAT(
                        'Does this review relate to PRODUCT EXPANSION, '
                        'such as adopting or wanting additional Wise products '
                        'or services beyond the primary use case? Review: ',
                        review_text
                    ),
                    ARRAY('Yes', 'No')
                )
            """) == "Yes",
            1
        ).otherwise(0)
    )

    # 7. Everyday Usage
    .withColumn(
        "everyday_usage_flag",
        F.when(
            F.expr("""
                ai_classify(
                    CONCAT(
                        'Does this review relate to EVERYDAY USAGE of Wise, '
                        'such as using Wise for regular spending, payments, '
                        'salary, daily financial activity, or travel? Review: ',
                        review_text
                    ),
                    ARRAY('Yes', 'No')
                )
            """) == "Yes",
            1
        ).otherwise(0)
    )

    # 8. Retention
    .withColumn(
        "retention_flag",
        F.when(
            F.expr("""
                ai_classify(
                    CONCAT(
                        'Does this review relate to RETENTION, '
                        'such as continuing to use Wise, considering leaving, '
                        'switching to competitors, account closure, or long-term '
                        'customer loyalty? Review: ',
                        review_text
                    ),
                    ARRAY('Yes', 'No')
                )
            """) == "Yes",
            1
        ).otherwise(0)
    )
)

# COMMAND ----------

a_spark_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("workspace.default.Reviews_w_funnel_flags")

# COMMAND ----------

a_spark_df = spark.table("workspace.default.Reviews_w_funnel_flags")

# COMMAND ----------

from pyspark.sql import functions as F

funnel_metrics = (
    a_spark_df.select(
        F.lit("Acquisition").alias("funnel_stage"),
        F.col("acquisition_flag").alias("flag"),
        F.col("rating")
    )
    .union(
        a_spark_df.select(
            F.lit("Onboarding"),
            F.col("onboarding_flag"),
            F.col("rating")
        )
    )
    .union(
        a_spark_df.select(
            F.lit("Verification"),
            F.col("verification_flag"),
            F.col("rating")
        )
    )
    .union(
        a_spark_df.select(
            F.lit("First Transaction"),
            F.col("first_transaction_flag"),
            F.col("rating")
        )
    )
    .union(
        a_spark_df.select(
            F.lit("Repeat Usage"),
            F.col("repeat_usage_flag"),
            F.col("rating")
        )
    )
    .union(
        a_spark_df.select(
            F.lit("Product Expansion"),
            F.col("product_expansion_flag"),
            F.col("rating")
        )
    )
    .union(
        a_spark_df.select(
            F.lit("Everyday Usage"),
            F.col("everyday_usage_flag"),
            F.col("rating")
        )
    )
    .union(
        a_spark_df.select(
            F.lit("Retention"),
            F.col("retention_flag"),
            F.col("rating")
        )
    )
    .filter(F.col("flag") == 1)
    .groupBy("funnel_stage")
    .agg(
        F.count("*").alias("reviews"),
        F.round(F.avg("rating"), 2).alias("avg_rating"),
        F.sum(
            F.when(F.col("rating") <= 2, 1).otherwise(0)
        ).alias("negative_reviews")
    )
    .withColumn(
        "negative_rate",
        F.round(
            F.col("negative_reviews") /
            F.col("reviews") * 100,
            1
        )
    )
    .orderBy(F.desc("negative_rate"))
)

display(funnel_metrics)