# Databricks notebook source
display(spark.table("workspace.default.reviews_w_funnel_flags"))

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

        F.round(
            F.avg("rating"), 
            2
        ).alias("avg_rating"),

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



# COMMAND ----------

funnel_metrics = funnel_metrics.withColumn(
    "negative_rate",
    F.concat(
        F.round(
            F.col("negative_reviews") /
            F.col("reviews") * 100,
            1
        ),
        F.lit("%")
    )
)

# COMMAND ----------

display(funnel_metrics)

# COMMAND ----------

top3_problematic_funnels = (
    a_spark_df
    .filter(
        (F.col("verification_flag") == 1) |
        (F.col("first_transaction_flag") == 1) |
        (F.col("onboarding_flag") == 1)
    )
    .withColumn(
        "pain_point",
        F.expr("""
            ai_classify(
                CONCAT(
                    'Identify the PRIMARY customer problem in this Wise review. ',
                    'Return ONE concise category that describes the problem. ',
                    'Examples include: verification restriction, document rejection, ',
                    'verification delay, technical issue, confusing onboarding, ',
                    'transaction failure, transaction delay, money held, high fees, ',
                    'poor exchange rate, customer support, or other. ',
                    'If there is no meaningful problem, return No pain point. ',
                    'Review: ', review_text
                ),
                ARRAY(
                    'Verification restriction',
                    'Document rejection',
                    'Verification delay',
                    'Technical issue',
                    'Confusing onboarding',
                    'Account setup problem',
                    'Transaction failure',
                    'Transaction delay',
                    'Money held / pending',
                    'High fees',
                    'Poor exchange rate',
                    'Customer support',
                    'Other',
                    'No pain point'
                )
            )
        """)
    ))


display(
    top3_problematic_funnels.select(
        "rating",
        "pain_point",
        "review_text"
    )
)

# COMMAND ----------

pain_summary = (
    top3_problematic_funnels
    .filter(F.col("pain_point") != "No pain point")
    .groupBy("pain_point")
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
    .orderBy(F.desc("reviews"))
)

display(pain_summary)