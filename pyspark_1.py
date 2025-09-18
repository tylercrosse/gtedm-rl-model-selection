# %%
# Ensure Spark uses Java 17 (fixes JAVA_GATEWAY_EXITED on newer JDKs)
import os, subprocess
try:
    java17_home = subprocess.check_output(['/usr/libexec/java_home','-v','17']).decode().strip()
    os.environ['JAVA_HOME'] = java17_home
    os.environ['PATH'] = java17_home + '/bin:' + os.environ.get('PATH', '')
    print('JAVA_HOME set to:', java17_home)
    print(subprocess.check_output(['java','-version'], stderr=subprocess.STDOUT).decode().splitlines()[0])
except Exception as e:
    print('Failed to set Java 17:', e)


# %% [markdown]
# # Getting Started Querying Data
# This notebook provides some boilerplate code to help you read the downloaded dataset into a PySpark DataFrame and do some queries of the dataframe.
# 
# You can replace the sample query code with your own and use this notebook for your research. The sample code is intended to help you set up a session as well as give some ideas on how to use pySpark to query the data. If you know of a better way to do any of this, please make a PR so that this notebook can beter support researchers who are new to these tools.

# %% [markdown]
# ## 1. Import dependencies and start Spark
# 
# These cells are mostly boilerplate code you will need to get started.
# 
# You will probably need to import more libraries, but otherwise I do not expect that people will need to alter these cells very much.

# %%
from pyspark.sql import SparkSession
import pyspark.sql.functions as F
from pyspark.sql.types import *
import pyspark
from delta import *
from delta.tables import *

# %%
# TODO: Change this if you downloaded the dataset to a different location
# NOTE: PLEASE DOWNLOAD AND USE THE events_v2 TABLE ONLY. DO NOT USE events.
PATH_TO_DATA = "./data/silver/events_v2"

# %%
def create_spark_session():
    builder = SparkSession.builder \
                    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
                    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
                    .config("spark.sql.parquet.compression.codec", "gzip") \
                    .appName("edx-query-download")

    spark = configure_spark_with_delta_pip(builder).getOrCreate()

    spark.sparkContext.setLogLevel("ERROR")

    return spark

# %%
# This will produce some "red" output related to finding the 
# jar files to enable Delta tables. This is normal.
spark = create_spark_session()

# %% [markdown]
# ## 2. Read the downloaded data as a Delta Table
# 
# The downloaded data should already include a `_delta_log` folder, which makes the dataset a Delta Table.
# 
# The cells below recognize the files as a Delta Table and read them into a data frame.
# 
# We print the count and schema only as confirmation that the process is on track. These can be deleted.

# %%
df = DeltaTable.forPath(spark, PATH_TO_DATA).toDF()

# %%
df.count()

# %%
df.printSchema()

# %% [markdown]
# ## 3. Query the data
# 
# Below is some sample code that queries the dataframe. You can replace this code with your own code for your research project. If you are new to PySpark, this code has some example queries that could be useful.
# 
# The first sevenral cells show some commonly used ways to group, count, filter, and sort data.
# 
# The `max_play_video_events()` function is based on a query needed for past research into video usage. It filters the dataset to include only the `play_video` event type for a given course. It then groups the data into pairs of learner id and video id, and shows the farthest point a particular learner watched a particular video.
# 
# The code demonstrates some common PySpark dataframe operations which may be useful if you are new to PySpark, such as selecting, filtering, and grouping and aggregating. 
# 

# %%
# Show the distinct dates represented in the dataset
df.select(["year", "month", "day"]) \
  .distinct() \
  .sort(["year", "month", "day"]) \
  .show()

# %%
# Count the number of distinct dates in the dataset
df.select(["year", "month", "day"]) \
  .distinct() \
  .count()

# %%
# Show number of distinct days represented in the dataset for each year
df.select(["year", "month", "day"]) \
  .distinct() \
  .groupBy("year") \
  .agg(F.count("year").alias("num_distinct_days")) \
  .sort("year") \
  .show()

# %%
# Count number of events per date, sorted by count descending
df.select(["year", "month", "day"]) \
  .groupBy(["year", "month", "day"]) \
  .count() \
  .sort("count", ascending=False) \
  .show()

# %%
# Count number of events per date in 2022 only, sorted by count descending
df.filter(df.year == '2022') \
  .select(["year", "month", "day"]) \
  .groupBy(["year", "month", "day"]) \
  .count() \
  .sort("count", ascending=False) \
  .show()

# %%
# Count number of events per course_id
# Notice that when selecting on the nested column "context.course_id", the resulting
# dataframe has the column name "course_id" (NOT "context.course_id")
df.select("context.course_id") \
  .groupBy("course_id") \
  .count() \
  .sort("count", ascending=False) \
  .show(10, False) # show up to first 10 rows, do not truncate for width

# %%
# Count number of events per course_id for 2021 courses only
# Notice that when selecting on the nested column "context.course_id", the resulting
# dataframe has the column name "course_id" (NOT "context.course_id")
df.select("context.course_id") \
  .filter(F.col("course_id").contains("2021")) \
  .groupBy("course_id") \
  .count() \
  .sort("count", ascending=False) \
  .show(100, False) # show up to first 100 rows, do not truncate for width

# %%
# Count number of courses (by course_id) taken by the same user
# And display all users who have taken >= 15 courses
df.select(["context.user_id", "context.course_id"]) \
  .distinct() \
  .filter(F.col("user_id").isNotNull()) \
  .groupBy("user_id") \
  .count() \
  .withColumnRenamed("count", "num_courses") \
  .filter(F.col("num_courses") >= 15) \
  .sort("num_courses", ascending=False) \
  .show()

# %%
def max_play_video_events(df, course_id):
    """Finds the play_video event with the maximum `currentTime` (viewing progress) value
    for each distinct (user_id, video id) pair."""
    # Filter predicates
    course_filter = F.col("context.course_id") == course_id
    event_type_filter = F.col("event_type") == "play_video"
    
    # Filter df to show only "play_video" events for the given course
    filtered_df = df.filter(course_filter & event_type_filter) \
                    .select(["context.course_id",
                             "context.user_id",
                             "event_type",
                             "event.id",
                             "event.currentTime"])

    # Group by max currentTime for each user_id / video.id pair
    grouped_df = filtered_df.groupBy(["user_id", "id"]).agg(F.max("currentTime"))

    return grouped_df

# %%
oncampus_df = max_play_video_events(df, "course-v1:GTx+CS1301+2T2021a")
print(oncampus_df.count())
oncampus_df.show(100, False)

# %%
online_df = max_play_video_events(df, "course-v1:GTx+CS1301xI+1T2021")
print(online_df.count())
online_df.show(100, False)

# %%



