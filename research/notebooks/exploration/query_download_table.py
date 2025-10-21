from pyspark.sql import SparkSession
import pyspark.sql.functions as F
from pyspark.sql.types import *
import pyspark
from delta import *
from delta.tables import * 

PATH_TO_DATA = "../../../data/silver/events_v2"

def create_spark_session():
    builder = SparkSession.builder \
                    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
                    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
                    .config("spark.sql.parquet.compression.codec", "gzip") \
                    .appName("edx-query-download")

    spark = configure_spark_with_delta_pip(builder).getOrCreate()

    spark.sparkContext.setLogLevel("ERROR")

    return spark


spark = create_spark_session()
PATH_TO_DATA 
df = DeltaTable.convertToDelta(spark, "parquet.`/Users/tylercrosse/dev/gtedm/edx-research-base/data/silver/events_v2`")
df = DeltaTable.forPath(spark, PATH_TO_DATA).toDF()
df.count()
df.printSchema()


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

oncampus_df = max_play_video_events(df, "course-v1:GTx+CS1301+1T2021a")
print(oncampus_df.count())
oncampus_df.show(100, False)

online_df = max_play_video_events(df, "course-v1:GTx+CS1301xI+1T2021")
print(online_df.count())
online_df.show(100, False)