
"""
EDX Course Structure and Content Viewership Analysis

This script demonstrates how to link course structure data from PostgreSQL with
event logs from Delta Lake to analyze content viewership patterns across different
course offerings and time periods.

Key Features:
- Extracts course structure metadata from PostgreSQL database
- Links course content IDs with event log data in Delta Lake
- Analyzes video content viewership across multiple course instances
- Groups courses by time periods and delivery formats (online vs on-campus)
- Generates content viewership matrix showing engagement patterns

Data Sources:
- PostgreSQL: Course structure and metadata (edx.course_structure table)
- Delta Lake: Student interaction event logs
- Combines both to create comprehensive content analytics

Output:
- CSV file containing content viewership matrix
- Rows: Course offerings
- Columns: Video content (by display name)
- Values: Viewership counts

Usage:
    python examples/structure_link_example.py

Author: GTEDM Research Lab
Date: 2025
"""

from models import Course
from db.base import mongodb_client
from db.base import psql_client
import pandas as pd
from pyspark.sql import SparkSession
import pyspark.sql.functions as F
from pyspark.sql.types import *
import pyspark
from delta import *
from delta.tables import * 

# Configuration
course_structure_table_name = 'edx.course_structure'

if __name__ == "__main__":
    """
    Main analysis workflow:
    1. Extract course structure from PostgreSQL
    2. Filter for video content interventions
    3. Link structure data with event logs
    4. Generate content viewership matrix
    5. Group by course periods and export results
    """
    
    # Path to Delta Lake event data
    PATH_TO_DATA = "./data/bronze/events"

    # Course grouping configuration
    # Groups course instances by time period and delivery format for analysis
    course_groups = {
        # Online course offerings by year
        '2021_online': ['course-v1:GTx+CS1301xI+1T2021',
                        'course-v1:GTx+CS1301xII+1T2021',
                        'course-v1:GTx+CS1301xIII+1T2021',
                        'course-v1:GTx+CS1301xIV+1T2021'
                        ],
        '2022_online': ['course-v1:GTx+CS1301xI+1T2022',
                        'course-v1:GTx+CS1301xII+1T2022',
                        'course-v1:GTx+CS1301xIII+1T2022',
                        'course-v1:GTx+CS1301xIV+1T2022'
        ],
        '2023_online': ['course-v1:GTx+CS1301xI+1T2023',
                        'course-v1:GTx+CS1301xII+1T2023',
                        'course-v1:GTx+CS1301xIII+1T2023',
                        'course-v1:GTx+CS1301xIV+1T2023'
        ],
        '2024_online': ['course-v1:GTx+CS1301xI+1T2024',
                        'course-v1:GTx+CS1301xII+1T2024',
                        'course-v1:GTx+CS1301xIII+1T2024',
                        'course-v1:GTx+CS1301xIV+1T2024'
        ],
        '2025_online': ['course-v1:GTx+CS1301xI+1T2025',
                        'course-v1:GTx+CS1301xII+1T2025',
                        'course-v1:GTx+CS1301xIII+1T2025',
                        'course-v1:GTx+CS1301xIV+1T2025'
        ],
        '2026_online': ['course-v1:GTx+CS1301xI+1T2026',
                        'course-v1:GTx+CS1301xII+1T2026',
                        'course-v1:GTx+CS1301xIII+1T2026',
                        'course-v1:GTx+CS1301xIV+1T2026'
        ],
        # On-campus course offerings by semester
        'spring_2022_oncampus': ['course-v1:GTx+CS1301+1T2022a'],
        'spring_2023_oncampus': ['course-v1:GTx+CS1301+1T2023a'],
        'spring_2024_oncampus': ['course-v1:GTx+CS1301+1T2024a'],
        'summer_2021_oncampus': ['course-v1:GTx+CS1301+2T2021'],
        'fall_2021_oncampus': ['course-v1:GTx+CS1301+2T2021a'],
    }

    
    # Step 1: Extract course structure from PostgreSQL database
    print('========')
    print('Getting Course List from PSQL database...')
    
    # Initialize PostgreSQL client for course structure data
    p_client = psql_client(useConnectionString=False)

    # Filter for interventions containing this substring (example: Maria-related content)
    intervention_name_filter = '%Maria%'

    # Get all CS1301 course instances from the database
    course_structure = p_client.execute("SELECT course_id FROM edx.course_structure where course_id like 'course-v1:GTx+CS1301%'")
    course_structure_df = pd.DataFrame.from_dict(course_structure)    
    course_list = course_structure_df['course_id'].unique()
    print('course instance list')
    print(course_list)
    
    print('========')
    print('selecting first course instance to get structure')
    
    # Step 2: Get detailed course structure metadata
    print('Getting Course Structure...')
    course_structure = p_client.execute("SELECT id, metadata->>'display_name' as display_name, category FROM edx.course_structure" )
    course_structure_df = pd.DataFrame.from_dict(course_structure)    
    print('Found following course items')
    print(course_structure_df)   
    
    # Step 3: Filter for video content specifically
    print('Filtering for video content interventions...')
    intervention_structure = p_client.execute(
        "SELECT id, metadata->>'display_name' as display_name, category FROM edx.course_structure where category='video'"
        # Note: Additional filtering by display name can be added here
        # "and metadata->>'display_name' like %s", (intervention_name_filter,)
    )                                                                             
    intervention_structure_df = pd.DataFrame.from_dict(intervention_structure)
    print('Found following video intervention items') 
    print(intervention_structure_df)
    
    print('========')
    # Select first intervention for demonstration
    intervention = intervention_structure_df.iloc[0]
    print('Selecting First intervention: %s' % intervention['display_name'])



    def create_spark_session():
        """
        Create and configure Spark session for Delta Lake processing.
        
        Configures Spark with Delta Lake extensions and optimizations for
        processing EDX event data stored in Delta format.
        
        Returns:
            SparkSession: Configured Spark session with Delta Lake support
        """
        builder = SparkSession.builder \
                        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
                        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
                        .config("spark.sql.parquet.compression.codec", "gzip") \
                        .config('spark.sql.codegen.wholeStage', 'false') \
                        .appName("edx-query-download")

        spark = configure_spark_with_delta_pip(builder).getOrCreate()
        spark.sparkContext.setLogLevel("ERROR")
        return spark

    # Step 4: Initialize Spark and load Delta Lake data
    print('Initializing Spark session and loading event data...')
    spark = create_spark_session()
    df = DeltaTable.forPath(spark, PATH_TO_DATA).toDF()
    
    print('Event data schema:')
    df.printSchema()

    # Step 5: Content ID transformation and linking
    
    # Critical function for linking course structure with event logs
    # The event logs use only the final part of the content ID (after the last '@')
    # while the course structure stores the full hierarchical ID
    def ConvertContentIdToEventId(course_content_id):
        """
        Convert full course content ID to event log ID format.
        
        In the PostgreSQL course structure, content IDs are stored as:
        "block-v1:GTx+CS1301xIII+1T2024+type@video+block@3da7948bfbe64c25a316105596464ae0"
        
        In the event logs, only the final part after the last '@' is used:
        "3da7948bfbe64c25a316105596464ae0"
        
        Args:
            course_content_id (str): Full content ID from course structure
            
        Returns:
            str: Shortened ID used in event logs
        """
        return course_content_id[course_content_id.rindex('@')+1:]

    # Convert single intervention ID for demonstration
    intervention_id = intervention['id']
    intervention_id = intervention_id[intervention_id.rindex('@')+1:]
    print('Sample Intervention ID conversion: %s' % intervention_id)
    
    # Convert all intervention IDs for batch processing
    intervention_structure_df['event_id'] = intervention_structure_df['id'].apply(lambda x: ConvertContentIdToEventId(x))

    # Create Spark filter for finding events related to this content
    block_id_filter = F.col("event.id").like(intervention_id)



    # Step 6: Sample grading data extraction (for reference)
    print('Extracting sample grading data...')
    grades_df = df.filter(
        "event.weighted_total_possible is not null and context.user_id is not null and event.id is not null"
    ).select([
        'context.course_id', 
        'event.id', 
        'event.attempt_id', 
        'event.weighted_total_possible', 
        'event.weighted_graded_earned', 
        'context.user_id'
    ]).limit(10).distinct().toPandas()

    print('Sample Grades Data:')
    print(grades_df.head(10))
    print('========')
    
    # Step 7: Main content viewership analysis
    print('Analyzing content viewership patterns...')
    
    # Create complex filter to find events for any of the video interventions
    # Uses regex to match any of the event IDs from our intervention list
    filtered_df = df.where(
        F.concat(*[F.regexp_extract("event.id", str(val), 0) for val in intervention_structure_df['event_id']]) != ""
    ).select([
        'context.course_id', 
        'event.id', 
        'context.user_id'
    ]).distinct().toPandas()
    # Step 8: Join structure data with event data
    print('Linking course structure with event data...')
    print('Filtered Event Data Sample:')
    print(filtered_df.head())
    print('Intervention Structure Sample:')
    print(intervention_structure_df.head(10))
    
    # Join the intervention structure with filtered event data
    # This links the human-readable display names with actual usage data
    join_df = pd.merge(
        intervention_structure_df, 
        filtered_df, 
        how='inner', 
        left_on='event_id', 
        right_on='id'
    ).drop_duplicates()
    
    # Add user count column and clean up
    join_df["user_id"] = 1  # Each row represents one user interaction
    join_df = join_df.drop(columns=['id_x', 'id_y', 'category', 'event_id'])
    print('Joined data structure:')
    print(join_df.info())

    print('====================')
    
    # Step 9: Aggregate data by course and content
    print('Aggregating viewership by course and content...')
    
    # Group by course and content display name to count interactions
    join_df = join_df.groupby(['course_id', 'display_name']).count()
    print('Aggregated data structure:')
    print(join_df.info())
    
    # Step 10: Create content viewership matrix
    print('Creating content viewership matrix...')
    
    # Pivot to create matrix: courses as rows, content as columns, counts as values
    pivot_df = join_df.reset_index().pivot(
        index='course_id',
        columns='display_name', 
        values='user_id'
    )
    print('Pivot Data Sample:') 
    print(pivot_df.head(10))
    
    # Fill missing values with 0 (courses that don't have certain content)
    pivot_df = pivot_df.fillna(0).astype(int)
    # Step 11: Group courses by time periods and delivery format
    print('Grouping courses by time periods and delivery format...')
    
    if course_groups:
        # Create a new DataFrame with course groupings
        grouped_df = pd.DataFrame(index=pivot_df.index)
        
        # Process each course group (e.g., 2021_online, spring_2022_oncampus)
        for group_name, course_list in course_groups.items():
            # Filter for courses that actually exist in our data
            existing_courses = [c for c in course_list if c in pivot_df.columns]
            
            if existing_courses:
                # Sum viewership across all courses in this time period/format group
                grouped_df[group_name] = pivot_df[existing_courses].sum(axis=1)
            else:
                print(f"Warning: None of the courses in group '{group_name}' were found in the data")
        
        # Add any ungrouped courses as individual columns
        if course_groups.get('include_ungrouped', True):
            # Find courses that aren't in any defined group
            all_grouped_courses = []
            for courses in course_groups.values():
                if isinstance(courses, list):  # Skip special configuration keys
                    all_grouped_courses.extend(courses)
            
            ungrouped_courses = [c for c in pivot_df.columns if c not in all_grouped_courses]
            
            # Add each ungrouped course as its own column
            for course in ungrouped_courses:
                grouped_df[course] = pivot_df[course]
        
        # Use the grouped DataFrame for the final result
        result_df = grouped_df.reset_index()
    else:
        # No grouping specified, use the original pivot table
        result_df = pivot_df.reset_index()        
    


    def save_df(df, file_name, iter):
        """
        Save DataFrame to CSV with collision handling.
        
        Attempts to save the DataFrame to a CSV file. If the file already exists,
        appends an iteration number to create a unique filename.
        
        Args:
            df (pd.DataFrame): DataFrame to save
            file_name (str): Base filename (without extension)
            iter (int): Iteration number for handling filename collisions
        """
        try:
            df.to_csv(f'{file_name}_{iter}.csv', index=False)
            print(f'✅ Data saved to: {file_name}_{iter}.csv')
        except Exception as e:
            print(f'⚠️ Error saving {file_name}_{iter}.csv: {e}')
            save_df(df, file_name, iter+1)
        
    # Step 12: Export results
    print('Saving content viewership matrix...')
    save_df(result_df, 'content_viewership', 0)

    print('====================')
    print('✅ Analysis Complete!')
    print(f'📊 Final matrix shape: {result_df.shape}')
    print('📁 Results saved to content_viewership_0.csv')
    print('💡 Matrix shows video content viewership across course periods and delivery formats')

    
