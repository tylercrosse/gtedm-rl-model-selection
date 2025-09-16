"""
EDX Data Analysis Queries Module

This module provides functions for querying and analyzing EDX learning platform data
using Apache Spark and Delta Lake tables. It serves as the primary interface for
extracting various types of learning analytics data from EDX event logs.

Key Features:
- Video interaction analysis (play, pause, seek events)
- Problem-solving behavior tracking (submissions, grades, attempts)
- User session analysis and temporal patterns
- Course content mapping and structure analysis
- Memory-optimized processing with configurable limits
- Fallback mechanisms for systems with limited resources

Data Path Configuration:
- Default path is configured in sys.py as EDX_DATA_PATH
- Can be overridden using environment variable EDX_DATA_PATH
- Can be changed programmatically using set_data_path(new_path)
- Current path can be retrieved using get_current_data_path()

Usage Examples:
    # Basic usage with default configuration
    import db.queries.spark.edx_queries as edx
    
    # Define a course
    course = {
        "course_name": "CS1301x",
        "course_id": ["course-v1:GTx+CS1301xI+1T2023"]
    }
    
    # Get problem check data
    problem_data = edx.getProblemChecks(course, limit=1000)
    
    # Get video events
    video_data = edx.getCourseVideoEvents(course, max_events=5000)
    
    # Override data path programmatically
    edx.set_data_path("/new/path/to/data")
    
    # Check current configuration
    print(edx.get_current_data_path())

Dependencies:
    - Apache Spark (PySpark)
    - Delta Lake
    - pandas
    - utils.edx_eventFilters (for event type definitions)

Author: EDX Research Team
Date: 2025
Version: 2.0
"""

import json
import sys
import os
from typing import Dict, List, Optional, Union, Any
import pyspark.sql.functions as F
from pyspark.sql.types import *
from pyspark.sql import DataFrame as SparkDataFrame
from delta import *
from delta.tables import *
import pandas as pd

PYSPARK_AVAILABLE = True

from .. import util
from utils import edx_eventFilters

# Import data path configuration from sys.py
try:
    # Add the project root to path to import sys configuration
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    
    # Import the data path from sys.py configuration
    import sys as config_sys
    from sys import EDX_DATA_PATH as DEFAULT_PATH_TO_DATA
except ImportError:
    # Fallback to hardcoded path if sys.py import fails
    print("Warning: Could not import sys.py configuration. Using hardcoded default path.")
    DEFAULT_PATH_TO_DATA = r"d:\Projects\GaTech\EDM\GNN\data\edx\silver\events_v2"

# Import SparkClient directly to avoid circular imports
try:
    # Add the project root to path to import spark_client
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    
    from db.base.spark_client import SparkClient, get_default_client
except ImportError as e:
    print(f"Warning: Could not import SparkClient: {e}")
    # Create a dummy SparkClient for testing
    class DummySparkClient:
        """Dummy SparkClient for testing when PySpark is not available"""
        def __init__(self, data_path: Optional[str] = None):
            self.data_path = data_path
            
        @property
        def is_available(self) -> bool:
            return PYSPARK_AVAILABLE
            
        def check_memory_and_recommend(self) -> bool:
            return True
            
        def use_csv_fallback(self) -> bool:
            return True
            
        def get_spark_session(self):
            raise RuntimeError("SparkClient not available")
            
        def get_dataframe(self):
            raise RuntimeError("SparkClient not available")
            
        def test_spark_initialization(self) -> bool:
            return False
    
    def get_default_client(data_path: Optional[str] = None) -> DummySparkClient:
        return DummySparkClient(data_path)

# Global variables for module state
_current_data_path: str = DEFAULT_PATH_TO_DATA
spark_client: Union[SparkClient, DummySparkClient] = None

def initialize_spark_client(data_path: Optional[str] = None) -> Union[SparkClient, DummySparkClient]:
    """Initialize the Spark client with the specified data path.
    
    This function sets up the global Spark client that will be used by all
    query functions in this module. It should be called before using any
    data retrieval functions.
    
    Args:
        data_path (str, optional): Path to the Delta table containing EDX data.
            If None, uses the default path configured in sys.py.
    
    Returns:
        SparkClient: Initialized Spark client instance ready for querying.
        
    Example:
        # Initialize with default path
        client = initialize_spark_client()
        
        # Initialize with custom path
        client = initialize_spark_client("/custom/path/to/edx/data")
    """
    global spark_client, _current_data_path
    
    if data_path is None:
        data_path = DEFAULT_PATH_TO_DATA
    
    _current_data_path = data_path
    spark_client = get_default_client(data_path)
    return spark_client

def get_current_data_path() -> str:
    """Get the currently configured data path.
    
    Returns:
        str: The current path to the EDX Delta table data.
    """
    return _current_data_path

def set_data_path(new_path: str) -> None:
    """Set a new data path and reinitialize the Spark client.
    
    This function allows you to change the data source at runtime and
    automatically reinitializes the Spark client to use the new path.
    
    Args:
        new_path (str): New path to the Delta table containing EDX data.
        
    Example:
        # Switch to a different dataset
        set_data_path("/path/to/different/course/data")
    """
    global _current_data_path
    _current_data_path = new_path
    initialize_spark_client(new_path)

# Initialize with default path
initialize_spark_client()

# Spark-related utility functions
def check_memory_and_recommend() -> bool:
    """Check available memory and provide recommendations for optimal processing.
    
    Returns:
        bool: True if memory is sufficient for large operations, False otherwise.
    """
    return spark_client.check_memory_and_recommend()

def use_csv_fallback() -> bool:
    """Provide CSV-based data processing as fallback when Spark is unavailable.
    
    Returns:
        bool: True if CSV fallback should be used, False if Spark is available.
    """
    return spark_client.use_csv_fallback()

def get_spark_session():
    """Get or create a Spark session configured for Delta tables with memory optimization.
    
    Returns:
        SparkSession: Configured Spark session for EDX data processing.
        
    Raises:
        RuntimeError: If SparkClient is not available.
    """
    return spark_client.get_spark_session()

def get_dataframe() -> SparkDataFrame:
    """Get the main DataFrame from the Delta table with error handling.
    
    Returns:
        SparkDataFrame: The main EDX events DataFrame loaded from Delta table.
        
    Raises:
        RuntimeError: If SparkClient is not available or data cannot be loaded.
    """
    return spark_client.get_dataframe()

def getProblemChecks(course: Dict[str, Any], limit: int = 0) -> pd.DataFrame:
    """Get problem check events for a specific course.
    
    Retrieves all server-side problem checking events, which represent student
    submissions and their evaluation results. This is crucial for analyzing
    problem-solving behavior and learning outcomes.
    
    Args:
        course (Dict[str, Any]): Course configuration dictionary containing:
            - course_name (str): Human-readable course name
            - course_id (List[str]): List of course identifiers
        limit (int, optional): Maximum number of records to retrieve. 
            If 0, uses default limit of 10,000 for memory safety.
    
    Returns:
        pd.DataFrame: DataFrame containing problem check events with columns:
            - event_source: Source of the event (should be "server")
            - event_type: Type of event (should be "problem_check")
            - event: JSON event data containing submission details
            - page: URL of the page where the event occurred
            - referer: Referring page URL
            - display_name: Human-readable name of the problem
            - context_path: Internal course path to the problem
    
    Example:
        course = {
            "course_name": "CS1301x Introduction to Computing",
            "course_id": ["course-v1:GTx+CS1301xI+1T2023"]
        }
        
        # Get first 500 problem check events
        problem_data = getProblemChecks(course, limit=500)
        print(f"Retrieved {len(problem_data)} problem check events")
    """
    if not spark_client.is_available:
        print("PySpark not available. Consider using CSV-based data processing.")
        return pd.DataFrame()
    
    try:
        util.printf("getting problem check featureset for course %s" % course["course_name"])
        
        df = get_dataframe()
        
        # Filter for server-side problem check events for the specified course
        filtered_df = df.filter(
            (F.col("event_source") == "server") &
            (F.col("event_type") == "problem_check") &
            (F.col("context.course_id").isin(course["course_id"]))
        ).select(
            F.col("event_source"),
            F.col("event_type"),
            F.col("event"),
            F.col("page"),
            F.col("referer"),
            F.col("context.module.display_name").alias("display_name"),
            F.col("context.path").alias("context_path")
        )
        
        # Apply safety limit to prevent memory issues
        if limit <= 0:
            limit = 10000  # Default safe limit
            util.printf("No limit specified, using default limit of %d" % limit)
        
        filtered_df = filtered_df.limit(limit)
        
        # Convert to pandas for easier analysis
        pandas_df = filtered_df.toPandas()
        util.printf("found %d records" % len(pandas_df))
        
        return pandas_df
    
    except MemoryError:
        util.printf("❌ Memory error occurred. Try reducing the limit or using CSV-based processing.")
        return pd.DataFrame()
    except Exception as e:
        util.printf("❌ Error retrieving problem checks: %s" % str(e))
        return pd.DataFrame()

def getCourseVideoEvents(course: Dict[str, Any], userList: Optional[List[str]] = None, 
                        max_events: int = 0) -> SparkDataFrame:
    """Get video interaction events for a specific course.
    
    Retrieves video play events which are essential for analyzing student
    engagement with course videos, viewing patterns, and content consumption.
    
    Args:
        course (Dict[str, Any]): Course configuration dictionary
        userList (List[str], optional): List of specific user IDs to filter for.
            If None, includes all users.
        max_events (int, optional): Maximum number of events to retrieve.
            If 0, retrieves all matching events (use with caution for large datasets).
    
    Returns:
        SparkDataFrame: Spark DataFrame containing video events with columns:
            - user_id: ID of the user who triggered the event
            - context: Full context information including course and module details
            - event_source: Source of the event (excludes mobile events)
            - event_type: Type of event (should be "play_video")
            - event: JSON event data with video-specific information
            - page: URL where the video event occurred
            - session: Session identifier for grouping related events
            - name: Event name
            - agent: User agent string (browser/device information)
            - time: Timestamp of the event
    
    Example:
        # Get all video events for a course
        video_events = getCourseVideoEvents(course)
        
        # Get video events for specific users only
        user_list = ["123456", "789012"]
        video_events = getCourseVideoEvents(course, userList=user_list, max_events=1000)
    """
    course_name = course["course_name"]
    util.printf("getting video event list for course " + course_name)
    
    df = get_dataframe()
    
    # Filter for video play events, excluding mobile sources
    filtered_df = df.filter(
        (F.col("event_type") == "play_video") &
        (F.col("context.course_id").isin(course["course_id"])) &
        (F.col("event_source") != "mobile") &
        (F.col("user_id").isin(userList) if userList else F.lit(True))
    ).select(
        F.col("context.user_id").alias("user_id"),
        F.col("context"),
        F.col("event_source"),
        F.col("event_type"),
        F.col("event"),
        F.col("page"),
        F.col("session"),
        F.col("name"),
        F.col("agent"),
        F.col("time")
    ).orderBy("time")
    
    # Apply limit if specified
    if max_events > 0:        
        util.printf('Limiting video events to %d' % max_events)
        filtered_df = filtered_df.limit(max_events)
    
    return filtered_df

def getProblemCheckLinks(course: Dict[str, Any], limit: int = 0) -> SparkDataFrame:
    """Get detailed problem check information including grading data.
    
    Retrieves comprehensive problem check events with grading information,
    useful for analyzing student performance, grade distributions, and
    assessment effectiveness.
    
    Args:
        course (Dict[str, Any]): Course configuration dictionary
        limit (int, optional): Maximum number of records to retrieve.
            If 0, retrieves all matching records.
    
    Returns:
        SparkDataFrame: Spark DataFrame with detailed problem check information:
            - event: Full event JSON data
            - name: Event name
            - context: Complete context information
            - context_path: Internal path to the problem
            - user_id: Student user identifier
            - display_name: Human-readable problem name
            - max_grade: Maximum possible grade for the problem
            - grade: Actual grade achieved by the student
            - event_source: Source of the event
            - event_type: Type of event
            - time: Event timestamp
            - session: Session identifier
            - page: Page URL where the event occurred
    """
    df = get_dataframe()
    
    # Filter and select relevant fields for problem analysis
    filtered_df = df.filter(
        (F.col("context.course_id").isin(course["course_id"])) &
        (F.col("event_type") == "problem_check") &
        (F.col("event_source") == "server")
    ).select(
        F.col("event"),
        F.col("name"),
        F.col('context').alias("context"),
        F.col("context.path").alias("context_path"),
        F.col("context.user_id").alias("user_id"),
        F.col("context.module.display_name").alias("display_name"),
        F.col("event.max_grade").alias("max_grade"),
        F.col("event.grade").alias("grade"),
        F.col("event_source"),
        F.col("event_type"),
        F.col("time"),
        F.col("session"),
        F.col("page")
    )
    
    # Apply limit and report results
    if limit > 0:
        filtered_df = filtered_df.limit(limit)
        util.printf("found %d problem check links (limited to %d)" % (filtered_df.count(), limit))
    else:
        util.printf("found %d problem check links" % filtered_df.count())
    
    return filtered_df

def getCourseInfoFromCsv(csvPath: str, course: Optional[Dict[str, Any]] = None, 
                        parseMetadata: bool = False) -> pd.DataFrame:
    """Load course information from a CSV file.
    
    Provides a fallback method for loading course data when Spark/Delta tables
    are not available or when working with exported/processed data.
    
    Args:
        csvPath (str): Path to the CSV file containing course data
        course (Dict[str, Any], optional): Course filter (currently unused)
        parseMetadata (bool, optional): Whether to parse JSON metadata columns
            into separate columns for easier analysis
    
    Returns:
        pd.DataFrame: DataFrame containing course information from CSV
    
    Example:
        # Load basic course data
        course_data = getCourseInfoFromCsv("course_export.csv")
        
        # Load and parse metadata
        course_data = getCourseInfoFromCsv("course_export.csv", parseMetadata=True)
    """
    if csvPath:
        # Load the CSV file
        csv_df = pd.read_csv(csvPath)
        
        # Parse metadata if requested
        if parseMetadata:
            csv_df = parse_json_column(csv_df, "metadata")
            csv_df['display_name'] = csv_df['metadata_display_name']
    
    print(csv_df.dtypes)
    return csv_df

def parse_json_column(df: pd.DataFrame, json_column: str) -> pd.DataFrame:
    """Parse a JSON column in a DataFrame into separate columns.
    
    Utility function for expanding JSON data stored in DataFrame columns
    into normalized tabular format for easier analysis.
    
    Args:
        df (pd.DataFrame): Input DataFrame containing JSON column
        json_column (str): Name of the column containing JSON data
    
    Returns:
        pd.DataFrame: DataFrame with JSON data expanded into separate columns
    """
    # Parse JSON strings into Python objects
    df[json_column + '_parsed'] = df[json_column].apply(
        lambda x: json.loads(x) if pd.notna(x) and x != '' else {}
    )
    
    # Normalize JSON data into separate columns
    json_df = pd.json_normalize(df[json_column + '_parsed'])
    
    # Add prefix to avoid column name conflicts
    json_df.columns = [f"{json_column}_{col}" for col in json_df.columns]
    
    # Combine with original dataframe
    result_df = pd.concat([df.drop(columns=[json_column + '_parsed']), json_df], axis=1)
    
    return result_df

def getPageInfo(course: Dict[str, Any], pageSubstring: str = '', limit: int = 2000) -> pd.DataFrame:
    """Get page information for video and problem check events.
    
    Analyzes page-level interactions to understand navigation patterns,
    content structure, and user engagement across different course components.
    
    Args:
        course (Dict[str, Any]): Course configuration dictionary
        pageSubstring (str, optional): Filter pages containing this substring
        limit (int, optional): Maximum number of events to retrieve
    
    Returns:
        pd.DataFrame: DataFrame containing page interaction data with video
            event counts and detailed event information
    """
    course_id = course["course_name"]
    util.printf("getting page list for course " + course_id)
    
    df = get_dataframe()
    
    # Base filter for video and problem events
    filtered_df = df.filter(
        (F.col("event_type").isin(["play_video", "problem_check"])) &
        (F.col("context.course_id").isin(course["course_id"]))
    )
    
    # Add substring filter if provided
    if len(pageSubstring) > 0:
        filtered_df = filtered_df.filter(
            F.col("context.path").contains(pageSubstring)
        )
    
    # Select relevant columns
    filtered_df = filtered_df.select(
        F.col("context"),
        F.col("event_source"),
        F.col("event_type"),
        F.col("event"),
        F.col("page"),
        F.col("referer"),
        F.col("agent"),
        F.col("time")
    )
    
    # Apply safety limits
    if limit <= 0:
        limit = 50000  # Set a reasonable default maximum
        util.printf("No limit specified, using default limit of %d" % limit)
    
    filtered_df = filtered_df.limit(limit)
    
    # Get count and convert to pandas
    try:
        total_count = filtered_df.count()
        util.printf("found %d total events (showing up to %d)" % (total_count, limit))
    except Exception as e:
        util.printf("Could not get total count due to: %s" % str(e))
    
    pandas_df = filtered_df.toPandas()
    util.printf("collected %d events" % len(pandas_df))
    
    # Count video events specifically
    video_events = pandas_df[pandas_df["event_type"].isin(edx_eventFilters.videoEventTypeFilter)]
    util.printf("found %d video events" % len(video_events))
    
    return pandas_df

def getProblemChecksBrowserEvents(course: Dict[str, Any]) -> pd.DataFrame:
    """Get browser-based problem check events.
    
    Retrieves client-side problem check events which complement server-side
    events and provide insights into user interface interactions.
    
    Args:
        course (Dict[str, Any]): Course configuration dictionary
    
    Returns:
        pd.DataFrame: DataFrame containing browser-side problem check events
    """
    util.printf("getting problem check browser events")
    
    df = get_dataframe()
    
    filtered_df = df.filter(
        (F.col("event_type") == "problem_check") &
        (F.col("context.course_id").isin(course["course_id"])) &
        (F.col("event_source") == "browser")
    ).select(
        F.col("event_source"),
        F.col("event_type"),
        F.col("event"),
        F.col("page")
    )
    
    pandas_df = filtered_df.toPandas()
    util.printf("found %d events" % len(pandas_df))
    
    return pandas_df

def getCourseUsers(course: Dict[str, Any]) -> SparkDataFrame:
    """Get distinct users enrolled in a course.
    
    Identifies all unique users who have generated events in the course,
    providing a foundation for user-level analysis and cohort studies.
    
    Args:
        course (Dict[str, Any]): Course configuration dictionary
    
    Returns:
        SparkDataFrame: DataFrame containing unique user IDs for the course
    """
    course_id = course["course_name"]
    util.printf("getting user list for course: " + course_id)
    
    df = get_dataframe()
    
    # Get distinct user IDs, filtering out null values
    users_df = df.filter(
        F.col("context.course_id").isin(course["course_id"])
    ).select(
        F.col("context.user_id").alias("user_id")
    ).distinct().filter(
        F.col("user_id").isNotNull()
    )
    
    return users_df

def getCourseSessions(course: Dict[str, Any]) -> pd.DataFrame:
    """Get session information for a course.
    
    Analyzes learning sessions to understand study patterns, session duration,
    and temporal engagement across the course timeline.
    
    Args:
        course (Dict[str, Any]): Course configuration dictionary
    
    Returns:
        pd.DataFrame: DataFrame containing session data with start times and user associations
    """
    df = get_dataframe()
    
    # Group by session to get session details
    sessions_df = df.filter(
        F.col("context.course_id").isin(course["course_id"])
    ).groupBy("session").agg(
        F.first("session").alias("session"),
        F.first("context.user_id").alias("user_id"),
        F.min("time").alias("startTime")
    ).select(
        F.col("session"),
        F.col("startTime"),
        F.col("user_id")
    ).orderBy("startTime")
    
    pandas_df = sessions_df.toPandas()
    return pandas_df

def getSessionInfo(sessionId: str) -> pd.DataFrame:
    """Get all events for a specific learning session.
    
    Provides detailed event-level data for a single session, enabling
    fine-grained analysis of learning behavior and interaction patterns.
    
    Args:
        sessionId (str): Unique identifier for the learning session
    
    Returns:
        pd.DataFrame: DataFrame containing all events from the specified session
    """
    df = get_dataframe()
    
    session_df = df.filter(
        F.col("session") == sessionId
    ).select(
        F.col("context"),
        F.col("event"),
        F.col("time"),
        F.col("event_source"),
        F.col("event_type"),
        F.col("page")
    ).orderBy("time")
    
    pandas_df = session_df.toPandas()
    return pandas_df

def getVideoDurations(course: Dict[str, Any]) -> pd.DataFrame:
    """Get video duration information for course content analysis.
    
    Extracts video metadata to support analysis of content consumption,
    completion rates, and engagement metrics relative to content length.
    
    Args:
        course (Dict[str, Any]): Course configuration dictionary
    
    Returns:
        pd.DataFrame: DataFrame containing video IDs and their durations
    """
    course_name = course["course_name"]
    util.printf("getting video event list for course " + course_name)
    
    df = get_dataframe()
    
    durations_df = df.filter(
        (F.col("event_type") == "play_video") &
        (F.col("context.course_id").isin(course["course_id"]))
    ).select(
        F.col("event_type"),
        F.col("event.id").alias("video_id"),
        F.col("event.duration").alias("duration")
    )
    
    pandas_df = durations_df.toPandas()
    return pandas_df

def getUserSessionData(course: Dict[str, Any], limit: int = 1000) -> SparkDataFrame:
    """Get comprehensive session data for all users in a course.
    
    Retrieves detailed user interaction data across all tracked event types,
    providing a comprehensive view of learning behavior and engagement patterns.
    
    Args:
        course (Dict[str, Any]): Course configuration dictionary
        limit (int, optional): Maximum number of records to retrieve
    
    Returns:
        SparkDataFrame: DataFrame containing user session data with full event details
    """
    df = get_dataframe()
    
    user_data_df = df.filter(
        (F.col("context.course_id").isin(course["course_id"])) &
        (F.col("event_type").isin(edx_eventFilters.eventTypeList))
    ).select(
        F.col("name"),
        F.col("session"),
        F.col("event"),
        F.col("context"),
        F.col("time"),
        F.col("event_type"),
        F.col("page"),
        F.col("agent"),
        F.col("event_source"),
        F.col("context.module.display_name").alias("displayName")
    ).orderBy("time")
    
    if limit > 0:
        user_data_df = user_data_df.limit(limit)

    return user_data_df

def getCourseMetadata(course: Dict[str, Any], skipWeeklyData: bool = False) -> pd.DataFrame:
    """Get course metadata and structural information.
    
    Extracts metadata about course structure, organization, and configuration
    to support analysis of course design and learning path effectiveness.
    
    Args:
        course (Dict[str, Any]): Course configuration dictionary
        skipWeeklyData (bool, optional): Whether to skip weekly aggregation data
    
    Returns:
        pd.DataFrame: DataFrame containing course metadata and structure information
    """
    util.printf("getting course metadata for course: " + course["course_name"])
    
    df = get_dataframe()
    
    metadata_df = df.filter(
        (F.col("context.course_id").isin(course["course_id"])) &
        (F.col("event_source") == "browser")
    ).select(
        F.col("session"),
        F.col("context.user_id").alias("user_id"),
        F.col("context"),
        F.col("time"),
        F.col("event_type")
    )
    
    pandas_df = metadata_df.toPandas()
    return pandas_df

def getUserSessionData_OLD(course: Dict[str, Any], user_id: str) -> SparkDataFrame:
    """Legacy function - redirects to getUserSessionData.
    
    Maintained for backward compatibility. Use getUserSessionData instead.
    
    Args:
        course (Dict[str, Any]): Course configuration dictionary
        user_id (str): User identifier (currently unused)
    
    Returns:
        SparkDataFrame: User session data
    """
    return getUserSessionData(course)

def getPageInfoBatched(course: Dict[str, Any], pageSubstring: str = '', 
                      batch_size: int = 10000) -> pd.DataFrame:
    """Get page information in batches to avoid memory issues.
    
    Memory-optimized version of getPageInfo that processes data in smaller
    chunks to handle large datasets without overwhelming system resources.
    
    Args:
        course (Dict[str, Any]): Course configuration dictionary
        pageSubstring (str, optional): Filter pages containing this substring
        batch_size (int, optional): Number of records to process per batch
    
    Returns:
        pd.DataFrame: Complete DataFrame containing all page information
    """
    course_id = course["course_name"]
    util.printf("getting page list for course %s in batches of %d" % (course_id, batch_size))
    
    df = get_dataframe()
    
    # Base filter
    filtered_df = df.filter(
        (F.col("event_type").isin(["play_video", "problem_check"])) &
        (F.col("context.course_id").isin(course["course_id"]))
    )
    
    # Add substring filter if provided
    if len(pageSubstring) > 0:
        filtered_df = filtered_df.filter(
            F.col("context.path").contains(pageSubstring)
        )
    
    # Select relevant columns
    filtered_df = filtered_df.select(
        F.col("context"),
        F.col("event_source"),
        F.col("event_type"),
        F.col("event"),
        F.col("page"),
        F.col("referer"),
        F.col("agent"),
        F.col("time")
    )
    
    # Process data in batches
    all_data = []
    offset = 0
    
    while True:
        batch_df = filtered_df.limit(batch_size).offset(offset)
        
        try:
            pandas_batch = batch_df.toPandas()
        except Exception as e:
            util.printf("Error converting batch to pandas: %s" % str(e))
            break
        
        if pandas_batch.empty:
            break
            
        util.printf("processed batch with %d records (total so far: %d)" % (len(pandas_batch), len(all_data)))
        all_data.append(pandas_batch)
        
        # Check if we've reached the end
        if len(pandas_batch) < batch_size:
            break
            
        offset += batch_size
    
    # Concatenate all batches
    if all_data:
        final_df = pd.concat(all_data, ignore_index=True)
        util.printf("found %d total events" % len(final_df))
        
        # Count video events
        video_events = final_df[final_df["event_type"].isin(edx_eventFilters.videoEventTypeFilter)]
        util.printf("found %d video events" % len(video_events))
        
        return final_df
    else:
        util.printf("No data found")
        return pd.DataFrame()

def test_memory_and_spark() -> bool:
    """Test if Spark can be initialized successfully.
    
    Diagnostic function to verify that the Spark environment is properly
    configured and has sufficient resources for data processing.
    
    Returns:
        bool: True if Spark initialization succeeds, False otherwise
    """
    return spark_client.test_spark_initialization()

# Module initialization and testing
if __name__ == "__main__":
    print(f"Using data path: {get_current_data_path()}")
    test_memory_and_spark()
else:
    # Quick check when imported
    if not spark_client.is_available:
        print("⚠️  PySpark not available. Some functions will be limited.")
        print(f"📁 Data path configured: {get_current_data_path()}")
    elif not spark_client.check_memory_and_recommend():
        print("⚠️  Low memory detected. Consider using CSV-based processing.")
        print(f"📁 Data path configured: {get_current_data_path()}")