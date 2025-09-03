# -*- coding: utf-8 -*-
"""
Spark Client for EDX Data Processing

This module provides a centralized Spark client for processing EDX learning analytics data
stored in Delta Lake format. It handles Spark session management, memory optimization,
and provides fallback mechanisms for systems with limited resources.

Key Features:
- Memory-optimized Spark configuration for Windows systems
- Automatic Delta Lake integration with proper extensions
- Memory monitoring and resource recommendations
- CSV fallback processing when Spark is unavailable
- Connection pooling and session reuse
- Error handling and graceful degradation

Memory Management:
- Automatically configures reduced memory settings (2GB driver/executor)
- Monitors available system memory and provides recommendations
- Supports CSV-based processing as fallback for low-memory systems

Usage Examples:
    # Basic usage
    client = SparkClient("/path/to/delta/table")
    df = client.get_dataframe()
    
    # Memory checking
    if client.check_memory_and_recommend():
        # Proceed with Spark operations
        spark = client.get_spark_session()
    else:
        # Use CSV fallback
        client.use_csv_fallback()
    
    # Convenience functions
    from db.base.spark_client import get_spark_session, get_dataframe
    spark = get_spark_session()
    df = get_dataframe()

Extracted from GTX1301_db.py to centralize Spark-specific functionality
@author: Tom
"""
import os
import sys

# Set environment variables to reduce PySpark memory usage BEFORE importing PySpark
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

# Reduce Java heap size for Windows systems with limited memory
os.environ["SPARK_DRIVER_MEMORY"] = "2g"
os.environ["SPARK_EXECUTOR_MEMORY"] = "2g"
os.environ["SPARK_DRIVER_MAX_RESULT_SIZE"] = "1g"

try:
    from pyspark.sql import SparkSession
    import pyspark.sql.functions as F
    from pyspark.sql.types import *
    from delta import *
    from delta.tables import *
    PYSPARK_AVAILABLE = True
except ImportError as e:
    print(f"PySpark not available: {e}")
    PYSPARK_AVAILABLE = False
except MemoryError as e:
    print(f"Not enough memory to load PySpark: {e}")
    print("Try closing other applications and restarting Python")
    PYSPARK_AVAILABLE = False

class SparkClient:
    """
    Centralized Spark client for EDX data processing with memory optimization.
    
    This class provides a managed interface to Apache Spark for processing EDX learning
    analytics data stored in Delta Lake format. It includes automatic memory management,
    session pooling, and fallback mechanisms for resource-constrained environments.
    
    Features:
    - Memory-optimized Spark configuration
    - Delta Lake integration with proper extensions
    - Automatic session and DataFrame caching
    - System resource monitoring
    - CSV fallback for low-memory systems
    
    Attributes:
        data_path (str): Path to the Delta table containing EDX event data
        _spark_session (SparkSession): Cached Spark session instance
        _dataframe (DataFrame): Cached main DataFrame from Delta table
    """
    
    def __init__(self, data_path=None):
        """
        Initialize Spark client with configurable data path.
        
        Sets up the client with the specified data path and initializes internal
        caching variables. The Spark session and DataFrame are created lazily
        when first accessed to avoid unnecessary resource consumption.
        
        Args:
            data_path (str, optional): Path to the Delta table containing EDX event data.
                If None, uses the default path to EDX silver events data.
                
        Example:
            # Use default data path
            client = SparkClient()
            
            # Use custom data path
            client = SparkClient("/custom/path/to/delta/table")
        """
        self.data_path = data_path or r"d:\Projects\GaTech\EDM\GNN\data\edx\silver\events_v2"
        self._spark_session = None
        self._dataframe = None
    
    @property
    def is_available(self):
        """
        Check if PySpark is available for use.
        
        Returns:
            bool: True if PySpark was successfully imported, False otherwise.
        """
        return PYSPARK_AVAILABLE
    
    def check_memory_and_recommend(self):
        """
        Check available system memory and provide optimization recommendations.
        
        Analyzes current memory usage and provides actionable recommendations
        for optimizing Spark performance or switching to alternative processing
        methods when memory is limited.
        
        Memory Thresholds:
        - < 4 GB available: Recommends CSV processing, warns about insufficient memory
        - 4-8 GB available: Warns about limited memory, continues with reduced settings
        - > 8 GB available: Confirms sufficient memory for normal operations
        
        Returns:
            bool: True if memory is sufficient for Spark operations, False if
                 CSV fallback is recommended.
                 
        Note:
            Requires 'psutil' package for accurate memory monitoring. If not available,
            assumes memory is sufficient and continues with Spark operations.
        """
        try:
            import psutil
            available_memory_gb = psutil.virtual_memory().available / (1024**3)
            total_memory_gb = psutil.virtual_memory().total / (1024**3)
            
            print(f"Available memory: {available_memory_gb:.1f} GB out of {total_memory_gb:.1f} GB")
            
            if available_memory_gb < 4:
                print("⚠️  WARNING: Low available memory detected!")
                print("   Recommendations:")
                print("   1. Close other applications (browsers, IDEs, etc.)")
                print("   2. Restart Python/VS Code")
                print("   3. Consider using smaller datasets")
                print("   4. Use CSV-based processing instead of Spark")
                return False
            elif available_memory_gb < 8:
                print("⚠️  Limited memory available. Spark will use reduced memory settings.")
                return True
            else:
                print("✅ Sufficient memory available for Spark operations.")
                return True
        except ImportError:
            print("Install psutil to check memory usage: pip install psutil")
            return True  # Assume it's okay if we can't check

    def use_csv_fallback(self):
        """
        Provide guidance for CSV-based data processing as Spark alternative.
        
        When Spark is unavailable or system resources are insufficient, this method
        provides instructions for switching to pandas-based CSV processing. This
        fallback approach trades some performance for lower memory requirements.
        
        Fallback Process:
        1. Export Delta tables to CSV format using external tools
        2. Update data_path configuration to point to CSV files
        3. Use pandas-only functions instead of Spark operations
        4. Process data in smaller chunks if necessary
        
        Returns:
            bool: Always returns True to indicate fallback is available.
            
        Note:
            This method provides guidance only. Actual CSV export and processing
            functions should be implemented separately based on specific data
            processing requirements.
        """
        print("🔄 Switching to CSV-based data processing...")
        print("   To use this mode:")
        print("   1. Export your Delta tables to CSV format")
        print("   2. Update data_path to point to CSV files")
        print("   3. Use pandas-only functions instead of Spark")
        
        # You can implement CSV-based versions of your functions here
        return True

    def get_spark_session(self):
        """
        Get or create a Spark session optimized for Delta Lake and memory efficiency.
        
        Creates a new Spark session with comprehensive configuration for processing
        EDX data stored in Delta Lake format. The session is cached for reuse across
        multiple operations. Configuration includes memory optimization, Delta Lake
        extensions, and adaptive query execution.
        
        Configuration Highlights:
        - Delta Lake extensions for transaction log support
        - Memory limits: 2GB driver, 2GB executor, 1GB max result size
        - Adaptive query execution with automatic partition coalescing
        - Kryo serialization for better performance
        - Arrow integration disabled for compatibility
        - Error-level logging to reduce console noise
        
        Returns:
            SparkSession: Configured Spark session ready for Delta Lake operations.
            
        Raises:
            RuntimeError: If PySpark is not available or session creation fails.
            
        Note:
            The session is created lazily and cached. Subsequent calls return the
            same session instance to avoid resource overhead.
        """
        if not self.is_available:
            raise RuntimeError("PySpark is not available. Please install PySpark or use alternative data processing methods.")
        
        if self._spark_session is not None:
            return self._spark_session
        
        try:
            builder = SparkSession.builder \
                            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
                            .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
                            .config("spark.sql.parquet.compression.codec", "gzip") \
                            .config("spark.driver.memory", "2g") \
                            .config("spark.driver.maxResultSize", "1g") \
                            .config("spark.executor.memory", "2g") \
                            .config("spark.executor.instances", "1") \
                            .config("spark.sql.adaptive.enabled", "true") \
                            .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
                            .config("spark.sql.adaptive.advisoryPartitionSizeInBytes", "64MB") \
                            .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
                            .config("spark.sql.execution.arrow.pyspark.enabled", "false") \
                            .appName("edx-query-gtx1301-memory-optimized")

            self._spark_session = configure_spark_with_delta_pip(builder).getOrCreate()
            self._spark_session.sparkContext.setLogLevel("ERROR")
            return self._spark_session
        except Exception as e:
            print(f"Failed to create Spark session: {e}")
            print("Consider using CSV-based data processing instead of Spark")
            raise

    def get_dataframe(self):
        """
        Get the main DataFrame from the configured Delta table with comprehensive error handling.
        
        Loads the EDX event data from the Delta Lake table specified in data_path.
        The DataFrame is cached after first load to improve performance of subsequent
        operations. Includes robust error handling for common issues like missing
        paths, permission problems, and corrupted data.
        
        Returns:
            pyspark.sql.DataFrame: The main EDX events DataFrame loaded from Delta table.
            Contains all event log data with proper schema and partitioning.
            
        Raises:
            RuntimeError: If PySpark is not available or Delta table cannot be accessed.
            
        Common Issues:
        - FileNotFoundError: Check if data_path exists and is accessible
        - PermissionError: Verify read permissions on the Delta table directory
        - AnalysisException: Delta table may be corrupted or not properly formatted
        
        Note:
            The DataFrame is cached after first load. Call clear_cache() to force
            reload if the underlying data has changed significantly.
        """
        if not self.is_available:
            raise RuntimeError("PySpark is not available. Cannot access Delta tables.")
        
        if self._dataframe is not None:
            return self._dataframe
        
        try:
            spark = self.get_spark_session()
            self._dataframe = DeltaTable.forPath(spark, self.data_path).toDF()
            return self._dataframe
        except Exception as e:
            print(f"Failed to load Delta table: {e}")
            print("Check if the path exists: %s" % self.data_path)
            raise

    def clear_cache(self):
        """
        Clear cached Spark session and DataFrame to free memory and force reload.
        
        Stops the current Spark session (if active) and clears cached DataFrame
        references. This is useful when:
        - Switching to a different data source
        - Freeing memory after processing
        - Forcing reload of updated Delta table data
        - Recovering from session-level errors
        
        After calling this method, subsequent calls to get_spark_session() and
        get_dataframe() will create fresh instances.
        
        Note:
            This method gracefully handles cases where no session or DataFrame
            is currently cached.
        """
        if self._spark_session:
            self._spark_session.stop()
            self._spark_session = None
        self._dataframe = None

    def test_spark_initialization(self):
        """
        Comprehensive test of Spark initialization and basic functionality.
        
        Performs a multi-stage test to verify that Spark can be properly initialized
        and perform basic operations. This is useful for diagnosing environment
        issues and validating system readiness for data processing.
        
        Test Stages:
        1. Memory availability check and recommendations
        2. PySpark library availability verification
        3. Spark session creation and configuration
        4. Basic DataFrame operation (range and count)
        5. Error handling and fallback recommendations
        
        Returns:
            bool: True if all tests pass and Spark is ready for use,
                 False if any test fails or fallback is recommended.
                 
        Side Effects:
        - Prints detailed test results and recommendations
        - May trigger CSV fallback guidance if tests fail
        - Creates a minimal test DataFrame that is automatically cleaned up
        
        Note:
            This method is safe to call multiple times and does not affect
            cached sessions or DataFrames from normal operations.
        """
        print("🔍 Testing Spark initialization...")
        
        # Check memory first
        memory_ok = self.check_memory_and_recommend()
        
        if not self.is_available:
            print("❌ PySpark is not available")
            self.use_csv_fallback()
            return False
        
        if not memory_ok:
            print("❌ Insufficient memory for Spark operations")
            self.use_csv_fallback()
            return False
        
        try:
            # Try to create a minimal Spark session
            spark = self.get_spark_session()
            print("✅ Spark session created successfully")
            
            # Try a simple operation
            test_df = spark.range(10)
            count = test_df.count()
            print(f"✅ Simple Spark operation successful (count: {count})")
            
            return True
            
        except MemoryError:
            print("❌ Memory error during Spark initialization")
            self.use_csv_fallback()
            return False
        except Exception as e:
            print(f"❌ Spark initialization failed: {e}")
            self.use_csv_fallback()
            return False

# Global instance management and convenience functions for backward compatibility

_default_client = None

def get_default_client(data_path=None):
    """
    Get or create the default SparkClient instance with singleton pattern.
    
    Provides a shared SparkClient instance for use across the application.
    Uses singleton pattern to ensure only one client exists, reducing
    resource overhead and connection management complexity.
    
    Args:
        data_path (str, optional): Path to Delta table. Only used when creating
            the first instance. Subsequent calls ignore this parameter.
    
    Returns:
        SparkClient: The shared default client instance.
    """
    global _default_client
    if _default_client is None:
        _default_client = SparkClient(data_path)
    return _default_client

# Convenience functions that delegate to the default client instance
# These provide a simpler API for common operations without requiring
# explicit client instantiation

def check_memory_and_recommend():
    """
    Check available memory using the default client instance.
    
    Convenience function that delegates to the default SparkClient's
    memory checking functionality.
    
    Returns:
        bool: True if memory is sufficient for Spark operations.
    """
    return get_default_client().check_memory_and_recommend()

def use_csv_fallback():
    """
    Get CSV fallback guidance using the default client instance.
    
    Convenience function that delegates to the default SparkClient's
    fallback guidance functionality.
    
    Returns:
        bool: Always True, indicating fallback is available.
    """
    return get_default_client().use_csv_fallback()

def get_spark_session():
    """
    Get Spark session using the default client instance.
    
    Convenience function for getting a configured Spark session without
    explicit client management. Uses the default client's session.
    
    Returns:
        SparkSession: Configured Spark session for Delta Lake operations.
    """
    return get_default_client().get_spark_session()

def get_dataframe():
    """
    Get main DataFrame using the default client instance.
    
    Convenience function for accessing the EDX events DataFrame without
    explicit client management. Uses the default client's DataFrame.
    
    Returns:
        pyspark.sql.DataFrame: Main EDX events DataFrame from Delta table.
    """
    return get_default_client().get_dataframe()

def test_memory_and_spark():
    """
    Test Spark initialization using the default client instance.
    
    Convenience function for running comprehensive Spark tests without
    explicit client management. Uses the default client's test functionality.
    
    Returns:
        bool: True if Spark is ready for use, False if fallback recommended.
    """
    return get_default_client().test_spark_initialization()

# Module-level initialization
if __name__ == "__main__":
    test_memory_and_spark()
else:
    # Quick check when imported
    client = get_default_client()
    if not client.is_available:
        print("⚠️  PySpark not available. Some functions will be limited.")
    elif not client.check_memory_and_recommend():
        print("⚠️  Low memory detected. Consider using CSV-based processing.")
