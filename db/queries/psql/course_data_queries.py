"""
Course Data Queries

PostgreSQL queries for retrieving course structure and metadata from the EDX database.
Provides functions to access course organization, content hierarchy, and structural information.

Functions:
    get_all_course_structure(course_id): Get complete course structure for a specific course
"""

from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from typing import List
from psycopg2.extras import RealDictRow
from db.base import psql_client


def get_all_course_structure(course_id: str) -> List[RealDictRow]:
    """
    Retrieve complete course structure for a specific course.
    
    Gets all structural elements (modules, units, components) and their metadata
    for the specified course from the edx.course_structure table.
    
    Args:
        course_id (str): The course identifier (e.g., 'course-v1:GTx+CS1301xI+1T2023')
    
    Returns:
        List[RealDictRow]: List of course structure records with all columns
    """
    cur = psql_client(useConnectionString = False).psql_client()
    
    cur.execute(
        "SELECT * \
        FROM edx.course_structure \
        WHERE course_id = %s;",
        (course_id,),
    )
    return cur.fetchall()
