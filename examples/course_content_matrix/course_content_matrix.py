from pathlib import Path
import sys


# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
from models import Course
from db.base import psql_client
import re

def get_course_content_matrix(sort_by_structure=True):
    # Database connection parameters - replace with your actual credentials

    course_groups = {
        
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
                    ],'2026_online': ['course-v1:GTx+CS1301xI+1T2026',
                                    'course-v1:GTx+CS1301xII+1T2026',
                                    'course-v1:GTx+CS1301xIII+1T2026',
                                    'course-v1:GTx+CS1301xIV+1T2026'
                    ], 'spring_2022_oncampus': ['course-v1:GTx+CS1301+1T2022a'],
                    'spring_2023_oncampus': ['course-v1:GTx+CS1301+1T2023a'],
                    'spring_2024_oncampus': ['course-v1:GTx+CS1301+1T2024a'],
                    'summer_2021_oncampus': ['course-v1:GTx+CS1301+2T2021'],
                    'fall_2021_oncampus': ['course-v1:GTx+CS1301+2T2021a'],

                                    
                    }

 

    # Method 1: Using psycopg2 directly
    p_client = psql_client(useConnectionString=False)
    
    # First, get all distinct content_ids to create the dynamic query

    query = """
    SELECT course_id, metadata->>'display_name' as display_name, COUNT(*) as item_count
    FROM edx.course_structure
    where course_id like 'course-v1:GTx+CS1301%'
		and category = 'video'
    GROUP BY course_id, metadata->>'display_name'
    ORDER BY course_id, metadata->>'display_name'
	    
    """

    raw_df = pd.DataFrame.from_dict(p_client.execute(query))
    
    #raw_df = raw_df.drop(columns=['id'])
    # Check if we got data
    if raw_df.empty:
        print("No data found in the database.")
        return None
        
    print(f"Raw data shape: {raw_df.shape}")
    print("Sample of raw data:")
    print(raw_df.head())
    
    #Create the pivot table with course_id as rows and display_name as columns
    pivot_df = raw_df.pivot(index='display_name',
                            columns='course_id', 
                            values='item_count')
    
    # Fill NaN values with 0 (where a course doesn't have a particular display_name)
    pivot_df = pivot_df.fillna(0).astype(int)
    
    t_numbers = [];

    if sort_by_structure:
        # Function to extract numeric structure from a string
        # Used primarily to determine what section of a course a piece 
        # of course content is attached to, e.g. Problem Set 1.2.3, Lecture 4.2: Strings, etc.
        def extract_sort_key(display_name):
            # Find arbitrary length pattern like (1.2.3.4 or 5.5) at the end of the string
            match = re.search(r'\((\d+(?:\.\d+)*)\)$', display_name)
            if match:
                # Convert each number to int for proper numeric sorting
                # Pad with zeros for consistent lexicographic sorting
                numbers = [int(n) for n in match.group(1).split('.')]
                # Return tuple for hierarchical sorting (good for version numbers)
                t_numbers.append(tuple(numbers))
                return tuple(numbers)
            # No structure found, sort to the top
            return (0,)
        
        # Function to extract text part before the structure
        def extract_text(display_name):
            # Remove pattern like (1.2.3.4) from the end of the string
            text = re.sub(r'\s*\\d+(?:\.\d+)*\$', '', display_name)
            return text.lower()  # Lowercase for case-insensitive sorting
        
        # Create a temporary DataFrame with sorting columns
        temp_df = pd.DataFrame(index=pivot_df.index)
        temp_df['sort_key'] = temp_df.index.map(extract_sort_key)
        #temp_df['text'] = temp_df.index.map(extract_text)
        
        # Sort by numeric structure
        new_index = temp_df.sort_values(['sort_key']).index
        
        # Reindex the result DataFrame with the new sort order
        pivot_df = pivot_df.reindex(new_index)
        
    t_numbers.sort();
    print(t_numbers);

    if course_groups:
    # Create a new DataFrame with the display_name index
        grouped_df = pd.DataFrame(index=pivot_df.index)
        
        # Process each course group
        for group_name, course_list in course_groups.items():
            # Filter for courses that actually exist in our data
            existing_courses = [c for c in course_list if c in pivot_df.columns]
            
            if existing_courses:
                # Sum the values across all courses in this group
                grouped_df[group_name] = pivot_df[existing_courses].sum(axis=1)
            else:
                print(f"Warning: None of the courses in group '{group_name}' were found in the data")
        
        # Add any ungrouped courses
        if course_groups.get('include_ungrouped', True):
            # Find courses that aren't in any group
            all_grouped_courses = []
            for courses in course_groups.values():
                if isinstance(courses, list):  # Skip special keys like 'include_ungrouped'
                    all_grouped_courses.extend(courses)
            
            ungrouped_courses = [c for c in pivot_df.columns if c not in all_grouped_courses]
            
            # Add each ungrouped course as its own column
            for course in ungrouped_courses:
                grouped_df[course] = pivot_df[course]
        
        # Use the grouped DataFrame for the result
        result_df = grouped_df.reset_index()
    else:
        # No grouping, just use the original pivot table
        result_df = pivot_df.reset_index()        
    
    return result_df

    
if __name__ == "__main__":
    df = get_course_content_matrix()
    
    if df is not None:
        print("Course-Content Matrix:")
        print(df.head())

        script_path = Path(__file__).parent
        csv_path = script_path / 'course_content_matrix.csv'
        df.to_csv(csv_path, index=False)
        print(f"Course-content matrix saved to {csv_path}")
        # Optional: Save to CSV        
