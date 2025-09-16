"""
String and Utility Helper Functions

This module provides utility functions for string manipulation and enhanced logging
commonly used throughout the EDX research project. These functions support data
processing, debugging, and general utility operations.

Functions:
    printf(*args, **kwargs): Print with timestamp prefix for better logging
    is_empty(s): Check if a string is None, empty, or contains only whitespace

Usage:
    from utils import string_helpers
    
    # Timestamped logging
    string_helpers.printf("Processing started")
    
    # String validation
    if not string_helpers.is_empty(user_input):
        process_input(user_input)

Author: GTEDM Research Lab
Date: 2025
"""

import datetime
from datetime import datetime, timedelta
from typing import Any, Optional

'''
    Print with timestamp prefix for enhanced logging and debugging.
'''
def printf(*arg, **kwarg, ):
    timestamp = datetime.now().strftime("%H:%M:%S")
    print("[%s]" % timestamp, *args, **kwargs)

'''
    Check if a string is None, empty, or contains only whitespace characters.
'''
def is_empty(s):
    return s is None or s =='' or len(s.strip())==0