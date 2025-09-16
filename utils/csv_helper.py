# -*- coding: utf-8 -*-
"""
CSV Helper Utilities

Simple utilities for reading and writing CSV files in the EDX research project.
Provides functions for writing dictionary data to CSV with automatic directory 
creation and loading CSV data back into dictionaries.

Functions:
    writeCsvFile(filename, data, columns): Write list of dictionaries to CSV
    loadCsv(filename): Load CSV file into list of dictionaries

Created on Sat Mar  9 09:22:34 2024
@author: TTrask
"""
from itertools import chain
import operator
import numpy as np
import json
import time
import pandas as pd
from bson.regex import Regex
from bson import ObjectId
import logging
import json
import datetime
from datetime import datetime, timedelta
from collections import Counter
import multiprocessing
from joblib import Parallel, delayed
from tqdm import tqdm
from multiprocessing import cpu_count, Pool
from urllib.parse import urlparse
from urllib.parse import parse_qs
from functools import partial
from itertools import groupby
import urllib.parse
import numpy as np
import networkx as nx

import multiprocessing
from string_helpers import printf, is_empty
import csv
from pathlib import Path



def writeCsvFile(filename, data, columns):
    """
    Write a list of dictionaries to a CSV file with specified columns.
    
    Creates directories as needed and filters data to only include specified columns.
    Uses timestamped logging to track progress.
    
    Args:
        filename (str): Output CSV file path
        data (list): List of dictionaries to write
        columns (list): Column names to include in the CSV
    """
    # Create directory structure if needed
    if('/' in filename):
        path = '/'.join(filename.split('/')[0:-1])        
        Path(path).mkdir(parents=True, exist_ok=True)    
    
    # Normalize path separators for Windows
    filename = filename.replace('/.', '/')
    filename = filename.replace('/', '\\')
    
    printf("writing %d records to file %s" % (len(data), filename))

    with open(filename, 'w', encoding='utf8', newline='') as output_file:
        w = csv.DictWriter(output_file, columns)
        w.writeheader()
        
        for row in data:            
            # Remove columns not in the specified list
            [row.pop(c) for c in row.copy().keys() if c not in columns]            
            w.writerow(row)
        
def loadCsv(filename):
    """
    Load a CSV file into a list of dictionaries.
    
    Each row becomes a dictionary with column names as keys.
    
    Args:
        filename (str): Path to the CSV file to load
        
    Returns:
        list: List of dictionaries, one per CSV row
    """
    filename = filename.replace('/.', '/')
    with open(filename, 'r') as file:
        csv_reader = csv.DictReader(file)
        data = [row for row in csv_reader]
    return data