"""
PostgreSQL Database Client

Simple PostgreSQL client for EDX research database connections.
Handles connection management and query execution with environment-based configuration.

Usage:
    client = psql_client()
    results = client.execute("SELECT * FROM table WHERE id = %s", (123,))
"""

from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import os
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv
from utils import string_helpers as util
import urllib.parse

load_dotenv()

# read credentials from env
DB_USER = urllib.parse.quote_plus(os.getenv("PSQL_DB_USER"))
DB_PW = os.getenv("PSQL_DB_PW")
DB_HOST = urllib.parse.quote_plus(os.getenv("PSQL_DB_HOST"))
DB_NAME = urllib.parse.quote_plus(os.getenv("PSQL_DB_NAME"))

# compose connection string

_client = None
_cursor = None

class psql_client:
    """PostgreSQL client with connection pooling and environment-based configuration."""
    
    def __init__(self, useConnectionString= True, encodePassword = True):
        """Initialize client with connection options."""
        self.useConnectionString = useConnectionString        
        self.encodePassword = encodePassword 

    def execute(self, query, params=None, verbose=False):
        """Execute a query and return all results."""
        cursor = self.psql_client(verbose)
        cursor.execute(query, params)
        return cursor.fetchall()
    
    def cursor(self):
        """Get a database cursor."""
        return self.psql_client()
    
    def psql_client(self, verbose=False):
        """Get or create a PostgreSQL connection and cursor."""
            
        global _client
        global _cursor
        
        # Validate required environment variables
        if util.is_empty(DB_NAME):
            raise Exception('PSQL_DB_NAME not set in .env file')
        if util.is_empty( DB_USER):
            raise Exception('PSQL_DB_USER not set in .env file')
        if util.is_empty( DB_HOST):
            raise Exception('PSQL_DB_HOST not set in .env file')
        if util.is_empty( DB_PW):
            raise Exception('PSQL_DB_PW not set in .env file')
    
        # Create connection if not exists
        if _client is None or _cursor is None:
            if(self.useConnectionString):
                # Connection string approach
                pw = DB_PW
                if(self.encodePassword):
                    pw = urllib.parse.quote_plus(pw)

                connection_string = f"postgresql://{DB_USER}:{pw}@{DB_HOST}/{DB_NAME}"
    
                print('intializing PostGreSQL client using connection string: %s' % connection_string)
                _client = psycopg2.connect(connection_string)
                print('intialized PostGreSQL client on host: %s' % DB_HOST)
                _cursor = _client.cursor(cursor_factory=RealDictCursor)

            else:
                # Parameter-based connection
                host = DB_HOST
                if(host.startswith('postgresql://')==False):
                    host = 'postgresql://%s' % host
        
                print('intializing PostGreSQL client using parameterized connection on host: %s' % host)
                
                _client = psycopg2.connect(dbname = DB_NAME,
                                         user = DB_USER,
                                         password = DB_PW,
                                         host = DB_HOST, 
                                         #sslmode = 'require'       
                    )
                _cursor = _client.cursor(cursor_factory=RealDictCursor)
        
        return _cursor
