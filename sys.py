import sys
import os


##Feel free to change these values to whatever you're using locally.
os.environ['HADOOP_HOME'] = "D:/Projects/GaTech/EDM/edx-research-base-2/hadoop"
sys.path.append("D:/Projects/GaTech/EDM/edx-research-base-2/hadoop/bin")

# Data path configuration for EDX analysis
# Default path to the Delta table containing EDX event data
DEFAULT_DATA_PATH = r"d:\Projects\GaTech\EDM\GNN\data\edx\silver\events_v2"

# You can override this by setting the EDX_DATA_PATH environment variable
EDX_DATA_PATH = os.environ.get('EDX_DATA_PATH', DEFAULT_DATA_PATH)
