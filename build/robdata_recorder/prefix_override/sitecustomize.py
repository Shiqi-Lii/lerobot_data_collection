import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/f/data_collection/robdata_recorder_3.0/install/robdata_recorder'
