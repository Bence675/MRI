#!/usr/bin/env python3
import pickle
import sys
from pprint import pprint

with open(sys.argv[1], "rb") as f:
    pprint(pickle.load(f))
