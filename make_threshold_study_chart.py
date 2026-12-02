#!/usr/bin/env python3

import json
import os

math_scores = []
math_labels = []
code_scores = []
code_labels = []
science_scores = []
science_labels = []
general_scores = []
general_labels = []

for filename in os.listdir():
    if "deltabench" in filename and "samples_with_contribution.jsonl" in filename:
