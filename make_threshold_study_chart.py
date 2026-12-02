#!/usr/bin/env python3

import json
import os
import numpy as np
import matplotlib.pyplot as plt

def plot_stacked_bar_chart(scores, labels, categories,subject):
    scores_array = np.array(scores)
    labels_array = np.array(labels)

    counts_0, counts_1 = [], []

    for cat in categories:
        mask = np.isclose(scores_array, cat)
        counts_0.append(np.sum(mask & (labels_array == 0)))
        counts_1.append(np.sum(mask & (labels_array == 1)))

    x = np.arange(len(categories))

    plt.figure(figsize=(10,10))
    plt.bar(x, counts_0, label="Incorrect", color='red')
    plt.bar(x, counts_1, bottom=counts_0, label = "Correct", color = "green")
    plt.xlabel("Threshold")
    plt.ylabel("Number of steps")
    plt.xticks(x, [str(c) for c in categories])
    plt.savefig(f"contribution_threshold_study_deltabench_{subject}.png")
    plt.close()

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
        _, subject, label, _, _, _ = filename.split("_")
        with open(filename) as f:
            contents = f.readlines()
            for raw_sample in contents:
                sample = json.loads(raw_sample)
                score = sample["contribution"]
                num_label = 1 if label == "correct" else 0
                if subject == "math":
                    math_labels.append(num_label)
                    math_scores.append(score)
                elif subject == "code":
                    code_labels.append(num_label)
                    code_scores.append(score)
                elif subject == "general":
                    general_labels.append(num_label)
                    general_scores.append(score)
                else:
                    science_labels.append(num_label)
                    science_scores.append(score)

math_scores = [round(s, 1) for s in math_scores]
code_scores = [round(s, 1) for s in code_scores]
science_scores = [round(s, 1) for s in science_scores]
gen_scores = [round(s, 1) for s in general_scores]
categories = [0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8, 0.9, 1.0]

plot_stacked_bar_chart(math_scores, math_labels, categories, "math")
plot_stacked_bar_chart(code_scores, code_labels, categories, "code")
plot_stacked_bar_chart(gen_scores, general_labels, categories, "general")
plot_stacked_bar_chart(science_scores, science_labels, categories, "science")