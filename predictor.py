import csv
import math
import numpy as np

# Logistic Model
weights = [0.02538671063081907, -0.33419657429668254, 1.1500944355052845, 0.43927009888289376, 0.22734744661118725, 0.47825484439785815]
bias = -4.5533

THRESHOLD = 0.5

features = []
targets = []

with open('data.csv', 'r') as file:
    reader = csv.reader(file)
    header = next(reader)
    for row in reader:
        screen_time = float(row[1])
        sleep = float(row[2])
        assessments = float(row[3])
        hard_classes = float(row[4])
        homework = float(row[5])
        form = float(row[6])

        stress_level = row[7]
        target = 1 if stress_level == 'High' else 0
        
        features.append([screen_time, sleep, assessments, hard_classes, homework, form])
        targets.append(target)

n_samples = len(features)
n_features = 6

predictions = []

print("Student | Actual Stress Level | Predicted Probability | Predicted Stress\n")

for i in range(n_samples):
    z = bias
    for j in range(n_features):
        z += weights[j] * features[i][j]
        
    P = 1.0 / (1.0 + math.exp(-z))

    prediction_binary = 1 if P >= THRESHOLD else 0
    predictions.append(prediction_binary)
    
    print(f"{i+1} | {targets[i]} | {P:.4f} | {prediction_binary}")

# -----------------------------------------------
TP = TN = FP = FN = 0

targets = np.array(targets)
predictions = np.array(predictions)

TP = np.sum((targets == 1) & (predictions == 1))
TN = np.sum((targets == 0) & (predictions == 0))
FP = np.sum((targets == 0) & (predictions == 1))
FN = np.sum((targets == 1) & (predictions == 0))

total = len(targets)

FPR = FP / (FP + TN)
TPR = TP / (TP + FN)

print(f"\nThreshold: {THRESHOLD}")
print(f"TP: {TP}")
print(f"TN: {TN}")
print(f"FP: {FP}")
print(f"FN: {FN}")
print(f"FPR: {FPR:.4f}")
print(f"TPR: {TPR:.4f}")