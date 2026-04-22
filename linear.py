import csv

NORMALIZE = False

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

        stress_level = row[7].strip()
        target = 1.0 if stress_level == 'High' else 0.0
        
        features.append([screen_time, sleep, assessments, hard_classes, homework, form])
        targets.append(target)

n_samples = len(features)
n_features = 6


if NORMALIZE:
    for j in range(n_features):
        column_values = [features[i][j] for i in range(n_samples)]
        
        col_min = min(column_values)
        col_max = max(column_values)
        
        for i in range(n_samples):
            features[i][j] = (features[i][j] - col_min) / (col_max - col_min)


weights = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
bias = 0.0

learning_rate = 0.001
epochs = 2000000

for epoch in range(epochs):
    weight_gradients = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    bias_gradient = 0.0
    
    for i in range(n_samples):
        y_pred = bias
        for j in range(n_features):
            y_pred += weights[j] * features[i][j]
            
        error = y_pred - targets[i]
        
        for j in range(n_features):
            weight_gradients[j] += (2 / n_samples) * error * features[i][j]
        bias_gradient += (2 / n_samples) * error
        
    for j in range(n_features):
        weights[j] -= learning_rate * weight_gradients[j]
    bias -= learning_rate * bias_gradient

print(f"Normalized: {NORMALIZE}")
print(f"Learning Rate: {learning_rate}")
print(f"Epochs: {epochs}")
print("Screen time, Sleep, Assessments, Hard classes, Homework, Form")
print(f"[{weights[0]}, {weights[1]}, {weights[2]}, {weights[3]}, {weights[4]}, {weights[5]}]")
print(f"Bias: {bias}")