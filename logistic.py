import csv
import math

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
        target = 1.0 if stress_level == 'High' else 0.0
        
        features.append([screen_time, sleep, assessments, hard_classes, homework, form])
        targets.append(target)

n_samples = len(features)
n_features = 6

weights = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
bias = 0.0

learning_rate = 0.0005
epochs = 10000000     

for epoch in range(epochs):
    if (epoch % 1000) == 0:
        print(f"{round((epoch/epochs)*100, 2)}%")
    weight_gradients = [0.0] * n_features
    bias_gradient = 0.0
    
    for i in range(n_samples):
        z = bias
        for j in range(n_features):
            z += weights[j] * features[i][j]

        P = 1.0 / (1.0 + math.exp(-z))
            
        error = P - targets[i]
        
        for j in range(n_features):
            weight_gradients[j] += (1 / n_samples) * error * features[i][j]
        bias_gradient += (1 / n_samples) * error
        
    for j in range(n_features):
        weights[j] -= learning_rate * weight_gradients[j]
    bias -= learning_rate * bias_gradient

total_log_loss = 0.0

for i in range(n_samples):
    z = bias
    for j in range(n_features):
        z += weights[j] * features[i][j]
        
    P = 1.0 / (1.0 + math.exp(-z))
    
    P = max(0.000001, min(0.999999, P))
    
    total_log_loss += -(targets[i] * math.log(P) + (1 - targets[i]) * math.log(1 - P))

average_log_loss = total_log_loss / n_samples
# --------------------------------

print(f"Final Bias: {bias}")
print(f"Average Log Loss: {average_log_loss:.4f}")
print(f"[{weights[0]}, {weights[1]}, {weights[2]}, {weights[3]}, {weights[4]}, {weights[5]}]")