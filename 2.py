import pandas as pd
import math
# Read dataset using read_csv
data = pd.read_csv("play_tennis.csv")
def entropy(column):
    values = column.value_counts()#count how many times each unique word appears
    ent = 0
    for count in values:
        p = count / len(column)
        ent -= p * math.log2(p)
    return ent
# Function to calculate information gain
def info_gain(data, attribute, target):
    total_entropy = entropy(data[target])
    values = data[attribute].unique()#This finds all possible values of the attribute.
    weighted_entropy = 0
    for value in values:
        subset = data[data[attribute] == value]#Eg:It extracts only rows where Outlook = Sunny.
        weighted_entropy += (len(subset) / len(data)) * entropy(subset[target])#Sunny + Overcast + Rainy
    return total_entropy - weighted_entropy
# ID3 Algorithm
def id3(data, attributes, target):
    # If all target values are same
    if len(data[target].unique()) == 1:
        return data[target].iloc[0]
    # If no attributes left
    if len(attributes) == 0:
        return data[target].mode()[0]
    # Choose best attribute
    gains = {attr: info_gain(data, attr, target) for attr in attributes}
    best_attr = max(gains, key=gains.get)
    tree = {best_attr: {}}
    for value in data[best_attr].unique():#Split Dataset Based on Attribute Values
        subset = data[data[best_attr] == value]#Create Subset (Partitioning)
        remaining_attrs = [attr for attr in attributes if attr != best_attr]#Remove Used Attribute
      #  print('tree',tree)
        tree[best_attr][value] = id3(subset, remaining_attrs, target)#Recursive Learning
    
    return tree
# Build decision tree
attributes = ['Outlook', 'Temperature', 'Humidity', 'Wind']
target = 'Play'
print(data)
decision_tree = id3(data, attributes, target)
print("Decision Tree:")
print(decision_tree)

# Classify a new sample
def classify(tree, sample):
    if isinstance(tree, str):#isinstance() is a built-in Python function
        return tree
    attribute = list(tree.keys())[0]
    value = sample[attribute]
    return classify(tree[attribute][value], sample)
# New sample
new_sample = {
    'Outlook': 'Sunny',
    'Temperature': 'Cool',
    'Humidity': 'Normal',
    'Wind': 'Strong'
}
result = classify(decision_tree, new_sample)
print("\nNew Sample:", new_sample)
print("Prediction:", result)
