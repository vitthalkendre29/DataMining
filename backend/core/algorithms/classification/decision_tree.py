import math
from collections import Counter

class DecisionTree:
    def __init__(self, criterion='entropy'):
        self.criterion = criterion
        self.tree = None
    
    def entropy(self, labels):
        counter = Counter(labels)
        entropy_val = 0
        total = len(labels)
        
        for count in counter.values():
            probability = count / total
            if probability > 0:
                entropy_val -= probability * math.log2(probability)
        
        return entropy_val
    
    def gini_index(self, labels):
        counter = Counter(labels)
        gini = 1
        total = len(labels)
        
        for count in counter.values():
            probability = count / total
            gini -= probability ** 2
        
        return gini
    
    def information_gain(self, parent_labels, left_labels, right_labels):
        total_samples = len(parent_labels)
        left_weight = len(left_labels) / total_samples
        right_weight = len(right_labels) / total_samples
        
        if self.criterion == 'entropy':
            parent_impurity = self.entropy(parent_labels)
            weighted_child_impurity = (left_weight * self.entropy(left_labels) + 
                                     right_weight * self.entropy(right_labels))
        else:  # gini
            parent_impurity = self.gini_index(parent_labels)
            weighted_child_impurity = (left_weight * self.gini_index(left_labels) + 
                                     right_weight * self.gini_index(right_labels))
        
        return parent_impurity - weighted_child_impurity
    
    def find_best_split(self, X, y):
        best_gain = -1
        best_feature = None
        best_threshold = None
        
        n_features = len(X[0])
        
        for feature in range(n_features):
            feature_values = [row[feature] for row in X]
            unique_values = sorted(set(feature_values))
            
            for i in range(len(unique_values) - 1):
                threshold = (unique_values[i] + unique_values[i + 1]) / 2
                
                left_indices = [j for j, row in enumerate(X) if row[feature] <= threshold]
                right_indices = [j for j, row in enumerate(X) if row[feature] > threshold]
                
                if len(left_indices) == 0 or len(right_indices) == 0:
                    continue
                
                left_labels = [y[j] for j in left_indices]
                right_labels = [y[j] for j in right_indices]
                
                gain = self.information_gain(y, left_labels, right_labels)
                
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold
        
        return best_feature, best_threshold, best_gain