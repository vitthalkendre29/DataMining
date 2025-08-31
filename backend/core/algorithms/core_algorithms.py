# Core Data Mining Algorithms - Pure Python Implementation
# File: backend/core/algorithms/core_algorithms.py

import math
import random
from collections import Counter, defaultdict

class DataPreprocessor:
    """Pure Python implementation of data preprocessing techniques"""
    
    @staticmethod
    def statistical_description(data):
        """Calculate measures of central tendency and dispersion"""
        if not data or len(data) == 0:
            return {}
        
        # Remove non-numeric values
        numeric_data = [x for x in data if isinstance(x, (int, float)) and not math.isnan(x)]
        
        if not numeric_data:
            return {}
        
        # Central tendency
        mean = sum(numeric_data) / len(numeric_data)
        
        sorted_data = sorted(numeric_data)
        n = len(sorted_data)
        if n % 2 == 0:
            median = (sorted_data[n//2 - 1] + sorted_data[n//2]) / 2
        else:
            median = sorted_data[n//2]
        
        # Mode calculation
        frequency = {}
        for value in numeric_data:
            frequency[value] = frequency.get(value, 0) + 1
        max_freq = max(frequency.values())
        modes = [k for k, v in frequency.items() if v == max_freq]
        mode = modes[0] if len(modes) == 1 else modes
        
        # Dispersion
        variance = sum((x - mean) ** 2 for x in numeric_data) / len(numeric_data)
        std_dev = math.sqrt(variance)
        data_range = max(numeric_data) - min(numeric_data)
        
        # Quartiles
        q1_pos = n * 0.25
        q3_pos = n * 0.75
        q1 = sorted_data[int(q1_pos)]
        q3 = sorted_data[int(q3_pos)]
        iqr = q3 - q1
        
        return {
            'mean': mean,
            'median': median,
            'mode': mode,
            'variance': variance,
            'std_deviation': std_dev,
            'range': data_range,
            'q1': q1,
            'q3': q3,
            'iqr': iqr,
            'min': min(numeric_data),
            'max': max(numeric_data),
            'count': len(numeric_data)
        }
    
    @staticmethod
    def chi_square_test(observed, expected):
        """Calculate Chi-square test statistic"""
        if len(observed) != len(expected):
            raise ValueError("Observed and expected arrays must have same length")
        
        chi_square = 0
        for i in range(len(observed)):
            if expected[i] == 0:
                continue
            chi_square += ((observed[i] - expected[i]) ** 2) / expected[i]
        
        # Degrees of freedom
        df = len(observed) - 1
        
        return {
            'chi_square': chi_square,
            'degrees_of_freedom': df
        }
    
    @staticmethod
    def correlation_coefficient(x_data, y_data):
        """Calculate Pearson correlation coefficient and covariance"""
        if len(x_data) != len(y_data):
            raise ValueError("X and Y data must have same length")
        
        n = len(x_data)
        mean_x = sum(x_data) / n
        mean_y = sum(y_data) / n
        
        # Covariance
        covariance = sum((x_data[i] - mean_x) * (y_data[i] - mean_y) for i in range(n)) / n
        
        # Standard deviations
        std_x = math.sqrt(sum((x - mean_x) ** 2 for x in x_data) / n)
        std_y = math.sqrt(sum((y - mean_y) ** 2 for y in y_data) / n)
        
        # Correlation coefficient
        if std_x == 0 or std_y == 0:
            correlation = 0
        else:
            correlation = covariance / (std_x * std_y)
        
        return {
            'correlation_coefficient': correlation,
            'covariance': covariance
        }
    
    @staticmethod
    def normalize_min_max(data, new_min=0, new_max=1):
        """Min-Max normalization"""
        if not data:
            return []
        
        old_min = min(data)
        old_max = max(data)
        
        if old_max == old_min:
            return [new_min] * len(data)
        
        normalized = []
        for value in data:
            normalized_val = ((value - old_min) / (old_max - old_min)) * (new_max - new_min) + new_min
            normalized.append(normalized_val)
        
        return normalized
    
    @staticmethod
    def normalize_z_score(data):
        """Z-score normalization"""
        if not data:
            return []
        
        mean = sum(data) / len(data)
        variance = sum((x - mean) ** 2 for x in data) / len(data)
        std_dev = math.sqrt(variance)
        
        if std_dev == 0:
            return [0] * len(data)
        
        return [(x - mean) / std_dev for x in data]
    
    @staticmethod
    def normalize_decimal_scaling(data):
        """Decimal scaling normalization"""
        if not data:
            return []
        
        max_abs = max(abs(x) for x in data)
        if max_abs == 0:
            return data
        
        j = 0
        temp_max = max_abs
        while temp_max >= 1:
            temp_max /= 10
            j += 1
        
        scaling_factor = 10 ** j
        return [x / scaling_factor for x in data]
    
    @staticmethod
    def discretize_equal_width(data, num_bins=5):
        """Equal-width binning"""
        if not data or num_bins <= 0:
            return []
        
        min_val = min(data)
        max_val = max(data)
        bin_width = (max_val - min_val) / num_bins
        
        bins = []
        for i in range(num_bins):
            bin_start = min_val + i * bin_width
            bin_end = min_val + (i + 1) * bin_width
            bins.append(f"[{bin_start:.2f}, {bin_end:.2f})")
        
        discretized = []
        for value in data:
            bin_index = min(int((value - min_val) / bin_width), num_bins - 1)
            discretized.append(bins[bin_index])
        
        return discretized
    
    @staticmethod
    def clean_data(data, method='mean'):
        """Data cleaning - handle missing values"""
        if not data:
            return []
        
        # Separate numeric and non-numeric values
        numeric_values = [x for x in data if isinstance(x, (int, float)) and not math.isnan(x)]
        
        if method == 'mean' and numeric_values:
            fill_value = sum(numeric_values) / len(numeric_values)
        elif method == 'median' and numeric_values:
            sorted_nums = sorted(numeric_values)
            n = len(sorted_nums)
            fill_value = sorted_nums[n//2] if n % 2 == 1 else (sorted_nums[n//2-1] + sorted_nums[n//2]) / 2
        elif method == 'mode' and numeric_values:
            frequency = Counter(numeric_values)
            fill_value = frequency.most_common(1)[0][0]
        else:
            fill_value = 0
        
        cleaned_data = []
        for value in data:
            if isinstance(value, (int, float)) and not math.isnan(value):
                cleaned_data.append(value)
            else:
                cleaned_data.append(fill_value)
        
        return cleaned_data


class DecisionTreeClassifier:
    """Pure Python Decision Tree implementation"""
    
    def __init__(self, criterion='entropy', max_depth=None, min_samples_split=2):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None
    
    def _entropy(self, labels):
        """Calculate entropy"""
        if not labels:
            return 0
        
        label_counts = Counter(labels)
        entropy = 0
        total = len(labels)
        
        for count in label_counts.values():
            probability = count / total
            if probability > 0:
                entropy -= probability * math.log2(probability)
        
        return entropy
    
    def _gini_index(self, labels):
        """Calculate Gini index"""
        if not labels:
            return 0
        
        label_counts = Counter(labels)
        gini = 1
        total = len(labels)
        
        for count in label_counts.values():
            probability = count / total
            gini -= probability ** 2
        
        return gini
    
    def _gain_ratio(self, parent_labels, left_labels, right_labels):
        """Calculate gain ratio"""
        total = len(parent_labels)
        left_weight = len(left_labels) / total
        right_weight = len(right_labels) / total
        
        parent_entropy = self._entropy(parent_labels)
        weighted_entropy = left_weight * self._entropy(left_labels) + right_weight * self._entropy(right_labels)
        
        information_gain = parent_entropy - weighted_entropy
        
        # Split information
        split_info = 0
        if left_weight > 0:
            split_info -= left_weight * math.log2(left_weight)
        if right_weight > 0:
            split_info -= right_weight * math.log2(right_weight)
        
        return information_gain / split_info if split_info != 0 else 0
    
    def _information_gain(self, parent_labels, left_labels, right_labels):
        """Calculate information gain"""
        total = len(parent_labels)
        left_weight = len(left_labels) / total
        right_weight = len(right_labels) / total
        
        if self.criterion == 'entropy':
            parent_impurity = self._entropy(parent_labels)
            child_impurity = left_weight * self._entropy(left_labels) + right_weight * self._entropy(right_labels)
        elif self.criterion == 'gini':
            parent_impurity = self._gini_index(parent_labels)
            child_impurity = left_weight * self._gini_index(left_labels) + right_weight * self._gini_index(right_labels)
        else:  # gain_ratio
            return self._gain_ratio(parent_labels, left_labels, right_labels)
        
        return parent_impurity - child_impurity
    
    def _find_best_split(self, X, y):
        """Find the best feature and threshold to split on"""
        best_gain = -1
        best_feature = None
        best_threshold = None
        
        n_features = len(X[0]) if X else 0
        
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
                
                gain = self._information_gain(y, left_labels, right_labels)
                
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold
        
        return best_feature, best_threshold, best_gain
    
    def _build_tree(self, X, y, depth=0):
        """Build decision tree recursively"""
        if not X or not y:
            return None
        
        # Check stopping criteria
        if (self.max_depth is not None and depth >= self.max_depth) or \
           len(set(y)) == 1 or \
           len(X) < self.min_samples_split:
            # Return leaf node with most common class
            return Counter(y).most_common(1)[0][0]
        
        best_feature, best_threshold, best_gain = self._find_best_split(X, y)
        
        if best_feature is None or best_gain <= 0:
            return Counter(y).most_common(1)[0][0]
        
        # Split the data
        left_X, left_y, right_X, right_y = [], [], [], []
        
        for i, row in enumerate(X):
            if row[best_feature] <= best_threshold:
                left_X.append(row)
                left_y.append(y[i])
            else:
                right_X.append(row)
                right_y.append(y[i])
        
        # Create node
        node = {
            'feature': best_feature,
            'threshold': best_threshold,
            'left': self._build_tree(left_X, left_y, depth + 1),
            'right': self._build_tree(right_X, right_y, depth + 1)
        }
        
        return node
    
    def fit(self, X, y):
        """Train the decision tree"""
        self.tree = self._build_tree(X, y)
    
    def _predict_sample(self, sample, node):
        """Predict a single sample"""
        if not isinstance(node, dict):
            return node
        
        if sample[node['feature']] <= node['threshold']:
            return self._predict_sample(sample, node['left'])
        else:
            return self._predict_sample(sample, node['right'])
    
    def predict(self, X):
        """Predict multiple samples"""
        if self.tree is None:
            raise ValueError("Model not trained yet")
        
        return [self._predict_sample(sample, self.tree) for sample in X]


class KNNClassifier:
    """Pure Python k-NN implementation"""
    
    def __init__(self, k=3, distance_metric='euclidean'):
        self.k = k
        self.distance_metric = distance_metric
        self.X_train = None
        self.y_train = None
    
    def _euclidean_distance(self, point1, point2):
        """Calculate Euclidean distance"""
        distance = 0
        for i in range(len(point1)):
            distance += (point1[i] - point2[i]) ** 2
        return math.sqrt(distance)
    
    def _manhattan_distance(self, point1, point2):
        """Calculate Manhattan distance"""
        distance = 0
        for i in range(len(point1)):
            distance += abs(point1[i] - point2[i])
        return distance
    
    def _calculate_distance(self, point1, point2):
        """Calculate distance based on selected metric"""
        if self.distance_metric == 'euclidean':
            return self._euclidean_distance(point1, point2)
        elif self.distance_metric == 'manhattan':
            return self._manhattan_distance(point1, point2)
        else:
            return self._euclidean_distance(point1, point2)
    
    def fit(self, X_train, y_train):
        """Store training data"""
        self.X_train = X_train
        self.y_train = y_train
    
    def predict(self, X_test):
        """Predict class labels for test data"""
        if self.X_train is None:
            raise ValueError("Model not trained yet")
        
        predictions = []
        
        for test_point in X_test:
            # Calculate distances to all training points
            distances = []
            for i, train_point in enumerate(self.X_train):
                distance = self._calculate_distance(test_point, train_point)
                distances.append((distance, self.y_train[i]))
            
            # Sort by distance and get k nearest neighbors
            distances.sort(key=lambda x: x[0])
            k_nearest = distances[:self.k]
            
            # Vote for classification
            votes = Counter([label for _, label in k_nearest])
            predicted_label = votes.most_common(1)[0][0]
            predictions.append(predicted_label)
        
        return predictions


class NaiveBayesClassifier:
    """Pure Python Naive Bayes implementation"""
    
    def __init__(self):
        self.class_priors = {}
        self.feature_means = {}
        self.feature_stds = {}
        self.classes = []
    
    def _calculate_prior(self, y):
        """Calculate prior probabilities"""
        class_counts = Counter(y)
        total_samples = len(y)
        
        for class_label, count in class_counts.items():
            self.class_priors[class_label] = count / total_samples
    
    def _calculate_likelihood_params(self, X, y):
        """Calculate mean and standard deviation for each feature per class"""
        self.classes = list(set(y))
        
        for class_label in self.classes:
            # Get samples for this class
            class_indices = [i for i, label in enumerate(y) if label == class_label]
            class_samples = [X[i] for i in class_indices]
            
            # Calculate mean and std for each feature
            n_features = len(X[0])
            self.feature_means[class_label] = []
            self.feature_stds[class_label] = []
            
            for feature in range(n_features):
                feature_values = [sample[feature] for sample in class_samples]
                mean = sum(feature_values) / len(feature_values)
                variance = sum((x - mean) ** 2 for x in feature_values) / len(feature_values)
                std = math.sqrt(variance) if variance > 0 else 1e-6
                
                self.feature_means[class_label].append(mean)
                self.feature_stds[class_label].append(std)
    
    def _gaussian_probability(self, x, mean, std):
        """Calculate Gaussian probability"""
        exponent = math.exp(-((x - mean) ** 2) / (2 * std ** 2))
        return (1 / (math.sqrt(2 * math.pi) * std)) * exponent
    
    def fit(self, X, y):
        """Train the Naive Bayes classifier"""
        self._calculate_prior(y)
        self._calculate_likelihood_params(X, y)
    
    def predict(self, X):
        """Predict class labels"""
        predictions = []
        
        for sample in X:
            class_probabilities = {}
            
            for class_label in self.classes:
                # Start with prior probability
                probability = self.class_priors[class_label]
                
                # Multiply by likelihood for each feature
                for feature in range(len(sample)):
                    mean = self.feature_means[class_label][feature]
                    std = self.feature_stds[class_label][feature]
                    likelihood = self._gaussian_probability(sample[feature], mean, std)
                    probability *= likelihood
                
                class_probabilities[class_label] = probability
            
            # Predict class with highest probability
            predicted_class = max(class_probabilities.items(), key=lambda x: x[1])[0]
            predictions.append(predicted_class)
        
        return predictions


class LinearRegression:
    """Pure Python Linear Regression implementation"""
    
    def __init__(self, learning_rate=0.01, max_iterations=1000):
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.weights = None
        self.bias = None
    
    def fit(self, X, y):
        """Train linear regression model using gradient descent"""
        n_samples, n_features = len(X), len(X[0])
        
        # Initialize weights and bias
        self.weights = [0.0] * n_features
        self.bias = 0.0
        
        # Gradient descent
        for _ in range(self.max_iterations):
            # Forward pass
            y_predicted = []
            for sample in X:
                prediction = self.bias + sum(w * x for w, x in zip(self.weights, sample))
                y_predicted.append(prediction)
            
            # Calculate cost (MSE)
            cost = sum((y_pred - y_true) ** 2 for y_pred, y_true in zip(y_predicted, y)) / (2 * n_samples)
            
            # Calculate gradients
            dw = [0.0] * n_features
            db = 0.0
            
            for i in range(n_samples):
                error = y_predicted[i] - y[i]
                db += error
                for j in range(n_features):
                    dw[j] += error * X[i][j]
            
            # Update parameters
            for j in range(n_features):
                self.weights[j] -= self.learning_rate * (dw[j] / n_samples)
            self.bias -= self.learning_rate * (db / n_samples)
    
    def predict(self, X):
        """Make predictions"""
        if self.weights is None:
            raise ValueError("Model not trained yet")
        
        predictions = []
        for sample in X:
            prediction = self.bias + sum(w * x for w, x in zip(self.weights, sample))
            predictions.append(prediction)
        
        return predictions


class SimpleNeuralNetwork:
    """Pure Python simple neural network (single hidden layer)"""
    
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.1):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        
        # Initialize weights randomly
        self.W1 = [[random.uniform(-1, 1) for _ in range(hidden_size)] for _ in range(input_size)]
        self.b1 = [0.0] * hidden_size
        self.W2 = [[random.uniform(-1, 1) for _ in range(output_size)] for _ in range(hidden_size)]
        self.b2 = [0.0] * output_size
    
    def _sigmoid(self, x):
        """Sigmoid activation function"""
        return 1 / (1 + math.exp(-max(min(x, 250), -250)))  # Prevent overflow
    
    def _sigmoid_derivative(self, x):
        """Derivative of sigmoid function"""
        return x * (1 - x)
    
    def _forward_pass(self, X):
        """Forward propagation"""
        # Input to hidden layer
        hidden_input = []
        for j in range(self.hidden_size):
            val = self.b1[j]
            for i in range(len(X)):
                val += X[i] * self.W1[i][j]
            hidden_input.append(val)
        
        hidden_output = [self._sigmoid(x) for x in hidden_input]
        
        # Hidden to output layer
        output_input = []
        for j in range(self.output_size):
            val = self.b2[j]
            for i in range(self.hidden_size):
                val += hidden_output[i] * self.W2[i][j]
            output_input.append(val)
        
        final_output = [self._sigmoid(x) for x in output_input]
        
        return hidden_output, final_output
    
    def fit(self, X_train, y_train, epochs=1000):
        """Train the neural network"""
        for epoch in range(epochs):
            for i in range(len(X_train)):
                # Forward pass
                hidden_output, final_output = self._forward_pass(X_train[i])
                
                # Convert target to one-hot if needed
                target = [0.0] * self.output_size
                if isinstance(y_train[i], int):
                    target[y_train[i]] = 1.0
                else:
                    target[0] = y_train[i]
                
                # Calculate output error
                output_errors = [target[j] - final_output[j] for j in range(self.output_size)]
                
                # Calculate output deltas
                output_deltas = [output_errors[j] * self._sigmoid_derivative(final_output[j]) 
                               for j in range(self.output_size)]
                
                # Calculate hidden layer errors
                hidden_errors = [0.0] * self.hidden_size
                for j in range(self.hidden_size):
                    for k in range(self.output_size):
                        hidden_errors[j] += output_deltas[k] * self.W2[j][k]
                
                # Calculate hidden deltas
                hidden_deltas = [hidden_errors[j] * self._sigmoid_derivative(hidden_output[j]) 
                               for j in range(self.hidden_size)]
                
                # Update weights and biases
                # Update W2 and b2
                for j in range(self.hidden_size):
                    for k in range(self.output_size):
                        self.W2[j][k] += self.learning_rate * output_deltas[k] * hidden_output[j]
                
                for k in range(self.output_size):
                    self.b2[k] += self.learning_rate * output_deltas[k]
                
                # Update W1 and b1
                for j in range(self.input_size):
                    for k in range(self.hidden_size):
                        self.W1[j][k] += self.learning_rate * hidden_deltas[k] * X_train[i][j]
                
                for k in range(self.hidden_size):
                    self.b1[k] += self.learning_rate * hidden_deltas[k]
    
    def predict(self, X_test):
        """Make predictions"""
        predictions = []
        for sample in X_test:
            _, output = self._forward_pass(sample)
            if self.output_size == 1:
                predictions.append(1 if output[0] > 0.5 else 0)
            else:
                predictions.append(output.index(max(output)))
        return predictions


class RuleBasedClassifier:
    """Simple rule-based classifier"""
    
    def __init__(self):
        self.rules = []
    
    def add_rule(self, condition_func, class_label):
        """Add a rule to the classifier"""
        self.rules.append((condition_func, class_label))
    
    def fit(self, X, y):
        """Generate simple rules based on feature thresholds"""
        # This is a simplified rule generation
        # In practice, you'd use more sophisticated algorithms
        n_features = len(X[0])
        classes = list(set(y))
        
        for class_label in classes:
            # Find samples of this class
            class_indices = [i for i, label in enumerate(y) if label == class_label]
            class_samples = [X[i] for i in class_indices]
            
            # For each feature, find a good threshold
            for feature in range(n_features):
                feature_values = [sample[feature] for sample in class_samples]
                if feature_values:
                    threshold = sum(feature_values) / len(feature_values)
                    
                    # Create rule function
                    def rule_func(sample, f=feature, t=threshold, direction='greater'):
                        if direction == 'greater':
                            return sample[f] > t
                        else:
                            return sample[f] <= t
                    
                    self.rules.append((lambda s, f=feature, t=threshold: s[f] > t, class_label))
    
    def predict(self, X):
        """Predict using rules"""
        predictions = []
        
        for sample in X:
            predicted_class = None
            
            # Apply rules in order
            for rule_func, class_label in self.rules:
                if rule_func(sample):
                    predicted_class = class_label
                    break
            
            # Default prediction if no rule matches
            if predicted_class is None:
                predicted_class = self.rules[0][1] if self.rules else 0
            
            predictions.append(predicted_class)
        
        return predictions


class ModelEvaluator:
    """Model evaluation metrics"""
    
    @staticmethod
    def accuracy(y_true, y_pred):
        """Calculate accuracy"""
        if len(y_true) != len(y_pred):
            return 0
        
        correct = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
        return correct / len(y_true)
    
    @staticmethod
    def confusion_matrix(y_true, y_pred):
        """Calculate confusion matrix"""
        classes = sorted(list(set(y_true + y_pred)))
        matrix = {}
        
        for true_class in classes:
            matrix[true_class] = {}
            for pred_class in classes:
                matrix[true_class][pred_class] = 0
        
        for true, pred in zip(y_true, y_pred):
            matrix[true][pred] += 1
        
        return matrix
    
    @staticmethod
    def precision_recall_f1(y_true, y_pred, average='macro'):
        """Calculate precision, recall, and F1-score"""
        classes = sorted(list(set(y_true)))
        
        if len(classes) == 2:  # Binary classification
            # Calculate for positive class (assume last class is positive)
            pos_class = classes[1]
            
            tp = sum(1 for true, pred in zip(y_true, y_pred) if true == pos_class and pred == pos_class)
            fp = sum(1 for true, pred in zip(y_true, y_pred) if true != pos_class and pred == pos_class)
            fn = sum(1 for true, pred in zip(y_true, y_pred) if true == pos_class and pred != pos_class)
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            return precision, recall, f1
        
        else:  # Multi-class classification
            precisions, recalls, f1s = [], [], []
            
            for class_label in classes:
                tp = sum(1 for true, pred in zip(y_true, y_pred) if true == class_label and pred == class_label)
                fp = sum(1 for true, pred in zip(y_true, y_pred) if true != class_label and pred == class_label)
                fn = sum(1 for true, pred in zip(y_true, y_pred) if true == class_label and pred != class_label)
                
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                precisions.append(precision)
                recalls.append(recall)
                f1s.append(f1)
            
            if average == 'macro':
                return (sum(precisions) / len(precisions), 
                       sum(recalls) / len(recalls), 
                       sum(f1s) / len(f1s))
            else:
                return precisions, recalls, f1s