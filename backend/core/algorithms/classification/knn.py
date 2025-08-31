class KNN:
    def __init__(self, k=3):
        self.k = k
        self.X_train = None
        self.y_train = None
    
    def euclidean_distance(self, point1, point2):
        distance = 0
        for i in range(len(point1)):
            distance += (point1[i] - point2[i]) ** 2
        return distance ** 0.5
    
    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train
    
    def predict(self, X_test):
        predictions = []
        
        for test_point in X_test:
            distances = []
            
            for i, train_point in enumerate(self.X_train):
                distance = self.euclidean_distance(test_point, train_point)
                distances.append((distance, self.y_train[i]))
            
            distances.sort(key=lambda x: x[0])
            k_nearest = distances[:self.k]
            
            # Vote for classification
            votes = {}
            for _, label in k_nearest:
                votes[label] = votes.get(label, 0) + 1
            
            predicted_label = max(votes.items(), key=lambda x: x[1])[0]
            predictions.append(predicted_label)
        
        return predictions