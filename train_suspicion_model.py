import json
import math
import random

# Simple Pure Python Neural Network (MLP) with 1 Hidden Layer
# Input: 4 features (task_deviation, faked_tasks, lies, corpse_proximity)
# Hidden: 8 neurons, ReLU activation
# Output: 1 neuron, Sigmoid activation (imposter probability)

class SimpleNN:
    def __init__(self):
        # Initialize weights and biases with small random values
        self.w1 = [[random.uniform(-0.5, 0.5) for _ in range(8)] for _ in range(4)]
        self.b1 = [0.0 for _ in range(8)]
        self.w2 = [[random.uniform(-0.5, 0.5)] for _ in range(8)]
        self.b2 = [0.0]

    def relu(self, x):
        return max(0.0, x)

    def relu_derivative(self, x):
        return 1.0 if x > 0.0 else 0.0

    def sigmoid(self, x):
        # Clip to prevent overflow
        x = max(-20.0, min(20.0, x))
        return 1.0 / (1.0 + math.exp(-x))

    def forward(self, x):
        # Input to Hidden
        self.h_inputs = [0.0 for _ in range(8)]
        self.h_outputs = [0.0 for _ in range(8)]
        for j in range(8):
            val = self.b1[j]
            for i in range(4):
                val += x[i] * self.w1[i][j]
            self.h_inputs[j] = val
            self.h_outputs[j] = self.relu(val)

        # Hidden to Output
        o_input = self.b2[0]
        for j in range(8):
            o_input += self.h_outputs[j] * self.w2[j][0]
        self.o_output = self.sigmoid(o_input)
        return self.o_output

    def train(self, X, y, epochs=100, lr=0.1):
        for epoch in range(epochs):
            total_loss = 0.0
            for k in range(len(X)):
                inputs = X[k]
                target = y[k]

                # Forward pass
                pred = self.forward(inputs)

                # Binary Cross Entropy Loss
                pred = max(1e-15, min(1.0 - 1e-15, pred))
                loss = - (target * math.log(pred) + (1.0 - target) * math.log(1.0 - pred))
                total_loss += loss

                # Backpropagation
                # Output layer error (dLoss/dOutput * dOutput/dInput)
                d_out = pred - target # derivative of BCE with Sigmoid

                # Gradient for w2, b2
                dw2 = [0.0 for _ in range(8)]
                db2 = d_out
                for j in range(8):
                    dw2[j] = d_out * self.h_outputs[j]

                # Hidden layer error
                d_hidden = [0.0 for _ in range(8)]
                for j in range(8):
                    d_hidden[j] = d_out * self.w2[j][0] * self.relu_derivative(self.h_inputs[j])

                # Gradient for w1, b1
                dw1 = [[0.0 for _ in range(8)] for _ in range(4)]
                db1 = [0.0 for _ in range(8)]
                for j in range(8):
                    db1[j] = d_hidden[j]
                    for i in range(4):
                        dw1[i][j] = d_hidden[j] * inputs[i]

                # Update weights and biases
                self.b2[0] -= lr * db2
                for j in range(8):
                    self.w2[j][0] -= lr * dw2[j]
                    self.b1[j] -= lr * db1[j]
                    for i in range(4):
                        self.w1[i][j] -= dw1[i][j] * lr

            # Print loss progression
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss/len(X):.4f}")

    def save(self, filepath):
        model_data = {
            "w1": self.w1,
            "b1": self.b1,
            "w2": self.w2,
            "b2": self.b2
        }
        with open(filepath, "w") as f:
            json.dump(model_data, f, indent=4)
        print(f"Model saved successfully to {filepath}")

# Generate Synthetic Dataset
def generate_dataset(size=1000):
    X = []
    y = []

    # Features: [task_deviation, faked_tasks, lies, corpse_proximity]
    # Label: 0 = Crewmate, 1 = Imposter

    for _ in range(size // 2):
        # Crewmate logic (Normal behavior)
        task_deviation = random.uniform(0.0, 1.5) # mostly fits 5-8s range (small deviation)
        faked_tasks = 0
        lies = 0
        corpse_proximity = random.uniform(0.0, 0.3) # far away from corpses mostly
        X.append([task_deviation, faked_tasks, lies, corpse_proximity])
        y.append(0)

    for _ in range(size // 2):
        # Imposter logic (Suspicious behavior)
        # 80% chance of faking tasks or lying, or being close to body
        task_deviation = random.choice([random.uniform(3.0, 10.0), random.uniform(0.0, 1.5)])
        faked_tasks = random.choice([0, 1, 2, 3])
        lies = random.choice([0, 1, 2, 3])
        corpse_proximity = random.uniform(0.4, 1.0)
        
        # Ensure at least one feature is clearly suspicious
        if faked_tasks == 0 and lies == 0 and task_deviation < 1.5 and corpse_proximity < 0.4:
            lies = random.randint(1, 3)

        X.append([task_deviation, faked_tasks, lies, corpse_proximity])
        y.append(1)

    return X, y

if __name__ == "__main__":
    print("Generating synthetic Among Us logs...")
    X, y = generate_dataset(2000)

    print("Training Suspicion Classifier...")
    model = SimpleNN()
    model.train(X, y, epochs=80, lr=0.05)

    # Save model
    model.save("suspicion_model.json")

    # Quick verification
    print("\nVerifying model with test inputs:")
    test_cases = [
        # [task_deviation, faked_tasks, lies, corpse_proximity]
        ([0.2, 0, 0, 0.1], "Perfect Crewmate"),
        ([5.5, 0, 0, 0.2], "Slow Task Finisher"),
        ([0.5, 2, 0, 0.1], "Faking Tasks"),
        ([0.2, 0, 3, 0.1], "Lying in Chat"),
        ([0.1, 0, 0, 0.95], "Near corpse at death"),
        ([6.0, 2, 2, 0.9], "Extreme Imposter behavior")
    ]
    for features, desc in test_cases:
        prob = model.forward(features)
        print(f"Features: {features} ({desc}) -> Sus Level: {prob*100:.2f}%")
