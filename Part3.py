import numpy as np
import matplotlib.pyplot as plt

# ==================================================
# GRADIENT DESCENT FOR FINDING MINIMUM OF A FUNCTION
# ==================================================

# Objective Function
# f(x) = x² + 4x + 4
def f(x):
    return x**2 + 4*x + 4

# Derivative of f(x)
# f'(x) = 2x + 4
def gradient(x):
    return 2*x + 4

# Initial Point
x = 8

# Learning Rate
learning_rate = 0.1

# Number of Iterations
iterations = 50

# Store points for visualization
x_history = []
y_history = []

print("=" * 50)
print("GRADIENT DESCENT OPTIMIZATION")
print("=" * 50)

print("\nFunction : f(x) = x² + 4x + 4")
print("Derivative : f'(x) = 2x + 4")
print("Learning Rate :", learning_rate)
print("Initial x :", x)

print("\nIteration Details")
print("-" * 50)

# Gradient Descent Algorithm
for i in range(iterations):

    current_y = f(x)

    x_history.append(x)
    y_history.append(current_y)

    print(
        "Iteration",
        str(i+1).rjust(2),
        " | x =",
        round(x,4),
        "| f(x) =",
        round(current_y,4)
    )

    # Update Rule
    x = x - learning_rate * gradient(x)

# Final Results
print("\n" + "=" * 50)
print("FINAL RESULT")
print("=" * 50)

print("Minimum x :", round(x,6))
print("Minimum Value :", round(f(x),6))

# ==================================================
# VISUALIZATION
# ==================================================

# Generate Function Values
x_vals = np.linspace(-10, 10, 200)
y_vals = f(x_vals)

plt.figure(figsize=(10,6))

# Objective Function Curve
plt.plot(
    x_vals,
    y_vals,
    color='blue',
    linewidth=3,
    label='Objective Function'
)

# Gradient Descent Steps
plt.scatter(
    x_history,
    y_history,
    color='red',
    marker='o',
    s=70,
    label='Gradient Descent Steps'
)

# Connect Descent Path
plt.plot(
    x_history,
    y_history,
    color='orange',
    linestyle='--',
    linewidth=2,
    label='Optimization Path'
)

# Final Minimum Point
plt.scatter(
    x,
    f(x),
    color='green',
    marker='*',
    s=300,
    label='Minimum Point'
)

# Highlight Minimum
plt.annotate(
    "Minimum",
    (x, f(x)),
    fontsize=12
)

# Graph Settings
plt.title(
    "Gradient Descent Optimization",
    fontsize=16,
    fontweight='bold'
)

plt.xlabel(
    "x",
    fontsize=12
)

plt.ylabel(
    "f(x)",
    fontsize=12
)

plt.grid(
    True,
    linestyle=':',
    linewidth=1
)

plt.legend()
plt.tight_layout()

# Show Plot
plt.show()