import pandas as pd

# Read CSV file
data = pd.read_csv("enjoySports.csv")

print("\nData:\n", data)

# Separate attributes and target
x = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

num_attr = len(x[0])

# Initialize specific and general hypotheses
s = ['0'] * num_attr
g = [['?'] * num_attr]

print("\nInitial Specific Hypothesis:", s)
print("Initial General Hypothesis:", g)

step = 1

for i in range(len(x)):
    print("\n---------------------------------")
    print("Training Example:", step)
    print("Instance:", x[i])
    print("Label:", y[i])

    if y[i].lower() == "yes":

        # Update specific hypothesis
        for j in range(num_attr):
            if s[j] == '0':
                s[j] = x[i][j]
            elif s[j] != x[i][j]:
                s[j] = '?'

        # Remove inconsistent hypotheses from G
        g = [hyp for hyp in g if all(
            hyp[k] == '?' or hyp[k] == s[k]
            for k in range(num_attr)
        )]

    else:

        # Generate minimal general hypotheses
        new_g = []

        for j in range(num_attr):
            if s[j] != '?' and s[j] != x[i][j]:
                temp = ['?'] * num_attr
                temp[j] = s[j]
                new_g.append(temp)

        g = new_g

    print("S{} = {}".format(step, s))
    print("G{} = {}".format(step, g))

    step += 1

print("\n---------------------------------")
print("Final Specific Boundary (S):", s)
print("Final General Boundary (G):", g)

print("\nVersion Space Hypothesis:")
print("S <=", s, "<= G")