import matplotlib.pyplot as plt
import random
from Classes.GenerationData import GenerationData

# this can be removed when we have actual generation data
gen = GenerationData()
amount = 10
for i in range(amount):
    gen.add_generation([random.randint(0, 100),random.randint(0, 100),random.randint(0, 100),random.randint(0, 100)])
    print(gen.median_values[i])
plt.plot(gen.best_values, label="best")
plt.plot(gen.median_values, label="median")
plt.plot(gen.worst_values, label="worst")
plt.legend(loc="upper left")
plt.show()
