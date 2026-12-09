candidates=[
    {"name":"Gaurav","age":19,"subject":"Math"},
    {"name":"Prajwal","age":20,"subject":"Science"},
    {"name":"Sandesh","age":21,"subject":"Physics"}
]

for candidate in candidates:
    print(candidate)

import pandas as pd
df = pd.DataFrame(candidates)
print(df['age'].sum()/df['age'].count())

df="I have experience in Python, Machine Learning, Deep Learning and Python programming."
df=df.lower()
print(df);

df=df.split(" ")
print(df)