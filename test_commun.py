from commun import *

df = load_data()
X = get_features(df)
groups = get_groups(df)
print(df.shape, X.shape, groups.nunique())