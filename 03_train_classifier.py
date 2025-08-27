import pickle
import numpy as np
from collections import Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

with open("data.pickle", "rb") as f:
    d = pickle.load(f)

data_all = d["data"]
labels_all = d["labels"]
index_to_label = d["index_to_label"]


X = np.array([x for x in data_all if len(x) == 42], dtype=np.float32)
y = np.array([y for x, y in zip(data_all, labels_all) if len(x) == 42], dtype=np.int32)

print("Class counts (before split):")
cnt = Counter(y.tolist())
for k,v in sorted(cnt.items()):
    print(f"  {k} -> {index_to_label[k]}: {v}")


test_size = 0.2
if len(cnt) > 1 and all(v >= 2 for v in cnt.values()):
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=test_size, shuffle=True, stratify=y, random_state=42)
else:
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=test_size, shuffle=True, random_state=42)

clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
clf.fit(x_train, y_train)

y_pred = clf.predict(x_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Accuracy: {acc*100:.2f}% on test split")


with open("model.p", "wb") as f:
    pickle.dump({"model": clf, "index_to_label": index_to_label}, f)

print("✅ Saved model to model.p")
