import pandas as pd
import matplotlib.pyplot as plt

cm = pd.read_csv("confusion_matrix.csv", index_col=0)

fig, ax = plt.subplots(figsize=(10, 9))
im = ax.imshow(cm.values, cmap="Blues", vmax=3)
ax.set_xticks(range(len(cm.columns)))
ax.set_xticklabels(cm.columns, rotation=90)
ax.set_yticks(range(len(cm.index)))
ax.set_yticklabels(cm.index)
ax.set_xlabel("Predicted crop")
ax.set_ylabel("Real crop")
ax.set_title("correlation")
fig.colorbar(im)
plt.tight_layout()
plt.savefig("correlation_matrix.png")
plt.show()
#   j