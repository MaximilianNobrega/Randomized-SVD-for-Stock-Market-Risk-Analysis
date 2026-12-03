
import time
import numpy
import pandas
import matplotlib.pyplot 

R = pandas.read_csv("returns_top10.csv", index_col=0, parse_dates=True)
tickers = R.columns.tolist()

mean = R.mean()
std = R.std()
standardized = (R - mean) / std
X = standardized.values

T, N = X.shape
print(f"X is {T} x {N}  (T days x N stocks)")


t0 = time.perf_counter() 
U, S, Vt = numpy.linalg.svd(X, full_matrices=False) 
t_svd = time.perf_counter() - t0
print(f"Exact SVD time: {t_svd*1e3:.2f} ms") 

eigvals = S**2 / T
var_explained = eigvals / eigvals.sum()

C = X.T @ X / T

eigs = numpy.linalg.eigvalsh(C)
eigs_sorted = numpy.sort(eigs)
eig_check = eigs_sorted[::-1]

difference = eigvals - eig_check
abs_difference = numpy.abs(difference)
max_difference = numpy.max(abs_difference)
print("Max |SVD eig - eigh eig|:", max_difference)


print("\nEigenvalue  |  % variance  |  cumulative %")
for i in range(N):
    lam = eigvals[i]
    v = var_explained[i]
    cumulative = var_explained[:i+1].sum()
    print(f"PC{i+1:<2} {lam:8.3f}   {100*v:8.2f}%   {100*cumulative:8.2f}%")

top3_rows = Vt[:3]
top3_columns = top3_rows.T
loadings = pandas.DataFrame(top3_columns, index=tickers, columns=["PC1", "PC2", "PC3"]) 

if loadings["PC1"].sum() < 0: 
    loadings["PC1"] *= -1
if loadings.loc["JPM", "PC2"] < 0:
    loadings["PC2"] *= -1

print("\nLoadings (weight of each stock in each PC):") 
print(loadings.round(3)) 


fig, ax = matplotlib.pyplot.subplots(figsize=(6, 5)) 
im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1) 

ax.set_xticks(range(N))
ax.set_xticklabels(tickers, rotation=45) 

ax.set_yticks(range(N))
ax.set_yticklabels(tickers)

fig.colorbar(im, label="Correlation") 
ax.set_title("Correlation of daily log returns, 2015–2025")
fig.tight_layout()
fig.savefig("fig_corr_heatmap.png", dpi=200)

components = range(1, N + 1)
per_component = 100 * var_explained
cumulative_percent = 100 * numpy.cumsum(var_explained)

fig, ax = matplotlib.pyplot.subplots(figsize=(6, 4))
ax.bar(components, per_component, label="Per component")
ax.plot(components, cumulative_percent, "o-", color="k", label="Cumulative")

ax.set_xlabel("Principal component")
ax.set_ylabel("% of variance explained")
ax.set_title("Variance explained by each principal component")

ax.legend()
fig.tight_layout()
fig.savefig("fig_variance_explained.png", dpi=200)


fig, axes = matplotlib.pyplot.subplots(1, 2, figsize=(10, 4), sharey=True)
pc_names = ["PC1", "PC2"]

for i in range(2):
    ax = axes[i]
    pc = pc_names[i]
    ax.barh(tickers, loadings[pc])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(f"{pc} loadings")

fig.tight_layout()
fig.savefig("fig_loadings.png", dpi=200)


pc1_weights = loadings["PC1"].values
pc1_series = X @ pc1_weights 
eq_weight = X.mean(axis=1) 

pc1_running = numpy.cumsum(pc1_series)
pc1_scaled = pc1_running / numpy.sqrt(N)
eq_running = numpy.cumsum(eq_weight)

fig, ax = matplotlib.pyplot.subplots(figsize=(8, 4))
ax.plot(R.index, pc1_scaled, label="PC1 factor")
ax.plot(R.index, eq_running, label="Equal-weight average", alpha=0.7) 
ax.set_title("PC1 tracks the overall market")

ax.legend()
fig.tight_layout()
fig.savefig("fig_pc1_vs_market.png", dpi=200)

corr_matrix = numpy.corrcoef(pc1_series, eq_weight)
pc1_corr = corr_matrix[0, 1]
print("Corr(PC1, equal-weight avg):", pc1_corr.round(3)) 

numpy.savez("svd_top10.npz", U=U, S=S, Vt=Vt) 
matplotlib.pyplot.show()
