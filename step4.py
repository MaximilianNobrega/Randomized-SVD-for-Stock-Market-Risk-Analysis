import numpy
import pandas
import time
import matplotlib.pyplot

# loads the S&P 500 data and standardizes each stock    
R = pandas.read_csv("returns_sp500.csv", index_col=0, parse_dates=True)
X = ((R - R.mean()) / R.std()).values #standardizes each column

T, N = X.shape #T = days, N = Stocks

print("days T:", T)
print("stocks N:", N)

q = N/T

lower = (1-numpy.sqrt(q)) ** 2 # lower marchenko pasteur bound of noise
upper = (1+numpy.sqrt(q)) ** 2 # upper bound

print("q: ",  round(q, 4))
print("noise lower bound: ", round(lower, 3))
print("noise upper bound: ", round(upper, 3))

C = X.T @ X / T # correlation matrix of the standard returns (n x n)

eigvals = numpy.linalg.eigvalsh(C)[::-1] # eigenvalues of C

num_real = (eigvals > upper).sum() # counts number of eigenvalues above the MP Upper bound

print("sum of eigenvalues: ", round(eigvals.sum(), 3))
print("top 5 eigenvalues: ", numpy.round(eigvals[:5], 2))
print("eigenvalues above the noise zone: ", num_real)

unused, eigvecs = numpy.linalg.eigh(C) # eigenvectors of C

# relists the eigvectors in descending order
order = numpy.argsort(eigvals)[::-1] 
eigvecs = eigvecs[:, ::-1]

is_real = eigvals > upper #True for real factors, false for noise

noise_avg = eigvals[~is_real].mean() # average of all the eigenvalues

clean_vals = eigvals.copy()
clean_vals[~is_real] = noise_avg

C_clean = eigvecs @ numpy.diag(clean_vals) @ eigvecs.T

print("noise average: ", round(noise_avg, 3))
print("trace of C: ", round(numpy.trace(C), 3))
print("trace of C_clean: ", round(numpy.trace(C_clean), 3))

w = numpy.ones(N) / N # equal weights, each stock gets 1/N of the money

var_raw = w @ C @ w # variance. = w^T * C * w

var_clean = w @ C_clean @ w

print("equal-weight variance, raw C: ", round(var_raw, 4))
print("equal-weight variance, C_clean: ", round(var_clean, 4))
print("equal-weight risk (std dev), raw C: ", round(numpy.sqrt(var_raw), 4))
print("equal-weight risk (std dev), C_clean: ", round(numpy.sqrt(var_clean), 4))

#Test Train Steps

split = int(0.7 * T) # day number where the data is divided for a train test split
X_train = X[:split]
X_test = X[split:]

T_train = X_train.shape[0]
T_test = X_test.shape[0]

C_train = X_train.T @ X_train / T_train # corellation matrix for training data
C_test = X_test.T @ X_test / T_test # for testing data

q_train = N / T_train # recomputed q for smaller training period. 

def clean_matrix(C, q): # Marchenko bound checks
    upper = (1+ numpy.sqrt(q)) ** 2
    eigvals, eigvecs = numpy.linalg.eigh(C)
    eigvals = eigvals[::-1]
    eigvecs = eigvecs[:, ::-1]
    is_real = eigvals > upper
    eigvals[~is_real] = eigvals[~is_real].mean()
    C_clean = eigvecs @ numpy.diag(eigvals) @ eigvecs.T
    return C_clean, is_real.sum() # cleaned matrix and number of real factors

C_train_clean, num_real_train = clean_matrix(C_train, q_train)

print("training days:", T_train, " test days:", T_test)
print("q for training period:", round(q_train, 4))
print("real factors in training period:", num_real_train)
print("trace of C_train:", round(numpy.trace(C_train), 3))
print("trace of C_train_clean:", round(numpy.trace(C_train_clean), 3))

def min_var_weights(C): # weights that minimize w^T * C * w, scaled so sum = 1
    ones = numpy.ones(C.shape[0]) 
    x = numpy.linalg.solve(C, ones)
    return x / x.sum() # rescale so the weights add to 1

w_raw = min_var_weights(C_train)
w_clean = min_var_weights(C_train_clean)
w_equal = numpy.ones(N) / N

print("               train var   test var   test risk")
for name, w in [("raw C", w_raw), ("cleaned C", w_clean), ("equal weight", w_equal)]:
    train_var = w @ C_train @ w
    test_var = w @ C_test @ w
    print(f"{name:<14} {train_var:10.4f} {test_var:10.4f} {numpy.sqrt(test_var):10.4f}")

def clean_matrix_svd(X, q):
    n_days = X.shape[0]
    upper = (1+numpy.sqrt(q)) ** 2

    U, S, Vt = numpy.linalg.svd(X, full_matrices=False)

    eigvals = S ** 2 / n_days 
    eigvecs = Vt.T

    is_real = eigvals > upper 
    eigvals[~is_real] = eigvals[~is_real].mean()

    C_clean = eigvecs @ numpy.diag(eigvals) @ eigvecs.T
    return C_clean, is_real.sum()

C_train_clean_svd, num_real_svd = clean_matrix_svd(X_train, q_train)

difference = numpy.abs(C_train_clean_svd - C_train_clean).max() # largest gap between the two matrices

print("real factors (SVD): ", num_real_svd)
print("biggest difference between the two cleaned matrices: ", difference)

rng = numpy.random.default_rng(0) 

def rsvd(A, k, p=10, q=2, rng=rng): #randomized SVD process
    m, n = A.shape #makes it mxn
    Omega = rng.standard_normal((n, k + p)) #Gaussian test matrix
 
    Y = A @ Omega
    Q, _ = numpy.linalg.qr(Y) #randomize with omega, qr orthonormalizes
 
    for _ in range(q): #power iterations
        Z = A.T @ Q
        Q, _ = numpy.linalg.qr(Z) #multiply by AT and re orthonormalize
 
        Y = A @ Q
        Q, _ = numpy.linalg.qr(Y) #same but now for A
 
    B = Q.T @ A #project A onto the subspace
    Ub, S, Vt = numpy.linalg.svd(B, full_matrices=False) #exact SVD of this projection matrix
    U = Q @ Ub
 
    U_k = U[:, :k]
    S_k = S[:k]
    Vt_k = Vt[:k]
    return U_k, S_k, Vt_k #just keeps the top k components

def clean_matrix_rsvd(X, q_ratio, k = 30):
    n_days, n_stocks = X.shape
    upper = (1 + numpy.sqrt(q_ratio)) ** 2

    U, S, Vt = rsvd(X, k)
    eigvals = S ** 2 / n_days
    eigvecs = Vt.T

    is_real = eigvals > upper
    eigvals_real = eigvals[is_real] 
    eigvecs_real = eigvecs[:, is_real]
    k_real = is_real.sum()

    total_variance = numpy.linalg.norm(X) ** 2 / n_days # trace of C

    noise_avg = (total_variance - eigvals_real.sum()) / (n_stocks - k_real)

    C_real = eigvecs_real @ numpy.diag(eigvals_real) @ eigvecs_real.T
    projector = eigvecs_real @ eigvecs_real.T # directions the real factors cover
    C_clean = C_real + noise_avg * (numpy.eye(n_stocks) - projector)

    return C_clean, k_real

C_train_clean_rsvd, num_real_rsvd = clean_matrix_rsvd(X_train, q_train)
diff_rsvd = numpy.abs(C_train_clean_rsvd - C_train_clean).max()
rel_diff = numpy.linalg.norm(C_train_clean_rsvd - C_train_clean) / numpy.linalg.norm(C_train_clean)

print("real factors (rSVD):", num_real_rsvd)
print("biggest difference from exact cleaned matrix:", round(diff_rsvd, 4))
print("relative difference:", round(rel_diff, 4))
print("trace of rSVD cleaned matrix:", round(numpy.trace(C_train_clean_rsvd), 3))

w_rsvd = min_var_weights(C_train_clean_rsvd)
train_var = w_rsvd @ C_train @ w_rsvd
test_var = w_rsvd @ C_test @ w_rsvd
print(f"rSVD cleaned   {train_var:10.4f} {test_var:10.4f} {numpy.sqrt(test_var):10.4f}")

def time_it(f, reps):
    f()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        f()
        times.append(time.perf_counter() - t0)
    return numpy.median(times)

def run_exact():
    return numpy.linalg.svd(X, full_matrices=False)

def run_rsvd():
    return rsvd(X, 10)

t_exact = time_it(run_exact, 5)
t_rsvd = time_it(run_rsvd, 10)

print("exact SVD time (ms):", round(t_exact * 1e3, 1))
print("randomized SVD time (ms):", round(t_rsvd * 1e3, 1))
print("speedup:", round(t_exact / t_rsvd, 1), "x")

x = numpy.linspace(lower, upper, 400)
density = numpy.sqrt((upper - x) * (x - lower)) / (2 * numpy.pi * q * x)
fig, ax = matplotlib.pyplot.subplots(figsize=(7, 4))
ax.hist(eigvals, bins=numpy.linspace(0, 4, 60), density=True, alpha=0.6, label="Eigenvalues of C")

ax.plot(x, density, "r-", label="Marchenko-Pastur prediction")
ax.axvline(upper, color="k", linestyle="--", label="Upper bound")

ax.set_xlim(0, 4)
ax.set_xlabel("Eigenvalue")
ax.set_ylabel("Density")
ax.set_title("S&P 500 eigenvalues vs. Marchenko-Pastur noise prediction")
ax.legend()

fig.tight_layout()
fig.savefig("fig_mp_histogram.png", dpi=200)
matplotlib.pyplot.show()

print("eigenvalues off the right edge of the plot:", (eigvals > 4).sum())

sigma2 = 1 - eigvals[0] / N # fraction of variance left after market takes share

lower_adj = sigma2 * lower # same marchenko bounds just scaled bc of the market
upper_adj = sigma2 * upper

num_real_adj = (eigvals > upper_adj).sum()

print("sigma2:", round(sigma2, 4))
print("adjusted lower bound:", round(lower_adj, 3))
print("adjusted upper bound:", round(upper_adj, 3))
print("real factors with adjusted bound:", num_real_adj)

x_adj = numpy.linspace(lower_adj, upper_adj, 400) # marchenko curve with the shrunken noise
density_adj = numpy.sqrt((upper_adj - x_adj) * (x_adj - lower_adj)) / (2 * numpy.pi * sigma2 * q * x_adj)

fig, ax = matplotlib.pyplot.subplots(figsize=(7, 4))

ax.hist(eigvals, bins=numpy.linspace(0, 4, 60), density=True, alpha=0.6, label="Eigenvalues of C")
ax.plot(x, density, "r--", label="Original MP curve (sigma2 = 1)")
ax.plot(x_adj, density_adj, "g-", label="Adjusted MP curve")
ax.axvline(upper_adj, color="k", linestyle="--", label="Adjusted upper bound")

ax.set_xlim(0, 4)
ax.set_xlabel("Eigenvalue")
ax.set_ylabel("Density")
ax.set_title("S&P 500 eigenvalues with adjusted noise zone")
ax.legend()

fig.tight_layout()
fig.savefig("fig_mp_adjusted.png", dpi=200)
matplotlib.pyplot.show()

def clean_matrix_adj(C, q): # same cleaning, but scaled for noise
    eigvals, eigvecs = numpy.linalg.eigh(C)
    eigvals = eigvals[::-1]
    eigvecs = eigvecs[:, ::-1]

    # variance left over after the biggest factor, measured on THIS matrix
    sigma2 = 1 - eigvals[0] / C.shape[0]
    upper = sigma2 * (1 + numpy.sqrt(q)) ** 2

    is_real = eigvals > upper
    eigvals[~is_real] = eigvals[~is_real].mean()
    C_clean = eigvecs @ numpy.diag(eigvals) @ eigvecs.T
    return C_clean, is_real.sum()

C_train_clean_adj, num_real_adj_train = clean_matrix_adj(C_train, q_train)

w_adj = min_var_weights(C_train_clean_adj)
train_var = w_adj @ C_train @ w_adj
test_var = w_adj @ C_test @ w_adj

print("real factors, adjusted bound (training):", num_real_adj_train)
print("               train var   test var   test risk")
print(f"adjusted C     {train_var:10.4f} {test_var:10.4f} {numpy.sqrt(test_var):10.4f}")

print("split   train days   test days      raw   cleaned   adjusted     equal")

print("split   train days   test days      raw   cleaned   adjusted  rSVD-clean     equal")

timing_rows = []

for frac in [0.5, 0.6, 0.7, 0.8]:
    cut = int(frac * T)

    # train on the days before the cut, test on the days after
    X_a = X[:cut]
    X_b = X[cut:]
    C_a = X_a.T @ X_a / cut
    C_b = X_b.T @ X_b / (T - cut)
    q_a = N / cut

    # three cleaned versions, built from the training part only
    C_a_clean, _ = clean_matrix(C_a, q_a)
    C_a_adj, _ = clean_matrix_adj(C_a, q_a)
    C_a_rsvd, _ = clean_matrix_rsvd(X_a, q_a)

    # test variance of the minimum-variance portfolio from each matrix
    results = []
    for M in [C_a, C_a_clean, C_a_adj, C_a_rsvd]:
        weights = min_var_weights(M)
        results.append(weights @ C_b @ weights)

    # equal-weight portfolio for comparison
    equal = numpy.ones(N) / N
    results.append(equal @ C_b @ equal)

    # how long the exact SVD and the randomized SVD take on this training data
    t_exact = time_it(lambda: numpy.linalg.svd(X_a, full_matrices=False), 5)
    t_rsvd = time_it(lambda: rsvd(X_a, 30), 10)
    timing_rows.append((frac, cut, t_exact, t_rsvd))

    print(f"{frac:<7} {cut:>10} {T - cut:>11} {results[0]:9.4f} {results[1]:9.4f} {results[2]:9.4f} {results[3]:11.4f} {results[4]:9.4f}")

# second table: speed
print()
print("split   train days   exact (ms)   rSVD (ms)   speedup")
for frac, cut, t_exact, t_rsvd in timing_rows:
    print(f"{frac:<7} {cut:>10} {t_exact * 1e3:12.1f} {t_rsvd * 1e3:11.1f} {t_exact / t_rsvd:9.1f}x")

    # fake data, same size as the real data, where every number is random noise
fake = rng.standard_normal((T, N))

# standardize it the same way as the real returns
fake = (fake - fake.mean(axis=0)) / fake.std(axis=0)

# correlation matrix and eigenvalues of the fake data
C_fake = fake.T @ fake / T
fake_eigvals = numpy.linalg.eigvalsh(C_fake)

print("smallest fake eigenvalue:", round(fake_eigvals.min(), 3))
print("largest fake eigenvalue:", round(fake_eigvals.max(), 3))
print("fake eigenvalues above the upper bound:", (fake_eigvals > upper).sum())

# two panels side by side, sharing the same y-axis so the heights are comparable
fig, (ax_left, ax_right) = matplotlib.pyplot.subplots(1, 2, figsize=(11, 4), sharey=True)

bins = numpy.linspace(0, 4, 50)

ax_left.hist(fake_eigvals, bins=bins, density=True, alpha=0.6, color="gray")
ax_left.set_title("Random noise (same size as the real data)")
ax_left.text(3.9, 1.6, f"{(fake_eigvals > upper).sum()} eigenvalues above the bound",
             ha="right", fontsize=10)

ax_right.hist(eigvals, bins=bins, density=True, alpha=0.6, color="steelblue")
ax_right.set_title("Real S&P 500 returns")
ax_right.text(3.9, 1.6, f"{num_real} eigenvalues above the bound",
              ha="right", fontsize=10)

# things both panels share
for ax in (ax_left, ax_right):
    ax.axvspan(lower, upper, color="red", alpha=0.08)
    ax.plot(x, density, "r-", linewidth=2)
    ax.axvline(upper, color="k", linestyle="--")
    ax.set_xlim(0, 4)
    ax.set_xlabel("Eigenvalue")

ax_left.set_ylabel("Density")

# one legend, built from stand-in lines
ax_right.plot([], [], "r-", linewidth=2, label="Marchenko-Pastur prediction")
ax_right.plot([], [], "k--", label="Upper bound")
ax_right.legend(loc="upper right", bbox_to_anchor=(1, 0.98), fontsize=9)

fig.tight_layout()
fig.savefig("fig_mp_noise_check.png", dpi=200)
matplotlib.pyplot.show()

# k = 30 on the 70% training matrix
t_exact_a = time_it(lambda: numpy.linalg.svd(X_train, full_matrices=False), 5)
t_rsvd_a = time_it(lambda: rsvd(X_train, 30), 10)

# k = 10 on the full matrix (the setting in your timing section)
t_exact_b = time_it(lambda: numpy.linalg.svd(X, full_matrices=False), 5)
t_rsvd_b = time_it(lambda: rsvd(X, 10), 10)

print("k=30, training matrix:", round(t_exact_a / t_rsvd_a, 1), "x faster")
print("k=10, full matrix:", round(t_exact_b / t_rsvd_b, 1), "x faster")
