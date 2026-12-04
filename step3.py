#This step will perform the rSVD and compare it to the SVD
import time
import numpy
import pandas
import matplotlib.pyplot

#This line fixes the random seed to make the results the same every time
rng = numpy.random.default_rng(0) 

#This function loads the returns CSV and standardizes the stocks
def load_standardized(path): 
    R = pandas.read_csv(path, index_col=0, parse_dates=True)
    mean = R.mean()
    std = R.std()
    standardized = (R - mean) / std
    X = standardized.values
    tickers = R.columns.tolist()
    return X, tickers

#This block loads our standardized S&P returns and prints a check to make sure it is the right size, also computes exact SVD for reference
X, _ = load_standardized("returns_sp500.csv") 
T, N = X.shape
print(f"S&P 500 matrix: {T} x {N}")
U_ex, S_ex, Vt_ex = numpy.linalg.svd(X, full_matrices=False) 
normX = numpy.linalg.norm(X) 
ks = [1, 2, 5, 10, 20, 50, 100] 
best = []

#This block finds the best rank k error from the exact SVD
for k in ks:
    tail = S_ex[k:]
    tail_energy = numpy.sum(tail**2)
    best.append(numpy.sqrt(tail_energy) / normX)

#This function performs the rSVD
def rsvd(A, k, p=10, q=2, rng=rng):
    m, n = A.shape 
    Omega = rng.standard_normal((n, k + p))
    Y = A @ Omega
    Q, _ = numpy.linalg.qr(Y) 
    for _ in range(q): 
        Z = A.T @ Q
        Q, _ = numpy.linalg.qr(Z)

        Y = A @ Q
        Q, _ = numpy.linalg.qr(Y) 
    B = Q.T @ A 
    Ub, S, Vt = numpy.linalg.svd(B, full_matrices=False)
    U = Q @ Ub
    U_k = U[:, :k]
    S_k = S[:k]
    Vt_k = Vt[:k]
    return U_k, S_k, Vt_k 

#This function finds relative error with the Frobenius norm
def rel_error(A, U, S, Vt):
    US = U * S
    A_approx = US @ Vt
    residual = A - A_approx
    residual_norm = numpy.linalg.norm(residual)
    A_norm = numpy.linalg.norm(A)
    return residual_norm / A_norm 

#This block finds the relative error of our rSVD for k values
errs = {0: [], 1: [], 2: []} 
for q in errs:
    for k in ks:
        U_r, S_r, Vt_r = rsvd(X, k, q=q)
        err = rel_error(X, U_r, S_r, Vt_r)
        errs[q].append(err) 


#This block prints our optimal and rSVD error for each k and q
print("\nRelative error ||X - X_k|| / ||X||") 
print(f"{'k':>4} {'optimal':>9} {'q=0':>9} {'q=1':>9} {'q=2':>9}") 
for i in range(len(ks)):
    k = ks[i]
    print(f"{k:>4} {best[i]:9.4f} {errs[0][i]:9.4f} {errs[1][i]:9.4f} {errs[2][i]:9.4f}") 

#This block creates a figure comparing the error from the SVD and rSVD
fig, ax = matplotlib.pyplot.subplots(figsize=(6, 4)) 
ax.plot(ks, best, "k-o", label="Exact SVD (optimal)")
q_values = [0, 1, 2]
markers = ["s--", "^--", "d--"]
for i in range(3):
    q = q_values[i]
    mk = markers[i]
    ax.plot(ks, errs[q], mk, label=f"Randomized, q={q}")
ax.set_xscale("log")
ax.set_xlabel("Rank k")
ax.set_ylabel("Relative Frobenius error")
ax.set_title("Rank-k approximation error, S&P 500 returns")
ax.legend()
fig.tight_layout()
fig.savefig("fig_rsvd_error_vs_k.png", dpi=200)

#This block creates a figure comparing the top singular values for different q
k = 20 
_, S_q0, _ = rsvd(X, k, q=0)
_, S_q2, _ = rsvd(X, k, q=2)
indices = range(1, k + 1)
S_ex_top = S_ex[:k]
fig, ax = matplotlib.pyplot.subplots(figsize=(6, 4))
ax.plot(indices, S_ex_top, "k-o", label="Exact")
ax.plot(indices, S_q0, "s--", label="Randomized, q=0")
ax.plot(indices, S_q2, "d--", label="Randomized, q=2")
ax.set_yscale("log")
ax.set_xlabel("Index i")
ax.set_ylabel(r"Singular value $\sigma_i$")
ax.set_title("Top 20 singular values, S&P 500 returns")
ax.legend()
fig.tight_layout()
fig.savefig("fig_rsvd_singular_values.png", dpi=200)

#This block calculates the error in the singular values of the rSVD
top10_exact = S_ex[:10]
top10_q2 = S_q2[:10]
abs_diff = numpy.abs(top10_q2 - top10_exact)
rel_diff = abs_diff / top10_exact
max_rel_diff = numpy.max(rel_diff)
print("\nMax relative error in top-10 singular values (q=2):", max_rel_diff.round(6))
#This block finds the angle between the SVD and rSVD PCs, to check how close they are
X10, tick10 = load_standardized("returns_top10.csv")
_, _, Vt10 = numpy.linalg.svd(X10, full_matrices=False)
_, _, Vt10_r = rsvd(X10, 3, p=5, q=2)


print("\nTop-10 data: |cos angle| between exact and randomized PCs (1 = identical)")
for i in range(3):
    dot = Vt10[i] @ Vt10_r[i]
    cos_angle = abs(dot)
    print(f"  PC{i+1}: {cos_angle:.6f}") 

#This function times how long it takes either the SVD or rSVD to run
def time_it(f, reps): 
    f() 
    times = [] 
    for _ in range(reps): 
        t0 = time.perf_counter() 
        f()
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
    return numpy.median(times) 

#This function performs the exact SVD
def run_exact():
    return numpy.linalg.svd(X, full_matrices=False)

#This function runs the rSVD with k = 10 for our timing comparison
def run_rsvd():
    return rsvd(X, 10)

#This block prints the median time and speedup to find the improvement of the rSVD
print("\nRuntime (median), k = 10, p = 10, q = 2")
t_ex = time_it(run_exact, 5) 
t_r = time_it(run_rsvd, 10) 
t_ex_ms = t_ex * 1e3
t_r_ms = t_r * 1e3
speedup = t_ex / t_r
print(f"  Real S&P 500 ({T}x{N}): exact {t_ex_ms:8.1f} ms | rSVD {t_r_ms:7.1f} ms | speedup {speedup:5.1f}x") 
