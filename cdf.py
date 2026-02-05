#Author: Jie Zhou
#Assistant Professor
#Department of Mathematics and Computer Science.
#Affiliation: Southern Arkansas University, Magnolia, USA
#Date: Feb 5th, 2026
#All copyrights reserved with the author.

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score

def mle_uniform_support(Z, known_support=(0.0, 1.0), estimate_support=False):
    """
    Uniform MLE.
    If estimate_support=False, treat (0,1) as known -> classical simple case.
    If estimate_support=True, MLE for Uniform(a,b) is (min Z, max Z).
    """
    if not estimate_support:
        a, b = known_support
    else:
        a, b = float(np.min(Z)), float(np.max(Z))
        # avoid degenerate interval
        if b - a < 1e-12:
            b = a + 1e-12
    return a, b

def cdf_score_uniform(x, a, b):
    """CDF of Uniform(a,b), clipped."""
    x = np.asarray(x)
    u = (x - a) / (b - a)
    return np.clip(u, 0.0, 1.0)

def knn_distance_1d(Z, x_eval, k=5):
    """
    kNN distance score in 1D: distance to k-th nearest neighbor in Z.
    Larger => more anomalous.
    """
    Z = np.asarray(Z).reshape(-1, 1)
    x_eval = np.asarray(x_eval).reshape(-1, 1)
    nbrs = NearestNeighbors(n_neighbors=k).fit(Z)
    dists, _ = nbrs.kneighbors(x_eval)
    return dists[:, -1]

def auc_against_fixed_outliers(score_in, score_out):
    """Outliers labeled 1, inliers labeled 0."""
    y = np.concatenate([np.zeros_like(score_in), np.ones_like(score_out)])
    s = np.concatenate([score_in, score_out])
    return roc_auc_score(y, s)

def simulate_theorem2_unif(
    reps=2000,
    n=40,                # sample size for Z
    n_test=4000,         # Monte Carlo for Xin in AUC probability
    outliers=(0.8,),     # fixed outlier set O
    k=5,                 # kNN parameter
    estimate_support=False,
    seed=0
):
    rng = np.random.default_rng(seed)
    O = np.array(outliers, dtype=float)
    m = len(O)

    auc_cdf_list = []
    auc_knn_list = []
    misorder_prob_list = []  # for j* = 0

    for _ in range(reps):
        # Random sample Z ~ f^n
        Z = rng.uniform(0.0, 1.0, size=n)

        # Independent inlier draws for AUC probability
        Xin = rng.uniform(0.0, 1.0, size=n_test)

        # --- CDF score ---
        a_hat, b_hat = mle_uniform_support(Z, estimate_support=estimate_support)
        s_cdf_in = cdf_score_uniform(Xin, a_hat, b_hat)
        s_cdf_out = cdf_score_uniform(O, a_hat, b_hat)

        # --- kNN score ---
        s_knn_in = knn_distance_1d(Z, Xin, k=k)
        s_knn_out = knn_distance_1d(Z, O, k=k)

        # AUCs
        auc_cdf_list. append(auc_against_fixed_outliers(s_cdf_in, s_cdf_out))
        
        auc_knn_list. append(auc_against_fixed_outliers(s_knn_in, s_knn_out))

        # Misordering probability:
        # event: o > Xin AND T_np(o;Z) <= T_np(Xin;Z)
        o = O[0]
        event = (o > Xin) & (s_knn_out[0] <= s_knn_in)
        misorder_prob_list.append(event.mean())

    def mean_std(x):
        x = np.asarray(x, float)
        return x.mean(), x.std(ddof=1)

    return {
        "AUC_CDF_mean,std": mean_std(auc_cdf_list),
        "AUC_kNN_mean,std": mean_std(auc_knn_list),
        "misorder_prob_mean,std": mean_std(misorder_prob_list),
        "settings": {
            "reps": reps,
            "n": n,
            "n_test": n_test,
            "outliers": outliers,
            "k": k,
            "estimate_support": estimate_support
        }
    }

if __name__ == "__main__":
    res = simulate_theorem2_unif(
        reps=1500,
        n=40,
        n_test=4000,
        outliers=(0.8,),
        k=5,
        estimate_support=False,
        seed=1
    )
    print(res["settings"])
    print("CDF AUC (mean,std):", res["AUC_CDF_mean,std"])
    print("kNN AUC (mean,std):", res["AUC_kNN_mean,std"])
    print("misordering prob for j*=0 (mean,std):", res["misorder_prob_mean,std"])