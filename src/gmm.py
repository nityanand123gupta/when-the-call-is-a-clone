"""Diagonal-covariance GMM with EM, running on the GPU.

Same algorithm sklearn's GaussianMixture implements, moved to torch because
the official ASVspoof baseline uses 512 components over frame-level features:
fitting touches millions of frames and scoring the eval split touches ~18M,
which is hours of CPU time per feature family and seconds on the GPU.

This is an implementation detail, not a methodological one — the model, the
component count and the likelihood-ratio scoring all follow the baseline.
"""
import numpy as np
import torch

LOG_2PI = float(np.log(2.0 * np.pi))


class DiagGMM:
    def __init__(self, n_components=512, n_iter=100, tol=1e-4,
                 reg_covar=1e-6, seed=1337, device=None, verbose=False):
        self.k = n_components
        self.n_iter = n_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.seed = seed
        self.verbose = verbose
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.means_ = self.vars_ = self.log_weights_ = None

    # -- internals ---------------------------------------------------------
    def _log_prob(self, X):
        """(n, d) -> (n, k) log N(x | mu_j, diag var_j) + log w_j."""
        # expand ||(x-mu)||^2 / var  as  x^2/var - 2 x mu/var + mu^2/var
        inv = 1.0 / self.vars_                                  # (k, d)
        log_det = torch.log(self.vars_).sum(1)                  # (k,)
        quad = (X * X) @ inv.T - 2.0 * X @ (self.means_ * inv).T \
            + (self.means_ * self.means_ * inv).sum(1)
        d = X.shape[1]
        return self.log_weights_ - 0.5 * (d * LOG_2PI + log_det + quad)

    def _init_params(self, X):
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        n, d = X.shape
        # random_from_data init: distinct random points as means. Cheap and
        # stable at k=512; k-means init would dominate the fit time.
        idx = torch.randperm(n, generator=g)[:self.k].to(X.device)
        self.means_ = X[idx].clone()
        var = X.var(dim=0, unbiased=False) + self.reg_covar
        self.vars_ = var.expand(self.k, d).clone()
        self.log_weights_ = torch.full((self.k,), -np.log(self.k),
                                       device=X.device, dtype=X.dtype)

    # -- public API --------------------------------------------------------
    def fit(self, X, batch=200_000):
        X = self._to_tensor(X)
        n, d = X.shape
        self._init_params(X)

        prev = -np.inf
        for it in range(self.n_iter):
            # accumulate sufficient statistics in batches to bound memory
            Nk = torch.zeros(self.k, device=X.device, dtype=X.dtype)
            Sx = torch.zeros(self.k, d, device=X.device, dtype=X.dtype)
            Sxx = torch.zeros(self.k, d, device=X.device, dtype=X.dtype)
            total_ll = 0.0

            for s in range(0, n, batch):
                xb = X[s:s + batch]
                lp = self._log_prob(xb)                       # (b, k)
                ll = torch.logsumexp(lp, dim=1)               # (b,)
                total_ll += float(ll.sum())
                resp = torch.exp(lp - ll[:, None])            # (b, k)
                Nk += resp.sum(0)
                Sx += resp.T @ xb
                Sxx += resp.T @ (xb * xb)

            Nk = Nk.clamp_min(1e-10)
            self.means_ = Sx / Nk[:, None]
            self.vars_ = (Sxx / Nk[:, None]
                          - self.means_ ** 2).clamp_min(self.reg_covar)
            self.log_weights_ = torch.log(Nk / n)

            mean_ll = total_ll / n
            if self.verbose and (it % 10 == 0 or it == self.n_iter - 1):
                print(f"      iter {it:3d}  mean log-lik {mean_ll:.4f}")
            if abs(mean_ll - prev) < self.tol:
                if self.verbose:
                    print(f"      converged at iter {it} "
                          f"(delta {abs(mean_ll-prev):.2e})")
                break
            prev = mean_ll
        self.n_iter_run_ = it + 1
        return self

    def score_samples(self, X, batch=100_000):
        """Per-sample log p(x). Returns a numpy array.

        Batched because the intermediate (batch, n_components) log-prob
        matrix is the memory high-water mark: at 512 components a 200k batch
        is ~400 MB before temporaries, which is enough to exhaust an 8 GB
        card once a few models are already resident.
        """
        X = self._to_tensor(X)
        out = torch.empty(X.shape[0], device=X.device, dtype=X.dtype)
        for s in range(0, X.shape[0], batch):
            out[s:s + batch] = torch.logsumexp(
                self._log_prob(X[s:s + batch]), dim=1)
        return out.cpu().numpy()

    def free(self):
        """Drop GPU tensors held by this model."""
        self.means_ = self.vars_ = self.log_weights_ = None
        return self

    def _to_tensor(self, X):
        if torch.is_tensor(X):
            return X.to(self.device, torch.float32)
        return torch.as_tensor(np.ascontiguousarray(X, dtype=np.float32),
                               device=self.device)

    def state(self):
        return dict(means=self.means_.cpu().numpy(),
                    vars=self.vars_.cpu().numpy(),
                    log_weights=self.log_weights_.cpu().numpy())

    def load(self, st, device=None):
        self.device = device or self.device
        self.means_ = torch.as_tensor(st["means"], device=self.device)
        self.vars_ = torch.as_tensor(st["vars"], device=self.device)
        self.log_weights_ = torch.as_tensor(st["log_weights"],
                                            device=self.device)
        self.k = self.means_.shape[0]
        return self


if __name__ == "__main__":
    # Recover a known 3-cluster mixture: means should come back, and the
    # likelihood ratio between a matched and a mismatched model should be
    # positive on data drawn from the matched one.
    rng = np.random.default_rng(0)
    true_mu = np.array([[0, 0], [6, 6], [-6, 5]], dtype=np.float32)
    X = np.vstack([rng.normal(m, 1.0, (4000, 2)) for m in true_mu]).astype(np.float32)

    g = DiagGMM(n_components=3, n_iter=200, seed=0, verbose=True).fit(X)
    found = np.sort(g.state()["means"], axis=0)
    print("recovered means:\n", np.round(found, 2))
    print("true means:\n", np.sort(true_mu, axis=0))
    err = np.abs(found - np.sort(true_mu, axis=0)).max()
    print(f"max mean error: {err:.3f}  -> {'OK' if err < 0.5 else 'FAIL'}")

    other = DiagGMM(n_components=3, n_iter=100, seed=1).fit(
        rng.normal(20, 1.0, (8000, 2)).astype(np.float32))
    llr = g.score_samples(X).mean() - other.score_samples(X).mean()
    print(f"mean LLR (matched - mismatched) = {llr:.1f}  "
          f"-> {'OK' if llr > 0 else 'FAIL'}")

    if torch.cuda.is_available():
        import time
        big = rng.normal(0, 1, (300_000, 60)).astype(np.float32)
        t = time.time()
        DiagGMM(n_components=512, n_iter=10, seed=0).fit(big)
        print(f"\n512 comps, 300k x 60-dim, 10 EM iters: {time.time()-t:.1f}s on GPU")
