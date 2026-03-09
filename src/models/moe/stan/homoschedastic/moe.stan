/* definition of the input data */
data {
    // dimensions
    int<lower = 1> N;   // number of datapoints
    int<lower = 2> M;   // number of experts
    int<lower = 1> P;   // number of features
    int<lower = 1> Q;   // number of embeddings
    int<lower = 1> T;   // number of test datapoints

    // training observations
    matrix[N, P] x;     // covariates
    matrix[N, Q] phi_x; // embeddings of covariates
    vector[N] y;        // outputs

    // test data
    matrix[T, P] v;     // test covariates
    matrix[T, Q] phi_v; // test embeddings of covariates
    vector[T] w;        // test outputs

    // prior hyperparameters
    matrix[M, P] theta_means;
    matrix<lower = 0>[M, P] theta_sigmas;
    vector[M] sigmas_log_means;
    vector[M] sigmas_log_sigmas;
    matrix[M, Q] alphas_coef_means;
    matrix<lower = 0>[M, Q] alphas_coef_sigmas;
}

/* auxiliary variables */
transformed data {
    // since the softmax is invariant to scaling, we fix one of the entries to zero to avoid unidentifiability
    row_vector[Q] zeros = rep_row_vector(0, Q);
}

/* definition of model parameters */
parameters {
    // training variables
    matrix[M, P - 1] thetas_coef;
    ordered[M] thetas_bias;
    vector<lower=0>[M] sigmas;

    // alpha (mixture gating)
    matrix[M - 1, Q] alphas_raw_coef;
}

/* nonlinear parameter transformations and links */
transformed parameters {
    // means of the dirichlet components
    matrix[M, Q] alphas_coef = append_row(alphas_raw_coef, zeros);
    matrix[M, P] thetas = append_col(thetas_bias, thetas_coef);
}

/* definition of the model */
// todo: separate priors for bias and coefficients
model {
    // priors - gating
    for (i in 1:M-1) {
        for (j in 1:Q) {
            alphas_coef[i, j] ~ logistic(alphas_coef_means[i, j], alphas_coef_sigmas[i, j]);
        }
   }

    // priors - experts
    for (i in 1:M) {
        sigmas[i] ~ lognormal(sigmas_log_means[i], sigmas_log_sigmas[i]);
        for (j in 1:P) {
            thetas[i, j] ~ normal(theta_means[i, j], theta_sigmas[i, j]);
        }
    }

    // likelihood
    for (n in 1:N) {
        vector[M] lpdfs;
        for (m in 1:M) {
            lpdfs[m] = normal_lpdf(y[n] | thetas[m] * x[n]', sigmas[m]);
        }
        // log_softmax_alphas is equivalent to log(softmax(alphas_coef * phi_x[n]'))
        vector[M] alpha_scores = alphas_coef * phi_x[n]';
        vector[M] log_softmax_alphas;
        real alpha_scores_lse = log_sum_exp(alpha_scores);
        for (m in 1:M) {
            log_softmax_alphas[m] = alpha_scores[m] - alpha_scores_lse;
        }
        target += log_sum_exp(log_softmax_alphas + lpdfs);
    }
}

/* quantities we need to store in order to compute WAIC */
generated quantities {
    // train log-likelihood (for WAIC and PSIS-LOO)
    vector[N] log_lik;

    for (n in 1:N) {
        vector[M] train_lpdfs;
        for (m in 1:M) {
            train_lpdfs[m] = normal_lpdf(y[n] | thetas[m] * x[n]', sigmas[m]);
        }
        vector[M] alpha_scores = alphas_coef * phi_x[n]';
        vector[M] log_softmax_alphas;
        real alpha_scores_lse = log_sum_exp(alpha_scores);
        for (m in 1:M) {
            log_softmax_alphas[m] = alpha_scores[m] - alpha_scores_lse;
        }
        log_lik[n] = log_sum_exp(log_softmax_alphas + train_lpdfs);
    }

    // test log-likelihood (for LPPD)
    vector[T] log_lik_test;

    for (t in 1:T) {
        vector[M] test_lpdfs;
        for (m in 1:M) {
            test_lpdfs[m] = normal_lpdf(w[t] | thetas[m] * v[t]', sigmas[m]);
        }
        vector[M] alpha_scores = alphas_coef * phi_v[t]';
        vector[M] log_softmax_alphas;
        real alpha_scores_lse = log_sum_exp(alpha_scores);
        for (m in 1:M) {
            log_softmax_alphas[m] = alpha_scores[m] - alpha_scores_lse;
        }
        log_lik_test[t] = log_sum_exp(log_softmax_alphas + test_lpdfs);
    }
}
