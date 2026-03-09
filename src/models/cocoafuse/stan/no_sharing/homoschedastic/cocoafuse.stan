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
    matrix[M, Q] gammas_coef_means;
    matrix<lower = 0>[M, Q] gammas_coef_sigmas;

    // competitive/collaborative behaviour (requires a nonlinear embedding of x)
    vector[Q] betas_coef_means;
    vector<lower = 0>[Q] betas_coef_sigmas;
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

    // beta (top-level/behaviour gating)
    vector[Q] betas_coef;

    // alpha (mixture gating)
    matrix[M - 1, Q] alphas_raw_coef;
    matrix[M - 1, Q] gammas_raw_coef;
}

/* nonlinear parameter transformations and links */
transformed parameters {
    // means of the dirichlet components
    // todo: find more elegant and convenient way to do this
    matrix[M, Q] alphas_coef = append_row(alphas_raw_coef, zeros);
    matrix[M, Q] gammas_coef = append_row(gammas_raw_coef, zeros);
    matrix[M, P] thetas = append_col(thetas_bias, thetas_coef);
}

/* definition of the model */
// todo: separate priors for bias and coefficients
model {
    // priors - gatings
    for (i in 1:Q) {
        betas_coef[i] ~ logistic(betas_coef_means[i], betas_coef_sigmas[i]);
    }
    for (i in 1:M-1) {
        for (j in 1:Q) {
            alphas_coef[i, j] ~ logistic(alphas_coef_means[i, j], alphas_coef_sigmas[i, j]);
            gammas_coef[i, j] ~ logistic(gammas_coef_means[i, j], gammas_coef_sigmas[i, j]);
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
    // the log-likelihood here is made up of two components (summed over all instances in the training set):
    for (n in 1:N) {
        // competitive term in the likelihood
        // TODO: check if a different expression can be used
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
        real comp_log_loss = log_sum_exp(log_softmax_alphas + lpdfs);

        // collaborative term in the likelihood - here we fuse the parameters of individual experts
        vector[M] sigmas_sq = square(sigmas);
        real coll_log_loss = normal_lpdf(y[n] | softmax(gammas_coef * phi_x[n]')' * thetas * x[n]', sqrt(softmax(gammas_coef * phi_x[n]')' * sigmas_sq));

        // combining the contributions
        real log_beta = -log1p_exp(-phi_x[n] * betas_coef);
        real log1m_beta = -log1p_exp(phi_x[n] * betas_coef);
        target += log_sum_exp(log_beta + comp_log_loss, log1m_beta + coll_log_loss);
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
        real train_comp_log_loss = log_sum_exp(log_softmax_alphas + test_lpdfs);

        // collaborative term in the likelihood
        // here we fuse the parameters of individual experts
        vector[M] sigmas_sq = square(sigmas);
        real train_coll_log_loss = normal_lpdf(y[n] | softmax(gammas_coef * phi_x[n]')' * thetas * x[n]', sqrt(softmax(gammas_coef * phi_x[n]')' * sigmas_sq));

        // combining the contributions
        real log_beta = -log1p_exp(-phi_x[n] * betas_coef);
        real log1m_beta = -log1p_exp(phi_x[n] * betas_coef);
        log_lik[n] = log_sum_exp(log_beta + train_comp_log_loss, log1m_beta + train_coll_log_loss);
    }

    // test log-likelihood (for LPPD)
    vector[T] log_lik_test;

    for (t in 1:T) {
        // competitive term in the likelihood (same trick as above)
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
        real test_comp_log_loss = log_sum_exp(log_softmax_alphas + train_lpdfs);

        // collaborative term in the likelihood
        // here we fuse the parameters of individual experts
        vector[M] sigmas_sq = square(sigmas);
        real test_coll_log_loss = normal_lpdf(w[t] | softmax(gammas_coef * phi_v[t]')' * thetas * v[t]', sqrt(softmax(gammas_coef * phi_v[t]')' * sigmas_sq));

        // combining the contributions
        real log_beta = -log1p_exp(-phi_v[t] * betas_coef);
        real log1m_beta = -log1p_exp(phi_v[t] * betas_coef);
        log_lik_test[t] = log_sum_exp(log_beta + test_comp_log_loss, log1m_beta + test_coll_log_loss);
    }
}
