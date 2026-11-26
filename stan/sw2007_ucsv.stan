
// Stock-Watson (2007) UC-SV model.
//   pi_t = tau_t + eta_t,   eta_t ~ N(0, exp(h_eta_t))
//   tau_t = tau_{t-1} + eps_t, eps_t ~ N(0, exp(h_eps_t))
//   h_t = h_{t-1} + nu_t,   nu_t ~ N(0, gamma)  => s.d. gamma_sd = sqrt(gamma)
// All three random walks are non-centred for sampling efficiency.
data {
  int<lower=1> T;
  vector[T] y;
  real<lower=0> gamma_sd;
}
parameters {
  real h_eps0;
  real h_eta0;
  vector[T-1] z_eps;
  vector[T-1] z_eta;
  real tau0;
  vector[T-1] z_tau;
}
transformed parameters {
  vector[T] h_eps;
  vector[T] h_eta;
  vector[T] tau;
  h_eps[1] = h_eps0;
  h_eta[1] = h_eta0;
  for (t in 2:T) {
    h_eps[t] = h_eps[t-1] + gamma_sd * z_eps[t-1];
    h_eta[t] = h_eta[t-1] + gamma_sd * z_eta[t-1];
  }
  tau[1] = tau0;
  for (t in 2:T)
    tau[t] = tau[t-1] + exp(0.5 * h_eps[t]) * z_tau[t-1];
}
model {
  h_eps0 ~ normal(0, 10);
  h_eta0 ~ normal(0, 10);
  z_eps ~ std_normal();
  z_eta ~ std_normal();
  tau0 ~ normal(0, 10);
  z_tau ~ std_normal();
  y ~ normal(tau, exp(0.5 * h_eta));
}
generated quantities {
  vector[T] sigma_eps = exp(0.5 * h_eps);
  vector[T] sigma_eta = exp(0.5 * h_eta);
  vector[T] theta;
  for (t in 1:T) {
    real q = exp(h_eta[t]) / (exp(h_eps[t]) + 2 * exp(h_eta[t]));
    theta[t] = (1 - sqrt(fmax(0, 1 - 4 * square(q)))) / (2 * q);
  }
}
