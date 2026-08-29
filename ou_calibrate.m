function ou = ou_calibrate(s15, Ts, alpha, tau_c)
%OU_CALIBRATE  Calibrate an Ornstein-Uhlenbeck fluctuation process from
%              coarse-resolution (15-min) field data.
%
%   ou = ou_calibrate(s15, Ts, alpha, tau_c)
%
%   THE PROBLEM.  Load frequency control lives on a seconds timescale, but open
%   TSO data is published at 15-minute resolution. We therefore do NOT claim the
%   data resolves second-scale variability. Instead we use it to calibrate a
%   fluctuation model under two explicitly declared assumptions.
%
%   INPUTS
%     s15    std. dev. of 15-min increments measured from the real data [pu]
%     Ts     target fine resolution [s]
%     alpha  sub-resolution scaling exponent: std of increments over lag dt is
%            assumed to scale as  s(dt) = s15 * (dt/900)^alpha.
%            alpha = 0.5 corresponds to random-walk (Brownian) scaling and is the
%            default; the paper reports a sensitivity study over alpha.
%     tau_c  fluctuation correlation time [s], taken from the literature for the
%            relevant resource (declared, not fitted).
%
%   METHOD.  For an OU process with stationary std sigma_s and correlation time
%   tau_c, the variance of increments over a lag d is
%       Var[y(t+d) - y(t)] = 2*sigma_s^2*(1 - exp(-d/tau_c)).
%   We choose sigma_s so this matches the extrapolated target s(Ts):
%       sigma_s = s(Ts) / sqrt( 2*(1 - exp(-Ts/tau_c)) ).
%
%   Exactly one quantity (sigma_s) is fitted; alpha and tau_c are declared. The
%   calling script verifies the result numerically at BOTH Ts and 900 s.

if nargin < 3 || isempty(alpha), alpha = 0.5;  end
if nargin < 4 || isempty(tau_c), tau_c = 60.0; end

s_Ts = s15 * (Ts/900)^alpha;                        % extrapolated target
denom = 2*(1 - exp(-Ts/tau_c));
sigma_s = s_Ts / sqrt(max(denom, eps));

ou = struct();
ou.s15     = s15;
ou.Ts      = Ts;
ou.alpha   = alpha;
ou.tau_c   = tau_c;
ou.s_Ts    = s_Ts;
ou.sigma_s = sigma_s;                                % stationary std [pu]
ou.a       = exp(-Ts/tau_c);                         % AR(1) coefficient
ou.b       = sigma_s*sqrt(1 - ou.a^2);               % AR(1) innovation std
end
