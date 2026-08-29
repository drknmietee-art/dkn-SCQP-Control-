function y = ou_path(ou, N, rngstream)
%OU_PATH  Generate one Ornstein-Uhlenbeck sample path of length N.
%
%   y = ou_path(ou, N)              uses the global RNG
%   y = ou_path(ou, N, rngstream)   uses a supplied RandStream (reproducibility)
%
%   Exact discretisation of the OU SDE at step ou.Ts:
%       y(k+1) = a*y(k) + b*e(k),   e ~ N(0,1)
%   with a = exp(-Ts/tau_c) and b = sigma_s*sqrt(1-a^2), so the sampled process
%   is stationary with std sigma_s for any Ts (no discretisation bias).

if nargin < 3 || isempty(rngstream)
    e = randn(N,1);
else
    e = randn(rngstream, N, 1);
end

y = zeros(N,1);
y(1) = ou.sigma_s * e(1);                 % start from the stationary distribution
for k = 1:N-1
    y(k+1) = ou.a*y(k) + ou.b*e(k+1);
end
end
