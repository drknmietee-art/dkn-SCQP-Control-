function fs = oustaloup(alpha, wb, wh, N)
%OUSTALOUP  Rational approximation of the fractional operator s^alpha.
%
%   fs = oustaloup(alpha, wb, wh, N)
%
%   Approximates s^alpha on the frequency band [wb, wh] by the standard
%   Oustaloup recursive filter of order 2N+1,
%       s^alpha ~ K * prod_{k=-N}^{N} (s + w'_k)/(s + w_k)
%   with
%       w'_k = wb (wh/wb)^{(k+N+(1-alpha)/2)/(2N+1)}
%       w_k  = wb (wh/wb)^{(k+N+(1+alpha)/2)/(2N+1)}
%       K    = wh^alpha
%   Valid for alpha in (-1,1); the FOPID baseline restricts lambda,mu to
%   (0.1,0.99) so this always holds.
%
%   The filter is stored as a cascade of first-order sections, each realised
%   in state space and advanced by EXACT zero-order-hold discretisation in
%   FRAC_STEP. No Control System Toolbox is required.

if nargin < 2 || isempty(wb), wb = 1e-3; end
if nargin < 3 || isempty(wh), wh = 1e3;  end
if nargin < 4 || isempty(N),  N  = 5;    end

k  = (-N:N)';
r  = wh/wb;
zk = wb * r.^((k + N + (1-alpha)/2)/(2*N+1));   % zeros
pk = wb * r.^((k + N + (1+alpha)/2)/(2*N+1));   % poles

fs.alpha = alpha;
fs.z = zk;  fs.p = pk;
fs.K = wh^alpha;
fs.n = numel(pk);
fs.x = zeros(fs.n,1);           % section states
fs.Ts = [];  fs.ad = [];  fs.bd = [];
end
