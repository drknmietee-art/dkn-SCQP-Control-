function [xbest, fbest, hist] = pso(fun, lb, ub, npart, niter, seed, verbose)
%PSO  Particle swarm optimisation, base MATLAB only.
%   Linearly decaying inertia, velocity clamped to 20% of the search range.
if nargin < 6 || isempty(seed), seed = 0; end
if nargin < 7, verbose = true; end
rng(seed);
lb = lb(:).';  ub = ub(:).';  d = numel(lb);
X  = lb + (ub-lb).*rand(npart,d);
V  = 0.1*(ub-lb).*(2*rand(npart,d)-1);
Vmax = 0.2*(ub-lb);
F  = arrayfun(@(i) fun(X(i,:)), 1:npart).';
Pb = X;  Fp = F;
[fbest, ib] = min(F);  xbest = X(ib,:);
hist = zeros(niter,1);
for it = 1:niter
    w  = 0.9 - 0.5*(it-1)/max(niter-1,1);
    r1 = rand(npart,d);  r2 = rand(npart,d);
    V  = w*V + 1.5*r1.*(Pb-X) + 1.5*r2.*(xbest-X);
    V  = min(max(V,-Vmax),Vmax);
    X  = min(max(X+V, lb), ub);
    F  = arrayfun(@(i) fun(X(i,:)), 1:npart).';
    imp = F < Fp;  Pb(imp,:) = X(imp,:);  Fp(imp) = F(imp);
    [fb, ib] = min(Fp);
    if fb < fbest, fbest = fb; xbest = Pb(ib,:); end
    hist(it) = fbest;
    if verbose && mod(it,5)==0
        fprintf('     iter %3d   best = %.6f\n', it, fbest);
    end
end
end
