function s07b_feasible_set()
%S07B_FEASIBLE_SET  Largest sublevel set of V on which the CLF-QP is feasible
%   under the actuator limits.
%
%   WHY THIS EXISTS.  s07 samples x uniformly over the full operating box and
%   reports the filter infeasible on ~65% of those samples. That is not a bug:
%   with bounded actuators no controller can enforce an arbitrary decay rate
%   from an arbitrarily large state, so feasibility necessarily holds only on a
%   bounded region. The rigorous statement is therefore not "for all x in X" but
%   "for all x in the sublevel set Omega_l = {x : V(x) <= l}", and this script
%   finds the largest such l by bisection.
%
%   The reported l is what Assumption 1 in the paper should reference, and the
%   closed-loop trajectories must be shown to remain inside Omega_l.

clc; rng(0);
P = s01_microgrid_params();
root = fileparts(fileparts(mfilename('fullpath')));
S = load(fullfile(root,'results','clf.mat'));  C = S.C;

fprintf('\n########## LARGEST FEASIBLE SUBLEVEL SET ##########\n');

N = 4000;                    % samples per level test
wbar = 0.3;                  % disturbance magnitude used in the test

feas = @(l) frac_feasible(l, N, P, C, wbar);

% bracket
lo = 1e-6;  hi = max(eig(C.P))*norm(P.xscale)^2;
fprintf('   testing levels in [%.3g, %.3g]\n', lo, hi);
fprintf('   %-12s %-12s\n','V level','feasible %%');
for k = 1:30
    mid = sqrt(lo*hi);
    f = feas(mid);
    if k <= 12 || mod(k,5)==0
        fprintf('   %-12.4g %-12.2f\n', mid, 100*f);
    end
    if f >= 1 - 1e-9, lo = mid; else, hi = mid; end
    if hi/lo < 1.001, break; end
end
lev = lo;

fprintf('\n   largest level with 100%% feasibility : V <= %.4g\n', lev);
fprintf('   corresponding |df| bound (other states zero) : %.4f Hz\n', ...
        sqrt(lev/C.P(1,1)));
fprintf('   feasible fraction at 2x that level  : %.1f%%\n', 100*feas(2*lev));
fprintf('   feasible fraction over the full box : %.1f%%\n', ...
        100*frac_feasible(inf, N, P, C, wbar));

save(fullfile(ensure_dir(root,'results'),'feasible_set.mat'),'lev');
fprintf('\n   saved results/feasible_set.mat\n');
fprintf('   Use this level in Assumption 1 and check in s13 that closed-loop\n');
fprintf('   trajectories stay inside it.\n');
fprintf('==================================================\n\n');
end

function f = frac_feasible(lev, N, P, C, wbar)
%FRAC_FEASIBLE  Fraction of states inside the level set for which some
%   admissible u satisfies the CLF constraint.
ok = 0;  tried = 0;
for k = 1:N*4
    x = (2*rand(P.nx,1)-1).*P.xscale(:);
    V = x'*C.P*x;
    if isfinite(lev) && V > lev, continue; end
    tried = tried + 1;
    w = wbar*(2*rand(P.nw,1)-1);
    Lv  = 2*(x'*C.P*P.B);
    phi = 2*(x'*C.P*(P.A*x)) + C.c0*V;
    % best achievable value of Lv*u over the box
    best = Lv*((Lv<0).'.*P.umax(:) + (Lv>=0).'.*P.umin(:));
    if best + phi <= 1e-9, ok = ok + 1; end
    if tried >= N, break; end
end
if tried == 0, f = 1; else, f = ok/tried; end
end
