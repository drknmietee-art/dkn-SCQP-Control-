function M = run_episode(ctrl, W, P, opts)
%RUN_EPISODE  Common closed-loop harness for every controller in the study.
%
%   M = run_episode(ctrl, W, P, opts)
%
%   ctrl.step   handle [a,cs] = step(x_used, cs, P) returning the PROPOSED action
%   ctrl.state  initial controller state
%   W           N x 3 disturbance sequence [dPL, dPpv, dPwt]
%   opts fields (all optional):
%     .trigger   'none' (periodic) | 'norm' | 'fidelity'          default 'none'
%     .delta,.delta0   triggering thresholds
%     .normthr   threshold for the norm trigger
%     .filter    true to apply the CLF safety filter                default false
%     .C         CLF struct from build_clf (required if .filter)
%     .softpen   true to only MEASURE the CLF violation without correcting
%                (used for the soft-penalty baseline)               default false
%     .delay_steps  measurement delay in control periods            default 0
%     .what_bound   record Vdot vs bound                            default true
%
%   Using one harness for baselines, the classical agents and the quantum agent
%   guarantees that every controller is scored on identical dynamics, identical
%   disturbances and identical metrics.

if nargin < 4, opts = struct(); end
g = @(f,d) getfielddef(opts,f,d);
trig   = g('trigger','none');
delta  = g('delta',0.01);   delta0 = g('delta0',1e-4);
normthr= g('normthr',0.05);
usefilt= g('filter',false);
softpen= g('softpen',false);
use_w  = g('use_w',false);
attack = g('attack',[]);
nd     = g('delay_steps',0);
C      = g('C',[]);

N  = size(W,1);
X  = zeros(N+1,P.nx);  U = zeros(N,P.nu);  A = zeros(N,P.nu);
ev = false(N,1);       Vd = zeros(N,1);    Vb = zeros(N,1);
infeas = 0;  active = 0;

x  = zeros(P.nx,1);  xk = x;  aux = [];  cs = ctrl.state;
buf = zeros(P.nx, max(nd,1)+1);           % measurement delay line

for k = 1:N
    % ---- delayed measurement -------------------------------------------
    buf = [x, buf(:,1:end-1)];
    xm  = buf(:, min(nd+1, size(buf,2)));

    % ---- false-data injection on the transmitted channel ------------------
    if ~isempty(attack), xm = attack(xm, k); end

    % ---- triggering ------------------------------------------------------
    switch trig
        case 'fidelity'
            fire = fidelity_trigger(xm, xk, delta, delta0, P);
        case 'norm'
            fire = norm((xm-xk)./P.xscale(:)) >= normthr;
        otherwise
            fire = true;
    end
    if fire || k == 1, xk = xm; ev(k) = true; end

    % ---- proposed action -------------------------------------------------
    [a, cs] = ctrl.step(xk, cs, P);
    a = min(max(a(:), P.umin(:)), P.umax(:));
    A(k,:) = a.';

    % ---- safety filter ---------------------------------------------------
    w = W(k,:).';
    if usefilt && ~isempty(C)
        [u, o] = safety_filter(xk, a, w, C, P, use_w);
        active = active + o.active;
        infeas = infeas + ~o.feasible;
    else
        u = a;
    end
    U(k,:) = u.';

    % ---- record the Lyapunov decrease actually achieved -------------------
    if ~isempty(C)
        V  = x.'*C.P*x;
        Vd(k) = 2*x.'*C.P*(P.A*x + P.B*u + P.E*w);
        Vb(k) = -C.c*V + C.sigma*(w.'*w);
    end

    [x, aux] = plant_step(x, u, w, P, aux);
    X(k+1,:) = x.';
    if ~isfinite(x(1)) || abs(x(1)) > 5, break; end     % diverged
end

% ---- metrics -------------------------------------------------------------
n  = min(k, N);
df = X(1:n+1,1);
t  = (0:n).'*P.Ts;
M.X = X(1:n+1,:);  M.U = U(1:n,:);  M.A = A(1:n,:);  M.t = t;
M.diverged = (n < N) || ~isfinite(df(end));
M.IAE   = sum(abs(df))*P.Ts;
M.ISE   = sum(df.^2)*P.Ts;
M.ITAE  = sum(t.*abs(df))*P.Ts;
M.nadir = min(df);
M.peak  = max(df);
M.rocof = max(abs(diff(df))/P.Ts);
M.settle = settling_time(t, df, 0.02);
M.ntrans = sum(ev(1:n));
M.transfrac = M.ntrans/n;
ei = find(ev(1:n));
M.iet = diff(ei)*P.Ts;
M.iet_min = min([M.iet; inf]);
M.active_frac = active/max(n,1);
M.infeas_frac = infeas/max(n,1);
if ~isempty(C)
    M.viol_frac = mean(Vd(1:n) > Vb(1:n) + 1e-9);
    M.Vd = Vd(1:n);  M.Vb = Vb(1:n);
    M.softpen_used = softpen;
else
    M.viol_frac = NaN;
end
end

% ======================================================================
function v = getfielddef(s,f,d)
if isfield(s,f) && ~isempty(s.(f)), v = s.(f); else, v = d; end
end

function ts = settling_time(t, df, band)
% last instant at which |df| leaves the band
idx = find(abs(df) > band, 1, 'last');
if isempty(idx), ts = 0; else, ts = t(min(idx+1,numel(t))); end
end
