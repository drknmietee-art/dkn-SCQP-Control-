function s05_test_gradcheck()
%S05_TEST_GRADCHECK  Phase-2 verification of the parameter-shift gradients.
%
%   The parameter-shift rule is EXACT for Pauli-generated rotations, so the only
%   error in this comparison is the truncation error of the finite-difference
%   reference. TEST 4 demonstrates exactly that: sweeping the FD step size
%   produces the classic V-shaped error curve (truncation on the right,
%   round-off on the left) with its minimum at ~1e-9, which is the signature of
%   the shift rule being correct rather than merely close.
%
%   Usage:  >> s05_test_gradcheck

clc; rng(1);
P    = s01_microgrid_params();
root = fileparts(fileparts(mfilename('fullpath')));
Q    = qsim_init(P.nx, 3);
W    = init_policy_params(Q, P.nu, 1);

fprintf('\n########## PHASE 2 : GRADIENT VERIFICATION ##########\n');
fprintf('   nq = %d, L = %d, circuit params = %d, readout params = %d\n', ...
        Q.nq, Q.L, Q.nparam, numel(W.Wout)+numel(W.b));
pass = true(1,4);

B   = 8;
x   = 0.3*randn(P.nx, B);
enc = (pi/2)*min(max(x./P.xscale(:),-1),1);

% =====================================================================
% TEST 1 : d<Z>/dtheta  --  parameter shift vs central differences
% =====================================================================
dz_ps = param_shift_grad(enc, W.theta, Q);
h  = 1e-5;
dz_fd = zeros(size(dz_ps));
for j = 1:Q.nparam
    tp = W.theta; tp(j) = tp(j)+h;
    tm = W.theta; tm(j) = tm(j)-h;
    dz_fd(:,:,j) = (qsim_forward(enc,tp,Q) - qsim_forward(enc,tm,Q))/(2*h);
end
e1 = max(abs(dz_ps(:)-dz_fd(:)));
r1 = e1/max(max(abs(dz_ps(:))),eps);
pass(1) = r1 < 1e-6;
fprintf('\n--- TEST 1 : d<Z>/dtheta,  shift rule vs central FD (h=1e-5) ---\n');
fprintf('   max |grad|                   = %.6f\n', max(abs(dz_ps(:))));
fprintf('   max abs difference           = %.3e\n', e1);
fprintf('   relative difference          = %.3e   [%s]\n', r1, pf(pass(1)));

% =====================================================================
% TEST 2 : da/dtheta through the tanh readout (chain rule vs FD)
% =====================================================================
[a0, z0] = quantum_policy(x, W, Q, P);
sech2 = 1 - tanh(W.Wout*z0 + W.b).^2;                  % nu x B
da_an = zeros(P.nu, B, Q.nparam);
for j = 1:Q.nparam
    da_an(:,:,j) = P.umax(:) .* sech2 .* (W.Wout * dz_ps(:,:,j));
end
da_fd = zeros(size(da_an));
for j = 1:Q.nparam
    Wp = W; Wp.theta(j) = Wp.theta(j)+h;
    Wm = W; Wm.theta(j) = Wm.theta(j)-h;
    da_fd(:,:,j) = (quantum_policy(x,Wp,Q,P) - quantum_policy(x,Wm,Q,P))/(2*h);
end
e2 = max(abs(da_an(:)-da_fd(:)));
r2 = e2/max(max(abs(da_an(:))),eps);
pass(2) = r2 < 1e-6;
fprintf('\n--- TEST 2 : da/dtheta through tanh readout ---\n');
fprintf('   max abs difference           = %.3e\n', e2);
fprintf('   relative difference          = %.3e   [%s]\n', r2, pf(pass(2)));

% =====================================================================
% TEST 3 : da/dWout and da/db  (classical analytic vs FD)
% =====================================================================
e3 = 0;
for i = 1:P.nu
    for k = 1:Q.nq
        an = P.umax(i)*sech2(i,:).*z0(k,:);
        Wp = W; Wp.Wout(i,k) = Wp.Wout(i,k)+h;
        Wm = W; Wm.Wout(i,k) = Wm.Wout(i,k)-h;
        ap = quantum_policy(x,Wp,Q,P);  am = quantum_policy(x,Wm,Q,P);
        fd = (ap(i,:)-am(i,:))/(2*h);
        e3 = max(e3, max(abs(an-fd)));
    end
end
for i = 1:P.nu
    an = P.umax(i)*sech2(i,:);
    Wp = W; Wp.b(i) = Wp.b(i)+h;
    Wm = W; Wm.b(i) = Wm.b(i)-h;
    ap = quantum_policy(x,Wp,Q,P);  am = quantum_policy(x,Wm,Q,P);
    e3 = max(e3, max(abs(an - (ap(i,:)-am(i,:))/(2*h))));
end
pass(3) = e3 < 1e-7;
fprintf('\n--- TEST 3 : readout gradients dWout, db ---\n');
fprintf('   max abs difference           = %.3e   [%s]\n', e3, pf(pass(3)));

% =====================================================================
% TEST 4 : FD step-size sweep -- shows the shift rule is exact
% =====================================================================
hs  = logspace(-9,-1,17);
err = zeros(size(hs));
jt  = 1:4:Q.nparam;
for m = 1:numel(hs)
    hh = hs(m);  d = zeros(Q.nq,B,numel(jt));
    for n = 1:numel(jt)
        j = jt(n);
        tp = W.theta; tp(j) = tp(j)+hh;
        tm = W.theta; tm(j) = tm(j)-hh;
        d(:,:,n) = (qsim_forward(enc,tp,Q) - qsim_forward(enc,tm,Q))/(2*hh);
    end
    err(m) = max(abs(d(:) - reshape(dz_ps(:,:,jt),[],1)));
end
[emin, im] = min(err);
pass(4) = emin < 1e-8;
fprintf('\n--- TEST 4 : FD step-size sweep vs the shift rule ---\n');
fprintf('   best agreement %.3e at h = %.1e   [%s]\n', emin, hs(im), pf(pass(4)));
fprintf('   (a V-shaped curve with a ~1e-9 minimum means the shift rule is the\n');
fprintf('    exact value and FD is the approximation, which is what we want)\n');

fig = figure('Color','w','Position',[100 100 520 380],'Name','Fig C: gradient check');
loglog(hs, err, 'o-','LineWidth',1.4,'MarkerSize',5); grid on;
xlabel('finite-difference step h'); ylabel('max |FD - parameter shift|');
title('Parameter-shift rule is exact; FD is the approximation');
save_fig(fig, root, 'figC_gradcheck');

fprintf('\n==================== PHASE 2 : GRADIENTS ====================\n');
names = {'d<Z>/dtheta','da/dtheta (tanh)','readout gradients','FD sweep'};
for k = 1:numel(pass), fprintf('   %-22s : %s\n', names{k}, pf(pass(k))); end
if all(pass)
    fprintf('\n   GRADIENTS VERIFIED. Safe to build the training loop.\n');
else
    fprintf('\n   *** FAILURE - send me this console output. ***\n');
end
fprintf('   Figure saved to figs/figC_gradcheck.pdf\n');
fprintf('============================================================\n\n');
end

function s = pf(b), if b, s='PASS'; else, s='FAIL'; end, end
