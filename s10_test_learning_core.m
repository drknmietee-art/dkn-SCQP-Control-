function s10_test_learning_core()
%S10_TEST_LEARNING_CORE  Phase-4 verification of the hand-coded MLP, Adam and
%   replay buffer. The critic gradients must be right before any training run:
%   a wrong dQ/da silently produces a policy that learns the wrong thing.
clc; rng(0);
fprintf('\n########## PHASE 4 : LEARNING CORE VERIFICATION ##########\n');
pass = true(1,6);
h = 1e-6;

% =====================================================================
% TEST 1 : MLP weight and bias gradients vs central differences
% =====================================================================
net = mlp_init([11 32 32 1], 1);
B   = 8;
X   = randn(11,B);
tgt = randn(1,B);

[y,cache] = mlp_forward(net,X);
dy = 2*(y-tgt);                                    % d/dy of sum((y-tgt).^2)
[gW,gb,dX] = mlp_backward(net,cache,dy);

loss = @(n) sum((mlp_forward(n,X)-tgt).^2,'all');
eW = 0; eb = 0;
for i = 1:net.L
    for k = 1:min(numel(net.W{i}),40)
        np = net; np.W{i}(k) = np.W{i}(k)+h;
        nm = net; nm.W{i}(k) = nm.W{i}(k)-h;
        eW = max(eW, abs((loss(np)-loss(nm))/(2*h) - gW{i}(k)));
    end
    for k = 1:numel(net.b{i})
        np = net; np.b{i}(k) = np.b{i}(k)+h;
        nm = net; nm.b{i}(k) = nm.b{i}(k)-h;
        eb = max(eb, abs((loss(np)-loss(nm))/(2*h) - gb{i}(k)));
    end
end
scale = max(max(abs(gW{1}(:))), 1);
pass(1) = eW/scale < 1e-5;
pass(2) = eb/scale < 1e-5;
fprintf('\n--- TEST 1 : MLP parameter gradients ---\n');
fprintf('   max |analytic - FD|  weights = %.3e\n', eW);
fprintf('   max |analytic - FD|  biases  = %.3e\n', eb);
fprintf('   relative (weights)           = %.3e   [%s]\n', eW/scale, pf(pass(1)));
fprintf('   relative (biases)            = %.3e   [%s]\n', eb/scale, pf(pass(2)));

% =====================================================================
% TEST 2 : input gradient dX  -- this is dQ/da in the actor update
% =====================================================================
eX = 0;
for k = 1:numel(X)
    Xp = X; Xp(k) = Xp(k)+h;
    Xm = X; Xm(k) = Xm(k)-h;
    fd = (sum((mlp_forward(net,Xp)-tgt).^2,'all') - ...
          sum((mlp_forward(net,Xm)-tgt).^2,'all'))/(2*h);
    eX = max(eX, abs(fd - dX(k)));
end
pass(3) = eX/max(max(abs(dX(:))),1) < 1e-5;
fprintf('\n--- TEST 2 : MLP input gradient (dQ/da path) ---\n');
fprintf('   max |analytic - FD|          = %.3e   [%s]\n', eX, pf(pass(3)));

% =====================================================================
% TEST 3 : Adam minimises a quadratic with a known solution
% =====================================================================
A = [3 0.5; 0.5 2];  bb = [1;-2];
p = {randn(2,1)};  st = adam_init(p);
for k = 1:4000
    g = {A*p{1} + bb};
    [p,st] = adam_step(p,g,st,0.02);
end
xstar = -A\bb;
e3 = norm(p{1}-xstar);
pass(4) = e3 < 1e-4;
fprintf('\n--- TEST 3 : Adam on a quadratic ---\n');
fprintf('   ||x - x*||                   = %.3e   [%s]\n', e3, pf(pass(4)));

% =====================================================================
% TEST 4 : replay buffer capacity and wraparound
% =====================================================================
R = replay_init(50, 7, 4);
for k = 1:130
    R = replay_add(R, k*ones(7,1), zeros(4,1), k, zeros(7,1), 0);
end
[~,~,r,~,~] = replay_sample(R, 1000);
pass(5) = R.n == 50 && min(r) >= 81 && max(r) <= 130;
fprintf('\n--- TEST 4 : replay buffer ---\n');
fprintf('   size after 130 adds (cap 50) = %d\n', R.n);
fprintf('   reward range retained        = [%d, %d]  (expect [81,130])   [%s]\n', ...
        min(r), max(r), pf(pass(5)));

% =====================================================================
% TEST 5 : timing of a critic update
% =====================================================================
critic = mlp_init([11 128 128 1], 2);
Xb = randn(11,64);  tb = randn(1,64);
prm = [critic.W, critic.b];  st2 = adam_init(prm);
[y2,c2] = mlp_forward(critic,Xb);
tic;
for k = 1:200
    [y2,c2] = mlp_forward(critic,Xb);
    [gW2,gb2,~] = mlp_backward(critic,c2,2*(y2-tb)/64);
    [prm,st2] = adam_step(prm,[gW2,gb2],st2,1e-3);
end
tc = toc/200;
fprintf('\n--- TEST 5 : timing ---\n');
fprintf('   critic fwd+bwd+Adam (B=64)   = %.3f ms\n', 1e3*tc);
fprintf('   => 2 critics, 1 update/step, 600 steps/ep, 250 ep: %.1f min\n', ...
        2*tc*600*250/60);
pass(6) = true;

fprintf('\n==================== PHASE 4 : CORE ====================\n');
nm = {'MLP weight grads','MLP bias grads','MLP input grad', ...
      'Adam convergence','replay buffer','timing'};
for k=1:numel(pass), fprintf('   %-20s : %s\n', nm{k}, pf(pass(k))); end
fprintf('\n   %s\n', tern(all(pass),'LEARNING CORE VERIFIED.','*** FAILURE - send output. ***'));
fprintf('=======================================================\n\n');
end
function s = pf(b), if b, s='PASS'; else, s='FAIL'; end, end
function o = tern(c,a,b), if c, o=a; else, o=b; end, end
