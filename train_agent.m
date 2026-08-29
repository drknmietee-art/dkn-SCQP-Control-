function out = train_agent(cfg, P, C, pr, q)
%TRAIN_AGENT  TD3 with either a classical MLP actor or the PQC actor.
%
%   cfg fields
%     .policy   'classical' | 'quantum'
%     .filter   apply the CLF safety filter during training and evaluation
%     .softpen  add a soft Lyapunov penalty to the reward (baseline 7)
%     .trigger  'none' | 'norm' | 'fidelity'
%     .delta,.delta0,.normthr
%     .seed, .nep, .nstep, .batch, .dpol, .lr_a, .lr_c, .gamma, .tau
%     .noise0, .noise_end, .lam_pen
%     .label
%
%   Returns the trained parameters, the learning curve and the evaluation
%   metrics on held-out profiles.
%
%   The optional fifth argument q is a parallel.pool.DataQueue. When supplied,
%   progress is sent to the client every 10 episodes. fprintf from inside parfor
%   is buffered and may not appear until a worker finishes, which is why a long
%   run can look frozen; a DataQueue streams properly.

rng(cfg.seed);
nx = P.nx;  nu = P.nu;
Wtr = pr.W(1:cfg.nstep,:,pr.idx_train);
ntr = size(Wtr,3);

% ---- actor ---------------------------------------------------------------
isq = strcmp(cfg.policy,'quantum');
if isq
    Qc = qsim_init(nx, 3);
    A  = init_policy_params(Qc, nu, cfg.seed);
    apar = {A.theta, A.Wout, A.b};
else
    Qc = [];
    actor  = mlp_init([nx 64 64 nu], cfg.seed);
    actor_t = actor;
    apar = [actor.W, actor.b];
end
ast = adam_init(apar);

% ---- twin critics --------------------------------------------------------
c1 = mlp_init([nx+nu 128 128 1], cfg.seed+11);
c2 = mlp_init([nx+nu 128 128 1], cfg.seed+22);
c1t = c1;  c2t = c2;
cp1 = [c1.W, c1.b];  cp2 = [c2.W, c2.b];
cst1 = adam_init(cp1);  cst2 = adam_init(cp2);

if isq
    At = A;                                  % target actor
else
    actor_t = actor;
end

R = replay_init(1e5, nx, nu);
curve = zeros(cfg.nep,1);

for ep = 1:cfg.nep
    w = Wtr(:,:,randi(ntr));
    x = zeros(nx,1);  xk = x;  aux = [];  ret = 0;
    nz = cfg.noise0 + (cfg.noise_end-cfg.noise0)*(ep-1)/max(cfg.nep-1,1);

    for k = 1:cfg.nstep
        % ---- triggering ---------------------------------------------------
        switch cfg.trigger
            case 'fidelity', fire = fidelity_trigger(x, xk, cfg.delta, cfg.delta0, P);
            case 'norm',     fire = norm((x-xk)./P.xscale(:)) >= cfg.normthr;
            otherwise,       fire = true;
        end
        if fire || k==1, xk = x; end

        % ---- action -------------------------------------------------------
        if isq
            aq = quantum_policy(xk, A, Qc, P);
        else
            aq = P.umax(:).*tanh(mlp_forward(actor, xk));
        end
        a = min(max(aq + nz*P.umax(:).*randn(nu,1), P.umin(:)), P.umax(:));

        % ---- safety filter -------------------------------------------------
        if cfg.filter
            u = safety_filter(xk, a, zeros(P.nw,1), C, P, false);
        else
            u = a;
        end

        wk = w(k,:).';
        V  = x'*C.P*x;
        Vd = 2*x'*C.P*(P.A*x + P.B*u);
        [x2, aux] = plant_step(x, u, wk, P, aux);

        r = qsl_reward(x, x2, u, P, cfg);
        if cfg.softpen
            r = r - cfg.lam_pen*max(0, Vd + C.c0*V);      % baseline 7
        end

        R = replay_add(R, xk, a, r, x2, 0);
        ret = ret + r;
        x = x2;
        if ~isfinite(x(1)) || abs(x(1)) > 5, break; end

        % ---- updates -------------------------------------------------------
        if R.n > 5*cfg.batch
            [bx,ba,br,bx2,~] = replay_sample(R, cfg.batch);

            % target action with policy smoothing
            if isq
                a2 = quantum_policy(bx2, At, Qc, P);
            else
                a2 = P.umax(:).*tanh(mlp_forward(actor_t, bx2));
            end
            % target policy smoothing: clipped Gaussian noise on the target action
            nse = 0.2*P.umax(:).*randn(nu,cfg.batch);
            nse = min(max(nse, -0.5*P.umax(:)), 0.5*P.umax(:));
            a2  = min(max(a2 + nse, P.umin(:)), P.umax(:));

            q1t = mlp_forward(c1t, [bx2; a2]);
            q2t = mlp_forward(c2t, [bx2; a2]);
            y   = br + cfg.gamma*min(q1t,q2t);

            [q1,k1c] = mlp_forward(c1, [bx; ba]);
            [g1W,g1b,~] = mlp_backward(c1, k1c, 2*(q1-y)/cfg.batch);
            [cp1,cst1] = adam_step(cp1, [g1W,g1b], cst1, cfg.lr_c);
            c1.W = cp1(1:c1.L);  c1.b = cp1(c1.L+1:end);

            [q2,k2c] = mlp_forward(c2, [bx; ba]);
            [g2W,g2b,~] = mlp_backward(c2, k2c, 2*(q2-y)/cfg.batch);
            [cp2,cst2] = adam_step(cp2, [g2W,g2b], cst2, cfg.lr_c);
            c2.W = cp2(1:c2.L);  c2.b = cp2(c2.L+1:end);

            % ---- delayed actor update -------------------------------------
            if mod(k, cfg.dpol) == 0
                if isq
                    [ab, zb, enc] = quantum_policy(bx, A, Qc, P);
                else
                    [mo, mc] = mlp_forward(actor, bx);
                    ab = P.umax(:).*tanh(mo);
                end
                [~, cc] = mlp_forward(c1, [bx; ab]);
                [~,~,dIn] = mlp_backward(c1, cc, ones(1,cfg.batch)/cfg.batch);
                dQda = dIn(nx+1:end, :);                       % nu x B

                if isq
                    sech2 = 1 - tanh(A.Wout*zb + A.b).^2;
                    common = dQda .* (P.umax(:).*sech2);        % nu x B
                    dz = param_shift_grad(enc, A.theta, Qc);    % nq x B x np
                    gth = zeros(numel(A.theta),1);
                    for j = 1:numel(A.theta)
                        gth(j) = -sum(sum(common .* (A.Wout*dz(:,:,j))));
                    end
                    gWo = -(common * zb.');
                    gbo = -sum(common,2);
                    [apar, ast] = adam_step({A.theta,A.Wout,A.b}, {gth,gWo,gbo}, ast, cfg.lr_a);
                    A.theta = apar{1};  A.Wout = apar{2};  A.b = apar{3};
                else
                    sech2 = 1 - tanh(mo).^2;
                    dy = -(dQda .* (P.umax(:).*sech2));
                    [gaW,gab,~] = mlp_backward(actor, mc, dy);
                    apar = [actor.W, actor.b];
                    [apar, ast] = adam_step(apar, [gaW,gab], ast, cfg.lr_a);
                    actor.W = apar(1:actor.L);  actor.b = apar(actor.L+1:end);
                end

                % ---- soft target updates --------------------------------
                if isq
                    At.theta = (1-cfg.tau)*At.theta + cfg.tau*A.theta;
                    At.Wout  = (1-cfg.tau)*At.Wout  + cfg.tau*A.Wout;
                    At.b     = (1-cfg.tau)*At.b     + cfg.tau*A.b;
                else
                    for i = 1:actor.L
                        actor_t.W{i} = (1-cfg.tau)*actor_t.W{i} + cfg.tau*actor.W{i};
                        actor_t.b{i} = (1-cfg.tau)*actor_t.b{i} + cfg.tau*actor.b{i};
                    end
                end
                for i = 1:c1.L
                    c1t.W{i} = (1-cfg.tau)*c1t.W{i} + cfg.tau*c1.W{i};
                    c1t.b{i} = (1-cfg.tau)*c1t.b{i} + cfg.tau*c1.b{i};
                    c2t.W{i} = (1-cfg.tau)*c2t.W{i} + cfg.tau*c2.W{i};
                    c2t.b{i} = (1-cfg.tau)*c2t.b{i} + cfg.tau*c2.b{i};
                end
            end
        end
    end
    curve(ep) = ret;
    if nargin >= 5 && ~isempty(q) && mod(ep,10)==0
        send(q, struct('label',cfg.label,'seed',cfg.seed,'ep',ep, ...
                       'nep',cfg.nep,'ret',ret));
    end
end

out.cfg = cfg;  out.curve = curve;
if isq
    out.A = A;  out.Q = Qc;  out.nparam = numel(A.theta)+numel(A.Wout)+numel(A.b);
else
    out.actor = actor;
    out.nparam = sum(cellfun(@numel,actor.W)) + sum(cellfun(@numel,actor.b));
end
end
