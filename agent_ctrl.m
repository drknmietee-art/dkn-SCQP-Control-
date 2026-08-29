function ctrl = agent_ctrl(o, P)
%AGENT_CTRL  Wrap a trained agent as a controller for RUN_EPISODE.
if isfield(o,'A')       % quantum actor
    A = o.A;  Qc = o.Q;
    ctrl.step = @(x,cs,Pm) deal(quantum_policy(x, A, Qc, Pm), cs);
else                    % classical MLP actor
    ac = o.actor;
    ctrl.step = @(x,cs,Pm) deal(Pm.umax(:).*tanh(mlp_forward(ac,x)), cs);
end
ctrl.state = [];
end
