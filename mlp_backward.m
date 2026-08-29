function [gW, gb, dX] = mlp_backward(net, cache, dy)
%MLP_BACKWARD  Backpropagation.
%   dy   nout x B, the gradient of the loss w.r.t. the network output
%   gW,gb  gradients SUMMED over the batch (divide by B at the call site)
%   dX     gradient w.r.t. the input, needed for the deterministic policy
%          gradient dQ/da
gW = cell(1,net.L);  gb = cell(1,net.L);
d  = dy;
dX = [];
for i = net.L:-1:1
    gW{i} = d * cache.a{i}.';
    gb{i} = sum(d,2);
    dprev = net.W{i}.' * d;
    if i > 1
        d = dprev .* (1 - cache.a{i}.^2);     % tanh'
    else
        dX = dprev;
    end
end
end
