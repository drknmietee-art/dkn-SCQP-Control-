function [y, cache] = mlp_forward(net, X)
%MLP_FORWARD  Batched forward pass. X is nin x B, y is nout x B.
a = X;
cache.a = cell(1,net.L+1);
cache.a{1} = X;
for i = 1:net.L
    z = net.W{i}*a + net.b{i};
    if i < net.L, a = tanh(z); else, a = z; end
    cache.a{i+1} = a;
end
y = a;
end
