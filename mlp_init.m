function net = mlp_init(sizes, seed)
%MLP_INIT  Multilayer perceptron with tanh hidden layers and a linear output.
%   net = mlp_init([nin h1 h2 ... nout], seed)
%   Xavier initialisation, appropriate for tanh activations.
if nargin > 1 && ~isempty(seed), rng(seed); end
net.sizes = sizes;
net.L     = numel(sizes)-1;
net.W = cell(1,net.L);  net.b = cell(1,net.L);
for i = 1:net.L
    net.W{i} = randn(sizes(i+1), sizes(i))*sqrt(1/sizes(i));
    net.b{i} = zeros(sizes(i+1),1);
end
end
