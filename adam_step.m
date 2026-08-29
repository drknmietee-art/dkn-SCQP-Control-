function [params, st] = adam_step(params, grads, st, lr, b1, b2, ep)
%ADAM_STEP  One Adam update over a cell array of parameter arrays.
if nargin < 5 || isempty(b1), b1 = 0.9;   end
if nargin < 6 || isempty(b2), b2 = 0.999; end
if nargin < 7 || isempty(ep), ep = 1e-8;  end
st.t = st.t + 1;
for i = 1:numel(params)
    st.m{i} = b1*st.m{i} + (1-b1)*grads{i};
    st.v{i} = b2*st.v{i} + (1-b2)*grads{i}.^2;
    mh = st.m{i}/(1-b1^st.t);
    vh = st.v{i}/(1-b2^st.t);
    params{i} = params{i} - lr*mh./(sqrt(vh)+ep);
end
end
