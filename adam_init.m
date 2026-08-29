function st = adam_init(params)
%ADAM_INIT  Optimiser state for a cell array of parameter arrays.
st.m = cellfun(@(p) zeros(size(p)), params, 'UniformOutput', false);
st.v = cellfun(@(p) zeros(size(p)), params, 'UniformOutput', false);
st.t = 0;
end
