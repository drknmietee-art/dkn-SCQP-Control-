function op = eval_opts(cfg, C)
%EVAL_OPTS  Build RUN_EPISODE options from a training config, so each agent is
%   evaluated under exactly the conditions it was trained for.
op = struct('C',C,'filter',cfg.filter,'trigger',cfg.trigger, ...
            'delta',cfg.delta,'delta0',cfg.delta0,'normthr',cfg.normthr, ...
            'use_w',false);
end
