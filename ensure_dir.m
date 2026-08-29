function p = ensure_dir(root, sub)
%ENSURE_DIR  Return <root>/<sub>, creating it if necessary.
p = fullfile(root, sub);
if ~exist(p,'dir'), mkdir(p); fprintf('   [ensure_dir] created %s\n', p); end
end
