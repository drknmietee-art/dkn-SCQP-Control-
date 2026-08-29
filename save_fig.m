function save_fig(fig, root, name)
%SAVE_FIG  Robustly export a figure to figs/<name>.pdf and figs/<name>.fig
%
%   Handles the two ways exportgraphics commonly fails:
%     1. The target folder does not exist (e.g. s00_setup_paths was not run, or
%        the script is being run from a copied/nested folder).
%     2. The figure contains transparency. MATLAB's histogram defaults to
%        FaceAlpha = 0.6, and 'ContentType','vector' refuses transparency with
%        "Vector graphics do not support transparency".
%   On a vector failure it falls back to a high-resolution embedded image, and
%   as a last resort to print(). It never aborts the calling script.

fdir = fullfile(root,'figs');
if ~exist(fdir,'dir')
    mkdir(fdir);
    fprintf('   [save_fig] created missing folder %s\n', fdir);
end
pdf = fullfile(fdir,[name '.pdf']);

try
    exportgraphics(fig, pdf, 'ContentType','vector');
catch ME1
    fprintf('   [save_fig] vector export failed: %s\n', ME1.message);
    try
        exportgraphics(fig, pdf, 'ContentType','image','Resolution',300);
        fprintf('   [save_fig] saved as 300 dpi embedded image instead.\n');
    catch ME2
        fprintf('   [save_fig] exportgraphics failed again: %s\n', ME2.message);
        try
            print(fig, pdf, '-dpdf', '-r300');
            fprintf('   [save_fig] saved via print().\n');
        catch ME3
            fprintf('   [save_fig] could not save PDF at all: %s\n', ME3.message);
        end
    end
end

try
    savefig(fig, fullfile(fdir,[name '.fig']));
catch ME4
    fprintf('   [save_fig] savefig failed: %s\n', ME4.message);
end
end
