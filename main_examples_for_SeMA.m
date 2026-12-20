% =========================================================================
% MATLAB Script: main file to reproduce all numerical examples
% Paper: Identification of a power-like reaction term in a 
%        reaction-diffusion SIS model (Coronel, Huancas & Sepúlveda, 2026)
% Date creation: 18/dec/2026
% Author: Anibal Coronel
% =========================================================================

clear; 
clc; 
close all;

while true
    fprintf('\n=========================================================================\n');
    fprintf('  Numerical Examples Menu - Reaction-Diffusion SIS Inverse Problem\n');
    fprintf('=========================================================================\n');
    fprintf('  [1] Example 1 (1D): Identification of incidence exponents (p, q)\n');
    fprintf('  [2] Example 2 (1D): Identification of reaction coefficients (beta, gamma)\n');
    fprintf('  [3] Example 3 (1D): Simultaneous identification of (beta, gamma, p, q)\n');
    fprintf('  [4] Example 4 (2D): Simultaneous identification in 2D\n');
    fprintf('  [5] Example 5 (2D): Comparative study across regimes (p=q=1, p>q, p<q)\n');
    fprintf('  [6] Run ALL examples sequentially (with pause after each example)\n');
    fprintf('  [0] Exit\n');
    fprintf('=========================================================================\n');
    
    choice = input('Select an option [0-6]: ');
    
    if isempty(choice) || ~isnumeric(choice) || ~ismember(choice, 0:6)
        fprintf('Invalid selection. Please enter a number between 0 and 6.\n');
        continue;
    end
    
    if choice == 0
        fprintf('Exiting main script.\n');
        break;
    end
    
    if choice == 6
        examples_to_run = 1:5;
    else
        examples_to_run = choice;
    end
    
    for idx = 1:length(examples_to_run)
        ex = examples_to_run(idx);
        
        % Execute the selected example in an isolated function workspace so
        % that 'clear' inside each script does not erase loop variables.
        run_example_isolated(ex);
        
        fprintf('\nExample %d finished.\n', ex);
        
        % Pause after each example if running sequentially and more remain
        if idx < length(examples_to_run)
            next_ex = examples_to_run(idx + 1);
            resp = input(sprintf('Continue to Example %d? [Y/n]: ', next_ex), 's');
            if strcmpi(strtrim(resp), 'n')
                fprintf('Sequential execution stopped by user.\n');
                break;
            end
        end
    end
    
    if choice == 6
        fprintf('\nAll selected examples have been processed.\n');
        break;
    end
end

% =========================================================================
% Local helper function: isolates each script's 'clear' command
% =========================================================================
function run_example_isolated(ex)
    switch ex
        case 1
            % =============================================================
            % Example 1 (1D): Identification of incidence exponents (p, q)
            % =============================================================
            fprintf('\n--- Running Example 1 (1D) ---\n');
            SeMA_journal_1D_example_1;
            
        case 2
            % =============================================================
            % Example 2 (1D): Identification of reaction coefficients
            % =============================================================
            fprintf('\n--- Running Example 2 (1D) ---\n');
            SeMA_journal_1D_example_2;
            
            % Clean up unused Example 2 figures not included in the manuscript
            keep_ex2 = { ...
                'suceptibles_full_ex2', 'infected_full_ex2', ...
                'suceptibles_profiles_ex2', 'infected_profiles_ex2', ...
                'coef_beta_obs_ex2', 'coef_beta_ig_ex2', ...
                'coef_beta_iden_ex2', 'coef_gamma_full_ex2' ...
            };
            files = dir(fullfile('FIGURAS_SEMA', '*_ex2.*'));
            for k = 1:length(files)
                [~, name, ~] = fileparts(files(k).name);
                if ~ismember(name, keep_ex2)
                    delete(fullfile('FIGURAS_SEMA', files(k).name));
                end
            end
            
        case 3
            % =============================================================
            % Example 3 (1D): Simultaneous identification (1D)
            % =============================================================
            fprintf('\n--- Running Example 3 (1D) ---\n');
            SeMA_journal_1D_example_3;
            
            % Clean up unused Example 3 figures not included in the manuscript
            keep_ex3 = { ...
                'suceptibles_profiles_ex3', 'infected_profiles_ex3', ...
                'coef_beta_obs_ex3', 'coef_beta_ig_ex3', ...
                'coef_beta_iden_ex3', 'coef_gamma_full_ex3', ...
                'incidence_obs_ex3', 'incidence_ig_ex3', ...
                'incidence_iden_ex3', 'incidence_comp_ex3' ...
            };
            files = dir(fullfile('FIGURAS_SEMA', '*_ex3.*'));
            for k = 1:length(files)
                [~, name, ~] = fileparts(files(k).name);
                if ~ismember(name, keep_ex3)
                    delete(fullfile('FIGURAS_SEMA', files(k).name));
                end
            end
            
        case 4
            % =============================================================
            % Example 4 (2D): Simultaneous identification in 2D
            % =============================================================
            fprintf('\n--- Running Example 4 (2D) ---\n');
            SeMA_journal_1D_example_4;
            
        case 5
            % =============================================================
            % Example 5 (2D): Comparative study across regimes
            % =============================================================
            fprintf('\n--- Running Example 5 (2D) ---\n');
            SeMA_journal_1D_example_5;
    end
end
