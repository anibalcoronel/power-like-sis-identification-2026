clear;
close all;
clc;
if ~exist('FIGURAS_SEMA', 'dir'), mkdir('FIGURAS_SEMA'); end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%  Author: Anibal Coronel Perez                      %
%  Date  : Marzo 16, 2026                            %
%  This file contains the information for simulation %
%  of SIS model with Diffusion Coronel et. al 2026.  %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%                HEAD BEGIN                    %%%%
%%%%   DATA: GEOMETRIC AND EQUATION PARAMETERS    %%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%% SYSTEM EQUATIONS %%%%
ncomp=2;  % Number of compartments.

%%%% GEOMETRIC DATA: DOMAIN AND MESH %%%%
L1i=0;   % Left boundary for x1.
L1f=1;   % Right boundary for x1.
Ti=0;    % Initial time of the process.
Tf=1;    % End time of the process.
M1=100;  % The spatial domain [L1i,L1f] is divided into M1+1 subintervals
Nt=200;  % Number of subintervals of temporal domain [Ti,Tf].

meshparam1d=[L1i L1f Ti Tf M1 Nt];     % Mesh parameters.

%%%% REACTION PARAMETERS %%%%
beta = 0.01;             % Transmission rate.
gamma = 0.006;            % Recovering rate.
qpow=1;                  % Power of infection force S^q I^p, q>0
ppow=1;                  % Power of infection force S^q I^p, 0<p<=1
paramcoef=[beta gamma];  % Coefficients reaction parameters vector.
paramincid=[qpow ppow];  % Incidence reaction parameters vector.

%%%% DIFFUSION PARAMETERS %%%%
d1=0.001;                % Susceptible diffusion
d2=0.003;                % Infected diffusion
paramd=[d1 d2];          % Diffusion parameters vector.

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%                HEAD END                      %%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%    PARAMETER IDENTIFICATION & FIGURES        %%%%
%%%%    FOR EXAMPLE 1 (1D)                        %%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% *******************************************************************%
% STEP 0: Mesh + observation + gradinent testing.                    %
% *******************************************************************%

% Mesh calculus
[L1i, L1s, Ti, Tf, M1, N, Dx1, Dt, x1, t] = ...
    mesh_calculus1d(meshparam1d);
% Observation calculus
[Sobs, Iobs, data] = observation_example1(x1);
% Discrete adjoint vs. finite-difference gradient verification
verify_adjoint_gradient_example1(meshparam1d, ...
    paramcoef, paramd, ncomp, Sobs, Iobs);


% *******************************************************************%
% STEP 1: Generation of cost surface and convergence histotoy        %
%         with its corresponding zoom.                               %
% *******************************************************************%
e_ig = [2.0, 2.0];  % Initial guess e^{ig} = (q0, p0)    

% Run Quasi-Newton (BFGS) optimization with exact discrete adjoint gradient
[paramincid_opt, J_opt, exitflag, output, EE_history, elapsed_time] = ...
    run_optimization_example1(meshparam1d, paramcoef, ...
    paramd, ncomp, Sobs, Iobs, e_ig);
% print results on scrren!
print_summary_example1(elapsed_time, output, e_ig, paramincid_opt, paramincid, J_opt);

% Now call the zoom plot function (with paramincid_opt and EE_history ready)
graficar_example_1_costo_convergence(paramincid_opt, EE_history, ...
    meshparam1d, paramcoef, paramd, ncomp, Sobs, Iobs);


% *******************************************************************%
% STEP 2: plot of identification results.                            %
% *******************************************************************%
[x1, t, u, mass] = graficar_perfiles_ex1(meshparam1d, paramcoef, ...
    paramincid, e_ig, paramincid_opt, paramd, ncomp, data);



% *******************************************************************%
% STEP 3: Fin.                                                       %
% *******************************************************************%
close all
fprintf('Done! All figures have been successfully printed to "FIGURAS_SEMA".\n');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%                        BEGIN                %%%%
%%%%                      FUNCTIONS              %%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%-----------------------------------------------------------------%
%   mesh_calculus1d is a function calculating the parameters of   %
%   the mesh discretizing the physical domain: [L1i,L1f]x[Ti,Tf]. %
%   Here [L1i,L1f]x[Ti,Tf] are divided into M1+1 and N+1 sub-     %
%   intervals, respectively. The Output variables are the mesh    %
%   information and                                               %
%   Dx1  the step size for x1 spatial discretization              %
%   Dxt  the step size for temporal discretization                %
%   x1   the M1+2 sapatial nodes for L1i,L1f]                     %
%   t    the N+2 sapatial nodes for [Ti,Tf]                       %
%-----------------------------------------------------------------%

function [L1i,L1s,Ti,Tf,M1,N,Dx1,Dt,x1,t]=mesh_calculus1d(meshparam1d)
    L1i=meshparam1d(1);  
    L1s=meshparam1d(2);    
    Ti=meshparam1d(3);
    Tf=meshparam1d(4);
    M1=meshparam1d(5);
    N=meshparam1d(6);
    Dx1=(L1s-L1i)/(M1+1);  
    Dt=(Tf-Ti)/N;         
    x1  = linspace(L1i, L1s, M1 + 2);        
    t   = linspace(Ti, Tf, N + 1);             
end


%-----------------------------------------------------------------%
%   icSIS_1d_type1 is a function calculating the initial          %
%   condition. The suceptibles is 5 on the spatial domain.        %
%   The infected is a "pick" centered in 0.4. The Output          %
%   variables are the following:                                  %
%   Unstate_ij  a matrix of size  2(M1+2) modellig the            %
%               0-state with the first M1+2 rows for S and the    %
%               next M1+2 rows for I                              %
%   vij_vector  is the 0-state is a vectorial representation      %
%               of Unstate_ij without bondary conditions          %
%-----------------------------------------------------------------%

function Unstate_i = icSIS_1d_type1(x1)
    M_full = length(x1);
    x_col = x1(:);
    eps_val = 0.001;

    S0 = 5 * ones(M_full, 1);
    I0 = eps_val * ones(M_full, 1);

    idx1 = (x_col > 0.3) & (x_col <= 0.5);
    idx2 = (x_col > 0.5) & (x_col <= 0.7);

    I0(idx1) =  5 * (2 - eps_val) * x_col(idx1) + 0.5 * (5 * eps_val - 6);
    I0(idx2) = -5 * (2 - eps_val) * x_col(idx2) + 0.5 * (14 - 5 * eps_val);

    Unstate_i = [S0; I0];
end


%-----------------------------------------------------------------%
%   Laplacian_1d_approach is a function defining the matrix with  %
%          approximation of the Laplacian on  the 1D mesh         %
%-----------------------------------------------------------------%

function Dt_times_Laplacian1d = Laplacian_1d_approach(Dx1, Dt, M1, paramd)
    mux_S = paramd(1) * Dt / (Dx1^2);
    mux_I = paramd(2) * Dt / (Dx1^2);

    sub_diag  = -ones(M1, 1);                   % Under diagonal
    main_diag = [1; 2 * ones(M1 - 2, 1); 1];    % Main diagonal 
    sup_diag  = -ones(M1, 1);                   % Upper diagonal   

    H = spdiags([sub_diag, main_diag, sup_diag], -1:1, M1, M1);

    Dt_times_Laplacian1d = blkdiag(mux_S * H, mux_I * H);
end

%-----------------------------------------------------------------%
%   linearized_rection_SIS_1D_vector is a function calculating    %
%         the linearization of the reaction term. The Output      %
%         is a matrix with the linearization part.                %
%-----------------------------------------------------------------%

function [Dt_x_Lin_reaction_SIS_matrix, Rhs_system] = ...
    linearized_rection_SIS_1D_vector(Vn_state_vector, ...
    Dt, ~, M1, paramcoef, paramincid, ~)

    Betacoef = paramcoef(1); 
    gamacoef = paramcoef(2); 
    qpow     = paramincid(1); 
    ppow     = paramincid(2); 

    Sn = Vn_state_vector(1:M1, 1);
    In = Vn_state_vector(M1+1:2*M1, 1);

    % Numerical safeguard for fractional 
    % exponents (q < 1 or p < 1) during 
    % optimization
    Sn_safe = max(Sn, 1e-14);
    In_safe = max(In, 1e-14);

    incidence   = (Sn_safe.^qpow) .* (In_safe.^ppow);
    DSincidence = qpow * (Sn_safe.^(qpow - 1)) .* (In_safe.^ppow);
    DIincidence = ppow * (Sn_safe.^qpow) .* (In_safe.^(ppow - 1));

    Efen   = -Betacoef * incidence + gamacoef * In;
    DSEfen = -Betacoef * DSincidence;
    DIEfen = -Betacoef * DIincidence + gamacoef;

    % Direct sparse block assembly 
    % (avoids dense 2*M1 x 2*M1 matrices)
    GS = spdiags(-Dt * DSEfen, 0, M1, M1);
    GI = spdiags(-Dt * DIEfen, 0, M1, M1);
    Dt_x_Lin_reaction_SIS_matrix = [ GS,  GI;
                                    -GS, -GI];

    % Right-hand side vector of linearized equation
    react_term = Dt * (Efen - DSEfen .* Sn - DIEfen .* In);
    EfenReact  = Sn + react_term;
    GgenReact  = In - react_term;
    Rhs_system = [EfenReact; GgenReact];
end


%-----------------------------------------------------------------%
%   imex_SIS_1d is a function implementing the IMEX scheme        %
%-----------------------------------------------------------------%


function [x1, t, u, mass] = imex_SIS_1d(initcond1d, react_term1d, ...
    meshparam1d, paramcoef, paramincid, paramd, ncomp)

    [~, ~, ~, ~, M1, N, Dx1, Dt, x1, t] = mesh_calculus1d(meshparam1d);
    U0 = initcond1d(x1);

    % Preallocate solution matrix and mass vector
    u = zeros(N + 1, 2 * (M1 + 2));
    u(1, :) = U0.';

    compute_mass = (nargout >= 4);
    if compute_mass
        mass = zeros(N + 1, 1);
        mass(1) = Dx1 * sum(u(1, :));
    end

    Sint = U0(2:M1+1);
    Iint = U0(M1+4:end-1);
    vold_vector = [Sint; Iint];

    Dt_times_Laplace = Laplacian_1d_approach(Dx1, Dt, M1, paramd);
    Id = speye(size(Dt_times_Laplace));

    for n = 2:N+1
        [Dt_times_ReactionLin, Rhsn] = ...
            react_term1d(vold_vector, Dt, Dx1, M1, paramcoef, paramincid, ncomp);

        A = Id + Dt_times_Laplace + Dt_times_ReactionLin;
        vnew_vector = A \ Rhsn;
        vold_vector = vnew_vector;

        Sn_new = vnew_vector(1:M1);
        In_new = vnew_vector(M1+1:2*M1);

        % Reconstruct full spatial domain with homogeneous Neumann BCs
        u(n, 1:M1+2)         = [Sn_new(1); Sn_new; Sn_new(end)].';
        u(n, M1+3:2*(M1+2))  = [In_new(1); In_new; In_new(end)].';

        if compute_mass
            mass(n) = Dx1 * sum(u(n, :));
        end
    end
end




%-----------------------------------------------------------------%
%   observation_example1 simulates the forward problem on the     %
%   fine mesh (dx=5e-4, dt=1e-3) to generate synthetic            %
%   observations without inverse crime.                           %
%-----------------------------------------------------------------%
function [Sobs, Iobs, data] = observation_example1(x)
    M1_fine   = 1999;
    Nt_fine   = 1000;
    mesh_fine = [0, 1, 0, 1, M1_fine, Nt_fine];

    paramcoef_true  = [0.01, 0.006];   % [beta, gamma]
    paramincid_true = [1.0, 1.0];      % [q, p]
    paramd_true     = [0.001, 0.003];  % [dS, dI]
    ncomp           = 2;

    [x_fine, ~, u_fine] = imex_SIS_1d(@icSIS_1d_type1, ...
        @linearized_rection_SIS_1D_vector, ...
        mesh_fine, paramcoef_true, paramincid_true, paramd_true, ncomp);

    S_fine_T = u_fine(end, 1 : M1_fine + 2);
    I_fine_T = u_fine(end, M1_fine + 3 : end);

    Sobs = interp1(x_fine, S_fine_T, x, 'spline');
    Iobs = interp1(x_fine, I_fine_T, x, 'spline');

    x_sensors = [0.0000; 0.1038; 0.2076; 0.3114; 0.4152; 0.5190; ...
                 0.6228; 0.7265; 0.8303; 0.9341; 1.0000];
    S_sensors = interp1(x_fine, S_fine_T, x_sensors, 'spline');
    I_sensors = interp1(x_fine, I_fine_T, x_sensors, 'spline');

    data = [x_sensors, S_sensors, I_sensors];
end

%-----------------------------------------------------------------%
%   costo_1d_example1 evaluates the discrete L2 cost functional J  %
%   at final time T for given incidence exponents (q, p).         %
%-----------------------------------------------------------------%
function costo = costo_1d_example1(meshparam1d, ...
    paramcoef, paramincid, paramd, ncomp, Sobs, Iobs)

    [x1, ~, u] = imex_SIS_1d(@icSIS_1d_type1, ...
        @linearized_rection_SIS_1D_vector, ...
        meshparam1d, paramcoef, paramincid, paramd, ncomp);

    M_full = length(x1);
    SN = u(end, 1:M_full);
    IN = u(end, M_full+1:end);

    Dx = x1(2) - x1(1);
    cost_susceptibles = 0.5 * Dx * norm(Sobs(:) - SN(:))^2;
    cost_infected     = 0.5 * Dx * norm(Iobs(:) - IN(:))^2;
    costo = cost_susceptibles + cost_infected;
end


%-----------------------------------------------------------------%
%   cost_and_grad_1d_example1 computes the discrete cost J and    %
%   its exact gradient via the discrete adjoint system (Sec. 3.2).%
%-----------------------------------------------------------------%
function [costo, grad_costo] = cost_and_grad_1d_example1(meshparam1d, ...
    paramcoef, paramincid, paramd, ncomp, Sobs, Iobs)

    [~, ~, ~, ~, M1, N, Dx, Dt, x1, ~] = mesh_calculus1d(meshparam1d);
    U0 = icSIS_1d_type1(x1);

    Sn = U0(2:M1+1);
    In = U0(M1+4:end-1);

    % Store interior trajectories S^n, I^n for n = 0..N
    S_hist = zeros(M1, N + 1);
    I_hist = zeros(M1, N + 1);
    S_hist(:, 1) = Sn;
    I_hist(:, 1) = In;

    Dt_times_Laplace = Laplacian_1d_approach(Dx, Dt, M1, paramd);
    Id = speye(2 * M1);

    for n = 1:N
        [Dt_React, Rhsn] = linearized_rection_SIS_1D_vector( ...
            [Sn; In], Dt, Dx, M1, paramcoef, paramincid, ncomp);
        vnew = (Id + Dt_times_Laplace + Dt_React) \ Rhsn;
        Sn = vnew(1:M1);
        In = vnew(M1+1:2*M1);
        S_hist(:, n + 1) = Sn;
        I_hist(:, n + 1) = In;
    end

    % Reconstruct full domain at T (homogeneous Neumann BCs)
    SN_full = [Sn(1); Sn; Sn(end)];
    IN_full = [In(1); In; In(end)];

    costo = 0.5 * Dx * (norm(Sobs(:) - SN_full)^2 + norm(Iobs(:) - IN_full)^2);

    if nargout < 2
        return;
    end

    % --- Discrete Adjoint Backward Pass (Section 3.2) ---
    Sobs_col = Sobs(:);
    Iobs_col = Iobs(:);

    wS = SN_full(2:M1+1) - Sobs_col(2:M1+1);
    wI = IN_full(2:M1+1) - Iobs_col(2:M1+1);
    wS(1)   = wS(1)   + (SN_full(1)   - Sobs_col(1));
    wS(end) = wS(end) + (SN_full(end) - Sobs_col(end));
    wI(1)   = wI(1)   + (IN_full(1)   - Iobs_col(1));
    wI(end) = wI(end) + (IN_full(end) - Iobs_col(end));
    w_next  = Dx * [wS; wI];

    beta  = paramcoef(1);
    qpow  = paramincid(1);
    ppow  = paramincid(2);

    grad_q = 0;
    grad_p = 0;

    for n = N:-1:1
        Sn  = max(S_hist(:, n), 1e-14);
        In  = max(I_hist(:, n), 1e-14);
        Sn1 = S_hist(:, n + 1);
        In1 = I_hist(:, n + 1);

        [Dt_React, ~] = linearized_rection_SIS_1D_vector( ...
            [Sn; In], Dt, Dx, M1, paramcoef, paramincid, ncomp);
        A_n = Id + Dt_times_Laplace + Dt_React;

        lambda = A_n.' \ w_next;
        lamS = lambda(1:M1);
        lamI = lambda(M1+1:2*M1);
        diff_lam = lamI - lamS;

        incid  = (Sn.^qpow) .* (In.^ppow);
        logS   = log(Sn);
        logI   = log(In);

        d_inc_dq = incid .* logS;
        d_dS_dq  = (Sn.^(qpow - 1)) .* (In.^ppow) .* (1 + qpow * logS);
        d_dI_dq  = ppow * (Sn.^qpow) .* (In.^(ppow - 1)) .* logS;

        d_inc_dp = incid .* logI;
        d_dS_dp  = qpow * (Sn.^(qpow - 1)) .* (In.^ppow) .* logI;
        d_dI_dp  = (Sn.^qpow) .* (In.^(ppow - 1)) .* (1 + ppow * logI);

        dR_dq = beta * (d_inc_dq + d_dS_dq .* (Sn1 - Sn) + d_dI_dq .* (In1 - In));
        dR_dp = beta * (d_inc_dp + d_dS_dp .* (Sn1 - Sn) + d_dI_dp .* (In1 - In));

        grad_q = grad_q + Dt * sum(diff_lam .* dR_dq);
        grad_p = grad_p + Dt * sum(diff_lam .* dR_dp);

        if n > 1
            d2S_inc  = qpow * (qpow - 1) * (Sn.^(qpow - 2)) .* (In.^ppow);
            d2I_inc  = ppow * (ppow - 1) * (Sn.^qpow) .* (In.^(ppow - 2));
            d2SI_inc = qpow * ppow * (Sn.^(qpow - 1)) .* (In.^(ppow - 1));

            term_S = Dt * beta * (d2S_inc  .* (Sn1 - Sn) + d2SI_inc .* (In1 - In));
            term_I = Dt * beta * (d2SI_inc .* (Sn1 - Sn) + d2I_inc  .* (In1 - In));

            w_next = [lamS - term_S .* diff_lam;
                      lamI - term_I .* diff_lam];
        end
    end

    grad_costo = [grad_q, grad_p];
end


%-----------------------------------------------------------------%
%   grad_costo_1d_example1 approximates the cost gradient via     %
%   forward finite differences (used to verify adjoint gradient). %
%-----------------------------------------------------------------%
function grad_costo = grad_costo_1d_example1(meshparam1d, ...
    paramcoef, paramincid, paramd, ncomp, Sobs, Iobs)

    Epsilon = 1e-7;
    costo = cost_and_grad_1d_example1(meshparam1d, ...
        paramcoef, paramincid, paramd, ncomp, Sobs, Iobs);

    grad_costo = zeros(1, 2);
    for k = 1:2
        paramincid_pert = paramincid;
        paramincid_pert(k) = paramincid_pert(k) + Epsilon;
        costoplus = cost_and_grad_1d_example1(meshparam1d, ...
            paramcoef, paramincid_pert, paramd, ncomp, Sobs, Iobs);
        grad_costo(k) = (costoplus - costo) / Epsilon;
    end
end



%-----------------------------------------------------------------%
%   graficar_example_1_costo_convergence plots the 4 cost figures %
%   (full [0.1, 2.0]^2 and tight zoom around optimal [q*, p*])    %
%   directly in memory without external .txt files.               %
%-----------------------------------------------------------------%
function graficar_example_1_costo_convergence(paramincid_opt, EE, ...
    meshparam1d, paramcoef, paramd, ncomp, Sobs, Iobs)

    fprintf('|-----------------------------------------------------------------------|\n');
    fprintf('|---   Computing and plotting cost surfaces and contours...          ---|\n');
    fprintf('|---   This process may take a few minutes, please wait.             ---|\n');
    fprintf('|-----------------------------------------------------------------------|\n');


    % Tight zoom window centered at the optimal point (radius = 0.08)
    delta = 0.08;
    q_min_z = max(0.05, paramincid_opt(1) - delta);
    q_max_z = paramincid_opt(1) + delta;
    p_min_z = max(0.05, paramincid_opt(2) - delta);
    p_max_z = paramincid_opt(2) + delta;

    % Configurations: {q_min, q_max, p_min, p_max, n_pts, is_zoom}
    configs = {
        0.1,     2.0,     0.1,     2.0,     100, false;  % Full domain
        q_min_z, q_max_z, p_min_z, p_max_z, 100, true    % Tight zoom around optimum
    };

    for c = 1:size(configs, 1)
        q_min   = configs{c, 1};
        q_max   = configs{c, 2};
        p_min   = configs{c, 3};
        p_max   = configs{c, 4};
        n_pts   = configs{c, 5};
        is_zoom = configs{c, 6};

        q_vec = linspace(q_min, q_max, n_pts);
        p_vec = linspace(p_min, p_max, n_pts);
        [qpot, ppot] = meshgrid(q_vec, p_vec);
        costosim = zeros(size(qpot));

        % Evaluate J(q,p) on the grid
        for idx = 1:numel(qpot)
            costosim(idx) = cost_and_grad_1d_example1(meshparam1d, ...
                paramcoef, [qpot(idx), ppot(idx)], paramd, ncomp, Sobs, Iobs);
        end

        niveles = linspace(min(costosim(:)), max(costosim(:)), 100);

        % 1. Contour plot
        figure;
        contour(qpot, ppot, costosim, niveles);
        axis([q_min q_max p_min p_max]);
        xlabel('$q$', 'FontSize', 16, 'Interpreter', 'latex');
        ylabel('$p$', 'FontSize', 16, 'Interpreter', 'latex');
        hold on;

        h1 = plot(1, 1, 's', 'LineWidth', 3, 'MarkerSize', 10);
        h2 = plot(paramincid_opt(1), paramincid_opt(2), 'd', 'LineWidth', 3, 'MarkerSize', 10);

        if ~is_zoom
            plot(EE(:, 1), EE(:, 2), ':k', 'LineWidth', 3);
            h0 = plot(EE(1, 1), EE(1, 2), '*', 'LineWidth', 3, 'MarkerSize', 10);
            legend([h0 h1 h2], '$e^{ig}$', '$e^{obs}$', '$e^{\infty}$', ...
                'FontSize', 16, 'Interpreter', 'latex', 'Location', 'southeast');
            fname_cont = 'FIGURAS_SEMA/contours_J_ex1';
            fname_surf = 'FIGURAS_SEMA/surface_J_ex1';
        else
            % Show individual iterates with markers in the zoomed window
            plot(EE(:, 1), EE(:, 2), ':ok', 'LineWidth', 2.5, 'MarkerSize', 6);
            legend([h1 h2], '$e^{obs}$', '$e^{\infty}$', ...
                'FontSize', 16, 'Interpreter', 'latex', 'Location', 'southeast');
            fname_cont = 'FIGURAS_SEMA/contours_J_ex1_zoom';
            fname_surf = 'FIGURAS_SEMA/surface_J_ex1_zoom';
        end




        set(gca, 'FontName', 'Times New Roman', 'FontSize', 16, ...
                 'FontWeight', 'bold', 'LineWidth', 1.5);
        print(fname_cont, '-depsc2', '-r300');
        exportgraphics(gcf, [fname_cont '.pdf'], 'ContentType', 'vector');


        % 2. 3D Surface plot
        figure;
        mesh(qpot, ppot, costosim, 'LineWidth', 2);
        xlim([q_min q_max]);
        ylim([p_min p_max]);
        xlabel('$q$', 'FontSize', 16, 'Interpreter', 'latex');
        ylabel('$p$', 'FontSize', 16, 'Interpreter', 'latex');
        zlabel('$J(q,p)$', 'FontSize', 16, 'Interpreter', 'latex');
        set(gca, 'FontName', 'Times New Roman', 'FontSize', 16, ...
                 'FontWeight', 'bold', 'LineWidth', 1.5);
        print(fname_surf, '-depsc2', '-r300');
        exportgraphics(gcf, [fname_surf '.pdf'], 'ContentType', 'vector');

    end
end

%-----------------------------------------------------------------%
%   verify_adjoint_gradient_example1 checks the discrete adjoint  %
%   gradient against forward finite differences at a test point.  %
%-----------------------------------------------------------------%
function verify_adjoint_gradient_example1(meshparam1d, paramcoef, paramd, ncomp, Sobs, Iobs)
    e_test = [1.5, 1.3];

    [~, g_adj] = cost_and_grad_1d_example1(meshparam1d, paramcoef, e_test, paramd, ncomp, Sobs, Iobs);
    g_fd       = grad_costo_1d_example1(meshparam1d, paramcoef, e_test, paramd, ncomp, Sobs, Iobs);

    rel_err   = norm(g_adj - g_fd) / norm(g_adj);
    cos_sim   = dot(g_adj, g_fd) / (norm(g_adj) * norm(g_fd));
    angle_deg = acosd(min(max(cos_sim, -1), 1));

    fprintf('|-----------------------------------------------------------------------|\n');
    fprintf('|--- Gradient Verification (Discrete Adjoint vs. Finite Differences) ---|\n');
    fprintf('|-----------------------------------------------------------------------|\n');
    fprintf('Test point (q, p)    : [%.4f, %.4f]\n', e_test(1), e_test(2));
    fprintf('Adjoint gradient     : [%.8e, %.8e]\n', g_adj(1), g_adj(2));
    fprintf('Finite-diff gradient : [%.8e, %.8e]\n', g_fd(1), g_fd(2));
    fprintf('Relative error       : %.2e | Direction angle: %.2e deg\n', rel_err, angle_deg);
    fprintf('------------------------------------------------------------------------\n\n');
end



%-----------------------------------------------------------------%
%   run_optimization_example1 executes fminunc with exact adjoint %
%   gradients and records the optimization trajectory [q, p, J].  %
%-----------------------------------------------------------------%
function [paramincid_opt, J_opt, exitflag, ...
    output, EE_history, elapsed_time] = ...
    run_optimization_example1(meshparam1d, paramcoef,...
    paramd, ncomp, Sobs, Iobs, e_ig)

    EE_history = zeros(0, 3);

    options = optimoptions('fminunc', ...
        'Algorithm', 'quasi-newton', ...
        'SpecifyObjectiveGradient', true, ...
        'Display', 'iter', ...
        'OptimalityTolerance', 1e-8, ...
        'StepTolerance', 1e-8, ...
        'FunctionTolerance', 1e-10, ...
        'OutputFcn', @record_step);

    obj_fun = @(e) cost_and_grad_1d_example1(meshparam1d, paramcoef, e, paramd, ncomp, Sobs, Iobs);

    tic;
    [paramincid_opt, J_opt, exitflag, output] = fminunc(obj_fun, e_ig, options);
    elapsed_time = toc;

    function stop = record_step(x, optimValues, state)
        stop = false;
        if strcmp(state, 'init') || strcmp(state, 'iter')
            EE_history(end + 1, :) = [x(1), x(2), optimValues.fval]; 
        end
    end
end

%-----------------------------------------------------------------%
%   print_summary_example1 prints the optimization summary table  %
%   consistent with Table 1 of the paper.                         %
%-----------------------------------------------------------------%
function print_summary_example1(elapsed_time, output, e_ig, ...
    paramincid_opt, paramincid, J_opt)
    fprintf('|-----------------------------------------------------------------------|\n');
    fprintf('|---           Results of optimization process                       ---|\n');
    fprintf('|-----------------------------------------------------------------------|\n');
    fprintf('Optimization finished in %.2f s (%d iterations)\n', elapsed_time, output.iterations);
    fprintf('Initial guess e^{ig} : (q, p) = (%.4f, %.4f)\n', e_ig(1), e_ig(2));
    fprintf('Optimal e^{inf}      : (q, p) = (%.6f, %.6f)\n', paramincid_opt(1), paramincid_opt(2));
    fprintf('True e^{obs}         : (q, p) = (%.6f, %.6f)\n', paramincid(1), paramincid(2));
    fprintf('Relative error       : %.2e\n', norm(paramincid_opt - paramincid) / norm(paramincid));
    fprintf('Final cost J(e^{inf}): %.4e\n', J_opt);
    fprintf('|-----------------------------------------------------------------------|\n');
end

%-----------------------------------------------------------------%
%   graficar_perfiles_ex1 plots the 3D space-time surfaces        %
%   S(x,t), I(x,t) and compares initial vs. optimal profiles at T.%
%-----------------------------------------------------------------%
function [x1, t, u, mass] = graficar_perfiles_ex1(meshparam1d, paramcoef, ...
    paramincid_true, e_ig, paramincid_opt, paramd, ncomp, data)

    % 1. Simulate true trajectories S(x,t), I(x,t)
    [x1, t, u, mass] = imex_SIS_1d(@icSIS_1d_type1, ...
        @linearized_rection_SIS_1D_vector, ...
        meshparam1d, paramcoef, paramincid_true, paramd, ncomp);

    M_full = length(x1);
    S = u(:, 1:M_full);
    I = u(:, M_full+1:end);

    La = x1(1);  Lb = x1(end);
    T0 = t(1);   Tf = t(end);
    Smin = min(S(:)); Smax = max(S(:));
    Imin = min(I(:)); Imax = max(I(:));

    fprintf('|-----------------------------------------------------------------------|\n');
    fprintf('|---   Plotting observed data and optimization profiles...           ---|\n');
    fprintf('|-----------------------------------------------------------------------|\n');


    % 3D Surface S(x,t)
    figure;
    mesh(x1, t, S, 'LineWidth', 2);
    axis([La Lb T0 Tf Smin Smax]);
    xlabel('$x$', 'FontSize', 16, 'Interpreter', 'latex');
    ylabel('$t$', 'FontSize', 16, 'Interpreter', 'latex');
    zlabel('$S(x,t)$', 'FontSize', 16, 'Interpreter', 'latex');
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 16, ...
             'FontWeight', 'bold', 'LineWidth', 1.5);
    print -depsc2 -r300 FIGURAS_SEMA/susceptibles_full_ex1;
    exportgraphics(gcf, 'FIGURAS_SEMA/susceptibles_full_ex1.pdf', ...
        'ContentType', 'vector');


    % 3D Surface I(x,t)
    figure;
    mesh(x1, t, I, 'LineWidth', 2);
    axis([La Lb T0 Tf Imin Imax]);
    xlabel('$x$', 'FontSize', 16, 'Interpreter', 'latex');
    ylabel('$t$', 'FontSize', 16, 'Interpreter', 'latex');
    zlabel('$I(x,t)$', 'FontSize', 16, 'Interpreter', 'latex');
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 16, ...
             'FontWeight', 'bold', 'LineWidth', 1.5);
    print -depsc2 -r300 FIGURAS_SEMA/infected_full_ex1;
    exportgraphics(gcf, 'FIGURAS_SEMA/infected_full_ex1.pdf', ...
        'ContentType', 'vector');

    % 2. Simulate initial guess (e^{ig}) and optimal solution (e^{\infty})
    [~, ~, uig] = imex_SIS_1d(@icSIS_1d_type1, ...
        @linearized_rection_SIS_1D_vector, ...
        meshparam1d, paramcoef, e_ig, paramd, ncomp);
    Sig_T = uig(end, 1:M_full);
    Iig_T = uig(end, M_full+1:end);

    [~, ~, uinf] = imex_SIS_1d(@icSIS_1d_type1, ...
        @linearized_rection_SIS_1D_vector, ...
        meshparam1d, paramcoef, paramincid_opt, paramd, ncomp);
    Sinf_T = uinf(end, 1:M_full);
    Iinf_T = uinf(end, M_full+1:end);

    % Y-axis limits with a 5% visual padding
    S_all = [data(:, 2); Sig_T(:); Sinf_T(:)];
    I_all = [data(:, 3); Iig_T(:); Iinf_T(:)];
    padS = 0.05 * max(max(S_all) - min(S_all), 1e-6);
    padI = 0.05 * max(max(I_all) - min(I_all), 1e-6);

    % Final time profile S(x,T)
    figure;
    plot(data(:, 1), data(:, 2), 'o', ...
         x1, Sig_T, '--', ...
         x1, Sinf_T, '-', ...
         'LineWidth', 3, 'MarkerSize', 10);
    axis([La Lb (min(S_all) - padS) (max(S_all) + padS)]);
    xlabel('$x$', 'FontSize', 16, 'Interpreter', 'latex');
    ylabel('$S(x,T)$', 'FontSize', 16, 'Interpreter', 'latex');
    legend('$S^{obs}$', '$S^{ig}$', '$S^{\infty}$', ...
        'FontSize', 16, 'Interpreter', 'latex', 'Location', 'southeast');
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 16, ...
             'FontWeight', 'bold', 'LineWidth', 1.5);
    print -depsc2 -r300 FIGURAS_SEMA/susceptibles_profiles_ex1;
    exportgraphics(gcf, 'FIGURAS_SEMA/susceptibles_profiles_ex1.pdf', ...
        'ContentType', 'vector');

    % Final time profile I(x,T)
    figure;
    plot(data(:, 1), data(:, 3), 'o', ...
         x1, Iig_T, '--', ...
         x1, Iinf_T, '-', ...
         'LineWidth', 3, 'MarkerSize', 10);
    axis([La Lb (min(I_all) - padI) (max(I_all) + padI)]);
    xlabel('$x$', 'FontSize', 16, 'Interpreter', 'latex');
    ylabel('$I(x,T)$', 'FontSize', 16, 'Interpreter', 'latex');
    legend('$I^{obs}$', '$I^{ig}$', '$I^{\infty}$', ...
        'FontSize', 16, 'Interpreter', 'latex', 'Location', 'northeast');
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 16, ...
             'FontWeight', 'bold', 'LineWidth', 1.5);
    print -depsc2 -r300 FIGURAS_SEMA/infected_profiles_ex1;
    exportgraphics(gcf, 'FIGURAS_SEMA/infected_profiles_ex1.pdf', ...
        'ContentType', 'vector');
end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%                        END                  %%%%
%%%%                      FUNCTIONS              %%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%