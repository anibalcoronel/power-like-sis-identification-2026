clear;
close all;
clc;
if ~exist('FIGURAS_SEMA_2D', 'dir'), mkdir('FIGURAS_SEMA_2D'); end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%  Author: Anibal Coronel Perez                                   %
%  Date  : December 18, 2026                                         %
%  2D Simulation and Parameter Identification (10 parameters)     %
%  for the SIS Reaction-Diffusion Model on [0,1]x[0,1]x[0,T]      %
%  Coronel et al. 2026 (SeMA Journal).                            %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%                HEAD BEGIN                    %%%%
%%%%   DATA: GEOMETRIC AND EQUATION PARAMETERS    %%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%% SYSTEM EQUATIONS %%%%
ncomp = 2;  % Number of compartments (S, I)

%%%% GEOMETRIC DATA: 2D DOMAIN [0,1]x[0,1] AND MESH %%%%
L1i = 0;    % Left boundary for x1
L1f = 1;    % Right boundary for x1
L2i = 0;    % Bottom boundary for x2
L2f = 1;    % Top boundary for x2
Ti  = 0;    % Initial time
Tf  = 1;    % Final time
M1  = 30;   % Interior nodes in x1 (total M1+2)
M2  = 30;   % Interior nodes in x2 (total M2+2)
Nt  = 200;  % Temporal subintervals

meshparam2d = [L1i, L1f, L2i, L2f, Ti, Tf, M1, M2, Nt];

%%%% REACTION PARAMETERS (True e^{obs}, 10 parameters) %%%%
beta  = [0.2, 1.5, 1.0, 0.7, 75.0];  % [beta_0, alpha_0, k_0, alpha_1, k_1]
gamma = [0.05, 0.30, 1.0];           % [gamma_min, gamma_max, k_2]
qpow  = 1.0;                         % Power q > 0
ppow  = 1.0;                         % Power 0 < p <= 1

paramcoef  = [beta, gamma];          % 8 parameters
paramincid = [qpow, ppow];           % 2 parameters

%%%% DIFFUSION PARAMETERS %%%%
d1 = 0.003;                          % Susceptible diffusion d_S
d2 = 0.002;                          % Infected diffusion d_I
paramd = [d1, d2];


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%                HEAD END                      %%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%    PARAMETER IDENTIFICATION & FIGURES        %%%%
%%%%    FOR EXAMPLE 4 (2D)                        %%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


% *******************************************************************%
% STEP 0: 2D Mesh + Observation + Adjoint Gradient Verification.     %
% *******************************************************************%
[L1i, L1f, L2i, L2f, Ti, Tf, M1, M2, Nt, Dx1, Dx2, Dt, x1, x2, X1, X2, t] = ...
    mesh_calculus2d(meshparam2d);

% Fine-mesh synthetic observations (80x80x320, no inverse crime)
[Sobs, Iobs, diag_data] = observation_example4_2d(X1, X2);

% Verify discrete 2D adjoint gradient against finite differences
verify_adjoint_gradient_example4_2d(meshparam2d, paramd, ncomp, Sobs, Iobs);

% *******************************************************************%
% STEP 1: Parameter identification with fmincon + 2D Adjoint.        %
% *******************************************************************%
% Initial guess e^{ig} matching Table 4: [beta0, alpha0, k0, alpha1, k1, gmin, gmax, k2, q, p]
e_ig = [0.7, 1.0, 2.0, 0.5, 100.0, 0.08, 0.8, 2.0, 2.0, 2.0];

[param_opt, J_opt, exitflag, output, EE_history, elapsed_time] = ...
    run_optimization_example4_2d(meshparam2d, paramd, ncomp, Sobs, Iobs, e_ig);

print_summary_example4_2d(elapsed_time, output, e_ig, param_opt, [paramcoef, paramincid], J_opt);

% *******************************************************************%
% STEP 2: Plot 2D surfaces and diagonal cross-sections at t = T.     %
% *******************************************************************%
fprintf('|-----------------------------------------------------------------------|\n');
fprintf('|---   Plotting 2D surfaces and diagonal optimization profiles...     ---|\n');
fprintf('|-----------------------------------------------------------------------|\n');
graficar_resultados_ejemplo4_2d(meshparam2d, [paramcoef, paramincid], ...
    paramd, ncomp, e_ig, param_opt, diag_data);

% *******************************************************************%
% STEP 3: End.                                                       %
% *******************************************************************%
close all;
fprintf('Done! All 2D Example 4 figures have been printed to "FIGURAS_SEMA_2D".\n');



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%    PARAMETER IDENTIFICATION & FIGURES        %%%%
%%%%    FOR EXAMPLE 4 (2D)                        %%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%                        BEGIN                %%%%
%%%%                      FUNCTIONS              %%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%-----------------------------------------------------------------%
%   mesh_calculus2d builds the 2D spatial-temporal grid.          %
%-----------------------------------------------------------------%
function [L1i, L1s, L2i, L2s, Ti, Tf, M1, M2, N, Dx1, Dx2, Dt, x1, x2, X1, X2, t] = ...
    mesh_calculus2d(meshparam2d)

    L1i = meshparam2d(1);  L1s = meshparam2d(2);
    L2i = meshparam2d(3);  L2s = meshparam2d(4);
    Ti  = meshparam2d(5);  Tf  = meshparam2d(6);
    M1  = meshparam2d(7);  M2  = meshparam2d(8);
    N   = meshparam2d(9);

    Dx1 = (L1s - L1i) / (M1 + 1);
    Dx2 = (L2s - L2i) / (M2 + 1);
    Dt  = (Tf - Ti) / N;

    x1 = linspace(L1i, L1s, M1 + 2);
    x2 = linspace(L2i, L2s, M2 + 2);
    [X1, X2] = ndgrid(x1, x2);  % Size [(M1+2) x (M2+2)]
    t  = linspace(Ti, Tf, N + 1);
end

%-----------------------------------------------------------------%
%   gaussian_pulse_2d evaluates the localized Gaussian pulse      %
%   Phi(x1,x2; xc,yc,sigma) = exp(-((x1-xc)^2+(x2-yc)^2)/sigma^2).%
%-----------------------------------------------------------------%
function Phi = gaussian_pulse_2d(X1, X2, xc, yc, sigma)
    Phi = exp(-((X1 - xc).^2 + (X2 - yc).^2) / (sigma^2));
end

%-----------------------------------------------------------------%
%   icSIS_2d_type4 computes smooth two-hotspot initial data       %
%   S0(x1,x2) and I0(x1,x2) on [0,1]x[0,1] via Gaussian pulses.   %
%-----------------------------------------------------------------%
function [S0_mat, I0_mat] = icSIS_2d_type4(X1, X2)
    Phi1 = gaussian_pulse_2d(X1, X2, 0.30, 0.35, sqrt(1/40));
    Phi2 = gaussian_pulse_2d(X1, X2, 0.70, 0.65, sqrt(1/50));

    S0_mat = 5.0 - 0.5 * Phi1 - 0.3 * Phi2;
    I0_mat = 0.1 + 0.5 * Phi1 + 0.3 * Phi2;
end

%-----------------------------------------------------------------%
%   beta_2d_type4 evaluates beta(x1,x2,t) according to Eq. (4)    %
%   on the interior nodes [M1 x M2 x (N+1)].                      %
%-----------------------------------------------------------------%
function Beta3D = beta_2d_type4(X1_int, X2_int, t, paramcoef)
    beta0  = paramcoef(1);
    alpha0 = paramcoef(2);
    k0     = paramcoef(3);
    alpha1 = paramcoef(4);
    k1     = paramcoef(5);

    xm = 0.25;  ym = 0.30;  sigma_m = 0.15;  tc = 0.5;

    Phi_m = gaussian_pulse_2d(X1_int, X2_int, xm, ym, sigma_m);  % [M1 x M2]

    [M1, M2] = size(X1_int);
    N_steps  = length(t);
    Beta3D   = zeros(M1, M2, N_steps);

    for n = 1:N_steps
        step_change     = 1 + ((k0 - 1) / 2) * (1 + tanh(k1 * (t(n) - tc)));
        seasonal_factor = 1 + alpha1 * sin(2 * pi * t(n));
        Beta3D(:, :, n) = (beta0 + alpha0 * Phi_m * step_change) * seasonal_factor;
    end
end

%-----------------------------------------------------------------%
%   gamma_2d_type4 evaluates gamma(x1,x2,t) according to Eq. (5)  %
%   on the interior nodes [M1 x M2 x (N+1)].                      %
%-----------------------------------------------------------------%
function Gamma3D = gamma_2d_type4(X1_int, X2_int, t, paramcoef)
    gmin = paramcoef(6);
    gmax = paramcoef(7);
    k2   = paramcoef(8);

    xh = 0.75;  yh = 0.70;  sigma_h = 0.15;  T_final = t(end);

    Phi_h         = gaussian_pulse_2d(X1_int, X2_int, xh, yh, sigma_h);  % [M1 x M2]
    spatial_gamma = gmin + (gmax - gmin) * Phi_h;                        % [M1 x M2]

    [M1, M2] = size(X1_int);
    N_steps  = length(t);
    Gamma3D  = zeros(M1, M2, N_steps);

    for n = 1:N_steps
        time_trend       = 1 + (k2 - 1) * (t(n) / T_final);
        Gamma3D(:, :, n) = spatial_gamma * time_trend;
    end
end



%-----------------------------------------------------------------%
%   Laplacian_2d_approach builds the 2D sparse Kronecker Laplacian %
%   with homogeneous Neumann boundary conditions.                 %
%-----------------------------------------------------------------%
function Dt_times_Laplacian2d = Laplacian_2d_approach(Dx1, Dx2, Dt, M1, M2, paramd)
    H1 = spdiags([-ones(M1,1), [1; 2*ones(M1-2,1); 1], -ones(M1,1)], -1:1, M1, M1);
    H2 = spdiags([-ones(M2,1), [1; 2*ones(M2-2,1); 1], -ones(M2,1)], -1:1, M2, M2);

    I1 = speye(M1);
    I2 = speye(M2);

    L2D = (1 / Dx1^2) * kron(I2, H1) + (1 / Dx2^2) * kron(H2, I1);
    Dt_times_Laplacian2d = blkdiag(paramd(1) * Dt * L2D, paramd(2) * Dt * L2D);
end

%-----------------------------------------------------------------%
%   linearized_reaction_SIS_2D_vector builds sparse reaction      %
%   Jacobian and RHS vector on interior nodes (M = M1*M2).        %
%-----------------------------------------------------------------%
function [Dt_React, Rhs_system] = linearized_reaction_SIS_2D_vector( ...
    Vn, Dt, M_tot, paramincid, Beta_vec, Gamma_vec)

    qpow = paramincid(1);
    ppow = paramincid(2);

    Sn = Vn(1:M_tot);
    In = Vn(M_tot+1:2*M_tot);

    Sn_safe = max(Sn, 1e-14);
    In_safe = max(In, 1e-14);

    incid   = (Sn_safe.^qpow) .* (In_safe.^ppow);
    DSincid = qpow * (Sn_safe.^(qpow - 1)) .* (In_safe.^ppow);
    DIincid = ppow * (Sn_safe.^qpow) .* (In_safe.^(ppow - 1));

    Efen   = -Beta_vec .* incid + Gamma_vec .* In;
    DSEfen = -Beta_vec .* DSincid;
    DIEfen = -Beta_vec .* DIincid + Gamma_vec;

    GS = spdiags(-Dt * DSEfen, 0, M_tot, M_tot);
    GI = spdiags(-Dt * DIEfen, 0, M_tot, M_tot);
    Dt_React = [ GS,  GI;
                -GS, -GI];

    react_term = Dt * (Efen - DSEfen .* Sn - DIEfen .* In);
    Rhs_system = [Sn + react_term;
                  In - react_term];
end

%-----------------------------------------------------------------%
%   apply_neumann_bc_2d reconstructs full [(M1+2)x(M2+2)] grid.   %
%-----------------------------------------------------------------%
function U_full = apply_neumann_bc_2d(U_int, M1, M2)
    U_grid = reshape(U_int, M1, M2);
    U_full = zeros(M1 + 2, M2 + 2);
    U_full(2:M1+1, 2:M2+1) = U_grid;
    U_full(1, 2:M2+1)      = U_grid(1, :);
    U_full(M1+2, 2:M2+1)   = U_grid(end, :);
    U_full(:, 1)           = U_full(:, 2);
    U_full(:, M2+2)        = U_full(:, M2+1);
end

%-----------------------------------------------------------------%
%   imex_SIS_2d solves the 2D SIS reaction-diffusion system.      %
%-----------------------------------------------------------------%
function [X1, X2, t, S_final, I_final, S_hist, I_hist] = imex_SIS_2d( ...
    meshparam2d, paramcoef, paramincid, paramd)

    [~, ~, ~, ~, ~, ~, M1, M2, N, Dx1, Dx2, Dt, ~, ~, X1, X2, t] = ...
        mesh_calculus2d(meshparam2d);

    M_tot  = M1 * M2;
    X1_int = X1(2:M1+1, 2:M2+1);
    X2_int = X2(2:M1+1, 2:M2+1);

    Beta3D  = beta_2d_type4(X1_int, X2_int, t, paramcoef);
    Gamma3D = gamma_2d_type4(X1_int, X2_int, t, paramcoef);

    [S0_mat, I0_mat] = icSIS_2d_type4(X1, X2);
    Sn = reshape(S0_mat(2:M1+1, 2:M2+1), M_tot, 1);
    In = reshape(I0_mat(2:M1+1, 2:M2+1), M_tot, 1);

    store_hist = (nargout >= 6);
    if store_hist
        S_hist = zeros(M_tot, N + 1);
        I_hist = zeros(M_tot, N + 1);
        S_hist(:, 1) = Sn;
        I_hist(:, 1) = In;
    end

    Dt_Lap = Laplacian_2d_approach(Dx1, Dx2, Dt, M1, M2, paramd);
    Id     = speye(2 * M_tot);

    for n = 1:N
        Beta_vec  = reshape(Beta3D(:, :, n + 1), M_tot, 1);
        Gamma_vec = reshape(Gamma3D(:, :, n + 1), M_tot, 1);
        [Dt_React, Rhsn] = linearized_reaction_SIS_2D_vector( ...
            [Sn; In], Dt, M_tot, paramincid, Beta_vec, Gamma_vec);

        vnew = (Id + Dt_Lap + Dt_React) \ Rhsn;
        Sn = vnew(1:M_tot);
        In = vnew(M_tot+1:2*M_tot);

        if store_hist
            S_hist(:, n + 1) = Sn;
            I_hist(:, n + 1) = In;
        end
    end

    S_final = apply_neumann_bc_2d(Sn, M1, M2);
    I_final = apply_neumann_bc_2d(In, M1, M2);
end

%-----------------------------------------------------------------%
%   observation_example4_2d generates fine-mesh 2D observations   %
%   (80x80x320) without inverse crime.                            %
%-----------------------------------------------------------------%
function [Sobs, Iobs, diag_data] = observation_example4_2d(X1, X2)
    mesh_fine =[0, 1, 0, 1, 0, 1, 80, 80, 320];
    paramcoef_true  = [0.2, 1.5, 1.0, 0.7, 75.0, 0.05, 0.30, 1.0];
    paramincid_true = [1.0, 1.0];
    paramd_true     = [0.003, 0.002];

    [X1_f, X2_f, ~, S_f, I_f] = imex_SIS_2d( ...
        mesh_fine, paramcoef_true, paramincid_true, paramd_true);

    Sobs = interpn(X1_f, X2_f, S_f, X1, X2, 'spline');
    Iobs = interpn(X1_f, X2_f, I_f, X1, X2, 'spline');

    s_sensors = linspace(0, 1, 11).';
    S_diag = interpn(X1_f, X2_f, S_f, s_sensors, s_sensors, 'spline');
    I_diag = interpn(X1_f, X2_f, I_f, s_sensors, s_sensors, 'spline');
    diag_data = [s_sensors, S_diag, I_diag];
end

%-----------------------------------------------------------------%
%   cost_and_grad_1d_example4_2d computes 2D cost J and exact     %
%   discrete adjoint gradient wrt all 10 parameters.              %
%-----------------------------------------------------------------%
function [costo, grad_costo] = cost_and_grad_1d_example4_2d(meshparam2d, ...
    param_full, paramd, ~, Sobs, Iobs)

    paramcoef  = param_full(1:8);
    paramincid = param_full(9:10);

    [~, ~, ~, ~, ~, ~, M1, M2, N, Dx1, Dx2, Dt, ~, ~, X1, X2, t] = ...
        mesh_calculus2d(meshparam2d);

    M_tot   = M1 * M2;
    area    = Dx1 * Dx2;
    T_final = t(end);

    if nargout < 2
        [~, ~, ~, SN_full, IN_full] = imex_SIS_2d(meshparam2d, paramcoef, paramincid, paramd);
    else
        [~, ~, ~, SN_full, IN_full, S_hist, I_hist] = imex_SIS_2d( ...
            meshparam2d, paramcoef, paramincid, paramd);
    end

    if any(~isfinite(SN_full(:))) || any(~isfinite(IN_full(:)))
        costo = 1e10;
        if nargout >= 2, grad_costo = zeros(1, 10); end
        return;
    end

    costo = 0.5 * area * (sum((Sobs(:) - SN_full(:)).^2) + sum((Iobs(:) - IN_full(:)).^2));

    if nargout < 2
        return;
    end

    % --- Fold Neumann boundary/corner residuals into interior adjoint terminal condition ---
    resS = SN_full - Sobs;
    resI = IN_full - Iobs;

    wS_grid = resS(2:M1+1, 2:M2+1);
    wI_grid = resI(2:M1+1, 2:M2+1);

    % Left/Right edges
    wS_grid(1, :)   = wS_grid(1, :)   + resS(1, 2:M2+1);
    wS_grid(end, :) = wS_grid(end, :) + resS(M1+2, 2:M2+1);
    wI_grid(1, :)   = wI_grid(1, :)   + resI(1, 2:M2+1);
    wI_grid(end, :) = wI_grid(end, :) + resI(M1+2, 2:M2+1);

    % Bottom/Top edges
    wS_grid(:, 1)   = wS_grid(:, 1)   + resS(2:M1+1, 1);
    wS_grid(:, end) = wS_grid(:, end) + resS(2:M1+1, M2+2);
    wI_grid(:, 1)   = wI_grid(:, 1)   + resI(2:M1+1, 1);
    wI_grid(:, end) = wI_grid(:, end) + resI(2:M1+1, M2+2);

    % 4 Corners
    wS_grid(1, 1)     = wS_grid(1, 1)     + resS(1, 1);
    wS_grid(end, 1)   = wS_grid(end, 1)   + resS(M1+2, 1);
    wS_grid(1, end)   = wS_grid(1, end)   + resS(1, M2+2);
    wS_grid(end, end) = wS_grid(end, end) + resS(M1+2, M2+2);

    wI_grid(1, 1)     = wI_grid(1, 1)     + resI(1, 1);
    wI_grid(end, 1)   = wI_grid(end, 1)   + resI(M1+2, 1);
    wI_grid(1, end)   = wI_grid(1, end)   + resI(1, M2+2);
    wI_grid(end, end) = wI_grid(end, end) + resI(M1+2, M2+2);

    w_next = area * [wS_grid(:); wI_grid(:)];

    % --- Precompute partial derivatives of beta(x1,x2,t) and gamma(x1,x2,t) ---
    X1_int = X1(2:M1+1, 2:M2+1);
    X2_int = X2(2:M1+1, 2:M2+1);
    x_vec  = X1_int(:);
    y_vec  = X2_int(:);
    t_vec  = t(2:N+1);   % [1 x N]

    beta0  = paramcoef(1); alpha0 = paramcoef(2); k0 = paramcoef(3);
    alpha1 = paramcoef(4); k1     = paramcoef(5);
    gmin   = paramcoef(6); gmax   = paramcoef(7); k2 = paramcoef(8);

    xm = 0.25; ym = 0.30; sigma_m = 0.15; tc = 0.5;
    xh = 0.75; yh = 0.70; sigma_h = 0.15;

    Phi_m = gaussian_pulse_2d(x_vec, y_vec, xm, ym, sigma_m);   % [M_tot x 1]
    Phi_h = gaussian_pulse_2d(x_vec, y_vec, xh, yh, sigma_h);   % [M_tot x 1]

    th_t   = tanh(k1 * (t_vec - tc));                           % [1 x N]
    sech2  = 1 - th_t.^2;                                       % [1 x N]
    step_t = 1 + ((k0 - 1) / 2) * (1 + th_t);                   % [1 x N]
    seas_t = 1 + alpha1 * sin(2 * pi * t_vec);                  % [1 x N]
    base_b = beta0 + alpha0 * (Phi_m * step_t);                 % [M_tot x N]

    dbeta_de = cell(1, 5);
    dbeta_de{1} = repmat(seas_t, M_tot, 1);
    dbeta_de{2} = Phi_m * (step_t .* seas_t);
    dbeta_de{3} = (alpha0 * 0.5) * (Phi_m * ((1 + th_t) .* seas_t));
    dbeta_de{4} = base_b .* repmat(sin(2 * pi * t_vec), M_tot, 1);
    dbeta_de{5} = (alpha0 * ((k0 - 1) / 2)) * (Phi_m * ((t_vec - tc) .* sech2 .* seas_t));

    spat_g = gmin + (gmax - gmin) * Phi_h;                      % [M_tot x 1]
    time_g = 1 + (k2 - 1) * (t_vec / T_final);                  % [1 x N]

    dgamma_de = cell(1, 3);
    dgamma_de{1} = (1 - Phi_h) * time_g;                        % [M_tot x N]
    dgamma_de{2} = Phi_h * time_g;                              % [M_tot x N]
    dgamma_de{3} = spat_g * (t_vec / T_final);                  % [M_tot x N]

    Beta3D  = beta_2d_type4(X1_int, X2_int, t, paramcoef);
    Gamma3D = gamma_2d_type4(X1_int, X2_int, t, paramcoef);

    Dt_Lap = Laplacian_2d_approach(Dx1, Dx2, Dt, M1, M2, paramd);
    Id     = speye(2 * M_tot);

    qpow = paramincid(1);
    ppow = paramincid(2);
    grad_costo = zeros(1, 10);

    for n = N:-1:1
        Sn  = max(S_hist(:, n), 1e-14);
        In  = max(I_hist(:, n), 1e-14);
        Sn1 = S_hist(:, n + 1);
        In1 = I_hist(:, n + 1);

        beta_vec  = reshape(Beta3D(:, :, n + 1), M_tot, 1);
        gamma_vec = reshape(Gamma3D(:, :, n + 1), M_tot, 1);
        [Dt_React, ~] = linearized_reaction_SIS_2D_vector( ...
            [Sn; In], Dt, M_tot, paramincid, beta_vec, gamma_vec);

        A_n = Id + Dt_Lap + Dt_React;
        lambda = A_n.' \ w_next;

        lamS = lambda(1:M_tot);
        lamI = lambda(M_tot+1:2*M_tot);
        diff_lam = lamI - lamS;

        incid  = (Sn.^qpow) .* (In.^ppow);
        dS_inc = qpow * (Sn.^(qpow - 1)) .* (In.^ppow);
        dI_inc = ppow * (Sn.^qpow) .* (In.^(ppow - 1));
        lin_inc_factor = incid + dS_inc .* (Sn1 - Sn) + dI_inc .* (In1 - In);

        for j = 1:5
            grad_costo(j) = grad_costo(j) + Dt * sum(diff_lam .* dbeta_de{j}(:, n) .* lin_inc_factor);
        end
        for j = 1:3
            grad_costo(5 + j) = grad_costo(5 + j) - Dt * sum(diff_lam .* dgamma_de{j}(:, n) .* In1);
        end

        logS = log(Sn);
        logI = log(In);
        dR_dq = beta_vec .* (incid .* logS + (Sn.^(qpow - 1)) .* (In.^ppow) .* (1 + qpow * logS) .* (Sn1 - Sn) + ppow * (Sn.^qpow) .* (In.^(ppow - 1)) .* logS .* (In1 - In));
        dR_dp = beta_vec .* (incid .* logI + qpow * (Sn.^(qpow - 1)) .* (In.^ppow) .* logI .* (Sn1 - Sn) + (Sn.^qpow) .* (In.^(ppow - 1)) .* (1 + ppow * logI) .* (In1 - In));

        grad_costo(9)  = grad_costo(9)  + Dt * sum(diff_lam .* dR_dq);
        grad_costo(10) = grad_costo(10) + Dt * sum(diff_lam .* dR_dp);

        if n > 1
            d2S_inc  = qpow * (qpow - 1) * (Sn.^(qpow - 2)) .* (In.^ppow);
            d2I_inc  = ppow * (ppow - 1) * (Sn.^qpow) .* (In.^(ppow - 2));
            d2SI_inc = qpow * ppow * (Sn.^(qpow - 1)) .* (In.^(ppow - 1));

            term_S = Dt * beta_vec .* (d2S_inc  .* (Sn1 - Sn) + d2SI_inc .* (In1 - In));
            term_I = Dt * beta_vec .* (d2SI_inc .* (Sn1 - Sn) + d2I_inc  .* (In1 - In));

            w_next = [lamS - term_S .* diff_lam;
                      lamI - term_I .* diff_lam];
        end
    end
end



%-----------------------------------------------------------------%
%   grad_costo_1d_example4_2d approximates gradient via FD.        %
%-----------------------------------------------------------------%
function grad_costo = grad_costo_1d_example4_2d(meshparam2d, ...
    param_full, paramd, ncomp, Sobs, Iobs)

    Epsilon    = 1e-7;
    costo      = cost_and_grad_1d_example4_2d(meshparam2d, param_full, paramd, ncomp, Sobs, Iobs);
    n_params   = length(param_full);
    grad_costo = zeros(1, n_params);

    for k = 1:n_params
        param_pert = param_full;
        step_k = Epsilon * max(1, abs(param_full(k)));
        param_pert(k) = param_pert(k) + step_k;
        costoplus = cost_and_grad_1d_example4_2d(meshparam2d, param_pert, paramd, ncomp, Sobs, Iobs);
        grad_costo(k) = (costoplus - costo) / step_k;
    end
end



%-----------------------------------------------------------------%
%   verify_adjoint_gradient_example4_2d checks 2D adjoint vs FD.  %
%-----------------------------------------------------------------%
function verify_adjoint_gradient_example4_2d(meshparam2d, paramd, ncomp, Sobs, Iobs)
    e_test = [0.25, 1.2, 0.8, 0.55, 60.0, 0.08, 0.25, 1.3, 1.15, 0.90];

    [~, g_adj] = cost_and_grad_1d_example4_2d(meshparam2d, e_test, paramd, ncomp, Sobs, Iobs);
    g_fd       = grad_costo_1d_example4_2d(meshparam2d, e_test, paramd, ncomp, Sobs, Iobs);

    rel_err   = norm(g_adj - g_fd) / norm(g_adj);
    cos_sim   = dot(g_adj, g_fd) / (norm(g_adj) * norm(g_fd));
    angle_deg = acosd(min(max(cos_sim, -1), 1));

    names = {'beta0 ', 'alpha0', 'k0    ', 'alpha1', 'k1    ', ...
             'gmin  ', 'gmax  ', 'k2    ', 'q     ', 'p     '};

    fprintf('|-----------------------------------------------------------------------|\n');
    fprintf('|--- Gradient Verification 2D Ex. 4 (Adjoint vs. Finite Differences) ---|\n');
    fprintf('|-----------------------------------------------------------------------|\n');
    fprintf('Param  |   Adjoint Grad   | Finite-Diff Grad |  Rel. Diff\n');
    fprintf('-------|------------------|------------------|------------\n');
    for j = 1:10
        comp_err = abs(g_adj(j) - g_fd(j)) / max(abs(g_adj(j)), 1e-14);
        fprintf('%s | %16.8e | %16.8e |  %.2e\n', names{j}, g_adj(j), g_fd(j), comp_err);
    end
    fprintf('------------------------------------------------------------------------\n');
    fprintf('Global Relative Error: %.2e | Direction Angle: %.2e deg\n', rel_err, angle_deg);
    fprintf('------------------------------------------------------------------------\n\n');
end



%-----------------------------------------------------------------%
%   run_optimization_example4_2d runs fmincon with 2D adjoint.    %
%-----------------------------------------------------------------%
function [param_opt, J_opt, exitflag, output, EE_history, elapsed_time] = ...
    run_optimization_example4_2d(meshparam2d, paramd, ncomp, Sobs, Iobs, e_ig)

    EE_history = zeros(0, length(e_ig) + 1);

    lb = [1e-4, 0.0, 0.1, 0.0,   1.0, 1e-3, 1e-2,  0.1, 1e-2, 1e-2];
    ub = [2.0,  5.0, 10.0, 1.0, 200.0, 0.5,  1.0,  10.0, 3.0,  3.0];

    options = optimoptions('fmincon', ...
        'Algorithm', 'interior-point', ...
        'HessianApproximation', 'bfgs', ...
        'SpecifyObjectiveGradient', true, ...
        'Display', 'iter', ...
        'OptimalityTolerance', 1e-7, ...
        'StepTolerance', 1e-7, ...
        'FunctionTolerance', 1e-9, ...
        'MaxIterations', 500, ...
        'MaxFunctionEvaluations', 1500, ...
        'OutputFcn', @record_step);

    obj_fun = @(e) cost_and_grad_1d_example4_2d(meshparam2d, e, paramd, ncomp, Sobs, Iobs);

    tic;
    [param_opt, J_opt, exitflag, output] = fmincon(obj_fun, e_ig, [], [], [], [], lb, ub, [], options);
    elapsed_time = toc;

    function stop = record_step(x, optimValues, state)
        stop = false;
        if strcmp(state, 'init') || strcmp(state, 'iter')
            EE_history(end + 1, :) = [x(:).', optimValues.fval]; 
        end
    end
end



%-----------------------------------------------------------------%
%   print_summary_example4_2d prints the 10-parameter table.      %
%-----------------------------------------------------------------%
function print_summary_example4_2d(elapsed_time, output, e_ig, param_opt, param_true, J_opt)
    names = {'beta0 ', 'alpha0', 'k0    ', 'alpha1', 'k1    ', ...
             'gmin  ', 'gmax  ', 'k2    ', 'q     ', 'p     '};

    fprintf('|-----------------------------------------------------------------------|\n');
    fprintf('|---        Results of 2D Optimization Process (Example 4)           ---|\n');
    fprintf('|-----------------------------------------------------------------------|\n');
    fprintf('Optimization finished in %.2f s (%d iterations)\n', elapsed_time, output.iterations);
    fprintf('Final cost J(e^{inf}): %.4e\n', J_opt);
    fprintf('Global relative error: %.2e\n', norm(param_opt - param_true) / norm(param_true));
    fprintf('-------------------------------------------------------------------------\n');
    fprintf('Param  |   Initial (e^ig) |  Optimal (e^inf) |    True (e^obs)  | Rel. Err\n');
    fprintf('-------|------------------|------------------|------------------|---------\n');
    for j = 1:length(param_true)
        rel_j = abs(param_opt(j) - param_true(j)) / abs(param_true(j));
        fprintf('%s | %16.6f | %16.6f | %16.6f | %.2e\n', ...
            names{j}, e_ig(j), param_opt(j), param_true(j), rel_j);
    end
    fprintf('|-----------------------------------------------------------------------|\n\n');
end

%-----------------------------------------------------------------%
%   graficar_resultados_ejemplo4_2d plots the 14 manuscript figures %
%   on a high-resolution (150x150) visualization grid.            %
%-----------------------------------------------------------------%
function graficar_resultados_ejemplo4_2d(meshparam2d, param_true, ...
    paramd, ~, e_ig, param_opt, diag_data)

    paramcoef_true = param_true(1:8);  paramincid_true = param_true(9:10);
    paramcoef_ig   = e_ig(1:8);        paramincid_ig   = e_ig(9:10);
    paramcoef_opt  = param_opt(1:8);   paramincid_opt  = param_opt(9:10);

    [X1, X2, t, S_true, I_true] = imex_SIS_2d(meshparam2d, paramcoef_true, paramincid_true, paramd);
    [~, ~, ~, S_ig, I_ig]       = imex_SIS_2d(meshparam2d, paramcoef_ig,   paramincid_ig,   paramd);
    [~, ~, ~, S_opt, I_opt]     = imex_SIS_2d(meshparam2d, paramcoef_opt,  paramincid_opt,  paramd);

    % High-resolution grid (150x150) for smooth publication-quality 2D plots
    x_fine = linspace(meshparam2d(1), meshparam2d(2), 150);
    y_fine = linspace(meshparam2d(3), meshparam2d(4), 150);
    [X1_hr, X2_hr] = ndgrid(x_fine, y_fine);

    S_true_hr = interpn(X1, X2, S_true, X1_hr, X2_hr, 'spline');
    I_true_hr = interpn(X1, X2, I_true, X1_hr, X2_hr, 'spline');

    % --- FIGURE 1 (4 panels): States at t = T + diagonal cross-sections ---
    plot_2d_surface(X1_hr, X2_hr, S_true_hr, '$S^{obs}(x,y,T)$', 'FIGURAS_SEMA_2D/susceptibles_obs_2d');
    plot_2d_surface(X1_hr, X2_hr, I_true_hr, '$I^{obs}(x,y,T)$', 'FIGURAS_SEMA_2D/infected_obs_2d');

    s_grid = diag(X1);
    figure;
    plot(diag_data(:,1), diag_data(:,2), 'o', s_grid, diag(S_ig), '--', s_grid, diag(S_opt), '-', 'LineWidth', 3, 'MarkerSize', 10);
    xlabel('$x = y$', 'FontSize', 16, 'Interpreter', 'latex');
    ylabel('$S(x,x,T)$', 'FontSize', 16, 'Interpreter', 'latex');
    legend('$S^{obs}$', '$S^{ig}$', '$S^{\infty}$', 'FontSize', 16, 'Interpreter', 'latex', 'Location', 'best');
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 16, 'FontWeight', 'bold', 'LineWidth', 1.5);
    print -depsc2 -r300 FIGURAS_SEMA_2D/susceptibles_diag_2d;
    exportgraphics(gcf, 'FIGURAS_SEMA_2D/susceptibles_diag_2d.pdf', 'ContentType', 'vector');

    figure;
    plot(diag_data(:,1), diag_data(:,3), 'o', s_grid, diag(I_ig), '--', s_grid, diag(I_opt), '-', 'LineWidth', 3, 'MarkerSize', 10);
    xlabel('$x = y$', 'FontSize', 16, 'Interpreter', 'latex');
    ylabel('$I(x,x,T)$', 'FontSize', 16, 'Interpreter', 'latex');
    legend('$I^{obs}$', '$I^{ig}$', '$I^{\infty}$', 'FontSize', 16, 'Interpreter', 'latex', 'Location', 'best');
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 16, 'FontWeight', 'bold', 'LineWidth', 1.5);
    print -depsc2 -r300 FIGURAS_SEMA_2D/infected_diag_2d;
    exportgraphics(gcf, 'FIGURAS_SEMA_2D/infected_diag_2d.pdf', 'ContentType', 'vector');

    % --- FIGURE 2 (6 panels): beta and gamma (obs, ig, opt) at t = T (150x150) ---
    B_obs_T = squeeze(beta_2d_type4(X1_hr, X2_hr, t(end), paramcoef_true));
    B_ig_T  = squeeze(beta_2d_type4(X1_hr, X2_hr, t(end), paramcoef_ig));
    B_opt_T = squeeze(beta_2d_type4(X1_hr, X2_hr, t(end), paramcoef_opt));

    G_obs_T = squeeze(gamma_2d_type4(X1_hr, X2_hr, t(end), paramcoef_true));
    G_ig_T  = squeeze(gamma_2d_type4(X1_hr, X2_hr, t(end), paramcoef_ig));
    G_opt_T = squeeze(gamma_2d_type4(X1_hr, X2_hr, t(end), paramcoef_opt));

    plot_2d_surface(X1_hr, X2_hr, B_obs_T, '$\beta^{obs}(x,y,T)$',     'FIGURAS_SEMA_2D/beta_obs_2d');
    plot_2d_surface(X1_hr, X2_hr, B_ig_T,  '$\beta^{ig}(x,y,T)$',      'FIGURAS_SEMA_2D/beta_ig_2d');
    plot_2d_surface(X1_hr, X2_hr, B_opt_T, '$\beta^{\infty}(x,y,T)$',  'FIGURAS_SEMA_2D/beta_opt_2d');

    plot_2d_surface(X1_hr, X2_hr, G_obs_T, '$\gamma^{obs}(x,y,T)$',    'FIGURAS_SEMA_2D/gamma_obs_2d');
    plot_2d_surface(X1_hr, X2_hr, G_ig_T,  '$\gamma^{ig}(x,y,T)$',     'FIGURAS_SEMA_2D/gamma_ig_2d');
    plot_2d_surface(X1_hr, X2_hr, G_opt_T, '$\gamma^{\infty}(x,y,T)$', 'FIGURAS_SEMA_2D/gamma_opt_2d');

    % --- FIGURE 3 (4 panels): Power-like incidence S^q I^p (120x120) ---
    S_grid = linspace(0.1, 5.5, 120);
    I_grid = linspace(0.1, 6.0, 120);
    [SS, II] = meshgrid(S_grid, I_grid);

    Inc_obs  = (SS.^paramincid_true(1)) .* (II.^paramincid_true(2));
    Inc_ig   = (SS.^paramincid_ig(1))   .* (II.^paramincid_ig(2));
    Inc_iden = (SS.^paramincid_opt(1))  .* (II.^paramincid_opt(2));

    plot_incidence_2d(S_grid, I_grid, Inc_obs,  'Observed Incidence',      'FIGURAS_SEMA_2D/incidence_obs_2d_ex4');
    plot_incidence_2d(S_grid, I_grid, Inc_ig,   'Initial guess Incidence', 'FIGURAS_SEMA_2D/incidence_ig_2d_ex4');
    plot_incidence_2d(S_grid, I_grid, Inc_iden, 'Identified Incidence',    'FIGURAS_SEMA_2D/incidence_iden_2d_ex4');

    SI_diag = linspace(0.1, 5.5, 100);
    y_obs   = SI_diag.^(paramincid_true(1) + paramincid_true(2));
    y_ig    = SI_diag.^(paramincid_ig(1)   + paramincid_ig(2));
    y_iden  = SI_diag.^(paramincid_opt(1)  + paramincid_opt(2));

    figure;
    plot(SI_diag, y_obs, ':r', SI_diag, y_ig, '--k', SI_diag, y_iden, '-b', 'LineWidth', 2.5);
    xlim([0.1 5.5]);
    xlabel('$S = I$', 'FontSize', 16, 'Interpreter', 'latex');
    ylabel('Incidence', 'FontSize', 16, 'Interpreter', 'latex');
    legend('obs', 'ig', 'Ident', 'FontSize', 14, 'Location', 'northwest');
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 16, 'FontWeight', 'bold', 'LineWidth', 1.5);

    ax_inset = axes('Position', [0.22 0.35 0.25 0.25]);
    box on; hold on;
    plot(ax_inset, SI_diag, y_obs, ':r', SI_diag, y_iden, '-b', 'LineWidth', 2);
    xlim(ax_inset, [0.1 5.5]);
    ylim(ax_inset, [0 32]);
    xticks(ax_inset, 0:1:5);
    yticks(ax_inset, 0:10:30);
    set(ax_inset, 'FontName', 'Times New Roman', 'FontSize', 10, 'FontWeight', 'bold');

    print -depsc2 -r300 FIGURAS_SEMA_2D/incidence_comp_2d_ex4;
    exportgraphics(gcf, 'FIGURAS_SEMA_2D/incidence_comp_2d_ex4.pdf', 'ContentType', 'vector');
end



%-----------------------------------------------------------------%
%   plot_2d_surface helper for 2D planar top-down views (view(2)).%
%-----------------------------------------------------------------%
function plot_2d_surface(X1, X2, Z, z_label_str, filepath)
    figure;
    surf(X1, X2, Z, 'EdgeColor', 'none');
    view(2);
    axis equal tight;
    xlabel('$x$', 'FontSize', 16, 'Interpreter', 'latex');
    ylabel('$y$', 'FontSize', 16, 'Interpreter', 'latex');
    cb = colorbar;
    ylabel(cb, z_label_str, 'FontSize', 16, 'Interpreter', 'latex');
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 16, 'FontWeight', 'bold', 'LineWidth', 1.5);
    print(filepath, '-depsc2', '-r300');
    exportgraphics(gcf, [filepath '.pdf'], 'ContentType', 'image', 'Resolution', 300);
end

%-----------------------------------------------------------------%
%   plot_incidence_2d helper for S^q I^p surfaces.                %
%-----------------------------------------------------------------%
function plot_incidence_2d(S_vec, I_vec, Z, z_label_str, filepath)
    figure;
    surf(S_vec, I_vec, Z, 'EdgeColor', 'none');
    xlabel('$S$', 'FontSize', 16, 'Interpreter', 'latex');
    ylabel('$I$', 'FontSize', 16, 'Interpreter', 'latex');
    zlabel(z_label_str, 'FontSize', 16, 'Interpreter', 'latex');
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 16, ...
             'FontWeight', 'bold', 'LineWidth', 1.5);
    print(filepath, '-depsc2', '-r300');
    exportgraphics(gcf, [filepath '.pdf'], 'ContentType', 'image', 'Resolution', 300);
end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%                        END                %%%%
%%%%                      FUNCTIONS              %%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%



































