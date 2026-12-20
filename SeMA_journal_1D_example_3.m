clear;
close all;
clc;
if ~exist('FIGURAS_SEMA', 'dir'), mkdir('FIGURAS_SEMA'); end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%  Author: Anibal Coronel Perez                      %
%  Date  : March 25, 2026                            %
%  This file contains the information for simulation %
%  of SIS model with Diffusion Coronel et. al 2026.  %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%                HEAD BEGIN                    %%%%
%%%%   DATA: GEOMETRIC AND EQUATION PARAMETERS    %%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%% SYSTEM EQUATIONS %%%%
ncomp=2;  %Number of compartments.

%%%% GEOMETRIC DATA: DOMAIN AND MESH %%%%
L1i=0;    %Left boundary for x1.
L1f=1;    %Right boundary for x1.
Ti=0;     %Initial time of the process.
Tf=2;   %End time of the process.
M1=100;     %The spatial domain [L1i,L1f] is divided into M1+1 subintervals
Nt=2000;   %Number of subintervals of temporal domain [Ti,Tf].

meshparam1d=[L1i L1f Ti Tf M1  Nt];     % Mesh parameters.

%%%% REACTION PARAMETERS %%%%
beta  = [0.2, 1.5, 1.0, 0.7, 75.0];  
       % [beta_0, alpha_urban, exp_beta, alpha_quar, k_quar]
       % beta_0
       % alpha in Betax = urban intensity
       % exponent factor in Betax
       % alpha in quarantine = efectivity rate
       % k in quarantine    = speed constant X scale =0.5*150
gamma = [0.05, 0.30, 1.0];           
       % [gamma_min, gamma_max, exp_gamma]
       % slow recovery
       % fast recovery
       % exponent factor in gammax
qpow  = 1;      % Power of infection force S^q I^p, q > 0
ppow  = 1;      % Power of infection force S^q I^p, 0 < p <= 1
paramcoef  = [beta, gamma];  % Coefficients reaction parameters vector
paramincid = [qpow, ppow];   % Incidence reaction parameters vector

%%%% DIFFUSION PARAMETERS %%%%
d1=0.003;                  % Suceptible diffusion
d2=0.002;                  % Infected diffusion
paramd=[d1 d2];        % Diffusion parameters vector.


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%    PARAMETER IDENTIFICATION & FIGURES        %%%%
%%%%    FOR EXAMPLE 1 (1D)                        %%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% *******************************************************************%
% STEP 0: Mesh + observation + gradient testing (Example 3).         %
% *******************************************************************%

% Mesh calculus
[L1i, L1s, Ti, Tf, M1, N, Dx1, Dt, x1, t] = ...
    mesh_calculus1d(meshparam1d);

% Observation calculus (fine mesh M1=1000, Nt=4000, no inverse crime)
[Sobs, Iobs, data] = observation_example2(x1);

% Discrete adjoint vs. finite-difference gradient verification (10 parameters)
verify_adjoint_gradient_example3(meshparam1d, ...
    paramd, ncomp, Sobs, Iobs);

% *******************************************************************%
% STEP 1: Parameter identification with Quasi-Newton (BFGS) and      %
%         discrete adjoint gradient (10 parameters).                 %
% *******************************************************************%
e_ig = [0.7, 1.0, 6.0, 0.5, 100.0, 0.08, 0.5, 6.0, 2.0, 2.0]; % Initial guess e^{ig} (Example 3)


% Run Quasi-Newton (BFGS) optimization with exact discrete adjoint gradient
[param_opt, J_opt, exitflag, output, EE_history, elapsed_time] = ...
    run_optimization_example3(meshparam1d, ...
    paramd, ncomp, Sobs, Iobs, e_ig);

% Print summary table consistent with Table 1 on screen
print_summary_example3(elapsed_time, output, e_ig, param_opt, [paramcoef, paramincid], J_opt);



% *******************************************************************%
% STEP 2: Plot of identification results (surfaces and profiles).    %
% *******************************************************************%
fprintf('|-----------------------------------------------------------------------|\n');
fprintf('|---   Plotting observed data and optimization profiles...           ---|\n');
fprintf('|-----------------------------------------------------------------------|\n');
graficar_resultados_ejemplo3(meshparam1d, [paramcoef, paramincid], ...
    paramd, ncomp, e_ig, param_opt, data);


% *******************************************************************%
% STEP 3: End.                                                       %
% *******************************************************************%
close all;
fprintf('Done! All Example 3 figures have been successfully printed to "FIGURAS_SEMA".\n');




%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%                        BEGIN                %%%%
%%%%%                      FUNCTIONS              %%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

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

function [L1i, L1s, Ti, Tf, M1, N, Dx1, Dt, x1, t] = ...
    mesh_calculus1d(meshparam1d)
    L1i = meshparam1d(1);  
    L1s = meshparam1d(2);    
    Ti  = meshparam1d(3);
    Tf  = meshparam1d(4);
    M1  = meshparam1d(5);
    N   = meshparam1d(6);
    Dx1 = (L1s - L1i) / (M1 + 1);  
    Dt  = (Tf - Ti) / N;         
    x1  = linspace(L1i, L1s, M1 + 2);        
    t   = linspace(Ti, Tf, N + 1);            
end

%-----------------------------------------------------------------%
%   icSIS_1d_type1 computes the initial conditions for Example 2: %
%   a parabolic profile S0(x) and a triangular peak I0(x)         %
%   centered at xc = 0.3 with baseline eps_val = 0.001.           %
%-----------------------------------------------------------------%
function Unstate_i = icSIS_1d_type1(x1)
    x_col   = x1(:);
    M_full  = length(x_col);
    eps_val = 0.001;

    % Initial condition for susceptibles population
    S0 = -15.62 * (x_col + 0.1) .* (x_col - 1.1);

    % Initial condition for infected population (peak centered at xc = 0.3)
    xc     = 0.3;
    xLeft  = xc - 0.2;
    xRight = xc + 0.2;
    mleft  = 5 * (2 - eps_val);

    I0 = eps_val * ones(M_full, 1);
    idx_left  = (x_col > xLeft) & (x_col <= xc);
    idx_right = (x_col > xc)    & (x_col <= xRight);

    I0(idx_left)  =  mleft * (x_col(idx_left)  - xc) + 2;
    I0(idx_right) = -mleft * (x_col(idx_right) - xc) + 2;

    Unstate_i = [S0; I0];
end

%-----------------------------------------------------------------%
%   beta_type2 computes the space-time transmission coefficient   %
%   beta(x,t) = beta_x(x) * sigma(t) modeling an urban focus at   %
%   xc = 0.25 and a lockdown intervention starting at t = 0.5.    %
%-----------------------------------------------------------------%
function BetaDelta = beta_type2(x1, t, paramcoef)
    % Spatial urban profile centered at xc = 0.25
    beta_rural   = paramcoef(1);  % beta_0
    alpha_urban  = paramcoef(2);  % urban intensity
    kexp         = paramcoef(3);  % exponent factor
    sigma_urbana = 0.1;           % radius of the focus
    xc           = 0.25;          % center of the focus

    Exponent = kexp * (x1(:) - xc).^2 / (2 * sigma_urbana^2);
    Betax    = beta_rural * (1 + alpha_urban * exp(-Exponent));

    % Temporal quarantine modulation starting at tcontrol = 0.5
    tcontrol   = 0.5;             % beginning of quarantine time
    alpha_quar = paramcoef(4);    % effectiveness rate
    k_quar     = paramcoef(5);    % transition speed constant

    ExpTmp = -k_quar * (t(:) - tcontrol);
    sigmat = 1 - (alpha_quar ./ (1 + exp(ExpTmp)));

    % Outer product yields matrix of size [length(t) x length(x1)]
    BetaDelta = sigmat * Betax.';
end


%-----------------------------------------------------------------%
%   Dxbeta_type2 computes the spatial partial derivative          %
%   d_x beta(x,t) = d_x beta_x(x) * sigma(t).                     %
%-----------------------------------------------------------------%
function DxBetaDelta = Dxbeta_type2(x1, t, paramcoef)
    % Spatial derivative of urban profile centered at xc = 0.25
    beta_rural   = paramcoef(1);  % beta_0
    alpha_urban  = paramcoef(2);  % urban intensity
    kexp         = paramcoef(3);  % exponent factor
    sigma_urbana = 0.1;           % radius of the focus
    xc           = 0.25;          % center of the focus

    Exponent  = kexp * (x1(:) - xc).^2 / (2 * sigma_urbana^2);
    factorDer = -kexp * (x1(:) - xc) / (sigma_urbana^2);
    DxBetax   = beta_rural * alpha_urban * factorDer .* exp(-Exponent);

    % Temporal quarantine modulation starting at tcontrol = 0.5
    tcontrol   = 0.5;             % beginning of quarantine time
    alpha_quar = paramcoef(4);    % effectiveness rate
    k_quar     = paramcoef(5);    % transition speed constant

    ExpTmp = -k_quar * (t(:) - tcontrol);
    sigmat = 1 - (alpha_quar ./ (1 + exp(ExpTmp)));

    % Outer product yields matrix of size [length(t) x length(x1)]
    DxBetaDelta = sigmat * DxBetax.';
end


%-----------------------------------------------------------------%
%   gamma_type2 computes the space-dependent recovery rate        %
%   gamma(x,t) = gamma_min + (gamma_max - gamma_min) * exp(...)   %
%   modeling a healthcare facility centered at x_hosp = 0.75.     %
%-----------------------------------------------------------------%
function GammaDelta = gamma_type2(x1, t, paramcoef)
    g_min   = paramcoef(6);    % baseline recovery rate
    g_max   = paramcoef(7);    % peak recovery rate at hospital
    kexp    = paramcoef(8);    % exponent factor
    sigma_h = 0.1;             % hospital radius
    x_hosp  = 0.75;            % hospital center location

    dist_sq = kexp * (x1(:).' - x_hosp).^2;
    ExpTmp  = dist_sq / (2 * sigma_h^2);

    % Spatial Gaussian recovery profile in [g_min, g_max]
    gamma_x = g_min + (g_max - g_min) * exp(-ExpTmp);

    % Replicate across all time steps: size [length(t) x length(x1)]
    GammaDelta = repmat(gamma_x, length(t), 1);
end

%-----------------------------------------------------------------%
%   Dxgamma_type2 computes the spatial partial derivative         %
%   d_x gamma(x,t) of the Gaussian recovery profile.              %
%-----------------------------------------------------------------%
function DxGammaDelta = Dxgamma_type2(x1, t, paramcoef)
    g_min   = paramcoef(6);    % baseline recovery rate
    g_max   = paramcoef(7);    % peak recovery rate at hospital
    kexp    = paramcoef(8);    % exponent factor
    sigma_h = 0.1;             % hospital radius
    x_hosp  = 0.75;            % hospital center location

    dist_sq     = kexp * (x1(:).' - x_hosp).^2;
    ExpTmp      = dist_sq / (2 * sigma_h^2);
    factor_dexp = -kexp * (x1(:).' - x_hosp) / (sigma_h^2);

    % Spatial derivative of Gaussian recovery profile
    Dxgamma_x = (g_max - g_min) * factor_dexp .* exp(-ExpTmp);

    % Replicate across all time steps: size [length(t) x length(x1)]
    DxGammaDelta = repmat(Dxgamma_x, length(t), 1);
end


%-----------------------------------------------------------------%
%   Laplacian_1d_approach is a function defining the matrix with  %
%          approximation of the Laplacian on  the 1D mesh         %
%-----------------------------------------------------------------%
function Dt_times_Laplacian1d = Laplacian_1d_approach(Dx1, Dt, M1, paramd, ~)
    mux_S = paramd(1) * Dt / (Dx1^2);
    mux_I = paramd(2) * Dt / (Dx1^2);

    sub_diag  = -ones(M1, 1);
    main_diag = [1; 2 * ones(M1 - 2, 1); 1];
    sup_diag  = -ones(M1, 1);

    H = spdiags([sub_diag, main_diag, sup_diag], -1:1, M1, M1);

    Dt_times_Laplacian1d = blkdiag(mux_S * H, mux_I * H);
end

%-----------------------------------------------------------------%
%   linearized_rection_SIS_1D_vector computes the sparse          %
%   Jacobian matrix and RHS vector of the linearized reaction     %
%   term with spatially varying coefficients BetaEne, GammaEne.   %
%-----------------------------------------------------------------%
function [Dt_x_Lin_reaction_SIS_matrix, Rhs_system] = ...
    linearized_rection_SIS_1D_vector(Vn_state_vector, ...
    Dt, ~, M1, ~, paramincid, ~, BetaEne, GammaEne)

    qpow      = paramincid(1); 
    ppow      = paramincid(2); 
    Betacoef  = BetaEne(:);
    Gammacoef = GammaEne(:);

    Sn = Vn_state_vector(1:M1, 1);
    In = Vn_state_vector(M1+1:2*M1, 1);

    Sn_safe = max(Sn, 1e-14);
    In_safe = max(In, 1e-14);

    % Incidence and partial derivatives
    incidence   = (Sn_safe.^qpow) .* (In_safe.^ppow);
    DSincidence = qpow * (Sn_safe.^(qpow - 1)) .* (In_safe.^ppow);
    DIincidence = ppow * (Sn_safe.^qpow) .* (In_safe.^(ppow - 1));

    % First component reaction f_S = -beta(x)*S^q*I^p + gamma(x)*I
    Efen   = -Betacoef .* incidence + Gammacoef .* In;
    DSEfen = -Betacoef .* DSincidence;
    DIEfen = -Betacoef .* DIincidence + Gammacoef;

    % Direct sparse block assembly (avoids dense 2*M1 x 2*M1 matrices)
    GS = spdiags(-Dt * DSEfen, 0, M1, M1);
    GI = spdiags(-Dt * DIEfen, 0, M1, M1);
    Dt_x_Lin_reaction_SIS_matrix = [ GS,  GI;
                                    -GS, -GI];

    % Right-hand side vector (Eq. 59)
    react_term = Dt * (Efen - DSEfen .* Sn - DIEfen .* In);
    EfenReact  = Sn + react_term;
    GgenReact  = In - react_term;
    Rhs_system = [EfenReact; GgenReact];
end

%-----------------------------------------------------------------%
%   imex_SIS_1d is a function implementing the IMEX scheme        %
%   for space-time varying coefficients beta(x,t) and gamma(x,t). %
%-----------------------------------------------------------------%
function [x1, t, u, mass] = imex_SIS_1d(initcond1d, react_term1d, ...
    meshparam1d, paramcoef, paramincid, paramd, ncomp, BetaMatrix_in, GammaMatrix_in)

    [~, ~, ~, ~, M1, N, Dx1, Dt, x1, t] = mesh_calculus1d(meshparam1d);

    if nargin >= 9 && ~isempty(BetaMatrix_in) && ~isempty(GammaMatrix_in)
        BetaMatrix  = BetaMatrix_in;
        GammaMatrix = GammaMatrix_in;
    else
        BetaMatrix  = beta_type2(x1, t, paramcoef);
        GammaMatrix = gamma_type2(x1, t, paramcoef);
    end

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

    Dt_times_Laplace = Laplacian_1d_approach(Dx1, Dt, M1, paramd, ncomp);
    Id = speye(size(Dt_times_Laplace));

    for n = 2:N+1
        BetaEne  = BetaMatrix(n, 2:end-1);
        GammaEne = GammaMatrix(n, 2:end-1);

        [Dt_times_ReactionLin, Rhsn] = ...
            react_term1d(vold_vector, Dt, Dx1, M1, paramcoef, paramincid, ncomp, ...
            BetaEne, GammaEne);

        A = Id + Dt_times_Laplace + Dt_times_ReactionLin;
        vnew_vector = A \ Rhsn;
        vold_vector = vnew_vector;

        Sn_new = vnew_vector(1:M1);
        In_new = vnew_vector(M1+1:2*M1);

        u(n, 1:M1+2)        = [Sn_new(1); Sn_new; Sn_new(end)].';
        u(n, M1+3:2*(M1+2)) = [In_new(1); In_new; In_new(end)].';

        if compute_mass
            mass(n) = Dx1 * sum(u(n, :));
        end
    end
end


%-----------------------------------------------------------------%
%   observation_example2 simulates the forward problem on the     %
%   fine mesh (M1=1000, Nt=4000 on [0,1]x[0,2]) to generate       %
%   synthetic observations without inverse crime.                 %
%-----------------------------------------------------------------%
function [Sobs, Iobs, data] = observation_example2(x)
    M1_fine   = 1000;
    Nt_fine   = 4000;
    mesh_fine = [0, 1, 0, 2, M1_fine, Nt_fine];

    % True parameters for Example 2 (Section 4.2)
    paramcoef_true  = [0.2, 1.5, 1.0, 0.7, 75.0, 0.05, 0.30, 1.0];
    paramincid_true = [1.0, 1.0];      % [q, p]
    paramd_true     = [0.003, 0.002];  % [dS, dI]
    ncomp           = 2;

    % Solve forward problem on fine mesh
    [x_fine, ~, u_fine] = imex_SIS_1d(@icSIS_1d_type1, ...
        @linearized_rection_SIS_1D_vector, ...
        mesh_fine, paramcoef_true, paramincid_true, paramd_true, ncomp);

    % Extract final time profiles S(x,T) and I(x,T)
    S_fine_T = u_fine(end, 1 : M1_fine + 2);
    I_fine_T = u_fine(end, M1_fine + 3 : end);

    % Interpolate onto the requested coarse mesh x
    Sobs = interp1(x_fine, S_fine_T, x, 'spline');
    Iobs = interp1(x_fine, I_fine_T, x, 'spline');

    % Sample 11 sensor points (matching the paper's observation grid) for plotting
    x_sensors = [0.000000000000000; 0.100899100899101; 0.201798201798202; ...
                 0.302697302697303; 0.403596403596404; 0.504495504495505; ...
                 0.605394605394605; 0.706293706293706; 0.807192807192807; ...
                 0.908091908091908; 1.000000000000000];
    S_sensors = interp1(x_fine, S_fine_T, x_sensors, 'spline');
    I_sensors = interp1(x_fine, I_fine_T, x_sensors, 'spline');

    data = [x_sensors, S_sensors, I_sensors];
end


%-----------------------------------------------------------------%
%   costo_1d_example2 evaluates the discrete L2 cost functional J  %
%   at final time T for Example 2 (with optional regularization). %
%-----------------------------------------------------------------%
function costo = costo_1d_example2(meshparam1d, ...
    paramcoef, paramincid, paramd, ncomp, Sobs, Iobs, reg_param)

    if nargin < 8
        reg_param = 0.0; % Section 4 sets regularization Gamma = 0
    end

    [x1, t, u] = imex_SIS_1d(@icSIS_1d_type1, ...
        @linearized_rection_SIS_1D_vector, ...
        meshparam1d, paramcoef, paramincid, paramd, ncomp);

    M_full = length(x1);
    SN = u(end, 1:M_full);
    IN = u(end, M_full+1:end);

    Dx = x1(2) - x1(1);
    cost_susceptibles = 0.5 * Dx * norm(Sobs(:) - SN(:))^2;
    cost_infected     = 0.5 * Dx * norm(Iobs(:) - IN(:))^2;
    costo = cost_susceptibles + cost_infected;

    if reg_param > 0
        Dt = t(2) - t(1);
        DxBeta  = Dxbeta_type2(x1, t, paramcoef);
        DxGamma = Dxgamma_type2(x1, t, paramcoef);
        cost_reg = 0.5 * reg_param * Dx * Dt * (sum(DxBeta(:).^2) + sum(DxGamma(:).^2));
        costo = costo + cost_reg;
    end
end


%-----------------------------------------------------------------%
%   cost_and_grad_1d_example3 computes the discrete cost J and    %
%   its exact gradient wrt e = [beta0, alpha0, k0, alpha1, k1,    %
%   gmin, gmax, k2, q, p] (10 parameters) via discrete adjoint.   %
%-----------------------------------------------------------------%
function [costo, grad_costo] = cost_and_grad_1d_example3(meshparam1d, ...
    param_full, paramd, ncomp, Sobs, Iobs, reg_param)

    if nargin < 7
        reg_param = 0.0; % Section 4 sets regularization Gamma = 0
    end

    paramcoef  = param_full(1:8);
    paramincid = param_full(9:10);

    [~, ~, ~, ~, M1, N, Dx, Dt, x1, t] = mesh_calculus1d(meshparam1d);

    BetaMatrix  = beta_type2(x1, t, paramcoef);
    GammaMatrix = gamma_type2(x1, t, paramcoef);

    U0 = icSIS_1d_type1(x1);
    Sn = U0(2:M1+1);
    In = U0(M1+4:end-1);

    % Store interior trajectories S^n, I^n for n = 0..N
    S_hist = zeros(M1, N + 1);
    I_hist = zeros(M1, N + 1);
    S_hist(:, 1) = Sn;
    I_hist(:, 1) = In;

    Dt_times_Laplace = Laplacian_1d_approach(Dx, Dt, M1, paramd, ncomp);
    Id = speye(2 * M1);

    for n = 1:N
        BetaEne  = BetaMatrix(n + 1, 2:end-1);
        GammaEne = GammaMatrix(n + 1, 2:end-1);

        [Dt_React, Rhsn] = linearized_rection_SIS_1D_vector( ...
            [Sn; In], Dt, Dx, M1, paramcoef, paramincid, ncomp, ...
            BetaEne, GammaEne);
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

    if reg_param > 0
        DxBeta  = Dxbeta_type2(x1, t, paramcoef);
        DxGamma = Dxgamma_type2(x1, t, paramcoef);
        costo = costo + 0.5 * reg_param * Dx * Dt * (sum(DxBeta(:).^2) + sum(DxGamma(:).^2));
    end

    % Guard against numerical blow-up during aggressive line-search trials
    if any(~isfinite(SN_full)) || any(~isfinite(IN_full))
        costo = 1e10;
        if nargout >= 2
            grad_costo = zeros(1, 10);
        end
        return;
    end

    if nargout < 2
        return;
    end

    % --- Precompute partial derivatives of beta(x,t;e) and gamma(x;e) wrt e (1..8) ---
    x_int = x1(2:M1+1).';  % [M1 x 1]
    t_vec = t(2:N+1);      % [1 x N] (steps n+1 for n=0..N-1)

    beta0  = paramcoef(1);
    alpha0 = paramcoef(2);
    k0     = paramcoef(3);
    alpha1 = paramcoef(4);
    k1     = paramcoef(5);
    gmin   = paramcoef(6);
    gmax   = paramcoef(7);
    k2     = paramcoef(8);

    sigma_m = 0.1;  xm = 0.25;  tc = 0.5;
    sigma_h = 0.1;  xh = 0.75;

    dist_m = (x_int - xm).^2 / (2 * sigma_m^2);
    exp_m  = exp(-k0 * dist_m);
    Bx     = beta0 * (1 + alpha0 * exp_m);         % [M1 x 1]

    exp_t  = exp(-k1 * (t_vec - tc));
    sig_t  = 1 - alpha1 ./ (1 + exp_t);            % [1 x N]

    % Derivatives of beta(x,t;e) wrt e(1..5): each is [M1 x N]
    dbeta_de = cell(1, 5);
    dbeta_de{1} = (1 + alpha0 * exp_m) * sig_t;                            % d_beta / d_beta0
    dbeta_de{2} = (beta0 * exp_m) * sig_t;                                 % d_beta / d_alpha0
    dbeta_de{3} = (-beta0 * alpha0 * dist_m .* exp_m) * sig_t;             % d_beta / d_k0
    dbeta_de{4} = Bx * (-1 ./ (1 + exp_t));                                % d_beta / d_alpha1
    dbeta_de{5} = Bx * (-alpha1 * (t_vec - tc) .* exp_t ./ (1 + exp_t).^2); % d_beta / d_k1

    % Derivatives of gamma(x;e) wrt e(6..8): each is [M1 x 1]
    dist_h = (x_int - xh).^2 / (2 * sigma_h^2);
    exp_h  = exp(-k2 * dist_h);

    dgamma_de = cell(1, 3);
    dgamma_de{1} = 1 - exp_h;                                              % d_gamma / d_gmin
    dgamma_de{2} = exp_h;                                                  % d_gamma / d_gmax
    dgamma_de{3} = -(gmax - gmin) * dist_h .* exp_h;                       % d_gamma / d_k2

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

    qpow = paramincid(1);
    ppow = paramincid(2);
    grad_costo = zeros(1, 10);

    for n = N:-1:1
        Sn  = max(S_hist(:, n), 1e-14);
        In  = max(I_hist(:, n), 1e-14);
        Sn1 = S_hist(:, n + 1);
        In1 = I_hist(:, n + 1);

        BetaEne  = BetaMatrix(n + 1, 2:end-1);
        GammaEne = GammaMatrix(n + 1, 2:end-1);
        beta_vec = BetaEne(:);

        [Dt_React, ~] = linearized_rection_SIS_1D_vector( ...
            [Sn; In], Dt, Dx, M1, paramcoef, paramincid, ncomp, ...
            BetaEne, GammaEne);
        A_n = Id + Dt_times_Laplace + Dt_React;

        lambda = A_n.' \ w_next;
        lamS = lambda(1:M1);
        lamI = lambda(M1+1:2*M1);
        diff_lam = lamI - lamS;

        incid  = (Sn.^qpow) .* (In.^ppow);
        dS_inc = qpow * (Sn.^(qpow - 1)) .* (In.^ppow);
        dI_inc = ppow * (Sn.^qpow) .* (In.^(ppow - 1));

        % 1. Gradient wrt beta parameters e(1..5)
        lin_inc_factor = incid + dS_inc .* (Sn1 - Sn) + dI_inc .* (In1 - In);
        for j = 1:5
            grad_costo(j) = grad_costo(j) + Dt * sum(diff_lam .* dbeta_de{j}(:, n) .* lin_inc_factor);
        end

        % 2. Gradient wrt gamma parameters e(6..8)
        for j = 1:3
            grad_costo(5 + j) = grad_costo(5 + j) - Dt * sum(diff_lam .* dgamma_de{j} .* In1);
        end

        % 3. Gradient wrt incidence exponents e(9..10) = [q, p]
        logS = log(Sn);
        logI = log(In);

        d_inc_dq = incid .* logS;
        d_dS_dq  = (Sn.^(qpow - 1)) .* (In.^ppow) .* (1 + qpow * logS);
        d_dI_dq  = ppow * (Sn.^qpow) .* (In.^(ppow - 1)) .* logS;

        d_inc_dp = incid .* logI;
        d_dS_dp  = qpow * (Sn.^(qpow - 1)) .* (In.^ppow) .* logI;
        d_dI_dp  = (Sn.^qpow) .* (In.^(ppow - 1)) .* (1 + ppow * logI);

        dR_dq = beta_vec .* (d_inc_dq + d_dS_dq .* (Sn1 - Sn) + d_dI_dq .* (In1 - In));
        dR_dp = beta_vec .* (d_inc_dp + d_dS_dp .* (Sn1 - Sn) + d_dI_dp .* (In1 - In));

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

    % Optional Tikhonov regularization gradient term (Eq. 67)
    if reg_param > 0
        DxBeta  = Dxbeta_type2(x1, t, paramcoef);  % [N+1 x M1+2]
        DxGamma = Dxgamma_type2(x1, t, paramcoef); % [N+1 x M1+2]
        DxB_int = DxBeta(2:N+1, 2:M1+1).';         % [M1 x N]
        DxG_int = DxGamma(2:N+1, 2:M1+1).';        % [M1 x N]

        dDxB_de = cell(1, 5);
        dDxB_de{1} = (-alpha0 * k0 * (x_int - xm) / sigma_m^2 .* exp_m) * sig_t;
        dDxB_de{2} = (-beta0  * k0 * (x_int - xm) / sigma_m^2 .* exp_m) * sig_t;
        dDxB_de{3} = (-beta0  * alpha0 * (x_int - xm) / sigma_m^2 .* (1 - k0 * dist_m) .* exp_m) * sig_t;
        dDxB_de{4} = (-beta0 * alpha0 * k0 * (x_int - xm) / sigma_m^2 .* exp_m) * (-1 ./ (1 + exp_t));
        dDxB_de{5} = (-beta0 * alpha0 * k0 * (x_int - xm) / sigma_m^2 .* exp_m) * (-alpha1 * (t_vec - tc) .* exp_t ./ (1 + exp_t).^2);

        dDxG_de = cell(1, 3);
        dDxG_de{1} = (k2 * (x_int - xh) / sigma_h^2 .* exp_h);
        dDxG_de{2} = (-k2 * (x_int - xh) / sigma_h^2 .* exp_h);
        dDxG_de{3} = (-(gmax - gmin) * (x_int - xh) / sigma_h^2 .* (1 - k2 * dist_h) .* exp_h);

        for j = 1:5
            grad_costo(j) = grad_costo(j) + reg_param * Dx * Dt * sum(DxB_int(:) .* dDxB_de{j}(:));
        end
        for j = 1:3
            grad_costo(5 + j) = grad_costo(5 + j) + reg_param * Dx * Dt * sum(DxG_int(:) .* dDxG_de{j}(:) * N);
        end
    end
end



%-----------------------------------------------------------------%
%   grad_costo_1d_example3 approximates the cost gradient wrt     %
%   param_full (10 parameters) via forward finite differences     %
%   (used to verify the discrete adjoint gradient).               %
%-----------------------------------------------------------------%
function grad_costo = grad_costo_1d_example3(meshparam1d, ...
    param_full, paramd, ncomp, Sobs, Iobs, reg_param)

    if nargin < 7
        reg_param = 0.0;
    end

    Epsilon = 1e-7;
    costo = cost_and_grad_1d_example3(meshparam1d, ...
        param_full, paramd, ncomp, Sobs, Iobs, reg_param);

    n_params   = length(param_full);
    grad_costo = zeros(1, n_params);

    for k = 1:n_params
        param_pert = param_full;
        step_k = Epsilon * max(1, abs(param_full(k)));
        param_pert(k) = param_pert(k) + step_k;

        costoplus = cost_and_grad_1d_example3(meshparam1d, ...
            param_pert, paramd, ncomp, Sobs, Iobs, reg_param);
        grad_costo(k) = (costoplus - costo) / step_k;
    end
end


%-----------------------------------------------------------------%
%   verify_adjoint_gradient_example3 checks the discrete adjoint  %
%   gradient (10 parameters) against forward finite differences.  %
%-----------------------------------------------------------------%
function verify_adjoint_gradient_example3(meshparam1d, paramd, ncomp, Sobs, Iobs, reg_param)
    if nargin < 6
        reg_param = 0.0;
    end

    % Test point perturbed away from the true solution (10 parameters)
    e_test = [0.25, 1.2, 0.8, 0.55, 60.0, 0.08, 0.25, 1.3, 1.2, 0.85];

    [~, g_adj] = cost_and_grad_1d_example3(meshparam1d, e_test, paramd, ncomp, Sobs, Iobs, reg_param);
    g_fd       = grad_costo_1d_example3(meshparam1d, e_test, paramd, ncomp, Sobs, Iobs, reg_param);

    rel_err   = norm(g_adj - g_fd) / norm(g_adj);
    cos_sim   = dot(g_adj, g_fd) / (norm(g_adj) * norm(g_fd));
    angle_deg = acosd(min(max(cos_sim, -1), 1));

    names = {'beta0 ', 'alpha0', 'k0    ', 'alpha1', 'k1    ', ...
             'gmin  ', 'gmax  ', 'k2    ', 'q     ', 'p     '};

    fprintf('|-----------------------------------------------------------------------|\n');
    fprintf('|--- Gradient Verification Ex. 3 (Discrete Adjoint vs. Finite Diff)  ---|\n');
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
%   run_optimization_example3 executes constrained Quasi-Newton   %
%   (fmincon / interior-point) with exact discrete adjoint        %
%   gradients for the 10 parameters [beta(1..5), gamma(1..3), q,p]%
%   with physical positivity and admissibility bounds (Hyp. H1).  %
%-----------------------------------------------------------------%
function [param_opt, J_opt, exitflag, ...
    output, EE_history, elapsed_time] = ...
    run_optimization_example3(meshparam1d, ...
    paramd, ncomp, Sobs, Iobs, e_ig, reg_param)

    if nargin < 7
        reg_param = 0.0;
    end

    n_params   = length(e_ig);
    EE_history = zeros(0, n_params + 1);

    % Physical positivity and box bounds (Hypothesis H1: q > 0, 0 < p <= 1)
    % e = [beta0, alpha0, k0, alpha1, k1, gmin, gmax, k2, q, p]
    lb = [1e-4, 0.0, 0.1, 0.0,   1.0, 1e-3, 1e-2,  0.1, 1e-2, 1e-2];
    ub = [2.0,  5.0, 10.0, 1.0, 200.0, 0.5,  1.0,  10.0, 5.0,  1.0];

    options = optimoptions('fmincon', ...
        'Algorithm', 'interior-point', ...
        'HessianApproximation', 'bfgs', ...
        'SpecifyObjectiveGradient', true, ...
        'Display', 'iter', ...
        'OptimalityTolerance', 1e-8, ...
        'StepTolerance', 1e-8, ...
        'FunctionTolerance', 1e-10, ...
        'MaxIterations', 500, ...
        'MaxFunctionEvaluations', 2500, ...
        'OutputFcn', @record_step);

    obj_fun = @(e) cost_and_grad_1d_example3(meshparam1d, ...
        e, paramd, ncomp, Sobs, Iobs, reg_param);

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
%   print_summary_example3 prints the optimization summary table  %
%   for the 10 parameters consistent with Table 1 of the paper.   %
%-----------------------------------------------------------------%
function print_summary_example3(elapsed_time, output, e_ig, ...
    param_opt, param_true, J_opt)

    names = {'beta0 ', 'alpha0', 'k0    ', 'alpha1', 'k1    ', ...
             'gmin  ', 'gmax  ', 'k2    ', 'q     ', 'p     '};

    fprintf('|-----------------------------------------------------------------------|\n');
    fprintf('|---           Results of optimization process (Example 3)           ---|\n');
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
%   graficar_resultados_ejemplo3 plots all 3D surfaces and 2D     %
%   profiles for Example 3 (10 parameters: beta, gamma, q, p):    %
%   S(x,t), I(x,t), beta(x,t), gamma(x,t) and comparisons at T.   %
%-----------------------------------------------------------------%
function graficar_resultados_ejemplo3(meshparam1d, param_true, ...
    paramd, ncomp, e_ig, param_opt, data)

    paramcoef_true  = param_true(1:8);
    paramincid_true = param_true(9:10);

    paramcoef_ig    = e_ig(1:8);
    paramincid_ig   = e_ig(9:10);

    paramcoef_opt   = param_opt(1:8);
    paramincid_opt  = param_opt(9:10);

    [x1, t, u_true] = imex_SIS_1d(@icSIS_1d_type1, ...
        @linearized_rection_SIS_1D_vector, ...
        meshparam1d, paramcoef_true, paramincid_true, paramd, ncomp);

    M_full = length(x1);
    Soriginal = u_true(:, 1:M_full);
    Ioriginal = u_true(:, M_full+1:end);

    % 1. 3D Surfaces S(x,t) and I(x,t)
    plot_3d_surface(x1, t, Soriginal, '$S(x,t)$', 'FIGURAS_SEMA/susceptibles_full_ex3');
    plot_3d_surface(x1, t, Ioriginal, '$I(x,t)$', 'FIGURAS_SEMA/infected_full_ex3');

    % 2. True coefficients beta^{obs}(x,t) and gamma^{obs}(x,t)
    BetaDiscreteobs  = beta_type2(x1, t, paramcoef_true);
    GammaDiscreteobs = gamma_type2(x1, t, paramcoef_true);
    plot_3d_surface(x1, t, BetaDiscreteobs,  '$\beta^{obs}(x,t)$',  'FIGURAS_SEMA/coef_beta_obs_ex3');
    plot_3d_surface(x1, t, GammaDiscreteobs, '$\gamma^{obs}(x,t)$', 'FIGURAS_SEMA/coef_gamma_obs_ex3');

    % 3. Initial guess coefficients beta^{ig}(x,t) and gamma^{ig}(x,t)
    BetaDiscreteig  = beta_type2(x1, t, paramcoef_ig);
    GammaDiscreteig = gamma_type2(x1, t, paramcoef_ig);
    plot_3d_surface(x1, t, BetaDiscreteig,  '$\beta^{ig}(x,t)$',  'FIGURAS_SEMA/coef_beta_ig_ex3');
    plot_3d_surface(x1, t, GammaDiscreteig, '$\gamma^{ig}(x,t)$', 'FIGURAS_SEMA/coef_gamma_ig_ex3');

    [~, ~, u_ig] = imex_SIS_1d(@icSIS_1d_type1, ...
        @linearized_rection_SIS_1D_vector, ...
        meshparam1d, paramcoef_ig, paramincid_ig, paramd, ncomp);
    Sig_T = u_ig(end, 1:M_full);
    Iig_T = u_ig(end, M_full+1:end);

    % 4. Optimal identified coefficients beta^{\infty}(x,t) and gamma^{\infty}(x,t)
    BetaDiscreteiden  = beta_type2(x1, t, paramcoef_opt);
    GammaDiscreteiden = gamma_type2(x1, t, paramcoef_opt);
    plot_3d_surface(x1, t, BetaDiscreteiden,  '$\beta^{\infty}(x,t)$',  'FIGURAS_SEMA/coef_beta_iden_ex3');
    plot_3d_surface(x1, t, GammaDiscreteiden, '$\gamma^{\infty}(x,t)$', 'FIGURAS_SEMA/coef_gamma_iden_ex3');

    [~, ~, u_inf] = imex_SIS_1d(@icSIS_1d_type1, ...
        @linearized_rection_SIS_1D_vector, ...
        meshparam1d, paramcoef_opt, paramincid_opt, paramd, ncomp);
    Sinf_T = u_inf(end, 1:M_full);
    Iinf_T = u_inf(end, M_full+1:end);

    % 5. Final time profiles S(x,T) and I(x,T)
    figure;
    plot(data(:, 1), data(:, 2), 'o', ...
         x1, Sig_T, '--', ...
         x1, Sinf_T, '-', ...
         'LineWidth', 3, 'MarkerSize', 10);
    xlabel('$x$', 'FontSize', 16, 'Interpreter', 'latex');
    ylabel('$S(x,T)$', 'FontSize', 16, 'Interpreter', 'latex');
    legend('$S^{obs}$', '$S^{ig}$', '$S^{\infty}$', ...
        'FontSize', 16, 'Interpreter', 'latex', 'Location', 'northwest');
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 16, ...
             'FontWeight', 'bold', 'LineWidth', 1.5);
    print -depsc2 -r300 FIGURAS_SEMA/susceptibles_profiles_ex3;
    exportgraphics(gcf, 'FIGURAS_SEMA/susceptibles_profiles_ex3.pdf', 'ContentType', 'vector');


    figure;
    plot(data(:, 1), data(:, 3), 'o', ...
         x1, Iig_T, '--', ...
         x1, Iinf_T, '-', ...
         'LineWidth', 3, 'MarkerSize', 10);
    xlabel('$x$', 'FontSize', 16, 'Interpreter', 'latex');
    ylabel('$I(x,T)$', 'FontSize', 16, 'Interpreter', 'latex');
    legend('$I^{obs}$', '$I^{ig}$', '$I^{\infty}$', ...
        'FontSize', 16, 'Interpreter', 'latex', 'Location', 'northwest');
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 16, ...
             'FontWeight', 'bold', 'LineWidth', 1.5);
    print -depsc2 -r300 FIGURAS_SEMA/infected_profiles_ex3;
    exportgraphics(gcf, 'FIGURAS_SEMA/infected_profiles_ex3.pdf', 'ContentType', 'vector');


    % 6. 1D comparison of gamma(x) at final time T
    figure;
    plot(x1, GammaDiscreteobs(end, :), '-', ...
         x1, GammaDiscreteig(end, :), '-', ...
         x1, GammaDiscreteiden(end, :), '-', ...
         'LineWidth', 3, 'MarkerSize', 8);
    xlabel('$x$', 'FontSize', 16, 'Interpreter', 'latex');
    ylabel('$\gamma(x)$', 'FontSize', 16, 'Interpreter', 'latex');
    legend('$\gamma^{obs}$', '$\gamma^{ig}$', '$\gamma^{\infty}$', ...
        'FontSize', 16, 'Interpreter', 'latex', 'Location', 'northwest');
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 16, ...
             'FontWeight', 'bold', 'LineWidth', 1.5);
    print -depsc2 -r300 FIGURAS_SEMA/coef_gamma_full_ex3;
    exportgraphics(gcf, 'FIGURAS_SEMA/coef_gamma_full_ex3.pdf', 'ContentType', 'vector');


    % 7. Power incidence functions S^q I^p on [0.1, 5.5] x [0.1, 6] (Figure 7)
    S_grid = linspace(0.1, 5.5, 60);
    I_grid = linspace(0.1, 6.0, 60);
    [SS, II] = meshgrid(S_grid, I_grid);

    Inc_obs  = (SS.^paramincid_true(1)) .* (II.^paramincid_true(2));
    Inc_ig   = (SS.^paramincid_ig(1))   .* (II.^paramincid_ig(2));
    Inc_iden = (SS.^paramincid_opt(1))  .* (II.^paramincid_opt(2));

    plot_incidence_surface(S_grid, I_grid, Inc_obs,  'Observed incidence',   'FIGURAS_SEMA/incidence_obs_ex3');
    plot_incidence_surface(S_grid, I_grid, Inc_ig,   'Initial guess incidence',    'FIGURAS_SEMA/incidence_ig_ex3');
    plot_incidence_surface(S_grid, I_grid, Inc_iden, 'Identified incidence', 'FIGURAS_SEMA/incidence_iden_ex3');

    % 1D diagonal slice S = I in [0.1, 5.5] with zoom inset (Figure 7d)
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

    % Zoom inset for obs vs Ident
    ax_inset = axes('Position', [0.22 0.35 0.25 0.25]);
    box on; hold on;
    plot(ax_inset, SI_diag, y_obs, ':r', SI_diag, y_iden, '-b', 'LineWidth', 2);
    xlim(ax_inset, [0 5.5]);
    ylim(ax_inset, [0 32]);
    xticks(ax_inset, 0:1:5);
    yticks(ax_inset, 0:10:30);
    set(ax_inset, 'FontName', 'Times New Roman', 'FontSize', 10, 'FontWeight', 'bold');

    print -depsc2 -r300 FIGURAS_SEMA/incidence_comp_ex3;
    exportgraphics(gcf, 'FIGURAS_SEMA/incidence_comp_ex3.pdf', 'ContentType', 'vector');

end


%-----------------------------------------------------------------%
%   plot_3d_surface helper function to avoid repetitive 3D plot   %
%   formatting across S, I, beta, and gamma surfaces.             %
%-----------------------------------------------------------------%
function plot_3d_surface(x1, t, Z, z_label_str, filepath)
    figure;
    mesh(x1, t, Z, 'LineWidth', 2);
    xlabel('$x$', 'FontSize', 16, 'Interpreter', 'latex');
    ylabel('$t$', 'FontSize', 16, 'Interpreter', 'latex');
    zlabel(z_label_str, 'FontSize', 16, 'Interpreter', 'latex');
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 16, ...
             'FontWeight', 'bold', 'LineWidth', 1.5);
    print(filepath, '-depsc2', '-r300');
    exportgraphics(gcf, [filepath '.pdf'], 'ContentType', 'image', 'Resolution', 300);
end

%-----------------------------------------------------------------%
%   plot_incidence_surface helper function for S^q I^p surfaces.  %
%-----------------------------------------------------------------%
function plot_incidence_surface(S_vec, I_vec, Z, z_label_str, filepath)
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

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%                        END                  %%%%
%%%%%                      FUNCTIONS              %%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

