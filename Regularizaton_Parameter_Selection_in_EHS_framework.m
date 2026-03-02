%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% SCRIPT: Regularization Parameter Selection in EHS Framework
%
% PURPOSE:
% This script implements a Monte-Carlo cross-validation procedure to 
% determine an optimal regularization parameter (v) for the Ensemble 
% Hydrograph Separation (EHS) linear inverse problem.
%
% The selection is based on three metrics:
%   1) Fidelity   (model accuracy in calibration and validation)
%   2) Smoothness (regularity of the estimated TTD curve)
%   3) Stability  (numerical conditioning of the regularized system)
%
% The script evaluates these metrics across a range of v-values and
% determines candidate optimal parameters using geometric criteria in
% 2D and 3D metric spaces.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% ===================== LOAD DATA ========================================

% Load dataset
% The dataset must be provided in .dat format. The first column should
% contain the weekly tracer measurements (output signal), while the
% subsequent columns must include the input tracer concentrations, 
% organized according to Eqs. 32–41 in Kirchner (2009). 
 load HP_10.dat; DATA = HP_10;
% load LP_10.dat; DATA = LP_10;
% load MF_10.dat; DATA = MF_10;
% load LF_25.dat; DATA = LF_25;
% load MP_10.dat; DATA = MP_10;
% load PA_25.dat; DATA = PA_25;
% load MF_25.dat; DATA = MF_25;

% Dataset name (used for exporting results)
nombre = 'MF_O18_25';

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% ===================== USER-DEFINED PARAMETERS ==========================

m = 12;               % Number of lags (TTD length)
int = 7;              % Sampling interval (days)
repeticiones = 100;   % Number of repetitions of the experiment,
                      % please see the section "Some important cautions
                      % and considerations in the manuscript" 

v_min = 0.0;          % Lower bound for regularization parameter
v_max = 0.99;         % Upper bound for regularization parameter

num_elementos = 100;  % Number of v discretization points
cal = 0.7;            % Training proportion (70% calibration)
rand = 1000;          % Monte-Carlo shuffles per v (n)

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% ===================== PARAMETER VECTOR =================================

parameters = [m,int,v_max,num_elementos,cal,rand];

incremento = (v_max-v_min)/(num_elementos-1);
vector_partes = v_min:incremento:v_max;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% ===================== DATA PREPROCESSING ===============================

% Remove mean from output and inputs
mn = mean(DATA(:,1));
mn1 = mean(DATA(:,2:end));

Ci_Cm_m = DATA(:,1) - mn;          % Output tracer
Pi_Cm_m = DATA(:,2:end) - mn1;     % Input tracer

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% ===================== SMOOTHNESS OPERATOR ==============================

% Construct second-difference operator
L = zeros(m-2,m);
patron = [1,-2,1];

for i = 1:m-2
    L(i, i:i+2) = patron;
end

H = L' * L;   % Phillips(1962) regularization matrix 

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% ===================== MONTE-CARLO CROSS-VALIDATION =====================

Mo = [Ci_Cm_m Pi_Cm_m];
cp = round(size(Mo,1)*cal);   % Calibration size
vp = size(Mo,1)-cp;           % Validation size

% Storage variables
error_cal = zeros(num_elementos,1);
error_val = zeros(num_elementos,1);
normaLx = zeros(num_elementos,1);
num_condicion = zeros(num_elementos,1);

for r=1:repeticiones
    
    for s=1:num_elementos
        
        v = vector_partes(s);
        
        % Initialize storage to measire Fidelity
        e_cal = zeros(rand,1);          %Fitting-fidelity storage
        e_val = zeros(rand,1);          %Evaluation-fidelity storage
        norm_Lx_reg = zeros(rand,1);    %Smoothness storage
        NC = zeros(rand,1);             %Stability storage
        
        for k=1:rand
            
            % Random shuffle (Monte-Carlo split)
            Ms = Mo(randperm(size(Mo,1)),:);
            
            % Data for fitting
            Y = Ms(1:cp,1);
            X = Ms(1:cp,2:end);
            
            % Data for evaluation
            y1 = Ms(cp+1:end,1);
            x1 = Ms(cp+1:end,2:end);
            
            % Covariance matrices
            CX = X'*X;
            CY = X'*Y;
            
            % Regularization scaling (Kirchner-type normalization)
            lambda = v/(1-v) * trace(CX)/trace(H);
            
            % Regularized solution
            breg = (CX + lambda*H)^(-1) * CY;
            
            % Stability metric (condition number)
            NC(k) = cond(CX + lambda*H);
            
            % Fitting prediction
            yo_reg_cal = X*breg;
            % Evaluation prediction
            yo_reg_val = x1*breg;
            
            % Fitting-fidelity
            e_cal(k) = norm(yo_reg_cal - Y);
            % Evaluation-fidelity
            e_val(k) = norm(yo_reg_val - y1);
            
            
            % Smoothness metric
            norm_Lx_reg(k) = norm(L*breg);
            
        end
        
        % Store mean metrics for each v
        error_cal(s) = mean(e_cal);     % Fitting-fidelity
        error_val(s) = mean(e_val);     % Evaluation-fidelity
        normaLx(s) = mean(norm_Lx_reg); % Smoothness
        num_condicion(s) = mean(NC);    % Stability
        
    end
    
    %% ===================== METRIC NORMALIZATION =========================
    
    fidelity_1 = error_val + error_cal;
    smoothness_1 = normaLx;
    stability_1 = num_condicion;
    
    fidelity = (fidelity_1 - min(fidelity_1)) ./ ...
               (max(fidelity_1)-min(fidelity_1));
    
    smoothness = (smoothness_1 - min(smoothness_1)) ./ ...
                 (max(smoothness_1)-min(smoothness_1));
    
    stability = (stability_1 - min(stability_1)) ./ ...
                (max(stability_1)-min(stability_1));

     % Three-Dimensional Trade-Off Between Stability, Fidelity,
     % and Smoothness in the EHS Regularization Framework          
    plot3(stability, fidelity, smoothness, ...
          'k-', 'LineWidth', 2)

    grid on
    hold on

    xlabel('Stability', 'FontSize', 12, 'Interpreter', 'latex')
    ylabel('Fidelity',  'FontSize', 12, 'Interpreter', 'latex')
    zlabel('Smoothness','FontSize', 12, 'Interpreter', 'latex')

    title('3D Trade-off Surface Between Stability, Fidelity, and Smoothness', ...
          'FontSize', 13)

    set(gca, 'FontSize', 11)
    
    %% ===================== GEOMETRIC SELECTION CRITERIA =================
    
    % Distance in Fidelity–Smoothness space
    dist1 = sqrt(fidelity.^2 + smoothness.^2);
    [~, idx1] = min(dist1);
    vsmf(r) = vector_partes(idx1);
    
    % Distance in Stability–Smoothness space
    dist2 = sqrt(stability.^2 + smoothness.^2);
    [~, idx2] = min(dist2);
    vsmst(r)=vector_partes(idx2);
    
    % Distance in Stability–Fidelity space
    dist3 = sqrt(stability.^2 + fidelity.^2);
    [~, idx3] = min(dist3);
    vstf(r)=vector_partes(idx3);
    
    
    % 3D distance to origin (integral criterion)
    dist3d = sqrt(fidelity.^2 + smoothness.^2 + stability.^2);
    [~, idx5] = min(dist3d);
    vr(r) = vector_partes(idx5);
    
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% ===================== FINAL PARAMETER ESTIMATION =======================

% Use statistical mode for robustness
vsmf_m = mode(vsmf);
vsmst_m = mode(vsmst);
vstf_m = mode(vstf);
vr_m = mode(vr);


fprintf('vsmf  = %.6f\n', vsmf_m);      %Smoothness-Fidelity
fprintf('vsmst = %.6f\n', vsmst_m );    %Smoothness-Stability
fprintf('vstf = %.6f\n', vstf_m );      %Stability-Fidelity
fprintf('vr    = %.6f\n', vr_m);        %Smothness-Stability-Fidelity

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%



