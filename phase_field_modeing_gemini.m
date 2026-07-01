% -------------------------------------------------------------------------
% Phase-Field Model for SMA (Austenite -> Martensite) under Tensile Loading
% 2D Finite Difference Implementation with Geometric Stress Concentration
% -------------------------------------------------------------------------

clear; clc; close all;

%% 1. Material and Simulation Parameters
Nx = 100;           % Grid size in X
Ny = 100;           % Grid size in Y
dx = 1.0;           % Grid spacing
dt = 0.01;          % Time step
nSteps = 2000;      % Total number of time steps

L_mob = 1.0;        % Kinetic mobility
kappa = 2.0;        % Gradient energy coefficient (interface energy)
A_chem = 1.0;       % Chemical energy barrier
sigma_app = 1.5;    % Applied nominal tensile stress
epsilon_T = 0.1;    % Maximum transformation strain

% Double-well potential parameters: f_chem = A * (eta^2 * (1-eta)^2)
% Derivative: df/deta = 2*A*eta*(1-eta)*(1-2*eta)

%% 2. Define Geometry and Stress Field
% We simulate a geometric defect (e.g., a hole or notch) at the center.
% This creates a stress concentration field (K_t > 1) around the defect.
sigma_field = ones(Nx, Ny) * sigma_app;
geometry_mask = ones(Nx, Ny); % 1 = material, 0 = void

% Create a central circular hole
center_x = Nx/2;
center_y = Ny/2;
radius = 10;

for i = 1:Nx
    for j = 1:Ny
        dist = sqrt((i - center_x)^2 + (j - center_y)^2);
        if dist <= radius
            geometry_mask(i,j) = 0; % Void
            sigma_field(i,j) = 0;   % No stress in the void
        else
            % Simple analytical approximation of stress concentration 
            % around a hole under uniaxial tension (y-direction)
            theta = atan2((j - center_y), (i - center_x));
            Kt = 1 + 0.5 * (radius/dist)^2 + 1.5 * (radius/dist)^4 * cos(2*theta);
            % Cap Kt to avoid numerical instability
            sigma_field(i,j) = sigma_app * min(Kt, 3.0); 
        end
    end
end

%% 3. Initialization
% Initialize entirely as Austenite (eta = 0) with small random noise to simulate thermal fluctuations
eta = 0.01 * rand(Nx, Ny) .* geometry_mask;

% Figure setup for real-time visualization
figure('Name', 'SMA Phase Field Evolution', 'Position', [100, 100, 800, 400]);

%% 4. Time Evolution Loop (Allen-Cahn Equation)
for t = 1:nSteps
    
    % Compute Laplacian of eta using central finite difference
    % Padded array to handle Neumann boundary conditions (zero flux)
    eta_pad = padarray(eta, [1 1], 'replicate');
    lap_eta = (eta_pad(1:end-2, 2:end-1) + eta_pad(3:end, 2:end-1) + ...
               eta_pad(2:end-1, 1:end-2) + eta_pad(2:end-1, 3:end) - ...
               4 * eta) / (dx^2);
    
    % Chemical driving force
    df_deta = 2 * A_chem * eta .* (1 - eta) .* (1 - 2 * eta);
    
    % Mechanical driving force (Coupling stress and transformation strain)
    % Assuming transformation strain is linear with eta: eps_T(eta) = epsilon_T * eta
    % Driving force = - sigma * d(eps_T)/deta = - sigma * epsilon_T
    df_mech = -sigma_field .* epsilon_T;
    
    % Time-Dependent Ginzburg-Landau (TDGL) update
    dEta_dt = -L_mob * (df_deta - kappa * lap_eta + df_mech);
    
    % Update order parameter explicitly
    eta = eta + dEta_dt * dt;
    
    % Enforce bounds [0, 1] and apply geometry mask
    eta(eta > 1) = 1;
    eta(eta < 0) = 0;
    eta = eta .* geometry_mask;
    
    % Visualization every 50 steps
    if mod(t, 50) == 0
        subplot(1,2,1);
        imagesc(sigma_field);
        colormap(gca, 'jet'); colorbar;
        title('Stress Field \sigma_{yy} (Geometry Effect)');
        axis equal tight;
        
        subplot(1,2,2);
        imagesc(eta, [0 1]);
        colormap(gca, 'parula'); colorbar;
        title(['Martensite Fraction \eta at Step ', num2str(t)]);
        axis equal tight;
        
        drawnow;
    end
end