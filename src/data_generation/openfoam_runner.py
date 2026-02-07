# openfoam_runner.py
"""
OpenFOAM case management and automation for CFD simulation.

This module provides a Python interface to set up and run OpenFOAM simulations
for airfoil aerodynamics analysis. It handles:
  - Case setup from template directories
  - Mesh conversion from Gmsh format
  - Boundary condition parameter substitution
  - Parallel and serial execution control
  - Aerodynamic force coefficient extraction

OpenFOAM is an open-source CFD toolbox using finite volume method (FVM) for
solving fluid flow equations discretized on unstructured meshes.

Key concepts:
  - Mesh conversion: Gmsh files must be converted to OpenFOAM format
  - Velocity decomposition: Freestream velocity is decomposed into x and y components
  - Parallel execution: Uses domain decomposition for multi-processor runs
  - Force coefficients: Drag (Cd), Lift (Cl), and Moment (Cm) computed from pressure and shear stress
"""
import os
import subprocess
import shutil
import numpy as np
from pathlib import Path

class OpenFOAMCase:
    """
    Manages OpenFOAM case setup and execution.
    
    This class automates the workflow of setting up CFD cases from a template
    directory, configuring boundary conditions, running the solver, and
    extracting results.
    """
    
    def __init__(self, case_dir: str, template_dir: str):
        """
        Initialize OpenFOAM case manager.
        
        Args:
            case_dir: Directory where the case will be created/run
            template_dir: Base case template with default configuration files
        """
        self.case_dir = Path(case_dir)
        self.template_dir = Path(template_dir)
        
    def setup_case(self, velocity: float, angle_of_attack: float, 
                   nu: float, mesh_file: str):
        """
        Setup OpenFOAM case from template.
        
        This method:
        1. Creates a fresh case directory from template
        2. Converts mesh from Gmsh to OpenFOAM format
        3. Decomposes freestream velocity into components
        4. Updates boundary conditions and fluid properties
        
        Args:
            velocity: Freestream velocity magnitude [m/s]
            angle_of_attack: Angle of attack in degrees (relative to x-axis)
            nu: Kinematic viscosity [m²/s] (velocity / density = momentum diffusivity)
            mesh_file: Path to Gmsh mesh file (.msh format)
        """
        # Clean and copy template case directory
        # This ensures a fresh case with default OpenFOAM directory structure:
        # - 0/: Initial and boundary conditions
        # - constant/: Constant properties, mesh
        # - system/: Solver and discretization settings
        if self.case_dir.exists():
            shutil.rmtree(self.case_dir)
        shutil.copytree(self.template_dir, self.case_dir)
        
        # Convert mesh from Gmsh format to OpenFOAM format
        # gmshToFoam creates the polymesh directory with:
        # - points: Mesh vertex coordinates
        # - faces: Cell face connectivity
        # - cells: Cell composition from faces
        # - boundary: Boundary patch definitions
        subprocess.run(
            ["gmshToFoam", mesh_file],
            cwd=self.case_dir,
            check=True
        )
        
        # Decompose freestream velocity into x and y components
        # This assumes 2D airfoil in x-y plane, with angle measured from x-axis (chord line)
        # Velocity components are computed using standard coordinate transformation:
        #   Ux = V * cos(α)
        #   Uy = V * sin(α)
        # where V is magnitude and α is angle of attack in radians
        alpha_rad = np.radians(angle_of_attack)
        Ux = velocity * np.cos(alpha_rad)
        Uy = velocity * np.sin(alpha_rad)
        
        # Update boundary conditions and fluid properties in case files
        self._update_velocity(Ux, Uy)
        self._update_transport_properties(nu)
        
    def _update_velocity(self, Ux: float, Uy: float):
        """
        Update inlet velocity boundary condition in 0/U file.
        
        The velocity is specified at the inlet patch as a Dirichlet boundary condition.
        The template contains placeholders __UX__ and __UY__ which are replaced
        with computed velocity components. The z-component is fixed at zero for 2D flow.
        
        Args:
            Ux: Velocity component in x-direction [m/s]
            Uy: Velocity component in y-direction [m/s]
        """
        u_file = self.case_dir / "0" / "U"
        content = u_file.read_text()
        content = content.replace("__UX__", str(Ux))
        content = content.replace("__UY__", str(Uy))
        u_file.write_text(content)
        
    def _update_transport_properties(self, nu: float):
        """
        Update kinematic viscosity in transportProperties file.
        
        Kinematic viscosity (nu) is a fluid material property defined as:
          nu = μ / ρ
        where μ is dynamic viscosity and ρ is density.
        
        It appears in the momentum equation as the diffusion coefficient of velocity.
        This is set in constant/transportProperties which is referenced by the solver.
        
        Args:
            nu: Kinematic viscosity [m²/s]
        """
        props_file = self.case_dir / "constant" / "transportProperties"
        content = props_file.read_text()
        content = content.replace("__NU__", str(nu))
        props_file.write_text(content)
        
    def run(self, solver: str = "simpleFoam", n_processors: int = 1):
        """
        Execute the CFD simulation.
        
        For parallel execution (n_processors > 1), uses domain decomposition:
        1. decomposePar: Partitions domain into subdomains (one per processor)
        2. mpirun: Executes solver in parallel across processors
        3. reconstructPar: Combines results from all processors into single case
        
        simpleFoam is a steady-state RANS solver using SIMPLE pressure-velocity coupling.
        It iterates until convergence (typically 1000-5000 iterations for airfoil cases).
        
        Args:
            solver: OpenFOAM solver executable name (default: simpleFoam for steady RANS)
            n_processors: Number of processors for parallel execution (default: 1, serial)
        """
        if n_processors > 1:
            # Domain decomposition for parallel execution
            # Distributes mesh among processors to reduce wall-clock time
            subprocess.run(["decomposePar"], cwd=self.case_dir, check=True)
            
            # Run solver in parallel using MPI (Message Passing Interface)
            # Each processor solves equations on its subdomain, with inter-processor communication
            subprocess.run(
                ["mpirun", "-np", str(n_processors), solver, "-parallel"],
                cwd=self.case_dir,
                check=True
            )
            
            # Reconstruct: Merge results from subdomains back to domain-level solution
            # Creates unified postProcessing directory with complete field data
            subprocess.run(["reconstructPar"], cwd=self.case_dir, check=True)
        else:
            # Serial execution on single processor (no MPI overhead)
            subprocess.run([solver], cwd=self.case_dir, check=True)
            
    def extract_coefficients(self) -> dict:
        """
        Extract aerodynamic coefficients from force coefficients output.
        
        The force function object (enabled in controlDict) computes:
          Cl = (Lift force) / (0.5 * ρ * V² * S)
          Cd = (Drag force) / (0.5 * ρ * V² * S)
          Cm = (Pitching moment) / (0.5 * ρ * V² * S * c)
        
        where:
          - Lift = normal force (perpendicular to freestream)
          - Drag = force component parallel to freestream (pressure + viscous)
          - S = reference area (airfoil span thickness in 2D)
          - c = reference length (chord)
          - ρ = fluid density, V = freestream velocity
        
        Coefficients are dimensionless, normalized by dynamic pressure and reference area,
        making them independent of scale and flow conditions for comparison.
        
        Returns:
            dict: Dictionary with keys 'Cl', 'Cd', 'Cm' containing aerodynamic coefficients
        """
        # Read force coefficients from postProcessing output
        # Format is typically: Time, Pressure_Drag, Viscous_Drag, Pressure_Lift, Moment
        coeff_file = self.case_dir / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat"
        
        # Parse the last converged line from the data file
        # Each line contains data from one iteration; final line = converged solution
        with open(coeff_file, 'r') as f:
            lines = f.readlines()
            last_line = lines[-1].split()
        
        # Extract coefficients from parsed columns
        # Column indexing depends on force function object configuration in controlDict
        # Typical order: Time, Cd_pressure, Cd_viscous, Cl, Cm
        return {
            'Cl': float(last_line[3]),  # Lift coefficient
            'Cd': float(last_line[2]),  # Drag coefficient (pressure + viscous)
            'Cm': float(last_line[4])   # Pitching moment coefficient
        }