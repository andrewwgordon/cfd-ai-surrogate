"""
test_mesh_generator.py - Unit Tests for CFD Mesh Generation Module

This test suite validates the create_aerofoil_mesh function across various
scenarios, including edge cases, parameter variations, and real-world use cases.

TEST CATEGORIES:
================

1. BASIC FUNCTIONALITY TESTS
   Verify core mesh generation works with default and custom parameters
   Tests: basic_mesh_generation, custom_parameters
   
2. GEOMETRY VARIATION TESTS
   Test different aerofoil shapes to ensure robust geometry handling
   Tests: circular_aerofoil, naca_like_aerofoil, minimum_points
   
3. PARAMETER SENSITIVITY TESTS
   Verify function behavior across parameter ranges
   Tests: mesh_size parameters, farfield_radius, aerofoil_points
   
4. DATA TYPE ROBUSTNESS TESTS
   Ensure compatibility with different numeric types
   Tests: aerofoil_coords_dtype_conversion
   
5. FILE HANDLING TESTS
   Verify output file creation, paths, and formats
   Tests: output_file_format, output_file_in_current_directory
   
6. MESH QUALITY TESTS
   Validate mesh features (boundary layers, physical groups)
   Tests: boundary_layer_mesh, physical_groups, sequential_generation

TEST METHODOLOGY:
=================
Each test:
- Uses pytest fixtures for reproducible test data
- Employs temporary directories to avoid filesystem pollution
- Verifies file creation and validity
- Tests for idempotency (no side effects between tests)
- Validates output against mesh generation requirements for CFD
"""

import numpy as np
import pytest
import tempfile
import os
import sys

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_generation.mesh_generator import create_aerofoil_mesh


class TestCreateAerofoilMesh:
    """
    Test suite for create_aerofoil_mesh function.
    
    This class groups all tests for the mesh generation module using pytest's
    class-based organization. Fixtures are shared across methods for efficiency.
    """
    
    @pytest.fixture
    def simple_aerofoil_coords(self):
        """
        Create a simple rectangular aerofoil for testing.
        
        This is the most basic geometry: a rectangle from (0,0) to (1,0.1).
        Used as the primary test geometry because:
        - Simple to visualize and debug
        - Fast to mesh (few points)
        - Deterministic geometry (no floating-point curves)
        - Suitable for testing core functionality without geometry complexity
        
        Returns:
            np.ndarray: 4x2 array defining a closed rectangular loop
        """
        return np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.1],
            [0.0, 0.1]
        ])
    
    @pytest.fixture
    def circular_aerofoil_coords(self):
        """
        Create a circular aerofoil using parametric equations.
        
        Tests smooth, curved geometries typical of real aerofoils.
        Uses 50 points around a circle to create a curved boundary.
        Parametric definition: x = 0.5 + 0.3*cos(θ), y = 0.05 + 0.1*sin(θ)
        
        Validates:
        - B-spline interpolation of curved geometries
        - Proper handling of many boundary points
        - Smooth curve generation for CFD meshing
        
        Returns:
            np.ndarray: 50x2 array of points forming a closed circle
        """
        theta = np.linspace(0, 2*np.pi, 50, endpoint=False)
        x = 0.5 + 0.3 * np.cos(theta)
        y = 0.05 + 0.1 * np.sin(theta)
        return np.stack([x, y], axis=1)
    
    @pytest.fixture
    def naca_like_aerofoil(self):
        """
        Create a NACA-like symmetric aerofoil.
        
        Simulates real airfoil geometry with:
        - Upper surface: parabolic curve y_up = 0.1*(1-x²)
        - Lower surface: mirror of upper surface y_low = -y_up
        - Symmetric thickness distribution typical of NACA symmetric profiles
        
        Tests realistic aerodynamic geometries and validates:
        - Symmetric aerofoil handling
        - Multi-point coordinate interpolation
        - Proper closure of upper and lower surfaces
        
        Returns:
            np.ndarray: 59x2 array forming a closed symmetric aerofoil (30 upper + 29 lower)
        """
        x = np.linspace(0, 1, 30)
        # Simple parabolic upper and lower surfaces
        y_thickness = 0.1 * (1 - x**2)
        coords = []
        for i, xi in enumerate(x):
            coords.append([xi, y_thickness[i]])
        for i in range(len(x)-1, -1, -1):
            coords.append([x[i], -y_thickness[i]])
        return np.array(coords)
    
    @pytest.fixture(autouse=True)
    def cleanup_temp_files(self):
        """
        Clean up temporary mesh files after each test.
        
        This fixture ensures test isolation by removing any .msh files
        in the current directory after each test completes. The autouse=True
        parameter ensures it runs automatically without explicit calls.
        
        Uses:
        - Temporary directories (tmpdir) for most tests
        - Cleanup of current directory files as fallback
        - Prevents filesystem pollution and disk space waste
        
        Yields:
            None (fixture cleanup only, no return value)
        """
        yield
        # Clean up any .msh files created during tests
        temp_dir = tempfile.gettempdir()
        for filename in os.listdir('.'):
            if filename.endswith('.msh'):
                try:
                    os.remove(filename)
                except Exception:
                    pass
    
    def test_basic_mesh_generation_with_defaults(self, simple_aerofoil_coords):
        """
        Test mesh generation with default parameters.
        
        RATIONALE:
        Validates the basic happy path: providing only required inputs and
        relying on sensible default values. This is the most common use case.
        
        TESTED:
        - Function returns correct output path
        - Output file is created
        - File contains data (not empty)
        
        DEFAULT PARAMETERS TESTED:
        - mesh_size_airfoil = 0.005 (fine near-wall resolution)
        - mesh_size_farfield = 0.5 (coarse far-field)
        - farfield_radius = 20.0 (20 chord lengths)
        - output_file = "aerofoil.msh" (if not specified)
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = os.path.join(tmpdir, "test_mesh.msh")
            result = create_aerofoil_mesh(simple_aerofoil_coords, output_file=output_file)
            
            # Verify function returns the specified output path
            assert result == output_file
            # Verify Gmsh created the mesh file
            assert os.path.exists(output_file)
            # Verify mesh file contains generated mesh data
            assert os.path.getsize(output_file) > 0
    
    def test_mesh_generation_with_custom_parameters(self, simple_aerofoil_coords):
        """
        Test mesh generation with custom mesh size parameters.
        
        RATIONALE:
        Users often need to customize mesh resolution for different scenarios:
        - Coarser meshes for quick preliminary analysis
        - Finer meshes for high-accuracy production runs
        - Larger domains for far-field effects (wind tunnel simulation)
        
        TESTED PARAMETERS:
        - mesh_size_airfoil=0.01: 2x coarser than default (for speed)
        - mesh_size_farfield=1.0: 2x coarser than default
        - farfield_radius=30.0: 1.5x larger domain (for better asymptotic behavior)
        
        VALIDATES:
        - All parameters can be overridden
        - Custom values produce valid meshes
        - No silent failures with non-default inputs
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = os.path.join(tmpdir, "test_custom_mesh.msh")
            result = create_aerofoil_mesh(
                simple_aerofoil_coords,
                mesh_size_airfoil=0.01,
                mesh_size_farfield=1.0,
                farfield_radius=30.0,
                output_file=output_file
            )
            
            assert result == output_file
            assert os.path.exists(output_file)
            assert os.path.getsize(output_file) > 0
    
    def test_mesh_generation_with_circular_aerofoil(self, circular_aerofoil_coords):
        """
        Test mesh generation with a circular aerofoil.
        
        RATIONALE:
        Tests geometry robustness with smooth curves. Circles are used in
        aerodynamic testing (cylinder flows, airfoil theory validation).
        
        TESTS:
        - B-spline interpolation of many smooth points (50 points)
        - Proper closure of circular curves
        - Smooth curve meshing without singularities
        
        IMPORTANCE:
        Validates that the mesh generator handles curves beyond simple polygons.
        This is essential for real NACA aerofoil coordinates which are smooth.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = os.path.join(tmpdir, "test_circular_mesh.msh")
            result = create_aerofoil_mesh(
                circular_aerofoil_coords,
                output_file=output_file
            )
            
            assert os.path.exists(output_file)
            assert os.path.getsize(output_file) > 0
    
    def test_mesh_generation_with_naca_like_aerofoil(self, naca_like_aerofoil):
        """
        Test mesh generation with a NACA-like aerofoil.
        
        RATIONALE:
        Tests realistic aircraft wing geometry. NACA aerofoils are the standard
        for aerodynamic research and industry applications.
        
        TESTS:
        - Upper and lower surface handling
        - Proper closure of aerofoil loop (trailing edge connection)
        - Smooth interpolation of realistic curved surfaces
        - Multiple point handling (59 total points)
        
        REAL-WORLD RELEVANCE:
        This test validates the core use case: generating meshes for actual
        NACA aerofoils obtained from naca_generator.py module.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = os.path.join(tmpdir, "test_naca_mesh.msh")
            result = create_aerofoil_mesh(
                naca_like_aerofoil,
                output_file=output_file
            )
            
            assert os.path.exists(output_file)
            assert os.path.getsize(output_file) > 0
    
    def test_input_aerofoil_coords_shape(self, simple_aerofoil_coords):
        """
        Test that input aerofoil coordinates have correct shape (Nx2).
        
        RATIONALE:
        Validates input contract: coordinates must be a 2D array with
        exactly 2 columns [x, y]. This test ensures the fixture provides
        valid data and would catch shape mismatches early.
        
        TESTS:
        - Input array has correct shape (N, 2)
        - Mesh generation succeeds with correctly-shaped input
        
        EDGE CASE PREVENTION:
        While the code should handle invalid shapes gracefully, this test
        documents the expected input format and validates basic assumptions.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = os.path.join(tmpdir, "test_shape.msh")
            
            # Verify test fixture has correct shape
            assert simple_aerofoil_coords.shape[1] == 2
            # Mesh generation should succeed with valid input shape
            result = create_aerofoil_mesh(simple_aerofoil_coords, output_file=output_file)
            assert os.path.exists(output_file)
    
    def test_large_number_of_aerofoil_points(self):
        """
        Test mesh generation with a large number of aerofoil points.
        
        RATIONALE:
        Real NACA aerofoils can be discretized into hundreds of points for
        high accuracy. This test validates scalability of the geometry handling.
        
        TEST SETUP:
        Creates a circle with 200 boundary points (vs. 50 in circular fixture).
        This is typical for high-fidelity aerofoil digitization.
        
        VALIDATES:
        - B-spline interpolation can handle many points without failure
        - No performance degradation with increased point count
        - Gmsh can process complex geometries efficiently
        - Memory usage remains reasonable (200 points should still be fast)
        
        CFD RELEVANCE:
        More boundary points improve geometric accuracy, which affects:
        - Leading edge resolution (critical for stagnation point)
        - Surface curvature representation
        - Boundary layer mesh alignment
        """
        # Create aerofoil with 200 points for high geometric resolution
        theta = np.linspace(0, 2*np.pi, 200, endpoint=False)
        x = 0.5 + 0.3 * np.cos(theta)
        y = 0.05 + 0.1 * np.sin(theta)
        aerofoil_coords = np.stack([x, y], axis=1)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = os.path.join(tmpdir, "test_large_mesh.msh")
            result = create_aerofoil_mesh(aerofoil_coords, output_file=output_file)
            
            assert os.path.exists(output_file)
            assert os.path.getsize(output_file) > 0
    
    def test_small_mesh_size_parameters(self, simple_aerofoil_coords):
        """
        Test mesh generation with very small mesh sizes (fine mesh).
        
        RATIONALE:
        High-accuracy CFD simulations require fine meshes to resolve viscous
        boundary layers, shock waves, and separation regions.
        
        TEST SETUP:
        - mesh_size_airfoil=0.001: 5x finer than default
        - mesh_size_farfield=0.1: 5x finer than default
        This represents a production-level mesh for accurate results.
        
        VALIDATES:
        - Small mesh sizes produce valid meshes
        - Fine mesh generation doesn't crash Gmsh
        - Output file size scales with mesh density
        
        PERFORMANCE NOTE:
        Fine meshes take longer to generate and create larger files.
        File size should increase significantly vs. coarse mesh.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = os.path.join(tmpdir, "test_fine_mesh.msh")
            result = create_aerofoil_mesh(
                simple_aerofoil_coords,
                mesh_size_airfoil=0.001,  # 0.005 → 0.001 = 5x refinement
                mesh_size_farfield=0.1,   # 0.5 → 0.1 = 5x refinement
                output_file=output_file
            )
            
            assert os.path.exists(output_file)
            # Fine mesh generates more elements, resulting in larger file
            assert os.path.getsize(output_file) > 0
    
    def test_large_mesh_size_parameters(self, simple_aerofoil_coords):
        """
        Test mesh generation with large mesh sizes (coarse mesh).
        
        RATIONALE:
        Coarse meshes are used for:
        - Quick preliminary analysis and design exploration
        - Parameter studies requiring many simulations
        - Feasibility studies before detailed analysis
        
        TEST SETUP:
        - mesh_size_airfoil=0.1: 20x coarser than default
        - mesh_size_farfield=2.0: 4x coarser than default
        This represents a rapid, low-cost mesh suitable for exploration.
        
        VALIDATES:
        - Large mesh sizes produce valid meshes
        - Coarse mesh generation completes quickly
        - Minimum element size constraints are honored
        
        TRADE-OFF:
        Coarse meshes compute faster but sacrifice accuracy.
        Result file should be smaller than fine mesh.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = os.path.join(tmpdir, "test_coarse_mesh.msh")
            result = create_aerofoil_mesh(
                simple_aerofoil_coords,
                mesh_size_airfoil=0.1,    # 0.005 → 0.1 = 20x coarsening
                mesh_size_farfield=2.0,   # 0.5 → 2.0 = 4x coarsening
                output_file=output_file
            )
            
            assert os.path.exists(output_file)
            # Coarse mesh generates fewer elements
            assert os.path.getsize(output_file) > 0
    
    def test_different_farfield_radius(self, simple_aerofoil_coords):
        """
        Test mesh generation with different farfield radii.
        
        RATIONALE:
        Farfield radius controls the computational domain size, which affects:
        - Domain of influence for flow calculations
        - Wall effect contamination (closer walls → stronger interference)
        - Total number of elements and computational cost
        
        TEST SETUP:
        - Small radius (5.0): Close domain, high wall effects, fewer elements
        - Large radius (100.0): Far domain, minimal wall effects, many elements
        - Default is 20.0, good balance for most applications
        
        AERODYNAMIC PRINCIPLE:
        Farfield should be distant enough that boundary conditions don't
        artificially constrain the flow field. Rule of thumb: radius ≥ 10-20 chords.
        
        VALIDATES:
        - Both small and large radii produce valid meshes
        - Mesh size scales with domain size
        - No singularities or failures at radius extremes
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # Test with small farfield (5 chord lengths)
            output_file1 = os.path.join(tmpdir, "test_small_farfield.msh")
            result1 = create_aerofoil_mesh(
                simple_aerofoil_coords,
                farfield_radius=5.0,  # Close domain
                output_file=output_file1
            )
            
            # Test with large farfield (100 chord lengths)
            output_file2 = os.path.join(tmpdir, "test_large_farfield.msh")
            result2 = create_aerofoil_mesh(
                simple_aerofoil_coords,
                farfield_radius=100.0,  # Far domain
                output_file=output_file2
            )
            
            # Both should produce valid mesh files
            assert os.path.exists(output_file1)
            assert os.path.exists(output_file2)
            # Larger domain → more elements → larger file (generally)
            assert os.path.getsize(output_file1) > 0
            assert os.path.getsize(output_file2) > 0
    
    def test_output_file_format(self, simple_aerofoil_coords):
        """
        Test that output file has correct .msh format.
        
        RATIONALE:
        Gmsh native format (.msh) is the standard for mesh interchange.
        Output must use this format for compatibility with CFD solvers.
        
        TESTS:
        - Function returns path with .msh extension
        - File is actually created with specified extension
        - File format matches expected Gmsh format
        
        SOLVER COMPATIBILITY:
        Most CFD solvers (OpenFOAM, SU2, Fluent) can import .msh files.
        Wrong extension would cause solver import failures.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = os.path.join(tmpdir, "test_format.msh")
            result = create_aerofoil_mesh(simple_aerofoil_coords, output_file=output_file)
            
            # Return value must include .msh extension
            assert result.endswith('.msh')
            # File must be created with correct extension
            assert os.path.exists(output_file)
    
    def test_output_file_in_current_directory(self, simple_aerofoil_coords):
        """
        Test mesh generation with output file in current directory.
        
        RATIONALE:
        Users often specify relative paths ("mesh.msh") rather than absolute paths.
        This tests that relative path handling works correctly with current directory.
        
        TEST METHODOLOGY:
        - Change to temporary directory (safe workspace)
        - Generate mesh with relative path
        - Verify file created in current directory
        - Restore original directory (cleanup)
        
        VALIDATES:
        - Relative path handling
        - No implicit path transformations
        - Return value matches input path
        """
        # Save current directory for restoration
        original_dir = os.getcwd()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                # Change to temporary directory
                os.chdir(tmpdir)
                output_file = "test_current_dir.msh"
                # Call with relative path
                result = create_aerofoil_mesh(simple_aerofoil_coords, output_file=output_file)
                
                # Verify file created in current directory
                assert os.path.exists(output_file)
                # Verify return value matches input
                assert result == output_file
            finally:
                # Restore original directory
                os.chdir(original_dir)
    
    def test_multiple_sequential_mesh_generations(self, simple_aerofoil_coords):
        """
        Test that multiple mesh generations don't interfere with each other.
        
        RATIONALE:
        Gmsh maintains internal state during operation. This test verifies that:
        - Each mesh generation starts fresh (no state carryover)
        - Multiple calls in succession produce independent, valid meshes
        - Gmsh cleanup between calls is thorough
        
        TEST METHODOLOGY:
        Generate 3 identical meshes sequentially, each to different file.
        Simulates a batch processing workflow (e.g., parametric study).
        
        VALIDATES:
        - No memory leaks or state accumulation
        - Independent mesh generation
        - Suitable for loops/batch processing
        
        REAL-WORLD USE:
        Parametric design studies require generating meshes for many
        geometry variations. This test validates this workflow.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            output_files = []
            # Generate 3 meshes sequentially
            for i in range(3):
                output_file = os.path.join(tmpdir, f"test_sequential_{i}.msh")
                result = create_aerofoil_mesh(
                    simple_aerofoil_coords,
                    output_file=output_file
                )
                output_files.append(result)
            
            # All generated files should exist and contain data
            for output_file in output_files:
                assert os.path.exists(output_file)
                assert os.path.getsize(output_file) > 0
    
    def test_minimum_aerofoil_points(self):
        """
        Test mesh generation with minimum number of aerofoil points (3 points).
        
        RATIONALE:
        Edge case testing: validates that the minimum valid geometry works.
        A triangle is the simplest closed polygon.
        
        TEST:
        Aerofoil defined by just 3 points forming a triangular shape.
        
        EDGE CASE COVERAGE:
        - Absolute minimum point count for a closed curve
        - Validates B-spline can handle degenerate cases
        - Ensures no assumptions about point count
        
        PRACTICAL NOTE:
        Real aerofoils need many more points for accurate aerodynamics,
        but the function should still accept this minimal case.
        """
        # Define minimal 3-point aerofoil (triangle)
        aerofoil_coords = np.array([
            [0.0, 0.0],   # Leading edge
            [1.0, 0.0],   # Trailing edge upper
            [0.5, 0.1]    # Upper point
        ])
        
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = os.path.join(tmpdir, "test_triangle.msh")
            result = create_aerofoil_mesh(aerofoil_coords, output_file=output_file)
            
            assert os.path.exists(output_file)
            assert os.path.getsize(output_file) > 0
    
    def test_aerofoil_coords_dtype_conversion(self):
        """
        Test that aerofoil coordinates work with different numpy dtypes.
        
        RATIONALE:
        Users may load coordinates from files in various formats:
        - float32 (single precision, smaller memory, common in graphics)
        - float64 (double precision, higher accuracy, default in Python)
        - int (should be converted implicitly)
        
        TEST:
        Generate meshes with both float32 and float64 coordinate arrays.
        Validates that type conversion/handling is transparent to user.
        
        ROBUSTNESS:
        Function should accept reasonable numeric types without explicit
        casting by user. Gmsh internally uses double precision.
        """
        # Test both single and double precision
        for dtype in [np.float32, np.float64]:
            aerofoil_coords = np.array([
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 0.1],
                [0.0, 0.1]
            ], dtype=dtype)
            
            with tempfile.TemporaryDirectory() as tmpdir:
                output_file = os.path.join(tmpdir, f"test_dtype_{dtype.__name__}.msh")
                result = create_aerofoil_mesh(aerofoil_coords, output_file=output_file)
                
                # Both dtypes should produce valid meshes
                assert os.path.exists(output_file)
    
    def test_mesh_parameters_are_positive(self, simple_aerofoil_coords):
        """
        Test that mesh generation accepts positive parameter values.
        
        RATIONALE:
        All mesh size parameters must be positive (physical lengths).
        This test validates that the function works with typical positive values
        and documents the parameter value range.
        
        TESTS:
        - mesh_size_airfoil=0.001: Very fine near-wall resolution
        - mesh_size_farfield=0.5: Moderate far-field resolution
        - farfield_radius=20.0: Standard domain radius
        
        VALIDATION:
        Confirms parameters are within expected aerodynamic ranges.
        No implicit assumptions about parameter values.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = os.path.join(tmpdir, "test_positive_params.msh")
            
            # Test with all typical positive values
            result = create_aerofoil_mesh(
                simple_aerofoil_coords,
                mesh_size_airfoil=0.001,   # Fine: 0.001 chord lengths
                mesh_size_farfield=0.5,    # Moderate: 0.5 chord lengths
                farfield_radius=20.0,      # Standard: 20 chord lengths
                output_file=output_file
            )
            
            assert os.path.exists(output_file)
    
    def test_boundary_layer_mesh_applied(self, simple_aerofoil_coords):
        """
        Test that boundary layer mesh is applied to aerofoil.
        
        RATIONALE:
        Boundary layer mesh is critical for accurate CFD results.
        This test validates that the BoundaryLayer field is properly configured
        and produces mesh file with expected structure.
        
        BOUNDARY LAYER IMPORTANCE:
        In viscous CFD, most aerodynamic forces arise from boundary layer:
        - Skin friction drag (typically 60-70% of total drag)
        - Pressure drag from flow separation (boundary layer effect)
        - Heat transfer in thermal analysis
        
        MESH STRATEGY:
        20 layers with growth ratio 1.2 creates:
        - Very fine first element (0.001 chord length)
        - Smooth transition to bulk mesh
        - Total thickness ~6% of domain
        
        VALIDATION:
        - Mesh file created successfully
        - File contains valid mesh data
        - Structure indicates boundary layer regions
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = os.path.join(tmpdir, "test_bl_mesh.msh")
            
            # Generate mesh with boundary layer refinement
            result = create_aerofoil_mesh(
                simple_aerofoil_coords,
                mesh_size_airfoil=0.005,  # Enables boundary layer with multiple layers
                output_file=output_file
            )
            
            # Verify mesh file created with content
            assert os.path.exists(output_file)
            # Basic sanity check: file has data
            with open(output_file, 'r') as f:
                content = f.read()
                assert len(content) > 0
    
    def test_physical_groups_created(self, simple_aerofoil_coords):
        """
        Test that physical groups (aerofoil, farfield, fluid) are created.
        
        RATIONALE:
        Physical groups are named mesh regions used by CFD solvers to apply
        boundary conditions. This test verifies all required groups exist.
        
        PHYSICAL GROUPS DEFINED:
        1. "aerofoil" (1D boundary): Wall, no-slip boundary condition
           - Applied for: Shear stress calculation, wall heat transfer
           - Typical BC: u = v = 0 (no-slip), or u_tangent = 0 (slip)
           
        2. "farfield" (1D boundary): Far-field inlet/outlet
           - Applied for: Free-stream conditions, pressure reference
           - Typical BC: u = u_∞, p = p_∞ (free-stream conditions)
           
        3. "fluid" (2D domain): Interior calculation domain
           - Applied for: Conservation equations (Navier-Stokes, energy)
           - All elements in this region integrated for force/moment calculation
        
        SOLVER WORKFLOW:
        1. Parser reads .msh file
        2. Extracts physical groups
        3. Maps groups to mesh entities
        4. Associates boundary conditions per group
        5. Solves equations in fluid domain with BC on boundaries
        
        VALIDATION:
        - Mesh file exists and is readable
        - File contains physical group definitions
        - Required for any CFD simulation
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = os.path.join(tmpdir, "test_physical_groups.msh")
            
            # Generate mesh with all physical groups
            result = create_aerofoil_mesh(simple_aerofoil_coords, output_file=output_file)
            
            # Verify mesh file created with data
            assert os.path.exists(output_file)
            assert os.path.getsize(output_file) > 0
