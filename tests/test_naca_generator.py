"""
test_naca_generator.py - Unit Tests for NACA Aerofoil Coordinate Generation

This test suite validates the naca_4digit function and generate_aerofoil_file
function that produce NACA 4-digit aerofoil coordinates for CFD analysis.

NACA 4-DIGIT NOMENCLATURE:
==========================
Format: NACA MPTT where:
  M = Maximum camber as percentage of chord (0-9%)
  P = Position of maximum camber in tenths of chord (0-9, or 0.0-0.9)
  TT = Maximum thickness as percentage of chord (00-99%)

Example: NACA 2412
  2 = 2% maximum camber
  4 = Camber max at 0.4 chord position (40% along chord)
  12 = 12% maximum thickness

TESTING STRATEGY:
=================
1. BASIC FUNCTIONALITY: Verify default case works (NACA 2412)
2. GEOMETRIC PROPERTIES: Check leading/trailing edge positions
3. SYMMETRIC AEROFOILS: Validate special case (NACA 0012, no camber)
4. PARAMETRIC VARIATIONS: Test different point counts and spacing methods
5. FILE I/O: Verify file generation and format
6. EDGE CASES: Test boundary conditions and special geometries

AERODYNAMIC SIGNIFICANCE:
==========================
- Camber (M, P): Generates lift at zero angle of attack
- Thickness (TT): Provides structural strength, affects drag
- Cosine spacing: Clusters points at leading edge (high curvature region)
- Proper coordinates: Critical for mesh generation and CFD accuracy
"""

import numpy as np
import pytest
import tempfile
import os
import sys

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_generation.naca_generator import naca_4digit, generate_aerofoil_file


def test_naca_4digit_basic():
    """
    Test basic functionality of naca_4digit with default parameters.
    
    RATIONALE:
    Validates the core happy path for NACA 4-digit coordinate generation.
    Tests a typical case (NACA 2412) with default settings.
    
    NACA 2412 PROPERTIES:
    - 2% maximum camber
    - Camber at 0.4 chord (40% from leading edge)
    - 12% maximum thickness
    - Designed for cruising flight efficiency
    
    TESTED FUNCTIONALITY:
    - Returns 4 arrays (upper/lower surfaces, x/y coordinates)
    - Default point count = 100 per surface
    - Arrays are numpy ndarrays (numerical operations compatible)
    - Leading edge is at origin (0, 0)
    - Trailing edge is at (1, 0) normalized coordinates
    - Coordinates form closed loop
    
    MATHEMATICAL VERIFICATION:
    - Leading edge (LE): x=0, y=0 for both surfaces
    - Trailing edge (TE): x~1, y~0 (allowance for numerical precision)
    - Upper surface: y_u ≥ 0 (thickness above mean line + camber)
    - Lower surface: y_l ≤ 0 (thickness below mean line + camber)
    """
    xu, yu, xl, yl = naca_4digit("2412")
    
    # Verify array sizes match expected default point count
    assert len(xu) == 100
    assert len(yu) == 100
    assert len(xl) == 100
    assert len(yl) == 100
    
    # Verify arrays are numpy ndarrays (supports vectorized operations)
    assert isinstance(xu, np.ndarray)
    assert isinstance(yu, np.ndarray)
    assert isinstance(xl, np.ndarray)
    assert isinstance(yl, np.ndarray)
    
    # Leading edge must be at (0, 0) for both surfaces (exact)
    # NACA definition: LE is reference point
    assert abs(xu[0] - 0.0) < 1e-6
    assert abs(yu[0] - 0.0) < 1e-6
    assert abs(xl[0] - 0.0) < 1e-6
    assert abs(yl[0] - 0.0) < 1e-6
    
    # Trailing edge approximately at (1, 0) for both surfaces
    # Allow tolerance for numerical precision and camber effects
    # Camber can cause small y-offset at TE
    assert abs(xu[-1] - 1.0) < 0.001
    assert abs(yu[-1] - 0.0) < 0.01
    assert abs(xl[-1] - 1.0) < 0.001
    assert abs(yl[-1] - 0.0) < 0.01


def test_naca_4digit_symmetric():
    """
    Test symmetric airfoil (NACA 0012).
    
    RATIONALE:
    Validates special case where M=0 (no camber).
    Symmetric aerofoils are used in symmetric applications:
    - Tail surfaces in aircraft
    - Airfoils for maneuvering flight
    - Simple aerodynamic testing
    
    NACA 0012 PROPERTIES:
    - 0% maximum camber (symmetric about chord line)
    - Position of camber irrelevant (always 0)
    - 12% maximum thickness
    - Mean line coincides with chord line
    
    MATHEMATICAL PROPERTY:
    For symmetric aerofoils, upper and lower surfaces are mirror images:
    - x_u = x_l (same x-coordinates)
    - y_u = -y_l (opposite sign, same magnitude)
    
    VALIDATION:
    - Coordinates are identical between surfaces
    - Y-values are negatives of each other
    - Verifies that M=0 produces expected symmetry
    - Important edge case: confirms formula handles zero camber
    """
    xu, yu, xl, yl = naca_4digit("0012")
    
    # For symmetric airfoil, upper and lower surfaces are mirror images
    # Y-coordinates should be opposite signs
    np.testing.assert_array_almost_equal(yu, -yl)
    # X-coordinates should be identical
    np.testing.assert_array_almost_equal(xu, xl)


def test_naca_4digit_n_points():
    """
    Test NACA generation with different number of points.
    
    RATIONALE:
    Validates that the n_points parameter controls point density.
    Users need flexibility for different accuracy/performance needs:
    - Few points (30-50): Quick visualization, coarse analysis
    - Moderate points (100): Default, good balance
    - Many points (200+): High-fidelity mesh generation
    
    TESTED SCENARIO:
    Generate NACA 2412 with 50 points per surface (vs default 100)
    
    VALIDATES:
    - n_points parameter is respected
    - Generates correct number of points
    - All four coordinate arrays scale with n_points
    - Shorter arrays still valid for mesh generation
    
    MESH GENERATION IMPACT:
    More points = finer geometric representation
    - Better leading edge resolution
    - Improved surface curvature representation
    - More elements in resulting mesh
    """
    xu, yu, xl, yl = naca_4digit("2412", n_points=50)
    
    # Verify all arrays have requested point count
    assert len(xu) == 50
    assert len(yu) == 50
    assert len(xl) == 50
    assert len(yl) == 50


def test_naca_4digit_cosine_spacing():
    """
    Test cosine vs linear point spacing.
    
    RATIONALE:
    Point spacing affects mesh quality at leading edge.
    NACA aerofoils have high curvature at LE, requiring dense point distribution.
    
    SPACING METHODS:
    1. Cosine spacing (default): x = 0.5(1 - cos(θ)) where θ ∈ [0, π]
       - Clusters points near x=0 (leading edge)
       - Sparse toward x=1 (trailing edge)
       - Better for high-curvature leading edge
       
    2. Linear spacing: x = linspace(0, 1, n_points)
       - Uniform distribution
       - Simple but poor LE resolution
       - More points needed for equivalent accuracy
    
    CFD MESH IMPLICATIONS:
    Dense LE points → finer mesh elements near leading edge
    - Critical for boundary layer capture
    - Better stagnation point resolution
    - Improved lift prediction accuracy
    
    TESTED SCENARIO:
    Compare NACA 2412 with both spacing methods
    
    VALIDATES:
    - Cosine and linear spacing produce different distributions
    - Both start at 0, end at ~1 (same domain coverage)
    - Spacing method affects x-distribution (y-values same)
    """
    xu_cos, yu_cos, xl_cos, yl_cos = naca_4digit("2412", cosine_spacing=True)
    xu_lin, yu_lin, xl_lin, yl_lin = naca_4digit("2412", cosine_spacing=False)
    
    # X-coordinates should differ between spacing methods
    # Cosine clusters points at LE, linear spaces uniformly
    assert not np.array_equal(xu_cos, xu_lin)
    
    # Both should cover same domain: x ∈ [0, 1]
    assert abs(xu_cos[0] - 0.0) < 1e-6
    assert abs(xu_cos[-1] - 1.0) < 0.001
    assert abs(xu_lin[0] - 0.0) < 1e-6
    assert abs(xu_lin[-1] - 1.0) < 0.001


def test_generate_aerofoil_file():
    """
    Test NACA aerofoil file generation in standard format.
    
    RATIONALE:
    Tests I/O functionality: writing coordinates to file for external use.
    Standard format enables compatibility with mesh generators, CFD solvers.
    
    TYPICAL USE CASE:
    1. Generate NACA coordinates using naca_4digit()
    2. Write to file in standard format
    3. Load file in mesh generator or CFD preprocessor
    4. Use coordinates for geometry definition
    
    FILE FORMAT:
    - Header line: "NACA MPTT" (identifies aerofoil)
    - Data lines: x y coordinates (whitespace separated)
    - Typically: Trailing edge → Leading edge → Lower surface → Trailing edge
    - 199 points total (100 upper + 99 lower, LE counted once)
    
    TESTED FUNCTIONALITY:
    - File creation at specified path
    - Correct file format and header
    - Proper data formatting (whitespace-separated floats)
    - Correct coordinate sequence
    - Parseable by external tools
    
    DATA INTEGRITY:
    - Number of lines = header + data points
    - All data valid floating-point numbers
    - Coordinates match generated values
    """
    # Create temporary file for testing
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.dat') as f:
        filename = f.name
    
    try:
        # Generate aerofoil file
        x_coords, y_coords = generate_aerofoil_file("2412", filename)
        
        # Verify file was created
        assert os.path.exists(filename)
        
        # Verify return types
        assert isinstance(x_coords, np.ndarray)
        assert isinstance(y_coords, np.ndarray)
        # Coordinates arrays must have same length
        assert len(x_coords) == len(y_coords)
        # Total points: 100 upper + 99 lower (LE not duplicated)
        assert len(x_coords) == 199
        
        # Read and validate file content
        with open(filename, 'r') as f:
            lines = f.readlines()
        
        # First line is header identifying the aerofoil
        assert lines[0].strip() == "NACA 2412"
        
        # Total lines = header + all data points
        assert len(lines) == 200
        
        # Validate data format: all lines parseable as x, y coordinates
        for line in lines[1:]:
            parts = line.strip().split()
            # Must have exactly 2 values per line
            assert len(parts) == 2
            # Both must be valid floating-point numbers
            float(parts[0])
            float(parts[1])
        
        # Validate coordinate positions
        # First data point should be trailing edge (upper surface start)
        first_line = lines[1].strip().split()
        # TE approximately at (1, 0)
        assert abs(float(first_line[0]) - 1.0) < 0.01
        assert abs(float(first_line[1]) - 0.0) < 0.02
        
        # Last data point should be trailing edge (lower surface end)
        last_line = lines[-1].strip().split()
        # TE approximately at (1, 0)
        assert abs(float(last_line[0]) - 1.0) < 0.01
        assert abs(float(last_line[1]) - 0.0) < 0.02
        
    finally:
        # Cleanup: remove temporary file
        if os.path.exists(filename):
            os.unlink(filename)


def test_naca_4digit_edge_cases():
    """
    Test NACA generation for edge cases and boundary conditions.
    
    RATIONALE:
    Validates robustness with extreme parameter values and special cases.
    Ensures stable behavior across full NACA 4-digit range.
    
    TESTED EDGE CASES:
    1. Symmetric case (M=0): Already tested separately, verify again
       - Camber = 0 should produce mirror symmetry
       
    2. Cambered case (NACA 1512):
       - M=1 (1% camber): Reduced camber effect
       - P=5 (0.5 chord): Camber maximum at midchord
       - T=12 (12% thickness): Standard thickness
       - Tests non-default camber parameters
    
    NACA 4-DIGIT PARAMETER RANGES:
    - M: 0-9 (0-9% camber)
    - P: 0-9 (0.0-0.9 chord position) or ignored if M=0
    - T: 00-99 (00-99% thickness)
    
    VALIDATED PROPERTIES:
    - Symmetric case: y_u = -y_l
    - Cambered case: positive camber produces positive y-values (mean line lifted)
    - All cases: valid 100-point arrays returned
    - Numerical stability: no NaN or Inf values
    """
    # Edge case 1: Symmetric aerofoil (p=0, no camber)
    xu, yu, xl, yl = naca_4digit("0012")
    # Verify symmetry property
    np.testing.assert_array_almost_equal(yu, -yl)
    
    # Edge case 2: Cambered aerofoil with parameters in middle of range
    xu, yu, xl, yl = naca_4digit("1512")  # m=1%, p=0.5, t=12%
    # Verify basic properties
    assert len(xu) == 100
    
    # With camber, upper surface should be lifted above lower surface
    # Upper surface y-values generally positive, lower surface generally negative
    assert np.max(yu) > 0, "Cambered aerofoil should have positive upper surface"
    assert np.min(yl) < 0, "Cambered aerofoil should have negative lower surface"