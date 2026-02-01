import numpy as np
import pytest
import tempfile
import os
import sys

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_generation.naca_generator import naca_4digit, generate_aerofoil_file


def test_naca_4digit_basic():
    """Test basic functionality of naca_4digit with default parameters."""
    xu, yu, xl, yl = naca_4digit("2412")
    
    # Check all arrays have correct length
    assert len(xu) == 100
    assert len(yu) == 100
    assert len(xl) == 100
    assert len(yl) == 100
    
    # Check they are numpy arrays
    assert isinstance(xu, np.ndarray)
    assert isinstance(yu, np.ndarray)
    assert isinstance(xl, np.ndarray)
    assert isinstance(yl, np.ndarray)
    
    # Check leading edge is at (0, 0)
    assert abs(xu[0] - 0.0) < 1e-6
    assert abs(yu[0] - 0.0) < 1e-6
    assert abs(xl[0] - 0.0) < 1e-6
    assert abs(yl[0] - 0.0) < 1e-6
    
    # Check trailing edge is at approximately (1, 0)
    # Allow for numerical precision and camber effects
    assert abs(xu[-1] - 1.0) < 0.001
    assert abs(yu[-1] - 0.0) < 0.01
    assert abs(xl[-1] - 1.0) < 0.001
    assert abs(yl[-1] - 0.0) < 0.01


def test_naca_4digit_symmetric():
    """Test symmetric airfoil (NACA 0012)."""
    xu, yu, xl, yl = naca_4digit("0012")
    
    # For symmetric airfoil, upper and lower surfaces should be mirror images
    np.testing.assert_array_almost_equal(yu, -yl)
    np.testing.assert_array_almost_equal(xu, xl)


def test_naca_4digit_n_points():
    """Test with different number of points."""
    xu, yu, xl, yl = naca_4digit("2412", n_points=50)
    
    assert len(xu) == 50
    assert len(yu) == 50
    assert len(xl) == 50
    assert len(yl) == 50


def test_naca_4digit_cosine_spacing():
    """Test cosine vs linear spacing."""
    xu_cos, yu_cos, xl_cos, yl_cos = naca_4digit("2412", cosine_spacing=True)
    xu_lin, yu_lin, xl_lin, yl_lin = naca_4digit("2412", cosine_spacing=False)
    
    # x coordinates should be different
    assert not np.array_equal(xu_cos, xu_lin)
    
    # But both should start at 0 and end at approximately 1
    assert abs(xu_cos[0] - 0.0) < 1e-6
    assert abs(xu_cos[-1] - 1.0) < 0.001
    assert abs(xu_lin[0] - 0.0) < 1e-6
    assert abs(xu_lin[-1] - 1.0) < 0.001


def test_generate_aerofoil_file():
    """Test file generation functionality."""
    # Create temporary file
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.dat') as f:
        filename = f.name
    
    try:
        # Generate file
        x_coords, y_coords = generate_aerofoil_file("2412", filename)
        
        # Check file exists
        assert os.path.exists(filename)
        
        # Check return values
        assert isinstance(x_coords, np.ndarray)
        assert isinstance(y_coords, np.ndarray)
        assert len(x_coords) == len(y_coords)
        # Should have 199 points (100 upper + 99 lower, excluding duplicate LE)
        assert len(x_coords) == 199
        
        # Read file content
        with open(filename, 'r') as f:
            lines = f.readlines()
        
        # Check header
        assert lines[0].strip() == "NACA 2412"
        
        # Check total lines: header + 199 data points
        assert len(lines) == 200
        
        # Check data format
        for line in lines[1:]:
            parts = line.strip().split()
            assert len(parts) == 2
            # Should be valid floats
            float(parts[0])
            float(parts[1])
            
        # Check first and last coordinates approximately
        first_line = lines[1].strip().split()
        last_line = lines[-1].strip().split()
        assert abs(float(first_line[0]) - 1.0) < 0.01
        assert abs(float(first_line[1]) - 0.0) < 0.02
        assert abs(float(last_line[0]) - 1.0) < 0.01
        assert abs(float(last_line[1]) - 0.0) < 0.02
        
    finally:
        # Clean up
        if os.path.exists(filename):
            os.unlink(filename)


def test_naca_4digit_edge_cases():
    """Test edge cases."""
    # Test with p=0 (symmetric)
    xu, yu, xl, yl = naca_4digit("0012")
    np.testing.assert_array_almost_equal(yu, -yl)
    
    # Test with maximum camber at TE (p=1, but NACA 4-digit p max is 9/10=0.9)
    # But formula handles p=1? Wait, in code: if p > 0, but for p=1, 1-p=0, division by zero
    # Actually, NACA 4-digit p goes from 0 to 9, so p=0.9 max
    # But let's test p=0.5
    xu, yu, xl, yl = naca_4digit("1512")  # m=1, p=5, t=12
    assert len(xu) == 100
    # Camber should be positive
    assert np.max(yu) > 0
    assert np.min(yl) < 0