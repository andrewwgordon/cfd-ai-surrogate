# naca_generator.py
"""
NACA 4-digit airfoil coordinate generator.

This module implements the analytical equations for generating NACA 4-digit
airfoil coordinates, which are widely used in aerodynamics for CFD analysis.

NACA 4-digit designation breakdown (e.g., NACA 2412):
  - 1st digit (2): Maximum camber as percentage of chord (0-9, here 2% camber)
  - 2nd digit (4): Position of maximum camber in tenths of chord (0-9, here 0.4 chord)
  - 3rd-4th digits (12): Maximum thickness as percentage of chord (00-99, here 12% thickness)

Reference: https://en.wikipedia.org/wiki/NACA_airfoil
"""
import numpy as np

def naca_4digit(number: str, n_points: int = 100, cosine_spacing: bool = True):
    """
    Generate NACA 4-digit aerofoil coordinates.
    
    Uses the standard NACA 4-digit equations to compute upper and lower surface
    coordinates. The method combines a symmetric thickness distribution with a
    cambered mean line to create the final airfoil shape.
    
    Args:
        number: 4-digit NACA designation (e.g., "2412")
        n_points: Number of points per surface (default 100)
        cosine_spacing: Use cosine spacing for better LE resolution (default True)
                       Cosine spacing clusters more points near the leading edge
                       where the airfoil has high curvature, improving mesh quality.
    
    Returns:
        xu, yu, xl, yl: Upper surface x, upper surface y, lower surface x, lower surface y
    """
    # Parse NACA 4-digit parameters
    m = int(number[0]) / 100.0  # Maximum camber as fraction of chord
    p = int(number[1]) / 10.0   # Location of max camber as fraction of chord
    t = int(number[2:]) / 100.0 # Maximum thickness as fraction of chord
    
    # Generate x-coordinates (0 to 1, normalized chord length)
    if cosine_spacing:
        # Cosine spacing: x = 0.5 * (1 - cos(beta)) where beta goes from 0 to π
        # This produces more points near x=0 (leading edge) and fewer near x=1 (trailing edge)
        # Better for capturing the sharp leading edge geometry
        beta = np.linspace(0, np.pi, n_points)
        x = 0.5 * (1 - np.cos(beta))
    else:
        # Linear spacing: evenly spaced from leading edge to trailing edge
        x = np.linspace(0, 1, n_points)
    
    # Calculate thickness distribution (symmetric part)
    # This formula defines the symmetric airfoil profile (without camber)
    # Standard NACA thickness formula with coefficients optimized for smooth, efficient shapes
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 
                  + 0.2843 * x**3 - 0.1015 * x**4)
    
    # Calculate mean camber line (asymmetric part)
    # The camber line is defined piecewise: one parabola before p, another after
    # This creates a smooth, aerodynamic shape with maximum thickness at p
    if p > 0:
        # Forward section (x < p): parabolic curve from LE to max camber point
        # Formula: yc = (m/p²) * (2px - x²)
        # Backward section (x ≥ p): parabolic curve from max camber to TE
        # Formula: yc = (m/(1-p)²) * ((1-2p) + 2px - x²)
        yc = np.where(x < p,
                      m / p**2 * (2 * p * x - x**2),
                      m / (1 - p)**2 * ((1 - 2 * p) + 2 * p * x - x**2))
    else:
        # Symmetric airfoil case: no camber
        yc = np.zeros_like(x)
    
    # Calculate slope of camber line (dyc/dx)
    # This gradient is needed to rotate the thickness distribution to be normal to the camber line
    if p > 0:
        # Forward section gradient: dyc/dx = (2m/p²) * (p - x)
        # Backward section gradient: dyc/dx = (2m/(1-p)²) * (p - x)
        dyc_dx = np.where(x < p,
                          2 * m / p**2 * (p - x),
                          2 * m / (1 - p)**2 * (p - x))
    else:
        # Symmetric airfoil: zero gradient
        dyc_dx = np.zeros_like(x)
    
    # Calculate angle of camber line at each point
    # This angle is used to rotate the thickness perpendicular to the camber line
    theta = np.arctan(dyc_dx)
    
    # Calculate upper and lower surface coordinates
    # The thickness is applied perpendicular to the camber line, not vertically
    # Upper surface: move thickness distribution in direction normal to camber line (away from chord)
    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    
    # Lower surface: move thickness distribution in direction normal to camber line (toward chord)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)
    
    return xu, yu, xl, yl

def generate_aerofoil_file(naca_number: str, filename: str):
    """
    Export aerofoil coordinates to file for meshing.
    
    Generates a closed airfoil profile by combining upper and lower surfaces
    in the correct order for CFD mesh generation. The profile starts at the
    trailing edge, follows the upper surface to the leading edge, then follows
    the lower surface back to the trailing edge.
    
    Args:
        naca_number: NACA 4-digit designation (e.g., "2412")
        filename: Output file path (typically .dat or .txt format)
    
    Returns:
        x_coords, y_coords: Combined coordinate arrays for the complete airfoil profile
    """
    # Generate upper and lower surface coordinates
    xu, yu, xl, yl = naca_4digit(naca_number)
    
    # Combine into single continuous curve for meshing
    # The profile order is: Trailing Edge → Upper Surface (reversed) → Leading Edge → Lower Surface → Trailing Edge
    # xu[::-1] reverses the upper surface to go from TE to LE
    # xl[1:] skips the first point of lower surface to avoid duplicating the leading edge
    x_coords = np.concatenate([xu[::-1], xl[1:]])
    y_coords = np.concatenate([yu[::-1], yl[1:]])
    
    # Write to file in standard format for CFD meshers (e.g., GMSH, Salome)
    # Format: simple 2-column CSV with header
    with open(filename, 'w') as f:
        f.write(f"NACA {naca_number}\n")
        for xi, yi in zip(x_coords, y_coords):
            # Format with 6 decimal places for precision without excessive file size
            f.write(f"{xi:.6f} {yi:.6f}\n")
    
    return x_coords, y_coords