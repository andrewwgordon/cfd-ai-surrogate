"""
mesh_generator.py - CFD Mesh Generation for Aerofoil Analysis

This module generates high-quality 2D unstructured meshes for aerodynamic simulations 
around aerofoil geometries using Gmsh (https://gmsh.info/). The mesh is optimized for 
CFD analysis with fine resolution near the aerofoil surface and progressively coarser
elements away from the body.

MESH GENERATION STRATEGY:
========================
1. Define aerofoil geometry as a closed spline curve from provided coordinates
2. Create a circular farfield domain (outer boundary) for the computational domain
3. Generate a planar surface by subtracting the aerofoil from the farfield circle
4. Apply boundary layer refinement near the aerofoil surface using advancing layers
5. Use transfinite mesh sizing fields to control element size transitions

This approach ensures:
- Accurate resolution of flow features near the aerofoil (boundary layer, wake)
- Efficient computation through coarser elements in the far-field
- Proper boundary conditions applied to different domains (wall, inlet, outlet)

MATHEMATICAL CONCEPTS:
======================
Mesh Sizing Fields: The mesh size parameter defines the target element edge length.
    - Near aerofoil (mesh_size_airfoil): Small elements for high gradient resolution
    - Far-field (mesh_size_farfield): Large elements to reduce computational cost
    
Boundary Layer Mesh: Uses a growth ratio to progressively increase element size away
    from the aerofoil surface. For viscous CFD, this captures the laminar/turbulent
    boundary layer effects on aerodynamic forces.
    
    Layer thickness growth: h_i = h_0 * r^(i-1)
    where: h_0 = initial layer thickness
           r = growth ratio (typically 1.1-1.3)
           i = layer number (1 to NbLayers)
"""

import gmsh
import numpy as np

def create_aerofoil_mesh(aerofoil_coords: np.ndarray, 
                          mesh_size_airfoil: float = 0.005,
                          mesh_size_farfield: float = 0.5,
                          farfield_radius: float = 20.0,
                          output_file: str = "aerofoil.msh"):
    """
    Generate a 2D unstructured mesh for aerofoil CFD analysis using Gmsh.
    
    Creates a computational domain consisting of a circular farfield region with an
    embedded aerofoil geometry. The mesh uses a boundary layer mesh strategy near
    the aerofoil surface to accurately capture aerodynamic effects.
    
    GEOMETRY SETUP:
    - Aerofoil: Defined by input coordinates, forms an inner boundary
    - Farfield: Circular domain centered at (0.5, 0) with specified radius
    - Computational domain: Fluid region between farfield circle and aerofoil
    
    MESH QUALITY FEATURES:
    - Boundary layer cells near aerofoil for accurate force/moment prediction
    - Graded mesh transitioning from fine to coarse elements
    - Physical groups for applying boundary conditions in solver
    
    Args:
        aerofoil_coords (np.ndarray): Nx2 array of aerofoil coordinates [x, y]
            Expected to form a closed loop (last point connects to first).
            Typically generated from NACA equations or experimental data.
            Shape: (N_points, 2)
            
        mesh_size_airfoil (float): Target element size near aerofoil surface [chords]
            Controls mesh refinement at the wall. Smaller values give finer mesh.
            Default 0.005 is suitable for viscous flow analysis.
            Typical range: 0.001 - 0.01 for engineering accuracy
            
        mesh_size_farfield (float): Target element size at farfield boundary [chords]
            Controls coarseness far from aerofoil. Larger values reduce elements.
            Default 0.5 provides reasonable domain coverage.
            Typical range: 0.1 - 1.0 depending on domain size
            
        farfield_radius (float): Distance from aerofoil to farfield boundary [chords]
            Defines the outer boundary of the computational domain.
            Default 20.0 is sufficient for most aerodynamic applications.
            Rule: radius should be ≥ 10-20 chord lengths to minimize wall effects
            
        output_file (str): Path and filename for output mesh file (*.msh format)
            Gmsh binary format (version 2.2) compatible with solvers
            
    Returns:
        str: Path to the generated mesh file
        
    PHYSICS RELEVANCE:
    - Boundary layer: First few elements capture viscous effects (shear stress, separation)
    - Element size ratio: Controls numerical stability through Courant number
    - Circular farfield: Mimics open-domain conditions, reduces computational cost
    """
    
    # Initialize Gmsh environment
    # gmsh.initialize() sets up the Gmsh kernel, required for all operations
    gmsh.initialize()
    
    # Create a new model named "aerofoil" for this mesh generation task
    # Models allow multiple geometries to be managed within a single Gmsh session
    gmsh.model.add("aerofoil")
    
    # ==================== AEROFOIL GEOMETRY ====================
    # Convert discrete aerofoil coordinates into a smooth spline curve.
    # This step interpolates the coordinate points to create a continuous surface.
    
    points = []
    
    # Iterate through aerofoil coordinates and create Gmsh point objects
    # gmsh.model.geo.addPoint(x, y, z, lcar) creates a geometric point where:
    #   x, y, z: Cartesian coordinates (z=0 for 2D)
    #   lcar: Characteristic length (mesh size at this point)
    for i, (x, y) in enumerate(aerofoil_coords):
        pt = gmsh.model.geo.addPoint(x, y, 0, mesh_size_airfoil)
        points.append(pt)
    
    # Create a smooth B-spline interpolating all aerofoil points
    # addSpline(points) creates a curve passing through all specified points
    # By appending points[0] to the end, we close the curve to form a loop:
    #   Upper surface: trailing edge (0) → leading edge → upper → trailing edge
    #   Lower surface: trailing edge → lower → trailing edge (0)
    # This ensures the aerofoil is a closed boundary for surface definition
    aerofoil_curve = gmsh.model.geo.addSpline(points + [points[0]])
    
    # Create a curve loop from the aerofoil spline
    # A curve loop is a topological entity representing a closed boundary
    # Required for defining a surface (surfaces need bounding curves)
    aerofoil_loop = gmsh.model.geo.addCurveLoop([aerofoil_curve])
    
    # ==================== FARFIELD GEOMETRY ====================
    # Define the outer boundary as a circle centered at (0.5, 0) with radius = farfield_radius
    # The center is at x=0.5 (quarter-chord) to capture leading edge effects asymmetrically.
    # A circular boundary mimics the "boundary at infinity" in theoretical aerodynamics.
    
    # Create center point of the circular farfield boundary
    # This point is the geometric center used to define circular arcs
    center_pt = gmsh.model.geo.addPoint(0.5, 0, 0, mesh_size_farfield)
    
    # Create four cardinal points on the circle boundary
    # Using four arcs instead of a single circle object for compatibility with Gmsh API
    # Mathematical definition (circle centered at (0.5, 0) with radius r):
    #   x(θ) = 0.5 + r*cos(θ)
    #   y(θ) = 0.5*r*sin(θ)
    # For r = farfield_radius:
    circle_pt1 = gmsh.model.geo.addPoint(0.5 + farfield_radius, 0, 0, mesh_size_farfield)           # θ = 0°   (right)
    circle_pt2 = gmsh.model.geo.addPoint(0.5, farfield_radius, 0, mesh_size_farfield)              # θ = 90°  (top)
    circle_pt3 = gmsh.model.geo.addPoint(0.5 - farfield_radius, 0, 0, mesh_size_farfield)          # θ = 180° (left)
    circle_pt4 = gmsh.model.geo.addPoint(0.5, -farfield_radius, 0, mesh_size_farfield)             # θ = 270° (bottom)
    
    # Create four circular arcs connecting the cardinal points
    # addCircleArc(start_point, center, end_point) creates a 90° arc
    # Gmsh uses the mathematical convention: arc is on the same side of start→end as center
    # By chaining four 90° arcs, we form a complete circle
    arc1 = gmsh.model.geo.addCircleArc(circle_pt1, center_pt, circle_pt2)  # Right → Top
    arc2 = gmsh.model.geo.addCircleArc(circle_pt2, center_pt, circle_pt3)  # Top → Left
    arc3 = gmsh.model.geo.addCircleArc(circle_pt3, center_pt, circle_pt4)  # Left → Bottom
    arc4 = gmsh.model.geo.addCircleArc(circle_pt4, center_pt, circle_pt1)  # Bottom → Right
    
    # Create a curve loop from all four arcs to form the farfield boundary
    # The order matters: arcs must form a continuous, closed loop
    # Counterclockwise orientation is the standard mathematical convention
    farfield_loop = gmsh.model.geo.addCurveLoop([arc1, arc2, arc3, arc4])
    
    # ==================== COMPUTATIONAL DOMAIN ====================
    # Define the fluid region as the area between the aerofoil and farfield boundaries
    # Using set theory: Domain = Farfield circle - Aerofoil region
    # This creates a surface with two holes/boundaries (one inner, one outer)
    
    # addPlaneSurface([outer_loop, inner_loop1, inner_loop2, ...])
    # Creates a planar surface bounded by outer_loop with holes defined by inner loops
    # Mathematical interpretation: surface consists of all points inside the outer loop
    # but outside all inner loops (representing solid aerofoil)
    surface = gmsh.model.geo.addPlaneSurface([farfield_loop, aerofoil_loop])
    
    # ==================== GEOMETRY SYNCHRONIZATION ====================
    # Synchronize CAD kernel and mesh generation
    # This step converts the geometric model to a format ready for meshing
    # Must be called after all geometric entities (points, curves, surfaces) are defined
    # But before applying mesh fields or generating the mesh
    gmsh.model.geo.synchronize()
    
    # ==================== BOUNDARY LAYER MESH FIELD ====================
    # Create a boundary layer mesh to accurately capture viscous effects near aerofoil
    # This is critical for CFD: aerodynamic forces (lift, drag) are dominated by
    # wall shear stress (skin friction) and pressure gradients in the boundary layer.
    
    # Add a BoundaryLayer field to the mesh
    # Mesh fields in Gmsh are used to control local mesh density based on various criteria
    gmsh.model.mesh.field.add("BoundaryLayer", 1)
    
    # Specify which curves get boundary layer refinement
    # We apply it to the aerofoil surface where viscous effects are important
    gmsh.model.mesh.field.setNumbers(1, "CurvesList", [aerofoil_curve])
    
    # Initial layer thickness at the wall
    # This is the thickness of the first element layer adjacent to the aerofoil surface
    # Must be sufficiently small to resolve the boundary layer
    # Typical values: 0.0001 to 0.001 times chord length
    # y+ ≈ ρ u_τ y / μ: for y+ < 1 (wall-resolved turbulence), y must be very small
    gmsh.model.mesh.field.setNumber(1, "Size", 0.001)
    
    # Growth ratio between successive layers
    # Each layer is ratio * (previous layer thickness)
    # Ratio = 1.2 means each layer is 20% thicker than the one before
    # This creates a smooth size transition without sudden jumps
    # Formula for layer i: thickness_i = initial_thickness * ratio^(i-1)
    gmsh.model.mesh.field.setNumber(1, "Ratio", 1.2)
    
    # Number of boundary layers to generate
    # 20 layers with ratio 1.2 gives cumulative thickness:
    #   Total = Size * (ratio^NbLayers - 1) / (ratio - 1)
    #        ≈ 0.001 * (1.2^20 - 1) / 0.2 ≈ 0.06 chord lengths
    # This extends the refinement zone ~5% of domain size, balancing resolution vs cost
    gmsh.model.mesh.field.setNumber(1, "NbLayers", 20)
    
    # Activate this field as a boundary layer mesh
    # This tells Gmsh to use this field for automatic layer generation
    gmsh.model.mesh.field.setAsBoundaryLayer(1)
    
    # ==================== PHYSICAL GROUPS ====================
    # Define physical groups to label regions and boundaries for solver input
    # Physical groups organize mesh entities (edges, surfaces) into named regions
    # The solver uses these labels to apply boundary conditions:
    #   - Dirichlet conditions (fixed values) on walls
    #   - Neumann conditions (gradient/flux) at far-field
    #   - Field variables defined on fluid regions
    
    # Physical group for aerofoil wall surface (1D curve in 2D mesh)
    # Tag = 1 (internal Gmsh ID), Name = "aerofoil" (human-readable label)
    # Used by solver to apply: no-slip boundary condition (u = 0), wall heating, etc.
    gmsh.model.addPhysicalGroup(1, [aerofoil_curve], name="aerofoil")
    
    # Physical group for far-field boundary (1D curves forming outer boundary)
    # All four arc segments combined into single physical group
    # Used by solver to apply: free-stream boundary conditions, radiation conditions
    gmsh.model.addPhysicalGroup(1, [arc1, arc2, arc3, arc4], name="farfield")
    
    # Physical group for fluid domain (2D surface)
    # Dimension 2 indicates a surface (vs curves, which are dimension 1)
    # Used by solver to apply: conservation equations (continuity, momentum, energy)
    # All elements in this region are integrated for aerodynamic force computation
    gmsh.model.addPhysicalGroup(2, [surface], name="fluid")
    
    # ==================== MESH GENERATION ====================
    # Generate the unstructured 2D finite element mesh using Gmsh's algorithms
    # Gmsh uses Delaunay triangulation combined with frontal advancing-front method
    # The mesh density is controlled by the Size field (characteristic length)
    
    # Generate 2D mesh (triangular elements)
    # Argument 2 specifies 2D meshing (1=1D line elements, 2=2D triangles, 3=3D tetrahedra)
    # Gmsh automatically:
    #   - Respects the boundary layer field for fine elements near aerofoil
    #   - Uses mesh_size_airfoil and mesh_size_farfield for element size targets
    #   - Creates transition elements between different size regions
    #   - Ensures element quality (angles, aspect ratios)
    gmsh.model.mesh.generate(2)
    
    # ==================== OUTPUT ====================
    # Write mesh to disk in Gmsh native format
    # gmsh.write(filename) saves the mesh in MSH format (Gmsh v2.2 binary)
    # This format includes:
    #   - Node coordinates and IDs
    #   - Element connectivity (triangle vertex indices)
    #   - Physical group definitions (boundary condition labels)
    #   - Element tags for field data (if any)
    # Most CFD solvers (OpenFOAM, SU2, Fluent) can import MSH files
    gmsh.write(output_file)
    
    # ==================== CLEANUP ====================
    # Finalize Gmsh and release allocated memory
    # After gmsh.finalize(), cannot use gmsh functions without re-initializing
    # Clean shutdown ensures all temporary files are removed
    gmsh.finalize()
    
    return output_file